"""OOT Platform Contract Test Suite (CPU-only CI gate).

Validates the out-of-tree (OOT) hardware platform extension contract against a
minimal CPU-backed ``MockOOTPlatform(SRTPlatform)`` fixture without requiring a
GPU or any accelerator packages:

1. ``BaseFusedOp`` contract & fallback: core fused-op layers dispatch cleanly
   to ``forward_native`` on ``MockOOTPlatform`` with zero CUDA calls, and OOT
   ``register_oot_forward`` / ``register_oot_compile_forward`` overrides work
   without touching CUDA.
2. Unguarded CUDA import / call guard (AST + runtime): prevents new unguarded
   top-level ``import sgl_kernel``, ``import flashinfer``, or
   ``torch.cuda.get_device_capability()`` regressions in platform, attention,
   and kernel modules, and verifies core OOT modules import cleanly at runtime
   when CUDA packages are absent and CUDA calls are forbidden.
3. ``SRTPlatform`` OOT plugin contract: enforces subclass method signature
   compatibility with ``SRTPlatform``, conservative ``PlatformCapabilities``
   defaults, and OOT guard helpers.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Iterator
from unittest.mock import patch

import torch
import torch.nn.functional as F

import sglang.kernels.fused_op as fo
import sglang.srt.platforms as plat_mod
from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.platforms import _load_platform_class
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import (
    PlatformCapabilities,
    SRTPlatform,
    reject_out_of_tree_path,
    require_out_of_tree_impl,
)
from sglang.srt.platforms.mlu import MluSRTPlatform
from sglang.srt.platforms.mps import MpsSRTPlatform
from sglang.srt.platforms.musa import MusaSRTPlatform
from sglang.srt.platforms.npu import NPUSRTPlatform
from sglang.srt.platforms.rocm import RocmSRTPlatform
from sglang.srt.platforms.sail import SailSRTPlatform
from sglang.srt.platforms.xpu import XpuSRTPlatform
from sglang.srt.runtime_context import get_context, get_platform
from sglang.srt.utils import device as device_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_REPO_PYTHON_ROOT = Path(__file__).resolve().parents[4] / "python"
_SGLANG_PKG_ROOT = _REPO_PYTHON_ROOT / "sglang"

# In-tree SRTPlatform subclasses whose method signatures must stay compatible
# with the SRTPlatform base contract.
_IN_TREE_PLATFORMS: tuple[type[SRTPlatform], ...] = (
    CudaSRTPlatform,
    CpuSRTPlatform,
    RocmSRTPlatform,
    NPUSRTPlatform,
    XpuSRTPlatform,
    MusaSRTPlatform,
    MpsSRTPlatform,
    MluSRTPlatform,
    SailSRTPlatform,
)

# Directories scanned by the AST guard for unguarded top-level CUDA-only
# imports (`sgl_kernel`, `flashinfer`) and `torch.cuda.get_device_capability()`.
# `kernels/aot` is excluded because it IS the standalone `sgl_kernel` AOT
# package plus its dedicated CUDA unit tests and benchmarks.
_AST_SCAN_DIRS: tuple[str, ...] = (
    "srt/platforms",
    "srt/layers/attention",
    "kernels",
)
_AST_EXCLUDED_PREFIXES: tuple[str, ...] = ("kernels/aot/",)

# Explicit allowlist of pre-existing modules with unguarded top-level
# `sgl_kernel` / `flashinfer` imports or `torch.cuda.get_device_capability()`
# calls. Kept as a bidirectional ratchet: any *new* offender fails CI, and
# removing an offender from the codebase requires deleting its entry here so
# the list only shrinks over time.
_KNOWN_UNGUARDED_CUDA_MODULES: frozenset[str] = frozenset(
    {
        # srt/layers/attention — unconditional sgl_kernel / flashinfer imports
        "srt/layers/attention/flashattention_backend.py",
        "srt/layers/attention/linear/kernels/gdn_xpu.py",
        "srt/layers/attention/llada2_cfg_flashinfer_backend.py",
        "srt/layers/attention/minicpm/sparse_utils.py",
        "srt/layers/attention/xpu_backend.py",
        # kernels/ops — CUDA / FlashInfer / XPU-specific kernel implementations
        "kernels/ops/attention/fla/utils.py",
        "kernels/ops/attention/linear/kda_nvidia_prefill/fuse_k4_only_persistent.py",
        "kernels/ops/communication/quick_all_reduce_hip.py",
        "kernels/ops/diffusion/gemm/flux3_fp8_prims_ts.py",
        "kernels/ops/diffusion/gemm/flux3_nvfp4_prims_ts.py",
        "kernels/ops/diffusion/gemm/flux3_prims_ts_config.py",
        "kernels/ops/diffusion/norm/scale_residual_norm_scale_shift_sycl.py",
        "kernels/ops/diffusion/rope/rmsnorm_interleaved_rope_cutedsl.py",
        "kernels/ops/gemm/nvfp4_gemm_swiglu_nvfp4_quant.py",
        "kernels/ops/moe/inkling2_flashinfer_moe.py",
        "kernels/ops/speculative/uno_tree.py",
    }
)

# Core OOT-compatible modules that must import cleanly at runtime when
# `MockOOTPlatform` is active, `sgl_kernel`/`flashinfer` are unavailable, and
# `torch.cuda.*` calls are forbidden.
_CORE_OOT_IMPORTABLE_MODULES: tuple[str, ...] = (
    # Platform abstraction
    "sglang.srt.platforms",
    "sglang.srt.platforms.interface",
    "sglang.srt.platforms.device_mixin",
    "sglang.srt.platforms.cpu",
    "sglang.srt.platforms.cuda",
    "sglang.srt.platforms.rocm",
    "sglang.srt.platforms.npu",
    "sglang.srt.platforms.xpu",
    "sglang.srt.platforms.musa",
    "sglang.srt.platforms.mps",
    "sglang.srt.platforms.mlu",
    "sglang.srt.platforms.sail",
    # Unified kernels infrastructure
    "sglang.kernels",
    "sglang.kernels.fused_op",
    "sglang.kernels.registry",
    "sglang.kernels.spec",
    "sglang.kernels.selector",
    "sglang.kernels.ops.activation",
    # Attention abstractions & hardware-agnostic backends
    "sglang.srt.layers.attention.base_attn_backend",
    "sglang.srt.layers.attention.attention_registry",
    "sglang.srt.layers.attention.torch_native_backend",
    "sglang.srt.layers.attention.local_attention",
    "sglang.srt.layers.attention.verify_mask",
    "sglang.srt.layers.attention.kv_shard_hooks",
    # Core BaseFusedOp layer modules
    "sglang.srt.layers.layernorm",
    "sglang.srt.layers.activation",
    "sglang.srt.layers.rotary_embedding.base",
    "sglang.srt.layers.moe.topk",
)


# ---------------------------------------------------------------------------
# Reusable MockOOTPlatform fixture & activation context
# ---------------------------------------------------------------------------


class MockOOTPlatform(SRTPlatform):
    """Minimal CPU-backed out-of-tree platform fixture for contract testing."""

    _enum = PlatformEnum.OOT
    device_name = "mock_oot"
    device_type = "cpu"
    capabilities = PlatformCapabilities()

    def get_dispatch_key_name(self) -> str:
        return "mock_oot"

    def get_device(self, device_id: int = 0) -> str:
        return "cpu"

    def set_device(self, device: torch.device) -> None:
        return None

    def get_device_capability(self, device_id: int = 0):
        return None

    def get_device_total_memory(self, device_id: int = 0) -> int:
        return 1 << 30

    def get_current_memory_usage(self, device=None) -> float:
        return 0.0

    def get_default_attention_backend(self) -> str:
        return "torch_native"


def _forbid_cuda_call(api_name: str):
    def _raiser(*args, **kwargs):
        raise AssertionError(
            f"Unexpected CUDA call torch.cuda.{api_name}() on MockOOTPlatform"
        )

    return _raiser


def _clear_platform_caches() -> None:
    fo._oot_dispatch_key.cache_clear()
    fo._platform_key.cache_clear()
    for probe in (
        device_utils.is_cuda,
        device_utils.is_cuda_alike,
        device_utils.is_cpu,
        device_utils.is_sm100_supported,
        device_utils.is_flashinfer_available,
    ):
        probe.cache_clear()


@contextlib.contextmanager
def activate_mock_oot_platform(
    platform: SRTPlatform | None = None,
) -> Iterator[SRTPlatform]:
    """Activate ``platform`` (default ``MockOOTPlatform``) and forbid CUDA calls."""
    active = platform if platform is not None else MockOOTPlatform()
    saved_platform = plat_mod._current_platform
    saved_oot = {k: dict(v) for k, v in BaseFusedOp._oot_forward_registry.items()}
    saved_compile = {
        k: dict(v) for k, v in BaseFusedOp._oot_compile_forward_registry.items()
    }
    saved_forced = fo._forced_backend

    plat_mod._current_platform = active
    fo.set_fused_op_backend(None)
    _clear_platform_caches()
    try:
        with (
            patch.object(device_utils, "current_platform", active),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(
                torch.cuda,
                "get_device_capability",
                side_effect=_forbid_cuda_call("get_device_capability"),
            ),
            patch.object(
                torch.cuda,
                "current_device",
                side_effect=_forbid_cuda_call("current_device"),
            ),
            patch.object(
                torch.cuda,
                "set_device",
                side_effect=_forbid_cuda_call("set_device"),
            ),
            patch.object(
                torch.cuda,
                "synchronize",
                side_effect=_forbid_cuda_call("synchronize"),
            ),
        ):
            yield active
    finally:
        plat_mod._current_platform = saved_platform
        fo._forced_backend = saved_forced
        BaseFusedOp._oot_forward_registry.clear()
        BaseFusedOp._oot_forward_registry.update(saved_oot)
        BaseFusedOp._oot_compile_forward_registry.clear()
        BaseFusedOp._oot_compile_forward_registry.update(saved_compile)
        _clear_platform_caches()


# ---------------------------------------------------------------------------
# AST scanning helpers
# ---------------------------------------------------------------------------


def _scan_unguarded_top_level_cuda(path: Path) -> list[tuple[int, str]]:
    """Return ``(lineno, desc)`` for unguarded top-level CUDA imports/calls.

    Inspects statements directly in module body (outside ``def`` / ``class`` /
    ``try`` / ``if`` guards) for:
      - ``import sgl_kernel`` / ``from sgl_kernel... import ...``
      - ``import flashinfer`` / ``from flashinfer... import ...``
      - calls to ``torch.cuda.get_device_capability(...)``
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    findings: list[tuple[int, str]] = []
    for stmt in tree.body:
        if isinstance(
            stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Try, ast.If)
        ):
            continue
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                top = alias.name.split(".", 1)[0]
                if top in ("sgl_kernel", "flashinfer"):
                    findings.append((stmt.lineno, f"import {alias.name}"))
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            top = stmt.module.split(".", 1)[0]
            if top in ("sgl_kernel", "flashinfer"):
                findings.append((stmt.lineno, f"from {stmt.module} import ..."))
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call):
                callee = ast.unparse(sub.func)
                if callee == "torch.cuda.get_device_capability":
                    findings.append((sub.lineno, f"{callee}()"))
    return findings


def _check_subclass_signatures(
    sub_cls: type[SRTPlatform], base_cls: type[SRTPlatform] = SRTPlatform
) -> list[str]:
    """Compare methods defined on ``sub_cls`` against ``base_cls`` signatures."""
    base_methods = {
        name: inspect.signature(getattr(base_cls, name))
        for name, _ in inspect.getmembers(
            base_cls,
            predicate=lambda obj: inspect.isfunction(obj) or inspect.ismethod(obj),
        )
        if not name.startswith("__")
    }
    mismatches: list[str] = []
    for name, base_sig in base_methods.items():
        if name not in sub_cls.__dict__:
            continue
        sub_sig = inspect.signature(getattr(sub_cls, name))
        base_params = [
            (p.name, p.kind, p.default is not inspect.Parameter.empty)
            for p in base_sig.parameters.values()
        ]
        sub_params = [
            (p.name, p.kind, p.default is not inspect.Parameter.empty)
            for p in sub_sig.parameters.values()
        ]
        if base_params != sub_params:
            mismatches.append(
                f"{sub_cls.__name__}.{name}: expected {base_sig}, got {sub_sig}"
            )
    return mismatches


# ---------------------------------------------------------------------------
# 1. BaseFusedOp contract & fallback on MockOOTPlatform
# ---------------------------------------------------------------------------


class TestOOTBaseFusedOpContract(CustomTestCase):
    """Core BaseFusedOp subclasses fall back to native and accept OOT overrides."""

    def test_core_fused_ops_dispatch_to_forward_native_without_cuda(self):
        torch.manual_seed(0)
        with activate_mock_oot_platform(), get_context().override_server_args():
            from sglang.srt.layers.activation import (
                GeluAndMul,
                NewGELU,
                QuickGELU,
                ReLU2,
                SiluAndMul,
            )
            from sglang.srt.layers.layernorm import (
                Gemma3RMSNorm,
                Gemma4RMSNorm,
                GemmaRMSNorm,
                LayerNorm,
                RMSNorm,
            )
            from sglang.srt.layers.moe.topk import TopK
            from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding

            x = torch.randn(4, 16)
            res = torch.randn(4, 16)

            # RMSNorm (with and without residual)
            rms = RMSNorm(hidden_size=16)
            y = rms(x)
            self.assertEqual(rms._forward_method, rms.forward_native)
            torch.testing.assert_close(y, rms.forward_native(x))
            y_res, new_res = rms(x.clone(), res.clone())
            ref_y, ref_res = rms.forward_native(x.clone(), res.clone())
            torch.testing.assert_close(y_res, ref_y)
            torch.testing.assert_close(new_res, ref_res)

            # GemmaRMSNorm, Gemma3RMSNorm, Gemma4RMSNorm, LayerNorm
            for norm_cls in (GemmaRMSNorm, Gemma3RMSNorm, Gemma4RMSNorm, LayerNorm):
                with self.subTest(op=norm_cls.__name__):
                    op = norm_cls(16)
                    out = op(x)
                    self.assertEqual(op._forward_method, op.forward_native)
                    torch.testing.assert_close(out, op.forward_native(x))

            # SiluAndMul & GeluAndMul
            x2 = torch.randn(4, 32)
            silu = SiluAndMul()
            silu_out = silu(x2)
            self.assertEqual(silu._forward_method, silu.forward_native)
            torch.testing.assert_close(silu_out, F.silu(x2[..., :16]) * x2[..., 16:])

            for approx in ("none", "tanh"):
                with self.subTest(op="GeluAndMul", approximate=approx):
                    gelu = GeluAndMul(approximate=approx)
                    gelu_out = gelu(x2)
                    self.assertEqual(gelu._forward_method, gelu.forward_native)
                    torch.testing.assert_close(
                        gelu_out, F.gelu(x2[..., :16], approximate=approx) * x2[..., 16:]
                    )

            # Elementwise activation ops
            for act_cls in (NewGELU, ReLU2, QuickGELU):
                with self.subTest(op=act_cls.__name__):
                    op = act_cls()
                    out = op(x)
                    self.assertEqual(op._forward_method, op.forward_native)
                    torch.testing.assert_close(out, op.forward_native(x))

            # RotaryEmbedding (neox and interleaved)
            positions = torch.arange(4, dtype=torch.long)
            q = torch.randn(4, 32)
            k = torch.randn(4, 32)
            for is_neox in (True, False):
                with self.subTest(op="RotaryEmbedding", is_neox_style=is_neox):
                    rope = RotaryEmbedding(
                        head_size=16,
                        rotary_dim=16,
                        max_position_embeddings=64,
                        base=10000,
                        is_neox_style=is_neox,
                        dtype=torch.float32,
                    )
                    q_out, k_out = rope(positions, q.clone(), k.clone())
                    self.assertEqual(rope._forward_method, rope.forward_native)
                    ref_q, ref_k = rope.forward_native(positions, q.clone(), k.clone())
                    torch.testing.assert_close(q_out, ref_q)
                    torch.testing.assert_close(k_out, ref_k)

            # TopK
            topk = TopK(top_k=2, layer_id=0, is_draft=False)
            router_logits = torch.randn(4, 8)
            topk_out = topk(x, router_logits)
            self.assertEqual(topk._forward_method, topk.forward_native)
            self.assertEqual(topk_out.topk_weights.shape, (4, 2))
            self.assertEqual(topk_out.topk_ids.shape, (4, 2))

    def test_register_oot_forward_overrides_core_ops_without_cuda(self):
        with activate_mock_oot_platform(), get_context().override_server_args():
            from sglang.srt.layers.activation import GeluAndMul, SiluAndMul
            from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
            from sglang.srt.layers.moe.topk import TopK
            from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding

            calls: list[str] = []

            def oot_rmsnorm(self, x, residual=None):
                calls.append(f"rmsnorm:{self.hidden_size}")
                return x + 42.0

            def oot_silu(self, x):
                calls.append("silu_and_mul")
                return x[..., : x.shape[-1] // 2] + 7.0

            def oot_gelu(self, x):
                calls.append(f"gelu_and_mul:{self.approximate}")
                return x[..., : x.shape[-1] // 2] + 9.0

            def oot_rope(self, positions, query, key=None):
                calls.append(f"rope:{self.head_size}")
                return query + 1.0, (key + 2.0 if key is not None else None)

            def oot_topk(self, hidden_states, router_logits, **kwargs):
                calls.append(f"topk:{self.layer_id}")
                return "mock_oot_topk_result"

            BaseFusedOp.register_oot_forward(RMSNorm, oot_rmsnorm, "mock_oot")
            BaseFusedOp.register_oot_forward(SiluAndMul, oot_silu, "mock_oot")
            BaseFusedOp.register_oot_forward(GeluAndMul, oot_gelu, "mock_oot")
            BaseFusedOp.register_oot_forward(RotaryEmbedding, oot_rope, "mock_oot")
            BaseFusedOp.register_oot_forward(TopK, oot_topk, "mock_oot")
            # Inactive platform registration must not trigger on mock_oot.
            BaseFusedOp.register_oot_forward(
                GemmaRMSNorm,
                lambda self, x, residual=None: (_ for _ in ()).throw(
                    AssertionError("wrong platform key invoked")
                ),
                "other_oot",
            )

            x = torch.zeros(2, 16)
            x2 = torch.zeros(2, 32)
            torch.testing.assert_close(RMSNorm(16)(x), torch.full((2, 16), 42.0))
            torch.testing.assert_close(SiluAndMul()(x2), torch.full((2, 16), 7.0))
            torch.testing.assert_close(
                GeluAndMul(approximate="tanh")(x2), torch.full((2, 16), 9.0)
            )
            q_out, k_out = RotaryEmbedding(
                head_size=16,
                rotary_dim=16,
                max_position_embeddings=32,
                base=10000,
                is_neox_style=True,
                dtype=torch.float32,
            )(torch.arange(2), x, x)
            torch.testing.assert_close(q_out, torch.ones_like(x))
            torch.testing.assert_close(k_out, torch.full_like(x, 2.0))
            self.assertEqual(
                TopK(top_k=2, layer_id=3, is_draft=False)(x, torch.zeros(2, 4)),
                "mock_oot_topk_result",
            )
            self.assertEqual(
                calls,
                [
                    "rmsnorm:16",
                    "silu_and_mul",
                    "gelu_and_mul:tanh",
                    "rope:16",
                    "topk:3",
                ],
            )

            # Exact-type isolation: GemmaRMSNorm still falls back to forward_native.
            gnorm = GemmaRMSNorm(16)
            torch.testing.assert_close(gnorm(x), gnorm.forward_native(x))
            self.assertEqual(gnorm._forward_method, gnorm.forward_native)

    def test_register_oot_compile_forward_roundtrip_without_cuda(self):
        with activate_mock_oot_platform():
            from sglang.srt.layers.activation import SiluAndMul

            BaseFusedOp.register_oot_forward(
                SiluAndMul, lambda self, x: x[..., : x.shape[-1] // 2] + 1.0, "mock_oot"
            )
            BaseFusedOp.register_oot_compile_forward(
                SiluAndMul, lambda self, x: x[..., : x.shape[-1] // 2] + 5.0, "mock_oot"
            )

            op = SiluAndMul()
            x = torch.zeros(2, 8)
            torch.testing.assert_close(op(x), torch.ones(2, 4))

            op.enter_torch_compile(num_tokens=2)
            op.enter_torch_compile(num_tokens=4)  # idempotent
            self.assertTrue(op.is_torch_compile)
            torch.testing.assert_close(op(x), torch.full((2, 4), 5.0))

            op.leave_torch_compile()
            self.assertFalse(op.is_torch_compile)
            torch.testing.assert_close(op(x), torch.ones(2, 4))


# ---------------------------------------------------------------------------
# 2. Unguarded CUDA import / call guard (AST + runtime)
# ---------------------------------------------------------------------------


class TestOOTUnguardedCudaGuard(CustomTestCase):
    """Prevent unguarded top-level CUDA imports/calls in OOT-visible modules."""

    def test_no_new_unguarded_top_level_cuda_imports_or_calls(self):
        offenders: dict[str, list[tuple[int, str]]] = {}
        for rel_dir in _AST_SCAN_DIRS:
            scan_root = _SGLANG_PKG_ROOT / rel_dir
            self.assertTrue(scan_root.is_dir(), f"Expected scan dir: {scan_root}")
            for py_file in sorted(scan_root.rglob("*.py")):
                rel_path = py_file.relative_to(_SGLANG_PKG_ROOT).as_posix()
                if any(rel_path.startswith(p) for p in _AST_EXCLUDED_PREFIXES):
                    continue
                findings = _scan_unguarded_top_level_cuda(py_file)
                if findings:
                    offenders[rel_path] = findings

        found_set = frozenset(offenders)
        new_regressions = sorted(found_set - _KNOWN_UNGUARDED_CUDA_MODULES)
        stale_allowlist = sorted(_KNOWN_UNGUARDED_CUDA_MODULES - found_set)

        if new_regressions:
            details = "\n".join(
                f"  {path}: {offenders[path]}" for path in new_regressions
            )
            self.fail(
                "New unguarded top-level sgl_kernel / flashinfer import or "
                "torch.cuda.get_device_capability() call detected. Guard it "
                "inside a function or platform check so OOT platforms can "
                f"import the module cleanly:\n{details}"
            )

        self.assertEqual(
            stale_allowlist,
            [],
            "Stale entries in _KNOWN_UNGUARDED_CUDA_MODULES (offenders were "
            "fixed — remove them from the allowlist to lock in the improvement): "
            f"{stale_allowlist}",
        )

    def test_core_oot_modules_import_without_cuda_packages_or_calls(self):
        """Fresh interpreter under MockOOTPlatform with CUDA blocked & poisoned."""
        script = f"""
import importlib
import sys
from unittest.mock import patch

class _BlockCudaPackagesFinder:
    _BLOCKED = frozenset({{"sgl_kernel", "flashinfer"}})
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in self._BLOCKED:
            raise ImportError(f"Blocked CUDA-only package on MockOOTPlatform: {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockCudaPackagesFinder())

import torch
import sglang.srt.platforms as plat_mod
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform

class _SubprocessMockOOTPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT
    device_name = "mock_oot"
    device_type = "cpu"
    capabilities = PlatformCapabilities()
    def get_dispatch_key_name(self) -> str:
        return "mock_oot"

plat_mod._current_platform = _SubprocessMockOOTPlatform()

def _forbid(name):
    def _fn(*args, **kwargs):
        raise AssertionError(f"Forbidden CUDA call torch.cuda.{{name}}() during import")
    return _fn

modules = {list(_CORE_OOT_IMPORTABLE_MODULES)!r}
with (
    patch.object(torch.cuda, "is_available", return_value=False),
    patch.object(torch.cuda, "get_device_capability", side_effect=_forbid("get_device_capability")),
    patch.object(torch.cuda, "current_device", side_effect=_forbid("current_device")),
    patch.object(torch.cuda, "set_device", side_effect=_forbid("set_device")),
    patch.object(torch.cuda, "synchronize", side_effect=_forbid("synchronize")),
):
    for mod_name in modules:
        importlib.import_module(mod_name)
"""
        env = os.environ.copy()
        existing_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{_REPO_PYTHON_ROOT}{os.pathsep}{existing_pythonpath}"
            if existing_pythonpath
            else str(_REPO_PYTHON_ROOT)
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=25,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"OOT clean-import subprocess failed:\nSTDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}",
        )


# ---------------------------------------------------------------------------
# 3. SRTPlatform OOT plugin contract & PlatformCapabilities
# ---------------------------------------------------------------------------


class TestSRTPlatformOOTContract(CustomTestCase):
    """Enforce SRTPlatform subclass signatures, capabilities, and OOT guards."""

    def test_mock_oot_platform_identity_and_loader_contract(self):
        plat = MockOOTPlatform()
        self.assertIsInstance(plat, SRTPlatform)
        self.assertTrue(plat.is_out_of_tree())
        self.assertFalse(plat.is_cuda())
        self.assertFalse(plat.is_cuda_alike())
        self.assertFalse(plat.is_cpu())
        self.assertEqual(plat.device_type, "cpu")
        self.assertEqual(plat.get_dispatch_key_name(), "mock_oot")
        self.assertEqual(plat.get_torch_distributed_backend_str(), "gloo")

        with patch(
            "sglang.srt.platforms.pkgutil.resolve_name", return_value=MockOOTPlatform
        ):
            resolved_cls = _load_platform_class("mock_pkg.platform:MockOOTPlatform")
        self.assertIs(resolved_cls, MockOOTPlatform)

    def test_platform_capabilities_conservative_defaults_and_immutability(self):
        caps = MockOOTPlatform().capabilities
        self.assertIsInstance(caps, PlatformCapabilities)
        for field in (
            "supports_triton",
            "graph_capture",
            "piecewise_graph",
            "hicache_device_kernels",
            "supports_pynccl",
            "supports_flashinfer",
            "prefill_only_noop_kv_pool",
        ):
            with self.subTest(capability=field):
                self.assertFalse(getattr(caps, field))

        # Frozen + kw_only struct contract
        with self.assertRaises((AttributeError, TypeError)):
            caps.supports_triton = True
        with self.assertRaises(TypeError):
            PlatformCapabilities(True)

        # supports_flashinfer capability gates availability even if package exists
        class _FlashInferOOT(MockOOTPlatform):
            capabilities = PlatformCapabilities(supports_flashinfer=True)

        for plat, expected in ((MockOOTPlatform(), False), (_FlashInferOOT(), True)):
            with (
                self.subTest(platform=type(plat).__name__),
                activate_mock_oot_platform(plat),
                patch.object(device_utils, "find_spec", return_value=object()),
                patch.dict(os.environ, SGLANG_IS_FLASHINFER_AVAILABLE="1"),
            ):
                device_utils.is_flashinfer_available.cache_clear()
                self.assertEqual(device_utils.is_flashinfer_available(), expected)
                self.assertEqual(get_platform().has_flashinfer, expected)

    def test_oot_guard_helpers_and_conservative_hook_defaults(self):
        oot = MockOOTPlatform()

        with self.assertRaisesRegex(
            NotImplementedError, "MockOOTPlatform.*mock_oot.*get_graph_runner_cls"
        ):
            require_out_of_tree_impl(
                oot, hook="get_graph_runner_cls", subsystem="graph runner"
            )

        with self.assertRaisesRegex(
            NotImplementedError, "MockOOTPlatform.*mock_oot.*cuda-only path"
        ):
            reject_out_of_tree_path(oot, subsystem="cuda-only path")

        # In-tree platforms are unaffected no-ops.
        for in_tree in (CudaSRTPlatform(), CpuSRTPlatform()):
            require_out_of_tree_impl(
                in_tree, hook="get_graph_runner_cls", subsystem="graph runner"
            )
            reject_out_of_tree_path(in_tree, subsystem="cuda-only path")

        # Conservative SRTPlatform hook defaults on OOT
        self.assertFalse(oot.is_pin_memory_available())
        self.assertFalse(oot.supports_speculative_algorithm("eagle"))
        self.assertFalse(
            oot.supports_speculative_draft_attention_backend("eagle", "fa3")
        )
        self.assertFalse(oot.support_mamba_cache_extra_buffer())
        self.assertFalse(oot.supports_kv_cache_dtype("custom_fp8"))
        for kind in ("mha", "mla", "dsa"):
            self.assertIsNone(oot.get_kv_pool_cls(kind=kind))
        self.assertIsNone(oot.get_paged_allocator_cls())
        self.assertIsNone(oot.get_graph_runner_cls())
        self.assertIsNone(oot.get_breakable_graph_backend_cls("decode"))
        self.assertIsNone(oot.get_speculative_worker_cls("eagle"))
        self.assertIsNone(oot.get_quantization_config("fp8"))
        self.assertEqual(oot.get_weight_update_handlers(), {})
        self.assertEqual(oot.get_group_coordinator_device(0), torch.device("cpu"))

    def test_srt_platform_subclass_signature_contract(self):
        all_subclasses = (MockOOTPlatform, *_IN_TREE_PLATFORMS)
        mismatches: list[str] = []
        for sub_cls in all_subclasses:
            mismatches.extend(_check_subclass_signatures(sub_cls))
        self.assertEqual(
            mismatches,
            [],
            "SRTPlatform subclass method signatures drifted from SRTPlatform:\n  "
            + "\n  ".join(mismatches),
        )

        # Negative check: verify the signature validator catches an incompatible
        # OOT subclass override (e.g., dropping keyword-only `kind` on get_kv_pool_cls).
        class _BrokenOOTPlatform(MockOOTPlatform):
            def get_kv_pool_cls(self, pool_type: str):
                return None

        detected = _check_subclass_signatures(_BrokenOOTPlatform)
        self.assertEqual(len(detected), 1)
        self.assertIn("get_kv_pool_cls", detected[0])


if __name__ == "__main__":
    unittest.main()
