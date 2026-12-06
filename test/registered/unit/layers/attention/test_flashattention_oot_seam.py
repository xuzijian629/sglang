"""CPU unit tests for FlashAttentionBackend's OOT BaseFusedOp seam.

Verifies that:
1. ``flashattention_backend`` imports cleanly on an out-of-tree platform when
   ``sgl_kernel`` / ``sgl_fa3`` / ``flashinfer`` are absent and CUDA calls are
   forbidden.
2. ``FlashAttnVarlenFuncOp``, ``FlashAttnWithKvcacheOp``, and ``MergeStateV2Op``
   dispatch to OOT registrations via ``BaseFusedOp.register_oot_forward`` on
   ``MockOOTPlatform`` (both standalone and through ``FlashAttentionBackend``).
3. ``MergeStateV2Op.forward_native`` computes numerically accurate state merges
   on CPU without ``sgl_kernel``, including ``+inf`` and ``-inf`` LSE edge cases.
4. CUDA dispatch behavior (per-version ``_fa_kernels`` routing, FA3->FA4 upgrade
   on SM90 wide heads, ``sgl_kernel.merge_state_v2``, and the 4-arg
   ``merge_state_v2_wrapper`` contract) is preserved unchanged.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Iterator
from unittest.mock import MagicMock, patch

import torch

import sglang.kernels.fused_op as fo
import sglang.srt.layers.attention.flashattention_backend as fa_mod
import sglang.srt.platforms as plat_mod
from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.flashattention_backend import (
    FlashAttentionBackend,
    FlashAttnVarlenFuncOp,
    FlashAttnWithKvcacheOp,
    MergeStateV2Op,
    merge_state_v2_wrapper,
)
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_REPO_PYTHON_ROOT = Path(__file__).resolve().parents[5] / "python"


class _MockOOTPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT
    device_name = "mock_oot"
    device_type = "cpu"
    capabilities = PlatformCapabilities()

    def get_dispatch_key_name(self) -> str:
        return "mock_oot"

    def get_device_capability(self, device_id: int = 0):
        return None


def _forbid_cuda(name: str):
    def _fn(*args, **kwargs):
        raise AssertionError(
            f"Unexpected CUDA call torch.cuda.{name}() on MockOOTPlatform"
        )

    return _fn


@contextlib.contextmanager
def _mock_platform_ctx(
    platform: SRTPlatform,
    *,
    platform_key: str,
    oot_key: str | None,
    forbid_cuda: bool = False,
) -> Iterator[SRTPlatform]:
    saved_platform = plat_mod._current_platform
    saved_oot = {k: dict(v) for k, v in BaseFusedOp._oot_forward_registry.items()}
    saved_compile = {
        k: dict(v) for k, v in BaseFusedOp._oot_compile_forward_registry.items()
    }
    saved_forced = fo._forced_backend
    saved_sgl_merge = fa_mod._sgl_kernel_merge_state_v2

    plat_mod._current_platform = platform
    fo.set_fused_op_backend(None)
    fo._oot_dispatch_key.cache_clear()
    fo._platform_key.cache_clear()
    fa_mod._sgl_kernel_merge_state_v2 = None

    stack = contextlib.ExitStack()
    try:
        stack.enter_context(patch.object(fo, "_platform_key", lambda: platform_key))
        stack.enter_context(patch.object(fo, "_oot_dispatch_key", lambda: oot_key))
        if forbid_cuda:
            stack.enter_context(
                patch.object(torch.cuda, "is_available", return_value=False)
            )
            stack.enter_context(
                patch.object(
                    torch.cuda,
                    "get_device_capability",
                    side_effect=_forbid_cuda("get_device_capability"),
                )
            )
            stack.enter_context(
                patch.object(
                    torch.cuda,
                    "current_device",
                    side_effect=_forbid_cuda("current_device"),
                )
            )
        yield platform
    finally:
        stack.close()
        plat_mod._current_platform = saved_platform
        fo._forced_backend = saved_forced
        fa_mod._sgl_kernel_merge_state_v2 = saved_sgl_merge
        BaseFusedOp._oot_forward_registry.clear()
        BaseFusedOp._oot_forward_registry.update(saved_oot)
        BaseFusedOp._oot_compile_forward_registry.clear()
        BaseFusedOp._oot_compile_forward_registry.update(saved_compile)
        fo._oot_dispatch_key.cache_clear()
        fo._platform_key.cache_clear()


def _make_fake_runner(*, head_dim: int = 128, kv_cache_dtype=torch.bfloat16):
    return SimpleNamespace(
        sliding_window_size=None,
        model_config=SimpleNamespace(
            is_encoder_decoder=False,
            is_local_attention_model=False,
            context_len=128,
            attention_arch=AttentionArch.MHA,
            head_dim=head_dim,
            hf_text_config=SimpleNamespace(
                num_attention_heads=4, attn_logit_softcapping=None
            ),
            get_num_kv_heads=lambda _tp: 2,
        ),
        device="cpu",
        req_to_token_pool=SimpleNamespace(
            row_width=128,
            req_to_token=torch.zeros((2, 128), dtype=torch.int32),
        ),
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(routes_to=lambda _kind: False)
        ),
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_dtype_str="auto",
        page_size=1,
        is_draft_worker=False,
        runner_ids=SimpleNamespace(is_translating=False),
        attention_chunk_size=None,
        prefill_aware_swa=False,
    )


@contextlib.contextmanager
def _patch_fa_runtime_context():
    spec = SimpleNamespace(
        speculative_algorithm=None,
        speculative_eagle_topk=None,
        speculative_num_draft_tokens=None,
    )
    parallel = SimpleNamespace(
        attn_cp_size=1,
        attn_tp_size=1,
        enable_prefill_cp=False,
        attn_dp_enabled=False,
    )
    execution = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False)
    )
    model = SimpleNamespace(is_embedding=False)
    schedule = SimpleNamespace(
        chunked_prefill_size=-1, prefill_only_disable_kv_cache=False
    )
    memory = SimpleNamespace(disable_radix_cache=False)
    with (
        patch.object(fa_mod, "get_spec", return_value=spec),
        patch.object(fa_mod, "get_parallel", return_value=parallel),
        patch.object(fa_mod, "get_exec", return_value=execution),
        patch.object(fa_mod, "get_model", return_value=model),
        patch.object(fa_mod, "get_schedule", return_value=schedule),
        patch.object(fa_mod, "get_memory", return_value=memory),
        patch.object(fa_mod, "get_kv_shard_pool", return_value=None),
    ):
        yield


class TestFlashAttentionOOTSeam(CustomTestCase):
    """Tests for the hardware-agnostic BaseFusedOp seam on FlashAttentionBackend."""

    def test_flashattention_backend_imports_cleanly_without_sgl_kernel_or_cuda(self):
        script = """
import sys
from unittest.mock import patch

class _BlockCudaPackages:
    _BLOCKED = frozenset({"sgl_kernel", "sgl_fa3", "flashinfer"})
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in self._BLOCKED:
            raise ImportError(f"Blocked package on OOT: {fullname}")
        return None

sys.meta_path.insert(0, _BlockCudaPackages())

import torch
import sglang.srt.platforms as plat_mod
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform

class _OOT(SRTPlatform):
    _enum = PlatformEnum.OOT
    device_name = "mock_oot"
    device_type = "cpu"
    capabilities = PlatformCapabilities()
    def get_dispatch_key_name(self):
        return "mock_oot"

plat_mod._current_platform = _OOT()

def _forbid(name):
    def _fn(*args, **kwargs):
        raise AssertionError(f"Forbidden CUDA call torch.cuda.{name}()")
    return _fn

with (
    patch.object(torch.cuda, "is_available", return_value=False),
    patch.object(torch.cuda, "get_device_capability", side_effect=_forbid("get_device_capability")),
    patch.object(torch.cuda, "current_device", side_effect=_forbid("current_device")),
):
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
        FlashAttnVarlenFuncOp,
        FlashAttnWithKvcacheOp,
        MergeStateV2Op,
        merge_state_v2_wrapper,
    )
    assert FlashAttentionBackend is not None
    assert FlashAttnVarlenFuncOp is not None
    assert FlashAttnWithKvcacheOp is not None
    assert MergeStateV2Op is not None
    assert merge_state_v2_wrapper is not None
"""
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{_REPO_PYTHON_ROOT}{os.pathsep}{existing}"
            if existing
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
            f"Clean OOT import of flashattention_backend failed:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_ops_dispatch_to_oot_registrations_on_mock_oot_platform(self):
        with (
            _mock_platform_ctx(
                _MockOOTPlatform(),
                platform_key="",
                oot_key="mock_oot",
                forbid_cuda=True,
            ),
            _patch_fa_runtime_context(),
        ):
            recorded: list[tuple[str, dict]] = []

            def oot_varlen(op, q, k, v, **kwargs):
                recorded.append(("varlen", {"fa_impl_ver": op.fa_impl_ver, **kwargs}))
                return q + 1.0

            def oot_kvcache(op, q, k_cache, v_cache, **kwargs):
                recorded.append(("kvcache", {"fa_impl_ver": op.fa_impl_ver, **kwargs}))
                return q + 2.0

            def oot_merge(op, o, s_a, o_exp, s_b):
                recorded.append(("merge", {"shape": tuple(o.shape)}))
                return o + o_exp, s_a + s_b

            BaseFusedOp.register_oot_forward(
                FlashAttnVarlenFuncOp, oot_varlen, "mock_oot"
            )
            BaseFusedOp.register_oot_forward(
                FlashAttnWithKvcacheOp, oot_kvcache, "mock_oot"
            )
            BaseFusedOp.register_oot_forward(MergeStateV2Op, oot_merge, "mock_oot")

            # Wide head_dim=512 initializes cleanly on OOT without SM90 / sgl_fa3.
            runner = _make_fake_runner(head_dim=512)
            backend = FlashAttentionBackend(runner, fa_impl_ver=3)
            self.assertFalse(backend.fa3_upgrades_to_fa4)
            self.assertEqual(backend.device_capability, (0, 0))
            wide_layer = SimpleNamespace(head_dim=512, v_head_dim=512)
            self.assertEqual(backend._ver_for(wide_layer), 3)

            q = torch.zeros(2, 4, 16)
            torch.testing.assert_close(
                backend.flash_attn_varlen_func(q, q, q, ver=3, causal=True),
                torch.ones_like(q),
            )

            # Verify FP8 descale batch expansion still runs before OOT dispatch.
            cu_seqlens_q = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
            k_descale = torch.ones(1, 2)
            v_descale = torch.ones(1, 2)
            torch.testing.assert_close(
                backend.flash_attn_with_kvcache(
                    q,
                    q,
                    q,
                    ver=3,
                    cu_seqlens_q=cu_seqlens_q,
                    k_descale=k_descale,
                    v_descale=v_descale,
                ),
                torch.full_like(q, 2.0),
            )
            self.assertEqual(recorded[1][0], "kvcache")
            self.assertEqual(recorded[1][1]["k_descale"].shape, (3, 2))
            self.assertEqual(recorded[1][1]["v_descale"].shape, (3, 2))

            o = torch.ones(2, 4, 16)
            s_a = torch.full((2, 4), 1.0)
            o_exp = torch.full((2, 4, 16), 3.0)
            s_b = torch.full((2, 4), 2.0)
            merged_o, merged_lse = merge_state_v2_wrapper(
                o, s_a, o_exp, s_b, merge_op=backend._merge_state_v2_op
            )
            torch.testing.assert_close(merged_o, torch.full_like(o, 4.0))
            torch.testing.assert_close(merged_lse, torch.full_like(s_a, 3.0))

            self.assertEqual([tag for tag, _ in recorded], ["varlen", "kvcache", "merge"])

    def test_merge_state_v2_native_fallback_on_oot_without_registration(self):
        with _mock_platform_ctx(
            _MockOOTPlatform(),
            platform_key="",
            oot_key="mock_oot",
            forbid_cuda=True,
        ):
            op = MergeStateV2Op()
            torch.manual_seed(7)
            o_a = torch.randn(4, 3, 8, dtype=torch.float32)
            o_b = torch.randn(4, 3, 8, dtype=torch.float32)
            s_a = torch.randn(4, 3, dtype=torch.float32)
            s_b = torch.randn(4, 3, dtype=torch.float32)

            out, lse = op(o_a, s_a, o_b, s_b)
            self.assertEqual(op._forward_method, op.forward_native)

            expected_lse = torch.logaddexp(s_a, s_b)
            w_a = torch.exp(s_a - expected_lse).unsqueeze(-1)
            w_b = torch.exp(s_b - expected_lse).unsqueeze(-1)
            expected_out = o_a * w_a + o_b * w_b
            torch.testing.assert_close(out, expected_out, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(lse, expected_lse, rtol=1e-5, atol=1e-5)

            # +inf (flash_attn empty mask) and both -inf must stay finite/NaN-free.
            s_a_edge = torch.tensor([[float("inf"), float("-inf")]])
            s_b_edge = torch.tensor([[1.5, float("-inf")]])
            o_a_edge = torch.ones(1, 2, 4) * 5.0
            o_b_edge = torch.ones(1, 2, 4) * 9.0
            out_edge, lse_edge = op(o_a_edge, s_a_edge, o_b_edge, s_b_edge)
            self.assertFalse(torch.isnan(out_edge).any())
            torch.testing.assert_close(out_edge[0, 0], torch.full((4,), 9.0))
            self.assertAlmostEqual(lse_edge[0, 0].item(), 1.5, places=5)
            self.assertTrue(torch.isneginf(lse_edge[0, 1]).item())

    def test_ops_preserve_cuda_dispatch_behavior(self):
        fa3_varlen = MagicMock(return_value="fa3_varlen_out")
        fa3_kvcache = MagicMock(return_value="fa3_kvcache_out")
        fa4_varlen = MagicMock(return_value="fa4_varlen_out")
        fa4_kvcache = MagicMock(return_value="fa4_kvcache_out")
        fake_sgl_merge = MagicMock(return_value=("cuda_merged_o", "cuda_merged_lse"))

        fake_sgl_fa3 = ModuleType("sgl_fa3")
        fake_sgl_fa3.get_scheduler_metadata = MagicMock()

        fake_v3 = ModuleType("sglang.kernels.ops.attention.flash_attention_v3")
        fake_v3.flash_attn_varlen_func = fa3_varlen
        fake_v3.flash_attn_with_kvcache = fa3_kvcache

        fake_v4 = ModuleType("sglang.kernels.ops.attention.flash_attention_v4")
        fake_v4.flash_attn_varlen_func = fa4_varlen
        fake_v4.flash_attn_with_kvcache = fa4_kvcache

        fake_sgl_kernel = ModuleType("sgl_kernel")
        fake_sgl_kernel.merge_state_v2 = fake_sgl_merge

        patched_modules = {
            "sgl_fa3": fake_sgl_fa3,
            "sglang.kernels.ops.attention.flash_attention_v3": fake_v3,
            "sglang.kernels.ops.attention.flash_attention_v4": fake_v4,
            "sgl_kernel": fake_sgl_kernel,
        }

        with (
            _mock_platform_ctx(
                CudaSRTPlatform(), platform_key="cuda", oot_key=None, forbid_cuda=False
            ),
            _patch_fa_runtime_context(),
            patch.dict(sys.modules, patched_modules),
            patch.object(fa_mod, "get_device_capability", return_value=(9, 0)),
        ):
            runner = _make_fake_runner(head_dim=512, kv_cache_dtype=torch.bfloat16)
            backend = FlashAttentionBackend(runner, fa_impl_ver=3)

            # SM90 + head_dim 512 keeps exact FA3->FA4 upgrade and _fa_kernels table.
            self.assertTrue(backend.fa3_upgrades_to_fa4)
            self.assertEqual(set(backend._fa_kernels), {3, 4})
            self.assertEqual(
                backend._ver_for(SimpleNamespace(head_dim=512, v_head_dim=512)), 4
            )
            self.assertEqual(
                backend._ver_for(SimpleNamespace(head_dim=128, v_head_dim=128)), 3
            )
            self.assertEqual(
                backend._ver_for(
                    SimpleNamespace(head_dim=128, v_head_dim=128), needs_fa4=True
                ),
                4,
            )

            self.assertEqual(
                backend.flash_attn_varlen_func("q", "k", "v", ver=3, causal=True),
                "fa3_varlen_out",
            )
            fa3_varlen.assert_called_once_with("q", "k", "v", causal=True)

            self.assertEqual(
                backend.flash_attn_varlen_func("q", "k", "v", ver=4, causal=False),
                "fa4_varlen_out",
            )
            fa4_varlen.assert_called_once_with("q", "k", "v", causal=False)

            self.assertEqual(
                backend.flash_attn_with_kvcache("q", "kc", "vc", ver=3),
                "fa3_kvcache_out",
            )
            fa3_kvcache.assert_called_once_with("q", "kc", "vc")

            self.assertEqual(
                backend.flash_attn_with_kvcache("q", "kc", "vc", ver=4),
                "fa4_kvcache_out",
            )
            fa4_kvcache.assert_called_once_with("q", "kc", "vc")

            # MergeStateV2Op and 4-arg merge_state_v2_wrapper route to sgl_kernel.
            self.assertEqual(
                backend._merge_state_v2_op("o", "sa", "oe", "sb"),
                ("cuda_merged_o", "cuda_merged_lse"),
            )
            self.assertEqual(
                merge_state_v2_wrapper("o2", "sa2", "oe2", "sb2"),
                ("cuda_merged_o", "cuda_merged_lse"),
            )
            self.assertEqual(fake_sgl_merge.call_count, 2)
            fake_sgl_merge.assert_any_call("o", "sa", "oe", "sb")
            fake_sgl_merge.assert_any_call("o2", "sa2", "oe2", "sb2")

            # Invalid version raises ValueError loudly.
            with self.assertRaises(ValueError):
                FlashAttnVarlenFuncOp(fa_impl_ver=99)("q")
            with self.assertRaises(ValueError):
                FlashAttnWithKvcacheOp(fa_impl_ver=99)("q")

    def test_should_upgrade_to_fa4_hook_is_overridable_by_subclass(self):
        class _NoUpgradeBackend(FlashAttentionBackend):
            def _should_upgrade_to_fa4(
                self, head_dim: int, *, needs_fa4: bool = False
            ) -> bool:
                return False

        fake_sgl_fa3 = ModuleType("sgl_fa3")
        fake_sgl_fa3.get_scheduler_metadata = MagicMock()
        fake_v3 = ModuleType("sglang.kernels.ops.attention.flash_attention_v3")
        fake_v3.flash_attn_varlen_func = MagicMock()
        fake_v3.flash_attn_with_kvcache = MagicMock()

        with (
            _mock_platform_ctx(
                CudaSRTPlatform(), platform_key="cuda", oot_key=None, forbid_cuda=False
            ),
            _patch_fa_runtime_context(),
            patch.dict(
                sys.modules,
                {
                    "sgl_fa3": fake_sgl_fa3,
                    "sglang.kernels.ops.attention.flash_attention_v3": fake_v3,
                },
            ),
            patch.object(fa_mod, "get_device_capability", return_value=(8, 0)),
        ):
            runner = _make_fake_runner(head_dim=512)
            backend = _NoUpgradeBackend(runner, fa_impl_ver=3)
            self.assertFalse(backend.fa3_upgrades_to_fa4)
            self.assertEqual(set(backend._fa_kernels), {3})
            self.assertEqual(
                backend._ver_for(
                    SimpleNamespace(head_dim=512, v_head_dim=512), needs_fa4=True
                ),
                3,
            )


if __name__ == "__main__":
    unittest.main()
