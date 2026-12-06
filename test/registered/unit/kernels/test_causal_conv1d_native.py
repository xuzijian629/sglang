"""CPU unit tests for pure-PyTorch causal conv1d native ops and OOT MambaMixer2."""

import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

import sglang.kernels.fused_op as fo
from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    _CAUSAL_CONV1D_OP,
    _CAUSAL_CONV1D_UPDATE_OP,
    PAD_SLOT_ID,
    CausalConv1dOp,
    CausalConv1dUpdateOp,
    causal_conv1d_fn,
    causal_conv1d_update,
)
from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import Mamba2Metadata
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _sliding_window_conv1d_ref(
    x_seq: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    init_state: torch.Tensor | None,
    activation: str | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Explicit sliding-window depthwise 1D convolution reference.

    Args:
        x_seq: ``(dim, seqlen)``
        weight: ``(dim, width)``
        bias: ``(dim,)`` or ``None``
        init_state: ``(dim, width - 1)`` or ``None`` (zeros)
    Returns:
        ``(out (dim, seqlen), final_state (dim, width - 1))``
    """
    dim, seqlen = x_seq.shape
    width = weight.shape[1]
    hist_len = width - 1
    if init_state is None:
        hist = torch.zeros((dim, hist_len), dtype=torch.float32, device=x_seq.device)
    else:
        hist = init_state.to(torch.float32)

    ext = torch.cat([hist, x_seq.to(torch.float32)], dim=-1)  # (dim, hist_len + seqlen)
    w_f32 = weight.to(torch.float32)
    b_f32 = bias.to(torch.float32) if bias is not None else None

    out = torch.empty((dim, seqlen), dtype=torch.float32, device=x_seq.device)
    for t in range(seqlen):
        acc = (
            b_f32.clone()
            if b_f32 is not None
            else torch.zeros(dim, dtype=torch.float32, device=x_seq.device)
        )
        for k in range(width):
            acc = acc + ext[:, t + k] * w_f32[:, k]
        if activation in ("silu", "swish"):
            acc = F.silu(acc)
        out[:, t] = acc

    final_state = ext[:, -hist_len:] if hist_len > 0 else ext[:, :0]
    return out.to(x_seq.dtype), final_state.to(x_seq.dtype)


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-5, 1e-5
    if dtype == torch.float16:
        return 2e-3, 2e-3
    return 1e-2, 2e-2


class TestCausalConv1dNative(CustomTestCase):
    def setUp(self):
        self._saved_oot = {
            k: dict(v) for k, v in BaseFusedOp._oot_forward_registry.items()
        }
        self._saved_fn_method = _CAUSAL_CONV1D_OP._forward_method
        self._saved_update_method = _CAUSAL_CONV1D_UPDATE_OP._forward_method

    def tearDown(self):
        BaseFusedOp._oot_forward_registry.clear()
        BaseFusedOp._oot_forward_registry.update(self._saved_oot)
        _CAUSAL_CONV1D_OP._forward_method = self._saved_fn_method
        _CAUSAL_CONV1D_UPDATE_OP._forward_method = self._saved_update_method
        fo.set_fused_op_backend(None)

    def test_prefill_varlen_matches_sliding_window_reference(self):
        op = CausalConv1dOp()
        # Lengths cover seqlen < width-1, seqlen == width-1, and seqlen > width-1,
        # plus a trailing padded sequence that must be skipped.
        seq_lens = [1, 2, 3, 7, 4]
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            rtol, atol = _tolerances(dtype)
            for width in (2, 3, 4, 5):
                for has_bias in (False, True):
                    for activation in (None, "silu", "swish"):
                        with self.subTest(
                            dtype=dtype,
                            width=width,
                            has_bias=has_bias,
                            activation=activation,
                        ):
                            torch.manual_seed(42)
                            dim = 16
                            total_tokens = sum(seq_lens)
                            num_slots = 10
                            x = torch.randn(total_tokens, dim, dtype=dtype).T
                            weight = torch.randn(dim, width, dtype=dtype)
                            bias = torch.randn(dim, dtype=dtype) if has_bias else None
                            conv_states = torch.randn(
                                num_slots, width - 1, dim, dtype=dtype
                            ).transpose(1, 2)
                            conv_states_before = conv_states.clone()
                            query_start_loc = torch.tensor(
                                [0, 1, 3, 6, 13, 17], dtype=torch.int32
                            )
                            cache_indices = torch.tensor(
                                [6, 1, 8, 3, PAD_SLOT_ID], dtype=torch.int32
                            )
                            has_initial_state = torch.tensor(
                                [True, False, True, False, True], dtype=torch.bool
                            )

                            out = op.forward_native(
                                x,
                                weight,
                                bias,
                                conv_states=conv_states,
                                query_start_loc=query_start_loc,
                                seq_lens_cpu=seq_lens,
                                cache_indices=cache_indices,
                                has_initial_state=has_initial_state,
                                activation=activation,
                                pad_slot_id=PAD_SLOT_ID,
                                validate_data=True,
                            )

                            expected_states = conv_states_before.clone()
                            starts = query_start_loc.tolist()
                            for i in range(len(seq_lens)):
                                slot = int(cache_indices[i])
                                if slot == PAD_SLOT_ID:
                                    continue
                                x_seq = x[:, starts[i] : starts[i + 1]]
                                init = (
                                    conv_states_before[slot]
                                    if bool(has_initial_state[i])
                                    else None
                                )
                                ref_out, ref_state = _sliding_window_conv1d_ref(
                                    x_seq, weight, bias, init, activation
                                )
                                torch.testing.assert_close(
                                    out[:, starts[i] : starts[i + 1]],
                                    ref_out,
                                    rtol=rtol,
                                    atol=atol,
                                )
                                expected_states[slot].copy_(ref_state)

                            torch.testing.assert_close(
                                conv_states, expected_states, rtol=rtol, atol=atol
                            )
                            # Untouched cache slots (and padded sequence) stay bitwise equal.
                            untouched = torch.ones(num_slots, dtype=torch.bool)
                            untouched[[6, 1, 8, 3]] = False
                            self.assertTrue(
                                torch.equal(
                                    conv_states[untouched],
                                    conv_states_before[untouched],
                                )
                            )

    def test_prefill_output_split_size_and_mixed_dtypes(self):
        torch.manual_seed(7)
        op = CausalConv1dOp()
        seq_lens = [2, 5, 1]
        hidden = 12
        dim = 3 * hidden
        width = 4
        # Non-contiguous [tokens, dim].T input, fp32 weights, bf16 conv_states.
        x = torch.randn(sum(seq_lens), dim + 8, dtype=torch.float16)[:, :dim].T
        weight = torch.randn(dim, width, dtype=torch.float32)
        bias = torch.randn(dim, dtype=torch.float16)
        state_seed = torch.randn(5, width - 1, dim, dtype=torch.bfloat16)
        states_plain = state_seed.clone().transpose(1, 2)
        states_split = state_seed.clone().transpose(1, 2)
        cu = torch.tensor([0, 2, 7, 8], dtype=torch.int32)
        slots = torch.tensor([4, 0, 2], dtype=torch.int32)
        has_init = torch.tensor([True, False, True], dtype=torch.bool)

        out_plain = op.forward_native(
            x,
            weight,
            bias,
            conv_states=states_plain,
            query_start_loc=cu,
            seq_lens_cpu=None,
            cache_indices=slots,
            has_initial_state=has_init,
            activation="silu",
        )
        out_split = op.forward_native(
            x,
            weight,
            bias,
            conv_states=states_split,
            query_start_loc=cu,
            seq_lens_cpu=None,
            cache_indices=slots,
            has_initial_state=has_init,
            activation="silu",
            output_split_size=hidden,
        )

        self.assertEqual(out_split.shape, (3, sum(seq_lens), hidden))
        for plane_split, plane_plain in zip(
            out_split.unbind(0), out_plain.T.split(hidden, dim=-1)
        ):
            self.assertTrue(plane_split.is_contiguous())
            self.assertTrue(torch.equal(plane_split, plane_plain))
        self.assertTrue(torch.equal(states_split, states_plain))

    def test_prefill_3d_batched_matches_reference(self):
        torch.manual_seed(3)
        op = CausalConv1dOp()
        batch, dim, seqlen, width = 3, 10, 6, 4
        x = torch.randn(batch, dim, seqlen, dtype=torch.float32)
        weight = torch.randn(dim, width, dtype=torch.float32)
        bias = torch.randn(dim, dtype=torch.float32)
        states = torch.randn(batch, dim, width - 1, dtype=torch.float32)
        states_before = states.clone()
        has_init = torch.tensor([True, False, True], dtype=torch.bool)

        out = op.forward_native(
            x,
            weight,
            bias,
            conv_states=states,
            has_initial_state=has_init,
            activation="silu",
        )
        for i in range(batch):
            ref_out, ref_state = _sliding_window_conv1d_ref(
                x[i],
                weight,
                bias,
                states_before[i] if bool(has_init[i]) else None,
                "silu",
            )
            torch.testing.assert_close(out[i], ref_out, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(states[i], ref_state, rtol=1e-5, atol=1e-5)

    def test_decode_update_matches_sliding_window_reference(self):
        op = CausalConv1dUpdateOp()
        for width in (2, 3, 4):
            for seqlen in (1, 3):
                for state_len in (width - 1, width + 3):
                    for has_bias in (False, True):
                        for activation in (None, "silu", "swish"):
                            with self.subTest(
                                width=width,
                                seqlen=seqlen,
                                state_len=state_len,
                                has_bias=has_bias,
                                activation=activation,
                            ):
                                torch.manual_seed(11)
                                batch, dim, num_slots = 3, 12, 8
                                x_3d = torch.randn(
                                    batch + 1, dim, seqlen, dtype=torch.float32
                                )
                                x_in = x_3d.squeeze(-1) if seqlen == 1 else x_3d
                                weight = torch.randn(dim, width, dtype=torch.float32)
                                bias = (
                                    torch.randn(dim, dtype=torch.float32)
                                    if has_bias
                                    else None
                                )
                                conv_state = torch.randn(
                                    num_slots, dim, state_len, dtype=torch.float32
                                )
                                conv_state_before = conv_state.clone()
                                indices = torch.tensor(
                                    [5, 2, 7, PAD_SLOT_ID], dtype=torch.int32
                                )

                                out = op.forward_native(
                                    x_in,
                                    conv_state,
                                    weight,
                                    bias=bias,
                                    activation=activation,
                                    conv_state_indices=indices,
                                    pad_slot_id=PAD_SLOT_ID,
                                    validate_data=True,
                                )
                                expected_shape = (
                                    (batch + 1, dim)
                                    if seqlen == 1
                                    else (batch + 1, dim, seqlen)
                                )
                                self.assertEqual(out.shape, expected_shape)
                                out_3d = out.unsqueeze(-1) if seqlen == 1 else out

                                for i in range(batch):
                                    slot = int(indices[i])
                                    prior = conv_state_before[slot, :, -(width - 1) :]
                                    ref_out, _ = _sliding_window_conv1d_ref(
                                        x_3d[i], weight, bias, prior, activation
                                    )
                                    expected_state = torch.cat(
                                        [conv_state_before[slot], x_3d[i]], dim=-1
                                    )[:, -state_len:]
                                    torch.testing.assert_close(
                                        out_3d[i], ref_out, rtol=1e-5, atol=1e-5
                                    )
                                    torch.testing.assert_close(
                                        conv_state[slot],
                                        expected_state,
                                        rtol=1e-5,
                                        atol=1e-5,
                                    )

                                untouched = torch.ones(num_slots, dtype=torch.bool)
                                untouched[[5, 2, 7]] = False
                                self.assertTrue(
                                    torch.equal(
                                        conv_state[untouched],
                                        conv_state_before[untouched],
                                    )
                                )

    def test_decode_update_circular_buffer(self):
        torch.manual_seed(17)
        op = CausalConv1dUpdateOp()
        batch, dim, width, state_len, seqlen = 2, 8, 4, 6, 2
        x = torch.randn(batch, dim, seqlen, dtype=torch.float32)
        weight = torch.randn(dim, width, dtype=torch.float32)
        bias = torch.randn(dim, dtype=torch.float32)
        conv_state = torch.randn(batch, dim, state_len, dtype=torch.float32)
        conv_state_before = conv_state.clone()
        cache_seqlens = torch.tensor([1, 5], dtype=torch.int32)

        out = op.forward_native(
            x,
            conv_state,
            weight,
            bias=bias,
            activation="silu",
            cache_seqlens=cache_seqlens,
        )
        for i in range(batch):
            seql = int(cache_seqlens[i])
            prior_idx = [(seql - (width - 1) + k) % state_len for k in range(width - 1)]
            prior = conv_state_before[i, :, prior_idx]
            ref_out, _ = _sliding_window_conv1d_ref(x[i], weight, bias, prior, "silu")
            torch.testing.assert_close(out[i], ref_out, rtol=1e-5, atol=1e-5)

            expected_state = conv_state_before[i].clone()
            for t in range(seqlen):
                expected_state[:, (seql + t) % state_len] = x[i, :, t]
            self.assertTrue(torch.equal(conv_state[i], expected_state))

    def test_decode_update_spec_decoding_intermediate_and_tree_mask(self):
        torch.manual_seed(29)
        op = CausalConv1dUpdateOp()
        batch, dim, width, seqlen = 2, 8, 4, 4
        # 1) Linear speculative verify with num_accept_tokens and intermediate window.
        state_len = (width - 1) + (seqlen - 1)
        x = torch.randn(batch, dim, seqlen, dtype=torch.float32)
        weight = torch.randn(dim, width, dtype=torch.float32)
        bias = torch.randn(dim, dtype=torch.float32)
        conv_state = torch.randn(batch, dim, state_len, dtype=torch.float32)
        conv_state_before = conv_state.clone()
        num_accept = torch.tensor([1, 3], dtype=torch.int32)
        inter_window = torch.zeros(batch, seqlen, dim, width - 1, dtype=torch.float32)

        out = op.forward_native(
            x,
            conv_state,
            weight,
            bias=bias,
            activation="silu",
            num_accept_tokens=num_accept,
            intermediate_conv_window=inter_window,
        )
        for i in range(batch):
            offset = int(num_accept[i]) - 1
            prior = conv_state_before[i, :, offset : offset + width - 1]
            ref_out, _ = _sliding_window_conv1d_ref(x[i], weight, bias, prior, "silu")
            torch.testing.assert_close(out[i], ref_out, rtol=1e-5, atol=1e-5)
            rows = torch.cat([prior[:, 1:], x[i]], dim=-1)
            for t in range(seqlen):
                self.assertTrue(
                    torch.equal(inter_window[i, t], rows[:, t : t + width - 1])
                )

        # 2) EAGLE tree mask:
        #    0 -> children 1, 2; 1 -> child 3
        next_tok = torch.tensor([[1, 3, -1, -1]], dtype=torch.int32)
        next_sib = torch.tensor([[-1, 2, -1, -1]], dtype=torch.int32)
        parent_out = torch.full((1, seqlen), -1, dtype=torch.int32)
        tree_state = torch.randn(1, dim, width - 1, dtype=torch.float32)
        tree_state_before = tree_state.clone()
        x_tree = torch.randn(1, dim, seqlen, dtype=torch.float32)
        tree_inter = torch.zeros(1, seqlen, dim, width - 1, dtype=torch.float32)
        out_tree = op.forward_native(
            x_tree,
            tree_state,
            weight,
            bias=bias,
            activation="silu",
            intermediate_conv_window=tree_inter,
            retrieve_next_token=next_tok,
            retrieve_next_sibling=next_sib,
            retrieve_parent_token=parent_out,
        )
        self.assertEqual(parent_out[0].tolist(), [0, 0, 0, 1])
        # Token 2's history is [state[-2], state[-1], x[0], x[2]].
        seq_for_tok2 = torch.stack([x_tree[0, :, 0], x_tree[0, :, 2]], dim=-1)
        ref_tok2, _ = _sliding_window_conv1d_ref(
            seq_for_tok2, weight, bias, tree_state_before[0], "silu"
        )
        torch.testing.assert_close(out_tree[0, :, 2], ref_tok2[:, 1], rtol=1e-5, atol=1e-5)
        # Token 3's history is [state[-1], x[0], x[1], x[3]].
        seq_for_tok3 = torch.stack(
            [x_tree[0, :, 0], x_tree[0, :, 1], x_tree[0, :, 3]], dim=-1
        )
        ref_tok3, _ = _sliding_window_conv1d_ref(
            seq_for_tok3, weight, bias, tree_state_before[0], "silu"
        )
        torch.testing.assert_close(out_tree[0, :, 3], ref_tok3[:, 2], rtol=1e-5, atol=1e-5)

    def test_prefill_then_decode_matches_full_prefill(self):
        """Chunked prefill + step-by-step decode must match a single full prefill."""
        torch.manual_seed(23)
        dim, width = 16, 4
        prefix_len, decode_steps = 5, 4
        total_len = prefix_len + decode_steps
        x_full = torch.randn(dim, total_len, dtype=torch.float32)
        weight = torch.randn(dim, width, dtype=torch.float32)
        bias = torch.randn(dim, dtype=torch.float32)

        full_state = torch.zeros(1, dim, width - 1, dtype=torch.float32)
        out_full = CausalConv1dOp().forward_native(
            x_full,
            weight,
            bias,
            conv_states=full_state,
            query_start_loc=torch.tensor([0, total_len], dtype=torch.int32),
            seq_lens_cpu=[total_len],
            activation="silu",
        )

        inc_state = torch.zeros(1, dim, width - 1, dtype=torch.float32)
        out_prefix = CausalConv1dOp().forward_native(
            x_full[:, :prefix_len],
            weight,
            bias,
            conv_states=inc_state,
            query_start_loc=torch.tensor([0, prefix_len], dtype=torch.int32),
            seq_lens_cpu=[prefix_len],
            activation="silu",
        )
        decoded = []
        update_op = CausalConv1dUpdateOp()
        for step in range(decode_steps):
            tok = x_full[:, prefix_len + step].unsqueeze(0)  # (1, dim)
            decoded.append(
                update_op.forward_native(
                    tok,
                    inc_state,
                    weight,
                    bias=bias,
                    activation="silu",
                ).squeeze(0)
            )
        out_inc = torch.cat([out_prefix, torch.stack(decoded, dim=-1)], dim=-1)

        torch.testing.assert_close(out_inc, out_full, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(inc_state, full_state, rtol=1e-5, atol=1e-5)

    def test_oot_platform_dispatches_to_native_and_respects_oot_override(self):
        torch.manual_seed(31)
        dim, width = 8, 4
        x = torch.randn(dim, 3, dtype=torch.float32)
        weight = torch.randn(dim, width, dtype=torch.float32)
        bias = torch.randn(dim, dtype=torch.float32)
        conv_states = torch.zeros(1, dim, width - 1, dtype=torch.float32)
        cu = torch.tensor([0, 3], dtype=torch.int32)

        with patch.object(fo, "_oot_dispatch_key", return_value="mock_oot"):
            _CAUSAL_CONV1D_OP._forward_method = None
            _CAUSAL_CONV1D_UPDATE_OP._forward_method = None

            out_prefill = causal_conv1d_fn(
                x, weight, bias, conv_states, cu, [3], activation="silu"
            )
            ref_prefill, ref_state = _sliding_window_conv1d_ref(
                x, weight, bias, None, "silu"
            )
            torch.testing.assert_close(out_prefill, ref_prefill, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(conv_states[0], ref_state, rtol=1e-5, atol=1e-5)

            x_dec = torch.randn(1, dim, dtype=torch.float32)
            out_dec = causal_conv1d_update(
                x_dec, conv_states, weight, bias, activation="silu"
            )
            ref_dec, _ = _sliding_window_conv1d_ref(
                x_dec.T, weight, bias, ref_state, "silu"
            )
            torch.testing.assert_close(out_dec, ref_dec.T, rtol=1e-5, atol=1e-5)

            # Registering an explicit OOT override takes precedence over native.
            marker_prefill = torch.full_like(x, 7.0)
            marker_update = torch.full_like(x_dec, 9.0)
            BaseFusedOp.register_oot_forward(
                CausalConv1dOp, lambda _self, *a, **kw: marker_prefill, "mock_oot"
            )
            BaseFusedOp.register_oot_forward(
                CausalConv1dUpdateOp, lambda _self, *a, **kw: marker_update, "mock_oot"
            )
            _CAUSAL_CONV1D_OP._forward_method = None
            _CAUSAL_CONV1D_UPDATE_OP._forward_method = None
            self.assertIs(
                causal_conv1d_fn(x, weight, bias, conv_states, cu, [3]),
                marker_prefill,
            )
            self.assertIs(
                causal_conv1d_update(x_dec, conv_states, weight, bias),
                marker_update,
            )


class TestMambaMixer2OOT(CustomTestCase):
    def setUp(self):
        self._saved_fn_method = _CAUSAL_CONV1D_OP._forward_method
        self._saved_update_method = _CAUSAL_CONV1D_UPDATE_OP._forward_method

    def tearDown(self):
        _CAUSAL_CONV1D_OP._forward_method = self._saved_fn_method
        _CAUSAL_CONV1D_UPDATE_OP._forward_method = self._saved_update_method

    def test_mamba_module_import_init_and_forward_on_mocked_oot_platform(self):
        """Reloading mamba.py under an OOT CPU platform binds causal_conv1d_fn/update
        without NameError and runs both prefill and decode through native conv1d."""
        import sglang.srt.layers.attention.mamba.mamba as mamba_mod
        import sglang.srt.utils as srt_utils

        fake_platform = SimpleNamespace(
            device_type="cpu",
            is_out_of_tree=lambda: True,
            get_dispatch_key_name=lambda: "mock_oot",
        )

        try:
            with (
                patch.object(srt_utils, "is_cuda", return_value=False),
                patch.object(srt_utils, "is_hip", return_value=False),
                patch.object(srt_utils, "is_npu", return_value=False),
                patch.object(srt_utils, "is_xpu", return_value=False),
                patch.object(srt_utils, "is_cpu", return_value=False),
                patch("sglang.srt.platforms.current_platform", fake_platform),
            ):
                mamba_reloaded = importlib.reload(mamba_mod)

            self.assertIs(mamba_reloaded.causal_conv1d_fn, causal_conv1d_fn)
            self.assertIs(mamba_reloaded.causal_conv1d_fn_triton, causal_conv1d_fn)
            self.assertIs(mamba_reloaded.causal_conv1d_update, causal_conv1d_update)
            self.assertIs(
                mamba_reloaded.causal_conv1d_update_triton, causal_conv1d_update
            )

            torch.manual_seed(0)
            hidden_size = 16
            num_heads = 2
            head_dim = 8
            intermediate_size = num_heads * head_dim
            ssm_state_size = 4
            n_groups = 1
            conv_kernel = 4
            conv_dim = intermediate_size + 2 * n_groups * ssm_state_size

            cache_params = Mamba2CacheParams(
                shape=Mamba2StateShape(
                    conv=[(conv_dim, conv_kernel - 1)],
                    temporal=(num_heads, head_dim, ssm_state_size),
                    conv_dim=conv_dim,
                    conv_kernel=conv_kernel,
                    intermediate_size=intermediate_size,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    ssm_state_size=ssm_state_size,
                    state_size=ssm_state_size,
                ),
                layers=[],
                dtype=Mamba2StateDType(conv=torch.float32, temporal=torch.float32),
            )

            with (
                patch.object(fo, "_oot_dispatch_key", return_value="mock_oot"),
                patch.object(
                    mamba_reloaded, "is_dp_attention_enabled", return_value=False
                ),
                patch(
                    "sglang.srt.layers.attention.mamba.mixer2_rms_norm_gated.is_dp_attention_enabled",
                    return_value=False,
                ),
                get_parallel().override(
                    tp_size=1,
                    tp_rank=0,
                    tp_group=None,
                    attn_tp_size=1,
                    attn_tp_rank=0,
                    attn_tp_group=None,
                    attn_dp_size=1,
                    attn_dp_rank=0,
                    attn_cp_size=1,
                    attn_cp_rank=0,
                    attn_cp_group=None,
                    moe_ep_size=1,
                    moe_ep_rank=0,
                    moe_ep_group=None,
                    moe_dp_size=1,
                    moe_tp_size=1,
                ),
            ):
                _CAUSAL_CONV1D_OP._forward_method = None
                _CAUSAL_CONV1D_UPDATE_OP._forward_method = None

                mixer = mamba_reloaded.MambaMixer2(
                    cache_params=cache_params,
                    hidden_size=hidden_size,
                    use_conv_bias=True,
                    use_bias=False,
                    n_groups=n_groups,
                    activation="silu",
                )
                with torch.no_grad():
                    for p in mixer.parameters():
                        torch.nn.init.normal_(p, mean=0.0, std=0.1)

                num_slots = 4
                conv_cache = torch.zeros(
                    num_slots, conv_dim, conv_kernel - 1, dtype=torch.float32
                )
                ssm_cache = torch.zeros(
                    num_slots,
                    num_heads,
                    head_dim,
                    ssm_state_size,
                    dtype=torch.float32,
                )
                layer_cache = SimpleNamespace(conv=[conv_cache], temporal=ssm_cache)

                def _fake_chunk_scan(x_p, *args, out=None, **kwargs):
                    out.copy_(x_p)
                    return None, torch.zeros(1, num_heads, head_dim, ssm_state_size), None

                def _fake_ssu(ssm_state, x_d, *args, out=None, **kwargs):
                    out.copy_(x_d)

                # Run mixed prefill (1 seq, 3 tokens) + decode (1 seq, 1 token).
                hidden_states = torch.randn(4, hidden_size, dtype=torch.float32)
                metadata = Mamba2Metadata(
                    query_start_loc=torch.tensor([0, 3, 4], dtype=torch.int32),
                    mamba_cache_indices=torch.tensor([1, 2], dtype=torch.int32),
                    num_prefills=1,
                    num_prefill_tokens=3,
                    num_decodes=1,
                    mixed_metadata=Mamba2Metadata.MixedMetadata(
                        has_initial_states=torch.tensor([False], dtype=torch.bool),
                        prep_initial_states=False,
                        chunk_size=128,
                        seq_idx=torch.zeros((1, 3), dtype=torch.int32),
                        chunk_indices=torch.tensor([0], dtype=torch.int32),
                        chunk_offsets=torch.tensor([0], dtype=torch.int32),
                        extend_seq_lens_cpu=[3],
                    ),
                )

                with (
                    torch.no_grad(),
                    patch.object(
                        mamba_reloaded,
                        "mamba_chunk_scan_combined",
                        side_effect=_fake_chunk_scan,
                    ),
                    patch.object(
                        mamba_reloaded,
                        "selective_state_update",
                        side_effect=_fake_ssu,
                    ),
                ):
                    mixer_out, _, _ = mixer(
                        hidden_states=hidden_states,
                        layer_cache=layer_cache,
                        metadata=metadata,
                    )

                self.assertEqual(mixer_out.shape, (4, hidden_size))
                self.assertTrue(torch.isfinite(mixer_out).all())
                # Both prefill slot 1 and decode slot 2 had their conv_state updated.
                self.assertTrue(conv_cache[1].abs().sum().item() > 0)
                self.assertTrue(conv_cache[2].abs().sum().item() > 0)
                self.assertTrue(torch.all(conv_cache[0] == 0))
                self.assertTrue(torch.all(conv_cache[3] == 0))
        finally:
            importlib.reload(mamba_mod)


if __name__ == "__main__":
    unittest.main()
