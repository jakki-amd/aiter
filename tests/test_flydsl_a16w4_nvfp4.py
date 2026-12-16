# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL a16w4 MoE stages with NVFP4 weights (w_dtype="nvfp4", gfx950).

gemm1 (gate/up rows interleaved, softcapped SiTU, per-row expert scale and
routing weight) and gemm2 (reduce epilog, per-row expert scale) against an
fp64 torch reference of the dequantized weights that rounds to bf16 where
the kernels do.
"""

import math

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950",
    reason="w_dtype='nvfp4' is gfx950-only",
)

E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
NUM_EXPERTS, HIDDEN, INTER, TOPK = 8, 1024, 256, 2
GATE_CAP, UP_CAP = 4.0, 25.0
BM, TILE_N1, TILE_K1, TILE_N2, TILE_K2 = 64, 128, 128, 256, 128


def random_nvfp4(*shape):
    """e2m1 codes (two per byte, low nibble first) and e4m3 scales per 16."""
    codes = torch.randint(0, 256, (*shape[:-1], shape[-1] // 2), device="cuda")
    scales = torch.rand(*shape[:-1], shape[-1] // 16, device="cuda") + 0.5
    return codes.to(torch.uint8), scales.to(torch.float8_e4m3fn)


def dequant_nvfp4(codes, scales):
    lut = torch.tensor(E2M1, device=codes.device, dtype=torch.float64)
    pairs = torch.stack([lut[(codes & 0xF).long()], lut[(codes >> 4).long()]], -1)
    return pairs.flatten(-2) * scales.double().repeat_interleave(16, -1)


def sorted_layout(experts, gammas, es13, es2, n_tokens):
    """Rows grouped by expert, each group padded to BM rows (pad token
    `n_tokens`): packed ids `token | slot << 24`, the expert of each BM
    block, the row count, per-row (w13 expert scale, routing weight) and
    w2 expert scale."""
    ids, eids, row_scale, sw2, routed = [], [], [], [], []
    for e in range(NUM_EXPERTS):
        rows = (experts == e).nonzero().tolist()
        if not rows:
            continue
        padded = -(-len(rows) // BM) * BM
        for tok, slot in rows:
            routed.append((len(ids), tok, slot, e))
            ids.append(tok | slot << 24)
            row_scale.append((es13[e].item(), gammas[tok, slot].item()))
            sw2.append(es2[e].item())
        ids += [n_tokens] * (padded - len(rows))
        row_scale += [(0.0, 0.0)] * (padded - len(rows))
        sw2 += [0.0] * (padded - len(rows))
        eids += [e] * (padded // BM)

    def tensor(values, dtype):
        return torch.tensor(values, dtype=dtype, device="cuda")

    return {
        "ids": tensor(ids, torch.int32),
        "eids": tensor(eids, torch.int32),
        "cumsum": tensor([len(ids)], torch.int32),
        "row_scale": tensor(row_scale, torch.float32).contiguous(),
        "sw2": tensor(sw2, torch.float32),
        "routed": routed,
    }


def softcap_situ(g, u):
    gate = GATE_CAP * torch.tanh(g / GATE_CAP) * torch.sigmoid(g)
    return gate * (UP_CAP * torch.tanh(u / UP_CAP))


@pytest.mark.parametrize("n_tokens", [3, 130, 777])
@torch.inference_mode()
def test_a16w4_nvfp4_stages_match_reference(n_tokens):
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import (
        flydsl_a16w4_gemm1,
        flydsl_a16w4_gemm2,
    )

    torch.manual_seed(0)
    x = torch.randn(n_tokens, HIDDEN, device="cuda").bfloat16()
    w13, w13_scale = random_nvfp4(NUM_EXPERTS, 2 * INTER, HIDDEN)
    w2, w2_scale = random_nvfp4(NUM_EXPERTS, HIDDEN, INTER)
    es13 = torch.rand(NUM_EXPERTS, device="cuda") * 0.01 + 0.005
    es2 = torch.rand(NUM_EXPERTS, device="cuda") * 0.01 + 0.005
    experts = torch.stack(
        [torch.randperm(NUM_EXPERTS, device="cuda")[:TOPK] for _ in range(n_tokens)]
    )
    gammas = torch.rand(n_tokens, TOPK, device="cuda") + 0.5
    layout = sorted_layout(experts, gammas, es13, es2, n_tokens)
    rows = layout["ids"].numel()

    inter = torch.full((rows, INTER), float("nan"), device="cuda").bfloat16()
    flydsl_a16w4_gemm1(
        a_bf16=x,
        w1_u8=w13,
        w1_scale_u8=w13_scale,
        sorted_expert_ids=layout["eids"],
        cumsum_tensor=layout["cumsum"],
        m_indices=layout["ids"],
        inter_sorted_bf16=inter,
        n_tokens=n_tokens,
        NE=NUM_EXPERTS,
        D_HIDDEN=HIDDEN,
        D_INTER=INTER,
        topk=TOPK,
        tile_m=BM,
        tile_n=TILE_N1,
        tile_k=TILE_K1,
        act="softcap_situ",
        situ_beta=GATE_CAP,
        situ_linear_beta=UP_CAP,
        swiglu_limit=math.inf,
        activation_bf16=True,
        w_dtype="nvfp4",
        row_scale=layout["row_scale"],
    )
    down = torch.full((n_tokens * TOPK, HIDDEN), float("nan"), device="cuda")
    down = down.bfloat16()
    flydsl_a16w4_gemm2(
        inter_sorted_bf16=inter,
        w2_u8=w2,
        w2_scale_u8=w2_scale,
        sorted_expert_ids=layout["eids"],
        cumsum_tensor=layout["cumsum"],
        sorted_token_ids=layout["ids"],
        sorted_weights=layout["sw2"],
        flat_out=down,
        M_logical=n_tokens,
        max_sorted=rows,
        NE=NUM_EXPERTS,
        D_HIDDEN=HIDDEN,
        D_INTER=INTER,
        topk=TOPK,
        tile_m=BM,
        tile_n=TILE_N2,
        tile_k=TILE_K2,
        w_dtype="nvfp4",
        epilog="reduce",
    )

    w13_ref = dequant_nvfp4(w13, w13_scale)
    w2_ref = dequant_nvfp4(w2, w2_scale)
    pos = torch.tensor([r[0] for r in layout["routed"]], device="cuda")
    tok = torch.tensor([r[1] for r in layout["routed"]], device="cuda")
    slot = torch.tensor([r[2] for r in layout["routed"]], device="cuda")
    exp = torch.tensor([r[3] for r in layout["routed"]], device="cuda")
    acc = torch.einsum("rk,rnk->rn", x[tok].double(), w13_ref[exp])
    acc = (acc * es13[exp, None].double()).bfloat16().double()
    act = softcap_situ(acc[:, 0::2], acc[:, 1::2]) * gammas[tok, slot, None].double()
    act = act.bfloat16()
    torch.testing.assert_close(
        inter[pos].float(), act.float(), rtol=1.6e-2, atol=1e-2 * act.abs().max()
    )
    out = torch.einsum("rk,rnk->rn", inter[pos].double(), w2_ref[exp])
    out = (out * es2[exp, None].double()).bfloat16()
    got = down[tok * TOPK + slot]
    torch.testing.assert_close(
        got.float(), out.float(), rtol=1.6e-2, atol=1e-2 * out.abs().max()
    )


def test_a16w4_nvfp4_requires_row_scale():
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import flydsl_a16w4_gemm1

    x = torch.zeros(4, HIDDEN, device="cuda").bfloat16()
    w13, w13_scale = random_nvfp4(NUM_EXPERTS, 2 * INTER, HIDDEN)
    with pytest.raises(ValueError, match="row_scale"):
        flydsl_a16w4_gemm1(
            a_bf16=x,
            w1_u8=w13,
            w1_scale_u8=w13_scale,
            sorted_expert_ids=torch.zeros(1, dtype=torch.int32, device="cuda"),
            cumsum_tensor=torch.full((1,), BM, dtype=torch.int32, device="cuda"),
            m_indices=torch.zeros(BM, dtype=torch.int32, device="cuda"),
            inter_sorted_bf16=torch.empty(BM, INTER, device="cuda").bfloat16(),
            n_tokens=4,
            NE=NUM_EXPERTS,
            D_HIDDEN=HIDDEN,
            D_INTER=INTER,
            topk=TOPK,
            tile_m=BM,
            tile_n=TILE_N1,
            tile_k=TILE_K1,
            act="softcap_situ",
            situ_beta=GATE_CAP,
            situ_linear_beta=UP_CAP,
            swiglu_limit=math.inf,
            activation_bf16=True,
            w_dtype="nvfp4",
        )
