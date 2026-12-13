"""Portable Triton + tlx explicit tile-loop attention kernels for FlashInfer-Bench ops."""

from __future__ import annotations

import torch

import m1triton
import m1triton.language as tl
import m1triton.tlx as tlx


def _next_pow2_min8(x: int) -> int:
    p = 8
    while p < x:
        p *= 2
    return p


@m1triton.jit(fast_math=True)
def _mla_ragged_causal_prefill_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    qo_indptr_ptr,
    kv_indptr_ptr,
    sm_scale,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_ot,
    stride_oh,
    BSZ: tl.constexpr,
    H_Q: tl.constexpr,
    KV_GROUP: tl.constexpr,
    D_QK: tl.constexpr,
    D_VO: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tlx.tile_spec(bm=BLOCK_M, bn=BLOCK_N, bk=64)
    tlx.structure("causal_mask")

    pid_tile = tl.program_id(0)
    hq = tl.program_id(1)
    hkv = hq // KV_GROUP

    b = -1
    q_start = 0
    q_end = 0
    local_tile = 0
    tile_acc = 0
    s0 = tl.load(qo_indptr_ptr)
    for bi in tl.static_range(0, BSZ):
        s1 = tl.load(qo_indptr_ptr + bi + 1)
        etiles = (s1 - s0 + BLOCK_M - 1) // BLOCK_M
        hit = (b < 0) & (pid_tile < tile_acc + etiles)
        b = tl.where(hit, bi, b)
        q_start = tl.where(hit, s0, q_start)
        q_end = tl.where(hit, s1, q_end)
        local_tile = tl.where(hit, pid_tile - tile_acc, local_tile)
        tile_acc += etiles
        s0 = s1

    if b >= 0:
        lq = q_end - q_start
        m_start = local_tile * BLOCK_M
        kv_start = tl.load(kv_indptr_ptr + b)
        kv_end = tl.load(kv_indptr_ptr + b + 1)
        lkv = kv_end - kv_start
        causal_off = lkv - lq

        offs_m = m_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < lq
        offs_vo = tl.arange(0, D_VO)
        q_rows = q_ptr + (q_start + offs_m[:, None]) * stride_qt + hq * stride_qh

        if D_QK == 192:
            d_main = tl.arange(0, 128)
            d_tail = 128 + tl.arange(0, 64)
            q0 = tl.load(q_rows + d_main[None, :], mask=mask_m[:, None], other=0.0)
            q1 = tl.load(q_rows + d_tail[None, :], mask=mask_m[:, None], other=0.0)
        else:
            d_all = tl.arange(0, D_QK)
            q0 = tl.load(q_rows + d_all[None, :], mask=mask_m[:, None], other=0.0)

        m_i = tl.full((BLOCK_M,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D_VO), dtype=tl.float32)

        kv_hi = tl.minimum(lkv, tl.maximum(0, m_start + BLOCK_M + causal_off))

        for n0 in range(0, kv_hi, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < lkv
            k_rows = k_ptr + (kv_start + offs_n[:, None]) * stride_kt + hkv * stride_kh
            if D_QK == 192:
                k0 = tl.load(k_rows + d_main[None, :], mask=mask_n[:, None], other=0.0)
                k1 = tl.load(k_rows + d_tail[None, :], mask=mask_n[:, None], other=0.0)
                s = tl.dot(q0, tl.trans(k0))
                s = tl.dot(q1, tl.trans(k1), acc=s) * sm_scale
            else:
                k0 = tl.load(k_rows + d_all[None, :], mask=mask_n[:, None], other=0.0)
                s = tl.dot(q0, tl.trans(k0)) * sm_scale

            valid_pair = mask_n[None, :] & (offs_n[None, :] <= (offs_m[:, None] + causal_off))
            s = tl.where(valid_pair, s, -1.0e30)
            m_ij = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid_pair, tl.exp(s - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            v_tile = tl.load(
                v_ptr + (kv_start + offs_n[:, None]) * stride_vt + hkv * stride_vh + offs_vo[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            acc = tl.dot(p.to(v_ptr.dtype), v_tile, acc=acc * alpha[:, None])

        inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
        tl.store(
            out_ptr + (q_start + offs_m[:, None]) * stride_ot + hq * stride_oh + offs_vo[None, :],
            acc * inv_l[:, None],
            mask=mask_m[:, None],
        )


@m1triton.jit(fast_math=True)
def _gqa_folded_causal_prefill_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    qo_indptr_ptr,
    kv_indptr_ptr,
    sm_scale,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_ot,
    stride_oh,
    BSZ: tl.constexpr,
    H_KV: tl.constexpr,
    KV_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tlx.tile_spec(bm=BLOCK_M, bn=BLOCK_N, bk=64)
    tlx.structure("causal_mask")

    pid_tile = tl.program_id(0)
    hkv = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)

    if BLOCK_Q == 1:
        b = 0
        for bi in tl.static_range(1, BSZ):
            ei = tl.load(qo_indptr_ptr + bi)
            b += tl.where(pid_tile >= ei, 1, 0)
        q_start = tl.load(qo_indptr_ptr + b)
        q_end = tl.load(qo_indptr_ptr + b + 1)
        lq = q_end - q_start
        q_tok_start = pid_tile - q_start
        kv_start = tl.load(kv_indptr_ptr + b)
        kv_end = tl.load(kv_indptr_ptr + b + 1)
        lkv = kv_end - kv_start
        kv_hi = tl.minimum(lkv, q_tok_start + (lkv - lq) + 1)

        hq = hkv * KV_GROUP + tl.arange(0, BLOCK_M)
        q_tile = tl.load(q_ptr + pid_tile * stride_qt + hq[:, None] * stride_qh + offs_d[None, :])

        m_i = tl.full((BLOCK_M,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        for n0 in range(0, kv_hi, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_hi
            k_tile = tl.load(
                k_ptr + (kv_start + offs_n[:, None]) * stride_kt + hkv * stride_kh + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            s = tl.where(mask_n[None, :], tl.dot(q_tile, tl.trans(k_tile)) * sm_scale, -1.0e30)
            m_ij = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(mask_n[None, :], tl.exp(s - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
            v_tile = tl.load(
                v_ptr + (kv_start + offs_n[:, None]) * stride_vt + hkv * stride_vh + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            acc = tl.dot(p.to(v_ptr.dtype), v_tile, acc=acc * alpha[:, None])

        inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
        tl.store(out_ptr + pid_tile * stride_ot + hq[:, None] * stride_oh + offs_d[None, :], acc * inv_l[:, None])
    else:
        b = -1
        q_start = 0
        q_end = 0
        local_tile = 0
        tile_acc = 0
        s0 = tl.load(qo_indptr_ptr)
        for bi in tl.static_range(0, BSZ):
            s1 = tl.load(qo_indptr_ptr + bi + 1)
            etiles = (s1 - s0 + BLOCK_Q - 1) // BLOCK_Q
            hit = (b < 0) & (pid_tile < tile_acc + etiles)
            b = tl.where(hit, bi, b)
            q_start = tl.where(hit, s0, q_start)
            q_end = tl.where(hit, s1, q_end)
            local_tile = tl.where(hit, pid_tile - tile_acc, local_tile)
            tile_acc += etiles
            s0 = s1

        if b >= 0:
            lq = q_end - q_start
            q_tok_start = local_tile * BLOCK_Q
            kv_start = tl.load(kv_indptr_ptr + b)
            kv_end = tl.load(kv_indptr_ptr + b + 1)
            lkv = kv_end - kv_start
            causal_off = lkv - lq

            offs_m = tl.arange(0, BLOCK_M)
            m_tok = q_tok_start + (offs_m // KV_GROUP)
            hq = hkv * KV_GROUP + (offs_m % KV_GROUP)
            mask_m = m_tok < lq

            q_tile = tl.load(
                q_ptr + (q_start + m_tok[:, None]) * stride_qt + hq[:, None] * stride_qh + offs_d[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )

            m_i = tl.full((BLOCK_M,), -1.0e30, dtype=tl.float32)
            l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
            acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

            kv_hi = tl.minimum(lkv, tl.maximum(0, q_tok_start + BLOCK_Q + causal_off))

            for n0 in range(0, kv_hi, BLOCK_N):
                offs_n = n0 + tl.arange(0, BLOCK_N)
                mask_n = offs_n < lkv
                k_tile = tl.load(
                    k_ptr + (kv_start + offs_n[:, None]) * stride_kt + hkv * stride_kh + offs_d[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                )
                s = tl.dot(q_tile, tl.trans(k_tile)) * sm_scale
                valid_pair = mask_n[None, :] & (offs_n[None, :] <= (m_tok[:, None] + causal_off))
                s = tl.where(valid_pair, s, -1.0e30)
                m_ij = tl.max(s, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.exp(m_i - m_new)
                p = tl.where(valid_pair, tl.exp(s - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = m_new
                v_tile = tl.load(
                    v_ptr + (kv_start + offs_n[:, None]) * stride_vt + hkv * stride_vh + offs_d[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                )
                acc = tl.dot(p.to(v_ptr.dtype), v_tile, acc=acc * alpha[:, None])

            inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
            tl.store(
                out_ptr + (q_start + m_tok[:, None]) * stride_ot + hq[:, None] * stride_oh + offs_d[None, :],
                acc * inv_l[:, None],
                mask=mask_m[:, None],
            )


@m1triton.jit(fast_math=True)
def _mla_splitkv_combine_kernel(
    po_ptr,
    plse_ptr,
    out_ptr,
    stride_pob,
    stride_pos,
    stride_poh,
    stride_plb,
    stride_pls,
    stride_plh,
    stride_ob,
    stride_oh,
    H_Q: tl.constexpr,
    D_NOPE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    tlx.vec_width(4)
    pid = tl.program_id(0)
    b = pid // H_Q
    hq = pid % H_Q
    offs_d = tl.arange(0, D_NOPE)

    m_max = -1.0e30
    for s in tl.static_range(0, NUM_SPLITS):
        lse_s = tl.load(plse_ptr + b * stride_plb + s * stride_pls + hq * stride_plh).to(tl.float32)
        m_max = tl.maximum(m_max, lse_s)

    acc = tl.zeros((D_NOPE,), dtype=tl.float32)
    sum_w = 0.0
    for s in tl.static_range(0, NUM_SPLITS):
        lse_s = tl.load(plse_ptr + b * stride_plb + s * stride_pls + hq * stride_plh).to(tl.float32)
        w_s = tl.where(lse_s > -1.0e20, tl.exp(lse_s - m_max), 0.0)
        sum_w += w_s
        po_s = tl.load(po_ptr + b * stride_pob + s * stride_pos + hq * stride_poh + offs_d).to(tl.float32)
        acc += po_s * w_s

    inv_w = 1.0 / tl.maximum(sum_w, 1.0e-30)
    tl.store(out_ptr + b * stride_ob + hq * stride_oh + offs_d, acc * inv_w)


@m1triton.jit(fast_math=True)
def _absorbed_mla_paged_decode_splitkv_kernel(
    qn_ptr,
    qp_ptr,
    ckv_ptr,
    kpe_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    kv_last_len_ptr,
    po_ptr,
    plse_ptr,
    sm_scale,
    stride_qnb,
    stride_qnh,
    stride_qpb,
    stride_qph,
    stride_ckvp,
    stride_ckvs,
    stride_kpep,
    stride_kpes,
    stride_pob,
    stride_pos,
    stride_poh,
    stride_plb,
    stride_pls,
    stride_plh,
    H_Q: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_LAST_LEN: tl.constexpr,
    FULL_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    tlx.tile_spec(bm=BLOCK_H, bn=BLOCK_N, bk=64)

    pid_h = tl.program_id(0)
    b = tl.program_id(1)
    s_id = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H_Q

    page_start = tl.load(kv_indptr_ptr + b)
    page_end = tl.load(kv_indptr_ptr + b + 1)
    num_pages = page_end - page_start
    if HAS_LAST_LEN:
        last_len = tl.load(kv_last_len_ptr + b)
        lkv = tl.where(num_pages > 0, (num_pages - 1) * PAGE_SIZE + last_len, 0)
    else:
        lkv = num_pages * PAGE_SIZE

    n_blocks = (lkv + BLOCK_N - 1) // BLOCK_N
    blocks_per_split = (n_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    n_start = s_id * blocks_per_split * BLOCK_N
    n_end = tl.minimum(lkv, n_start + blocks_per_split * BLOCK_N)

    d0 = tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 128)
    d2 = 256 + tl.arange(0, 128)
    d3 = 384 + tl.arange(0, 128)
    po_base = po_ptr + b * stride_pob + s_id * stride_pos + offs_h[:, None] * stride_poh
    plse_base = plse_ptr + b * stride_plb + s_id * stride_pls + offs_h * stride_plh

    if n_start < n_end:
        d_pe = tl.arange(0, 64)
        qp_rows = qp_ptr + b * stride_qpb + offs_h[:, None] * stride_qph
        qn_base = qn_ptr + b * stride_qnb + offs_h[:, None] * stride_qnh
        if FULL_H:
            qp = tl.load(qp_rows + d_pe[None, :])
            q0 = tl.load(qn_base + d0[None, :])
            q1 = tl.load(qn_base + d1[None, :])
            q2 = tl.load(qn_base + d2[None, :])
            q3 = tl.load(qn_base + d3[None, :])
        else:
            qp = tl.load(qp_rows + d_pe[None, :], mask=mask_h[:, None], other=0.0)
            q0 = tl.load(qn_base + d0[None, :], mask=mask_h[:, None], other=0.0)
            q1 = tl.load(qn_base + d1[None, :], mask=mask_h[:, None], other=0.0)
            q2 = tl.load(qn_base + d2[None, :], mask=mask_h[:, None], other=0.0)
            q3 = tl.load(qn_base + d3[None, :], mask=mask_h[:, None], other=0.0)

        m_i = tl.full((BLOCK_H,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        a0 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        a1 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        a2 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        a3 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)

        for n0 in range(n_start, n_end, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_end
            if PAGE_SIZE == BLOCK_N:
                phys_page = tl.load(kv_indices_ptr + page_start + (n0 // PAGE_SIZE))
                page_off = tl.arange(0, BLOCK_N)
                ckv_rows = ckv_ptr + phys_page * stride_ckvp + page_off[:, None] * stride_ckvs
                kpe_rows = kpe_ptr + phys_page * stride_kpep + page_off[:, None] * stride_kpes
            elif PAGE_SIZE % BLOCK_N == 0:
                phys_page = tl.load(kv_indices_ptr + page_start + (n0 // PAGE_SIZE))
                page_off = (n0 % PAGE_SIZE) + tl.arange(0, BLOCK_N)
                ckv_rows = ckv_ptr + phys_page * stride_ckvp + page_off[:, None] * stride_ckvs
                kpe_rows = kpe_ptr + phys_page * stride_kpep + page_off[:, None] * stride_kpes
            elif PAGE_SIZE == 1:
                phys_page = tl.load(kv_indices_ptr + page_start + offs_n, mask=mask_n, other=0)
                ckv_rows = ckv_ptr + phys_page[:, None] * stride_ckvp
                kpe_rows = kpe_ptr + phys_page[:, None] * stride_kpep
            else:
                log_page = offs_n // PAGE_SIZE
                page_off = offs_n % PAGE_SIZE
                phys_page = tl.load(kv_indices_ptr + page_start + log_page, mask=mask_n, other=0)
                ckv_rows = ckv_ptr + phys_page[:, None] * stride_ckvp + page_off[:, None] * stride_ckvs
                kpe_rows = kpe_ptr + phys_page[:, None] * stride_kpep + page_off[:, None] * stride_kpes

            kp = tl.load(kpe_rows + d_pe[None, :], mask=mask_n[:, None], other=0.0)
            c0 = tl.load(ckv_rows + d0[None, :], mask=mask_n[:, None], other=0.0)
            c1 = tl.load(ckv_rows + d1[None, :], mask=mask_n[:, None], other=0.0)
            c2 = tl.load(ckv_rows + d2[None, :], mask=mask_n[:, None], other=0.0)
            c3 = tl.load(ckv_rows + d3[None, :], mask=mask_n[:, None], other=0.0)
            s = tl.dot(qp, tl.trans(kp))
            s = tl.dot(q0, tl.trans(c0), acc=s)
            s = tl.dot(q1, tl.trans(c1), acc=s)
            s = tl.dot(q2, tl.trans(c2), acc=s)
            s = tl.dot(q3, tl.trans(c3), acc=s)
            s = tl.where(mask_n[None, :], s * sm_scale, -1.0e30)

            m_ij = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(mask_n[None, :], tl.exp(s - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
            pt = p.to(ckv_ptr.dtype)

            a0 = tl.dot(pt, c0, acc=a0 * alpha[:, None])
            a1 = tl.dot(pt, c1, acc=a1 * alpha[:, None])
            a2 = tl.dot(pt, c2, acc=a2 * alpha[:, None])
            a3 = tl.dot(pt, c3, acc=a3 * alpha[:, None])

        inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
        lse = m_i + tl.log(tl.maximum(l_i, 1.0e-30))
        if FULL_H:
            tl.store(po_base + d0[None, :], a0 * inv_l[:, None])
            tl.store(po_base + d1[None, :], a1 * inv_l[:, None])
            tl.store(po_base + d2[None, :], a2 * inv_l[:, None])
            tl.store(po_base + d3[None, :], a3 * inv_l[:, None])
            tl.store(plse_base, lse)
        else:
            tl.store(po_base + d0[None, :], a0 * inv_l[:, None], mask=mask_h[:, None])
            tl.store(po_base + d1[None, :], a1 * inv_l[:, None], mask=mask_h[:, None])
            tl.store(po_base + d2[None, :], a2 * inv_l[:, None], mask=mask_h[:, None])
            tl.store(po_base + d3[None, :], a3 * inv_l[:, None], mask=mask_h[:, None])
            tl.store(plse_base, lse, mask=mask_h)
    else:
        z = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        neg_inf = tl.full((BLOCK_H,), -1.0e30, dtype=tl.float32)
        if FULL_H:
            tl.store(po_base + d0[None, :], z)
            tl.store(po_base + d1[None, :], z)
            tl.store(po_base + d2[None, :], z)
            tl.store(po_base + d3[None, :], z)
            tl.store(plse_base, neg_inf)
        else:
            tl.store(po_base + d0[None, :], z, mask=mask_h[:, None])
            tl.store(po_base + d1[None, :], z, mask=mask_h[:, None])
            tl.store(po_base + d2[None, :], z, mask=mask_h[:, None])
            tl.store(po_base + d3[None, :], z, mask=mask_h[:, None])
            tl.store(plse_base, neg_inf, mask=mask_h)


@m1triton.jit(fast_math=True)
def _absorbed_mla_paged_prefill_mqa_kernel(
    qn_ptr,
    qp_ptr,
    ckv_ptr,
    kpe_ptr,
    qo_indptr_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    kv_last_len_ptr,
    out_ptr,
    sm_scale,
    stride_qnt,
    stride_qnh,
    stride_qpt,
    stride_qph,
    stride_ckvp,
    stride_ckvs,
    stride_kpep,
    stride_kpes,
    stride_ot,
    stride_oh,
    BSZ: tl.constexpr,
    H_Q: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    FULL_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tlx.tile_spec(bm=BLOCK_H, bn=BLOCK_N, bk=64)
    tlx.structure("causal_mask")

    q_tok = tl.program_id(0)
    hb = tl.program_id(1)

    b = 0
    for bi in tl.static_range(1, BSZ):
        ei = tl.load(qo_indptr_ptr + bi)
        b += tl.where(q_tok >= ei, 1, 0)

    q_start = tl.load(qo_indptr_ptr + b)
    q_end = tl.load(qo_indptr_ptr + b + 1)
    lq = q_end - q_start
    tok_rel = q_tok - q_start

    page_start = tl.load(kv_indptr_ptr + b)
    page_end = tl.load(kv_indptr_ptr + b + 1)
    num_pages = page_end - page_start
    last_len = tl.load(kv_last_len_ptr + b)
    lkv = tl.where(num_pages > 0, (num_pages - 1) * PAGE_SIZE + last_len, 0)
    kv_hi = tl.minimum(lkv, tok_rel + (lkv - lq) + 1)

    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H_Q
    d_pe = tl.arange(0, 64)
    d0 = tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 128)
    d2 = 256 + tl.arange(0, 128)
    d3 = 384 + tl.arange(0, 128)

    qp_rows = qp_ptr + q_tok * stride_qpt + offs_h[:, None] * stride_qph
    qn_base = qn_ptr + q_tok * stride_qnt + offs_h[:, None] * stride_qnh
    if FULL_H:
        qp = tl.load(qp_rows + d_pe[None, :])
        q0 = tl.load(qn_base + d0[None, :])
        q1 = tl.load(qn_base + d1[None, :])
        q2 = tl.load(qn_base + d2[None, :])
        q3 = tl.load(qn_base + d3[None, :])
    else:
        qp = tl.load(qp_rows + d_pe[None, :], mask=mask_h[:, None], other=0.0)
        q0 = tl.load(qn_base + d0[None, :], mask=mask_h[:, None], other=0.0)
        q1 = tl.load(qn_base + d1[None, :], mask=mask_h[:, None], other=0.0)
        q2 = tl.load(qn_base + d2[None, :], mask=mask_h[:, None], other=0.0)
        q3 = tl.load(qn_base + d3[None, :], mask=mask_h[:, None], other=0.0)

    m_i = tl.full((BLOCK_H,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    a0 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    a1 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    a2 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    a3 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)

    for n0 in range(0, kv_hi, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < kv_hi
        if PAGE_SIZE == BLOCK_N:
            phys_page = tl.load(kv_indices_ptr + page_start + (n0 // PAGE_SIZE))
            page_off = tl.arange(0, BLOCK_N)
            ckv_rows = ckv_ptr + phys_page * stride_ckvp + page_off[:, None] * stride_ckvs
            kpe_rows = kpe_ptr + phys_page * stride_kpep + page_off[:, None] * stride_kpes
        elif PAGE_SIZE % BLOCK_N == 0:
            phys_page = tl.load(kv_indices_ptr + page_start + (n0 // PAGE_SIZE))
            page_off = (n0 % PAGE_SIZE) + tl.arange(0, BLOCK_N)
            ckv_rows = ckv_ptr + phys_page * stride_ckvp + page_off[:, None] * stride_ckvs
            kpe_rows = kpe_ptr + phys_page * stride_kpep + page_off[:, None] * stride_kpes
        else:
            log_page = offs_n // PAGE_SIZE
            page_off = offs_n % PAGE_SIZE
            phys_page = tl.load(kv_indices_ptr + page_start + log_page, mask=mask_n, other=0)
            ckv_rows = ckv_ptr + phys_page[:, None] * stride_ckvp + page_off[:, None] * stride_ckvs
            kpe_rows = kpe_ptr + phys_page[:, None] * stride_kpep + page_off[:, None] * stride_kpes

        kp = tl.load(kpe_rows + d_pe[None, :], mask=mask_n[:, None], other=0.0)
        c0 = tl.load(ckv_rows + d0[None, :], mask=mask_n[:, None], other=0.0)
        c1 = tl.load(ckv_rows + d1[None, :], mask=mask_n[:, None], other=0.0)
        c2 = tl.load(ckv_rows + d2[None, :], mask=mask_n[:, None], other=0.0)
        c3 = tl.load(ckv_rows + d3[None, :], mask=mask_n[:, None], other=0.0)
        s = tl.dot(qp, tl.trans(kp))
        s = tl.dot(q0, tl.trans(c0), acc=s)
        s = tl.dot(q1, tl.trans(c1), acc=s)
        s = tl.dot(q2, tl.trans(c2), acc=s)
        s = tl.dot(q3, tl.trans(c3), acc=s)
        s = tl.where(mask_n[None, :], s * sm_scale, -1.0e30)

        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(mask_n[None, :], tl.exp(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        pt = p.to(ckv_ptr.dtype)

        a0 = tl.dot(pt, c0, acc=a0 * alpha[:, None])
        a1 = tl.dot(pt, c1, acc=a1 * alpha[:, None])
        a2 = tl.dot(pt, c2, acc=a2 * alpha[:, None])
        a3 = tl.dot(pt, c3, acc=a3 * alpha[:, None])

    inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
    o_base = out_ptr + q_tok * stride_ot + offs_h[:, None] * stride_oh
    if FULL_H:
        tl.store(o_base + d0[None, :], a0 * inv_l[:, None])
        tl.store(o_base + d1[None, :], a1 * inv_l[:, None])
        tl.store(o_base + d2[None, :], a2 * inv_l[:, None])
        tl.store(o_base + d3[None, :], a3 * inv_l[:, None])
    else:
        tl.store(o_base + d0[None, :], a0 * inv_l[:, None], mask=mask_h[:, None])
        tl.store(o_base + d1[None, :], a1 * inv_l[:, None], mask=mask_h[:, None])
        tl.store(o_base + d2[None, :], a2 * inv_l[:, None], mask=mask_h[:, None])
        tl.store(o_base + d3[None, :], a3 * inv_l[:, None], mask=mask_h[:, None])


@m1triton.jit(fast_math=True)
def _dsa_paged_sparse_splitkv_kernel(
    qn_ptr,
    qp_ptr,
    ckv_ptr,
    kpe_ptr,
    page_table_ptr,
    topk_ptr,
    po_ptr,
    plse_ptr,
    sm_scale,
    stride_qnb,
    stride_qnh,
    stride_qpb,
    stride_qph,
    stride_ckvp,
    stride_ckvs,
    stride_kpep,
    stride_kpes,
    stride_ptb,
    stride_ptm,
    stride_tkb,
    stride_tkk,
    stride_pob,
    stride_pos,
    stride_poh,
    stride_plb,
    stride_pls,
    stride_plh,
    H_Q: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    FULL_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    tlx.tile_spec(bm=BLOCK_H, bn=BLOCK_N, bk=64)

    pid_h = tl.program_id(0)
    b = tl.program_id(1)
    s_id = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H_Q
    d_pe = tl.arange(0, 64)
    d0 = tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 128)
    d2 = 256 + tl.arange(0, 128)
    d3 = 384 + tl.arange(0, 128)

    qp_rows = qp_ptr + b * stride_qpb + offs_h[:, None] * stride_qph
    qn_base = qn_ptr + b * stride_qnb + offs_h[:, None] * stride_qnh
    if FULL_H:
        qp = tl.load(qp_rows + d_pe[None, :])
        q0 = tl.load(qn_base + d0[None, :])
        q1 = tl.load(qn_base + d1[None, :])
        q2 = tl.load(qn_base + d2[None, :])
        q3 = tl.load(qn_base + d3[None, :])
    else:
        qp = tl.load(qp_rows + d_pe[None, :], mask=mask_h[:, None], other=0.0)
        q0 = tl.load(qn_base + d0[None, :], mask=mask_h[:, None], other=0.0)
        q1 = tl.load(qn_base + d1[None, :], mask=mask_h[:, None], other=0.0)
        q2 = tl.load(qn_base + d2[None, :], mask=mask_h[:, None], other=0.0)
        q3 = tl.load(qn_base + d3[None, :], mask=mask_h[:, None], other=0.0)

    po_base = po_ptr + b * stride_pob + s_id * stride_pos + offs_h[:, None] * stride_poh
    plse_base = plse_ptr + b * stride_plb + s_id * stride_pls + offs_h * stride_plh

    if SINGLE_TILE:
        offs_k = s_id * BLOCK_N + tl.arange(0, BLOCK_N)
        in_bounds = offs_k < TOPK
        tok_idx = tl.load(topk_ptr + b * stride_tkb + offs_k * stride_tkk, mask=in_bounds, other=-1)
        valid_k = in_bounds & (tok_idx >= 0)
        safe_tok = tl.where(valid_k, tok_idx, 0)
        log_page = safe_tok // PAGE_SIZE
        page_off = safe_tok % PAGE_SIZE
        phys_page = tl.load(page_table_ptr + b * stride_ptb + log_page * stride_ptm, mask=valid_k, other=0)

        ckv_rows = ckv_ptr + phys_page[:, None] * stride_ckvp + page_off[:, None] * stride_ckvs
        kpe_rows = kpe_ptr + phys_page[:, None] * stride_kpep + page_off[:, None] * stride_kpes

        kp = tl.load(kpe_rows + d_pe[None, :], mask=valid_k[:, None], other=0.0)
        c0 = tl.load(ckv_rows + d0[None, :], mask=valid_k[:, None], other=0.0)
        c1 = tl.load(ckv_rows + d1[None, :], mask=valid_k[:, None], other=0.0)
        c2 = tl.load(ckv_rows + d2[None, :], mask=valid_k[:, None], other=0.0)
        c3 = tl.load(ckv_rows + d3[None, :], mask=valid_k[:, None], other=0.0)
        s = tl.dot(qp, tl.trans(kp))
        s = tl.dot(q0, tl.trans(c0), acc=s)
        s = tl.dot(q1, tl.trans(c1), acc=s)
        s = tl.dot(q2, tl.trans(c2), acc=s)
        s = tl.dot(q3, tl.trans(c3), acc=s)
        s = tl.where(valid_k[None, :], s * sm_scale, -1.0e30)

        m_i = tl.max(s, axis=1)
        p = tl.where(valid_k[None, :], tl.exp(s - m_i[:, None]), 0.0)
        l_i = tl.sum(p, axis=1)
        pt = p.to(ckv_ptr.dtype)

        a0 = tl.dot(pt, c0)
        a1 = tl.dot(pt, c1)
        a2 = tl.dot(pt, c2)
        a3 = tl.dot(pt, c3)

        has_any = l_i > 0.0
        inv_l = tl.where(has_any, 1.0 / tl.maximum(l_i, 1.0e-30), 0.0)
        lse = tl.where(has_any, m_i + tl.log(tl.maximum(l_i, 1.0e-30)), -1.0e30)
        if FULL_H:
            tl.store(po_base + d0[None, :], a0 * inv_l[:, None])
            tl.store(po_base + d1[None, :], a1 * inv_l[:, None])
            tl.store(po_base + d2[None, :], a2 * inv_l[:, None])
            tl.store(po_base + d3[None, :], a3 * inv_l[:, None])
            tl.store(plse_base, lse)
        else:
            tl.store(po_base + d0[None, :], a0 * inv_l[:, None], mask=mask_h[:, None])
            tl.store(po_base + d1[None, :], a1 * inv_l[:, None], mask=mask_h[:, None])
            tl.store(po_base + d2[None, :], a2 * inv_l[:, None], mask=mask_h[:, None])
            tl.store(po_base + d3[None, :], a3 * inv_l[:, None], mask=mask_h[:, None])
            tl.store(plse_base, lse, mask=mask_h)
    else:
        split_k = ((TOPK + NUM_SPLITS - 1) // NUM_SPLITS + BLOCK_N - 1) // BLOCK_N * BLOCK_N
        k_start = s_id * split_k
        k_end = tl.minimum(TOPK, k_start + split_k)

        m_i = tl.full((BLOCK_H,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        a0 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        a1 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        a2 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        a3 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)

        for k0 in range(k_start, k_end, BLOCK_N):
            offs_k = k0 + tl.arange(0, BLOCK_N)
            in_bounds = offs_k < k_end
            tok_idx = tl.load(topk_ptr + b * stride_tkb + offs_k * stride_tkk, mask=in_bounds, other=-1)
            valid_k = in_bounds & (tok_idx >= 0)
            safe_tok = tl.where(valid_k, tok_idx, 0)
            log_page = safe_tok // PAGE_SIZE
            page_off = safe_tok % PAGE_SIZE
            phys_page = tl.load(page_table_ptr + b * stride_ptb + log_page * stride_ptm, mask=valid_k, other=0)

            ckv_rows = ckv_ptr + phys_page[:, None] * stride_ckvp + page_off[:, None] * stride_ckvs
            kpe_rows = kpe_ptr + phys_page[:, None] * stride_kpep + page_off[:, None] * stride_kpes

            kp = tl.load(kpe_rows + d_pe[None, :], mask=valid_k[:, None], other=0.0)
            c0 = tl.load(ckv_rows + d0[None, :], mask=valid_k[:, None], other=0.0)
            c1 = tl.load(ckv_rows + d1[None, :], mask=valid_k[:, None], other=0.0)
            c2 = tl.load(ckv_rows + d2[None, :], mask=valid_k[:, None], other=0.0)
            c3 = tl.load(ckv_rows + d3[None, :], mask=valid_k[:, None], other=0.0)
            s = tl.dot(qp, tl.trans(kp))
            s = tl.dot(q0, tl.trans(c0), acc=s)
            s = tl.dot(q1, tl.trans(c1), acc=s)
            s = tl.dot(q2, tl.trans(c2), acc=s)
            s = tl.dot(q3, tl.trans(c3), acc=s)
            s = tl.where(valid_k[None, :], s * sm_scale, -1.0e30)

            m_ij = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid_k[None, :], tl.exp(s - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
            pt = p.to(ckv_ptr.dtype)

            a0 = tl.dot(pt, c0, acc=a0 * alpha[:, None])
            a1 = tl.dot(pt, c1, acc=a1 * alpha[:, None])
            a2 = tl.dot(pt, c2, acc=a2 * alpha[:, None])
            a3 = tl.dot(pt, c3, acc=a3 * alpha[:, None])

        has_any = l_i > 0.0
        inv_l = tl.where(has_any, 1.0 / tl.maximum(l_i, 1.0e-30), 0.0)
        lse = tl.where(has_any, m_i + tl.log(tl.maximum(l_i, 1.0e-30)), -1.0e30)
        if FULL_H:
            tl.store(po_base + d0[None, :], a0 * inv_l[:, None])
            tl.store(po_base + d1[None, :], a1 * inv_l[:, None])
            tl.store(po_base + d2[None, :], a2 * inv_l[:, None])
            tl.store(po_base + d3[None, :], a3 * inv_l[:, None])
            tl.store(plse_base, lse)
        else:
            tl.store(po_base + d0[None, :], a0 * inv_l[:, None], mask=mask_h[:, None])
            tl.store(po_base + d1[None, :], a1 * inv_l[:, None], mask=mask_h[:, None])
            tl.store(po_base + d2[None, :], a2 * inv_l[:, None], mask=mask_h[:, None])
            tl.store(po_base + d3[None, :], a3 * inv_l[:, None], mask=mask_h[:, None])
            tl.store(plse_base, lse, mask=mask_h)


@m1triton.jit(fast_math=True)
def _gqa_paged_decode_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    kv_last_len_ptr,
    out_ptr,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_kp,
    stride_ks,
    stride_kh,
    stride_vp,
    stride_vs,
    stride_vh,
    stride_ob,
    stride_oh,
    H_KV: tl.constexpr,
    KV_GROUP: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tlx.tile_spec(bm=BLOCK_G, bn=BLOCK_N, bk=HEAD_DIM)

    pid_g = tl.program_id(0)
    pid_bhkv = tl.program_id(1)
    b = pid_bhkv // H_KV
    hkv = pid_bhkv % H_KV

    offs_g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
    mask_g = offs_g < KV_GROUP
    hq = hkv * KV_GROUP + offs_g
    offs_d = tl.arange(0, HEAD_DIM)

    q_tile = tl.load(
        q_ptr + b * stride_qb + hq[:, None] * stride_qh + offs_d[None, :],
        mask=mask_g[:, None],
        other=0.0,
    )

    page_start = tl.load(kv_indptr_ptr + b)
    page_end = tl.load(kv_indptr_ptr + b + 1)
    num_pages = page_end - page_start
    last_len = tl.load(kv_last_len_ptr + b)
    lkv = tl.where(num_pages > 0, (num_pages - 1) * PAGE_SIZE + last_len, 0)

    m_i = tl.full((BLOCK_G,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_G,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_G, HEAD_DIM), dtype=tl.float32)

    for n0 in range(0, lkv, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < lkv
        if PAGE_SIZE == BLOCK_N:
            phys_page = tl.load(kv_indices_ptr + page_start + (n0 // PAGE_SIZE))
            page_off = tl.arange(0, BLOCK_N)
            k_tile = tl.load(
                k_cache_ptr + phys_page * stride_kp + page_off[:, None] * stride_ks + hkv * stride_kh + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            v_tile = tl.load(
                v_cache_ptr + phys_page * stride_vp + page_off[:, None] * stride_vs + hkv * stride_vh + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
        elif PAGE_SIZE % BLOCK_N == 0:
            phys_page = tl.load(kv_indices_ptr + page_start + (n0 // PAGE_SIZE))
            page_off = (n0 % PAGE_SIZE) + tl.arange(0, BLOCK_N)
            k_tile = tl.load(
                k_cache_ptr + phys_page * stride_kp + page_off[:, None] * stride_ks + hkv * stride_kh + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            v_tile = tl.load(
                v_cache_ptr + phys_page * stride_vp + page_off[:, None] * stride_vs + hkv * stride_vh + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
        else:
            log_page = offs_n // PAGE_SIZE
            page_off = offs_n % PAGE_SIZE
            phys_page = tl.load(kv_indices_ptr + page_start + log_page, mask=mask_n, other=0)
            k_tile = tl.load(
                k_cache_ptr + phys_page[:, None] * stride_kp + page_off[:, None] * stride_ks + hkv * stride_kh + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            v_tile = tl.load(
                v_cache_ptr + phys_page[:, None] * stride_vp + page_off[:, None] * stride_vs + hkv * stride_vh + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )

        s = tl.where(mask_n[None, :], tl.dot(q_tile, tl.trans(k_tile)) * sm_scale, -1.0e30)
        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(mask_n[None, :], tl.exp(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        acc = tl.dot(p.to(v_cache_ptr.dtype), v_tile, acc=acc * alpha[:, None])

    inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
    tl.store(
        out_ptr + b * stride_ob + hq[:, None] * stride_oh + offs_d[None, :],
        acc * inv_l[:, None],
        mask=mask_g[:, None],
    )


def _run_mla_paged_decode_splitkv(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    sm_scale: float,
    *,
    has_last_len: bool,
    block_h: int,
    block_n: int,
    num_splits: int,
    num_warps: int,
) -> torch.Tensor:
    qn_c = q_nope if q_nope.stride(-1) == 1 else q_nope.contiguous()
    qp_c = q_pe if q_pe.stride(-1) == 1 else q_pe.contiguous()
    ckv_c = ckv_cache if ckv_cache.stride(-1) == 1 else ckv_cache.contiguous()
    kpe_c = kpe_cache if kpe_cache.stride(-1) == 1 else kpe_cache.contiguous()

    bsz, hq, d_nope = qn_c.shape
    ps = ckv_c.shape[1]
    out = torch.empty_like(qn_c)
    partial_out = torch.empty((bsz, num_splits, hq, d_nope), device=qn_c.device, dtype=torch.float32)
    partial_lse = torch.empty((bsz, num_splits, hq), device=qn_c.device, dtype=torch.float32)

    grid = (m1triton.cdiv(hq, block_h), bsz, num_splits)
    _absorbed_mla_paged_decode_splitkv_kernel[grid](
        qn_c,
        qp_c,
        ckv_c,
        kpe_c,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        partial_out,
        partial_lse,
        float(sm_scale),
        qn_c.stride(0),
        qn_c.stride(1),
        qp_c.stride(0),
        qp_c.stride(1),
        ckv_c.stride(0),
        ckv_c.stride(1),
        kpe_c.stride(0),
        kpe_c.stride(1),
        partial_out.stride(0),
        partial_out.stride(1),
        partial_out.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
        partial_lse.stride(2),
        H_Q=hq,
        PAGE_SIZE=ps,
        HAS_LAST_LEN=has_last_len,
        FULL_H=(hq % block_h == 0),
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        NUM_SPLITS=num_splits,
        num_warps=num_warps,
    )

    _mla_splitkv_combine_kernel[(bsz * hq,)](
        partial_out,
        partial_lse,
        out,
        partial_out.stride(0),
        partial_out.stride(1),
        partial_out.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
        partial_lse.stride(2),
        out.stride(0),
        out.stride(1),
        H_Q=hq,
        D_NOPE=d_nope,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out


def op_01_mla_ragged_prefill_causal(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    q_c = q if q.stride(-1) == 1 else q.contiguous()
    k_c = k if k.stride(-1) == 1 else k.contiguous()
    v_c = v if v.stride(-1) == 1 else v.contiguous()
    total_q, hq, d_qk = q_c.shape
    hkv = k_c.shape[1]
    d_vo = v_c.shape[2]
    bsz = qo_indptr.shape[0] - 1
    out = torch.empty((total_q, hq, d_vo), device=q_c.device, dtype=q_c.dtype)
    if total_q == 0 or bsz == 0:
        return out
    block_m = 16
    block_n = 16
    _mla_ragged_causal_prefill_kernel[(m1triton.cdiv(total_q, block_m) + bsz, hq)](
        q_c,
        k_c,
        v_c,
        out,
        qo_indptr,
        kv_indptr,
        float(sm_scale),
        q_c.stride(0),
        q_c.stride(1),
        k_c.stride(0),
        k_c.stride(1),
        v_c.stride(0),
        v_c.stride(1),
        out.stride(0),
        out.stride(1),
        BSZ=bsz,
        H_Q=hq,
        KV_GROUP=hq // hkv,
        D_QK=d_qk,
        D_VO=d_vo,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=8,
    )
    return out


def op_02_mla_paged_decode_ps1(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    return _run_mla_paged_decode_splitkv(
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        kv_indptr,
        kv_indices,
        kv_indptr,
        sm_scale,
        has_last_len=False,
        block_h=16,
        block_n=32,
        num_splits=8,
        num_warps=8,
    )


def op_03_mla_paged_decode_ps64(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    return _run_mla_paged_decode_splitkv(
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        sm_scale,
        has_last_len=True,
        block_h=16,
        block_n=16,
        num_splits=8,
        num_warps=8,
    )


def op_04_mla_paged_prefill_causal(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    qn_c = q_nope if q_nope.stride(-1) == 1 else q_nope.contiguous()
    qp_c = q_pe if q_pe.stride(-1) == 1 else q_pe.contiguous()
    ckv_c = ckv_cache if ckv_cache.stride(-1) == 1 else ckv_cache.contiguous()
    kpe_c = kpe_cache if kpe_cache.stride(-1) == 1 else kpe_cache.contiguous()

    total_q, hq, _ = qn_c.shape
    ps = ckv_c.shape[1]
    bsz = qo_indptr.shape[0] - 1
    out = torch.empty_like(qn_c)
    if total_q == 0 or bsz == 0:
        return out
    block_h = _next_pow2_min8(min(hq, 16))
    h_blocks = m1triton.cdiv(hq, block_h)
    block_n = 16
    _absorbed_mla_paged_prefill_mqa_kernel[(total_q, h_blocks)](
        qn_c,
        qp_c,
        ckv_c,
        kpe_c,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        out,
        float(sm_scale),
        qn_c.stride(0),
        qn_c.stride(1),
        qp_c.stride(0),
        qp_c.stride(1),
        ckv_c.stride(0),
        ckv_c.stride(1),
        kpe_c.stride(0),
        kpe_c.stride(1),
        out.stride(0),
        out.stride(1),
        BSZ=bsz,
        H_Q=hq,
        PAGE_SIZE=ps,
        FULL_H=(hq % block_h == 0),
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        num_warps=8,
    )
    return out


def op_08_dsa_paged_sparse_attn(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    page_table: torch.Tensor,
    topk_indices: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    qn_c = q_nope if q_nope.stride(-1) == 1 else q_nope.contiguous()
    qp_c = q_pe if q_pe.stride(-1) == 1 else q_pe.contiguous()
    ckv_c = ckv_cache if ckv_cache.stride(-1) == 1 else ckv_cache.contiguous()
    kpe_c = kpe_cache if kpe_cache.stride(-1) == 1 else kpe_cache.contiguous()

    bsz, hq, d_nope = qn_c.shape
    ps = ckv_c.shape[1]
    topk = topk_indices.shape[1]
    out = torch.empty_like(qn_c)

    block_h = _next_pow2_min8(min(hq, 16))
    block_n = 16
    num_splits = 8
    single_tile = topk <= num_splits * block_n

    partial_out = torch.empty((bsz, num_splits, hq, d_nope), device=qn_c.device, dtype=torch.float32)
    partial_lse = torch.empty((bsz, num_splits, hq), device=qn_c.device, dtype=torch.float32)

    grid = (m1triton.cdiv(hq, block_h), bsz, num_splits)
    _dsa_paged_sparse_splitkv_kernel[grid](
        qn_c,
        qp_c,
        ckv_c,
        kpe_c,
        page_table,
        topk_indices,
        partial_out,
        partial_lse,
        float(sm_scale),
        qn_c.stride(0),
        qn_c.stride(1),
        qp_c.stride(0),
        qp_c.stride(1),
        ckv_c.stride(0),
        ckv_c.stride(1),
        kpe_c.stride(0),
        kpe_c.stride(1),
        page_table.stride(0),
        page_table.stride(1),
        topk_indices.stride(0),
        topk_indices.stride(1),
        partial_out.stride(0),
        partial_out.stride(1),
        partial_out.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
        partial_lse.stride(2),
        H_Q=hq,
        PAGE_SIZE=ps,
        TOPK=topk,
        FULL_H=(hq % block_h == 0),
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        NUM_SPLITS=num_splits,
        SINGLE_TILE=single_tile,
        num_warps=4,
    )

    _mla_splitkv_combine_kernel[(bsz * hq,)](
        partial_out,
        partial_lse,
        out,
        partial_out.stride(0),
        partial_out.stride(1),
        partial_out.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
        partial_lse.stride(2),
        out.stride(0),
        out.stride(1),
        H_Q=hq,
        D_NOPE=d_nope,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out


def _run_gqa_ragged_folded(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    sm_scale: float,
    *,
    block_q: int,
    block_n: int,
    num_warps: int,
) -> torch.Tensor:
    q_c = q if q.stride(-1) == 1 else q.contiguous()
    k_c = k if k.stride(-1) == 1 else k.contiguous()
    v_c = v if v.stride(-1) == 1 else v.contiguous()
    total_q, hq, d = q_c.shape
    hkv = k_c.shape[1]
    kv_group = hq // hkv
    bsz = cu_seqlens_q.shape[0] - 1
    out = torch.empty_like(q_c)
    if total_q == 0 or bsz == 0:
        return out
    block_m = block_q * kv_group
    if block_m >= 8 and (block_m % 8 == 0):
        grid_x = total_q if block_q == 1 else (m1triton.cdiv(total_q, block_q) + bsz)
        _gqa_folded_causal_prefill_kernel[(grid_x, hkv)](
            q_c,
            k_c,
            v_c,
            out,
            cu_seqlens_q,
            cu_seqlens_k,
            float(sm_scale),
            q_c.stride(0),
            q_c.stride(1),
            k_c.stride(0),
            k_c.stride(1),
            v_c.stride(0),
            v_c.stride(1),
            out.stride(0),
            out.stride(1),
            BSZ=bsz,
            H_KV=hkv,
            KV_GROUP=kv_group,
            HEAD_DIM=d,
            BLOCK_Q=block_q,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    else:
        _mla_ragged_causal_prefill_kernel[(m1triton.cdiv(total_q, 16) + bsz, hq)](
            q_c,
            k_c,
            v_c,
            out,
            cu_seqlens_q,
            cu_seqlens_k,
            float(sm_scale),
            q_c.stride(0),
            q_c.stride(1),
            k_c.stride(0),
            k_c.stride(1),
            v_c.stride(0),
            v_c.stride(1),
            out.stride(0),
            out.stride(1),
            BSZ=bsz,
            H_Q=hq,
            KV_GROUP=kv_group,
            D_QK=d,
            D_VO=d,
            BLOCK_M=16,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    return out


def op_09_gqa_ragged_prefill_d128(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    return _run_gqa_ragged_folded(
        q, k, v, cu_seqlens_q, cu_seqlens_k, sm_scale, block_q=2, block_n=32, num_warps=8
    )


def op_10_gqa_ragged_prefill_d64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    return _run_gqa_ragged_folded(
        q, k, v, cu_seqlens_q, cu_seqlens_k, sm_scale, block_q=8, block_n=16, num_warps=8
    )


def op_11_gqa_paged_decode_ps16(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    q_c = q if q.stride(-1) == 1 else q.contiguous()
    kc = k_cache if k_cache.stride(-1) == 1 else k_cache.contiguous()
    vc = v_cache if v_cache.stride(-1) == 1 else v_cache.contiguous()

    bsz, hq, d = q_c.shape
    ps, hkv = kc.shape[1], kc.shape[2]
    kv_group = hq // hkv
    block_g = _next_pow2_min8(min(kv_group, 16))
    block_n = 16 if (ps >= 16 and ps % 16 == 0) else 32
    out = torch.empty_like(q_c)
    grid = (m1triton.cdiv(kv_group, block_g), bsz * hkv)
    _gqa_paged_decode_kernel[grid](
        q_c,
        kc,
        vc,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        out,
        float(sm_scale),
        q_c.stride(0),
        q_c.stride(1),
        kc.stride(0),
        kc.stride(1),
        kc.stride(2),
        vc.stride(0),
        vc.stride(1),
        vc.stride(2),
        out.stride(0),
        out.stride(1),
        H_KV=hkv,
        KV_GROUP=kv_group,
        PAGE_SIZE=ps,
        HEAD_DIM=d,
        BLOCK_G=block_g,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out
