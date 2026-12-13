"""Portable Triton + tlx chunked linear losses and full-vocabulary divergence losses."""

from __future__ import annotations

import torch

import m1triton
import m1triton.language as tl
import m1triton.tlx as tlx


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p *= 2
    return p


@m1triton.jit
def _masked_loss_mean_reduce_kernel(
    row_loss_ptr,
    row_valid_ptr,
    out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    tlx.vec_width(4)
    pid = tl.program_id(0)
    sum_loss_v = tl.zeros((BLOCK,), dtype=tl.float32)
    sum_valid_v = tl.zeros((BLOCK,), dtype=tl.float32)
    for i0 in range(0, N, BLOCK):
        offs = i0 + tl.arange(0, BLOCK)
        mask = offs < N
        sum_loss_v += tl.load(row_loss_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sum_valid_v += tl.load(row_valid_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sum_loss = tl.sum(sum_loss_v, axis=0)
    sum_valid = tl.sum(sum_valid_v, axis=0)
    denom = tl.maximum(sum_valid, 1.0)
    tl.store(out_ptr + pid, sum_loss / denom)


@m1triton.jit
def _tiled_linear_nt_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_bn,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SG: tl.constexpr,
):
    tlx.tile_spec(
        bm=BLOCK_M,
        bn=BLOCK_N,
        bk=BLOCK_K,
        num_simdgroups=NUM_SG,
        double_buffer=False,
    )
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            a_ptr + offs_m[:, None] * stride_am + offs_k[None, :],
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None],
            mask=(offs_n[None, :] < N) & (offs_k[:, None] < K),
            other=0.0,
        )
        acc += tl.dot(a, b)
    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@m1triton.jit
def _chunked_ce_row_kernel(
    z_ptr,
    target_ptr,
    row_m_ptr,
    row_l_ptr,
    row_picked_ptr,
    row_loss_ptr,
    row_valid_ptr,
    v_start,
    cur_v,
    ignore_index,
    stride_z,
    IS_FIRST_CHUNK: tl.constexpr,
    IS_LAST_CHUNK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    tgt = tl.load(target_ptr + row)
    is_valid = tgt != ignore_index

    if is_valid:
        row_base = row * stride_z
        m_v = tl.full((BLOCK_V,), -3.0e4, dtype=tl.float32)
        l_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for v0 in range(0, cur_v, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            z = tl.load(z_ptr + row_base + offs, mask=offs < cur_v, other=-6.5e4)
            m_new = tl.maximum(m_v, z)
            l_v = l_v * tl.exp(m_v - m_new) + tl.exp(z - m_new)
            m_v = m_new
        m_c = tl.max(m_v, axis=0)
        l_c = tl.sum(l_v * tl.exp(m_v - m_c), axis=0)

        in_chunk = (tgt >= v_start) & (tgt < v_start + cur_v)
        safe_v = tl.where(in_chunk, tgt - v_start, 0)
        zp = tl.load(z_ptr + row_base + safe_v, mask=in_chunk, other=0.0)

        if IS_FIRST_CHUNK:
            m_tot = m_c
            l_tot = l_c
            picked = zp
        else:
            prev_m = tl.load(row_m_ptr + row)
            prev_l = tl.load(row_l_ptr + row)
            prev_p = tl.load(row_picked_ptr + row)
            m_tot = tl.maximum(prev_m, m_c)
            l_tot = prev_l * tl.exp(prev_m - m_tot) + l_c * tl.exp(m_c - m_tot)
            picked = prev_p + zp

        if IS_LAST_CHUNK:
            lse = m_tot + tl.log(tl.maximum(l_tot, 1.0e-30))
            tl.store(row_loss_ptr + row, lse - picked)
            tl.store(row_valid_ptr + row, 1.0)
        else:
            tl.store(row_m_ptr + row, m_tot)
            tl.store(row_l_ptr + row, l_tot)
            tl.store(row_picked_ptr + row, picked)
    else:
        if IS_LAST_CHUNK:
            tl.store(row_loss_ptr + row, 0.0)
            tl.store(row_valid_ptr + row, 0.0)


@m1triton.jit
def _chunked_jsd_logits_row_kernel(
    zq_ptr,
    zp_ptr,
    labels_ptr,
    row_loss_ptr,
    row_valid_ptr,
    row_offset,
    V,
    beta,
    one_minus_beta,
    ignore_index,
    stride_z,
    BLOCK_V: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    g_row = row_offset + row
    lbl = tl.load(labels_ptr + g_row)
    is_valid = lbl != ignore_index

    if is_valid:
        base = row * stride_z
        mq_v = tl.full((BLOCK_V,), -3.0e4, dtype=tl.float32)
        lq_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        mp_v = tl.full((BLOCK_V,), -3.0e4, dtype=tl.float32)
        lp_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            zq = tl.load(zq_ptr + base + offs, mask=mask, other=-6.5e4)
            zp = tl.load(zp_ptr + base + offs, mask=mask, other=-6.5e4)
            nq = tl.maximum(mq_v, zq)
            lq_v = lq_v * tl.exp(mq_v - nq) + tl.exp(zq - nq)
            mq_v = nq
            np = tl.maximum(mp_v, zp)
            lp_v = lp_v * tl.exp(mp_v - np) + tl.exp(zp - np)
            mp_v = np

        mq = tl.max(mq_v, axis=0)
        lq = tl.sum(lq_v * tl.exp(mq_v - mq), axis=0)
        mp = tl.max(mp_v, axis=0)
        lp = tl.sum(lp_v * tl.exp(mp_v - mp), axis=0)
        lse_q = mq + tl.log(tl.maximum(lq, 1.0e-30))
        lse_p = mp + tl.log(tl.maximum(lp, 1.0e-30))

        acc_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            zq = tl.load(zq_ptr + base + offs, mask=mask, other=-6.5e4)
            zp = tl.load(zp_ptr + base + offs, mask=mask, other=-6.5e4)
            log_q = zq - lse_q
            log_p = zp - lse_p
            p = tl.exp(log_p)
            q = tl.exp(log_q)
            log_m = tl.log(tl.maximum(beta * p + one_minus_beta * q, 1.0e-37))
            tp = tl.where(p > 0.0, p * (log_p - log_m), 0.0)
            tq = tl.where(q > 0.0, q * (log_q - log_m), 0.0)
            acc_v += beta * tp + one_minus_beta * tq
        tl.store(row_loss_ptr + g_row, tl.sum(acc_v, axis=0))
        tl.store(row_valid_ptr + g_row, 1.0)
    else:
        tl.store(row_loss_ptr + g_row, 0.0)
        tl.store(row_valid_ptr + g_row, 0.0)


@m1triton.jit
def _chunked_kl_row_kernel(
    zs_ptr,
    zt_ptr,
    labels_ptr,
    row_ms_ptr,
    row_ls_ptr,
    row_mt_ptr,
    row_lt_ptr,
    row_wt_ptr,
    row_loss_ptr,
    row_valid_ptr,
    cur_v,
    inv_temp,
    temp_sq,
    ignore_index,
    stride_z,
    IS_FIRST_CHUNK: tl.constexpr,
    IS_LAST_CHUNK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    lbl = tl.load(labels_ptr + row)
    is_valid = lbl != ignore_index

    if is_valid:
        base = row * stride_z
        ms_v = tl.full((BLOCK_V,), -3.0e4, dtype=tl.float32)
        ls_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        mt_v = tl.full((BLOCK_V,), -3.0e4, dtype=tl.float32)
        lt_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        wt_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for v0 in range(0, cur_v, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < cur_v
            b_v = tl.load(zs_ptr + base + offs, mask=mask, other=-6.5e4) * inv_temp
            a_v = tl.load(zt_ptr + base + offs, mask=mask, other=-6.5e4) * inv_temp
            ns = tl.maximum(ms_v, b_v)
            ls_v = ls_v * tl.exp(ms_v - ns) + tl.exp(b_v - ns)
            ms_v = ns
            nt = tl.maximum(mt_v, a_v)
            at = tl.exp(mt_v - nt)
            et = tl.exp(a_v - nt)
            lt_v = lt_v * at + et
            wt_v = wt_v * at + et * (a_v - b_v)
            mt_v = nt

        ms_c = tl.max(ms_v, axis=0)
        ls_c = tl.sum(ls_v * tl.exp(ms_v - ms_c), axis=0)
        mt_c = tl.max(mt_v, axis=0)
        scale_t = tl.exp(mt_v - mt_c)
        lt_c = tl.sum(lt_v * scale_t, axis=0)
        wt_c = tl.sum(wt_v * scale_t, axis=0)

        if IS_FIRST_CHUNK:
            ms_tot = ms_c
            ls_tot = ls_c
            mt_tot = mt_c
            lt_tot = lt_c
            wt_tot = wt_c
        else:
            pms = tl.load(row_ms_ptr + row)
            pls = tl.load(row_ls_ptr + row)
            pmt = tl.load(row_mt_ptr + row)
            plt = tl.load(row_lt_ptr + row)
            pwt = tl.load(row_wt_ptr + row)
            ms_tot = tl.maximum(pms, ms_c)
            ls_tot = pls * tl.exp(pms - ms_tot) + ls_c * tl.exp(ms_c - ms_tot)
            mt_tot = tl.maximum(pmt, mt_c)
            sp = tl.exp(pmt - mt_tot)
            sc = tl.exp(mt_c - mt_tot)
            lt_tot = plt * sp + lt_c * sc
            wt_tot = pwt * sp + wt_c * sc

        if IS_LAST_CHUNK:
            lse_s = ms_tot + tl.log(tl.maximum(ls_tot, 1.0e-30))
            lse_t = mt_tot + tl.log(tl.maximum(lt_tot, 1.0e-30))
            kl = (wt_tot / tl.maximum(lt_tot, 1.0e-30) - (lse_t - lse_s)) * temp_sq
            tl.store(row_loss_ptr + row, kl)
            tl.store(row_valid_ptr + row, 1.0)
        else:
            tl.store(row_ms_ptr + row, ms_tot)
            tl.store(row_ls_ptr + row, ls_tot)
            tl.store(row_mt_ptr + row, mt_tot)
            tl.store(row_lt_ptr + row, lt_tot)
            tl.store(row_wt_ptr + row, wt_tot)
    else:
        if IS_LAST_CHUNK:
            tl.store(row_loss_ptr + row, 0.0)
            tl.store(row_valid_ptr + row, 0.0)


@m1triton.jit
def _ce_zloss_smooth_row_kernel(
    logits_ptr,
    target_ptr,
    row_loss_ptr,
    row_valid_ptr,
    V,
    inv_v,
    ignore_index,
    label_smoothing,
    lse_square_scale,
    softcap,
    inv_softcap,
    stride_l,
    HAS_SOFTCAP: tl.constexpr,
    IS_V_ALIGNED: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    tgt = tl.load(target_ptr + row)
    is_valid = tgt != ignore_index

    if is_valid:
        row_base = row * stride_l
        if IS_V_ALIGNED:
            m_v = tl.full((BLOCK_V,), -3.0e4, dtype=tl.float32)
            l_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            sum_z_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                z = tl.load(logits_ptr + row_base + offs, mask=offs < V, other=0.0).to(tl.float32)
                if HAS_SOFTCAP:
                    z = softcap * tl.tanh(z * inv_softcap)
                sum_z_v += z
                m_new = tl.maximum(m_v, z)
                l_v = l_v * tl.exp(m_v - m_new) + tl.exp(z - m_new)
                m_v = m_new
            m_i = tl.max(m_v, axis=0)
            l_i = tl.sum(l_v * tl.exp(m_v - m_i), axis=0)
            sum_z = tl.sum(sum_z_v, axis=0)
        else:
            m_i = -1.0e30
            l_i = 0.0
            sum_z = 0.0
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                mask = offs < V
                z = tl.load(logits_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_SOFTCAP:
                    z = softcap * tl.tanh(z * inv_softcap)
                sum_z += tl.sum(tl.where(mask, z, 0.0), axis=0)
                z_masked = tl.where(mask, z, -1.0e30)
                m_new = tl.maximum(m_i, tl.max(z_masked, axis=0))
                l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.where(mask, tl.exp(z_masked - m_new), 0.0), axis=0)
                m_i = m_new

        lse = m_i + tl.log(l_i)
        picked = tl.load(logits_ptr + row_base + tgt).to(tl.float32)
        if HAS_SOFTCAP:
            picked = softcap * tl.tanh(picked * inv_softcap)
        nll = lse - picked
        smooth = lse - sum_z * inv_v
        tok_loss = (1.0 - label_smoothing) * nll + label_smoothing * smooth + lse_square_scale * (lse * lse)
        tl.store(row_loss_ptr + row, tok_loss)
        tl.store(row_valid_ptr + row, 1.0)
    else:
        tl.store(row_loss_ptr + row, 0.0)
        tl.store(row_valid_ptr + row, 0.0)


@m1triton.jit
def _jsd_logprob_row_kernel(
    log_q_ptr,
    log_p_ptr,
    labels_ptr,
    row_loss_ptr,
    row_valid_ptr,
    V,
    beta,
    one_minus_beta,
    ignore_index,
    stride_lq,
    stride_lp,
    BLOCK_V: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    lbl = tl.load(labels_ptr + row)
    is_valid = lbl != ignore_index

    if is_valid:
        base_q = row * stride_lq
        base_p = row * stride_lp
        acc_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            lq = tl.load(log_q_ptr + base_q + offs, mask=mask, other=0.0).to(tl.float32)
            lp = tl.load(log_p_ptr + base_p + offs, mask=mask, other=0.0).to(tl.float32)
            p = tl.exp(lp)
            q = tl.exp(lq)
            log_m = tl.log(tl.maximum(beta * p + one_minus_beta * q, 1.0e-37))
            tp = tl.where(p > 0.0, p * (lp - log_m), 0.0)
            tq = tl.where(q > 0.0, q * (lq - log_m), 0.0)
            acc_v += beta * tp + one_minus_beta * tq
        tl.store(row_loss_ptr + row, tl.sum(acc_v, axis=0))
        tl.store(row_valid_ptr + row, 1.0)
    else:
        tl.store(row_loss_ptr + row, 0.0)
        tl.store(row_valid_ptr + row, 0.0)


@m1triton.jit
def _kl_div_logprob_row_kernel(
    log_q_ptr,
    log_p_ptr,
    labels_ptr,
    row_loss_ptr,
    row_valid_ptr,
    V,
    ignore_index,
    stride_lq,
    stride_lp,
    BLOCK_V: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    lbl = tl.load(labels_ptr + row)
    is_valid = lbl != ignore_index

    if is_valid:
        base_q = row * stride_lq
        base_p = row * stride_lp
        acc_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            lq = tl.load(log_q_ptr + base_q + offs, mask=mask, other=0.0).to(tl.float32)
            lp = tl.load(log_p_ptr + base_p + offs, mask=mask, other=0.0).to(tl.float32)
            p = tl.exp(lp)
            acc_v += tl.where(p > 0.0, p * (lp - lq), 0.0)
        tl.store(row_loss_ptr + row, tl.sum(acc_v, axis=0))
        tl.store(row_valid_ptr + row, 1.0)
    else:
        tl.store(row_loss_ptr + row, 0.0)
        tl.store(row_valid_ptr + row, 0.0)


@m1triton.jit
def _tvd_prob_multi_row_kernel(
    p_ptr,
    q_ptr,
    labels_ptr,
    part_loss_ptr,
    part_valid_ptr,
    BT,
    V,
    ignore_index,
    stride_p,
    stride_q,
    ROWS_PER_TG: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    tlx.vec_width(4)
    pid = tl.program_id(0)
    r_start = pid * ROWS_PER_TG
    r_end = tl.minimum(BT, r_start + ROWS_PER_TG)
    tot_loss = 0.0
    tot_valid = 0.0
    for r in range(r_start, r_end):
        lbl = tl.load(labels_ptr + r)
        if lbl != ignore_index:
            base_p = r * stride_p
            base_q = r * stride_q
            acc_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                mask = offs < V
                pv = tl.load(p_ptr + base_p + offs, mask=mask, other=0.0).to(tl.float32)
                qv = tl.load(q_ptr + base_q + offs, mask=mask, other=0.0).to(tl.float32)
                acc_v += tl.abs(pv - qv)
            tot_loss += tl.sum(acc_v, axis=0)
            tot_valid += 1.0
    tl.store(part_loss_ptr + pid, 0.5 * tot_loss)
    tl.store(part_valid_ptr + pid, tot_valid)


def _reduce_masked_mean(row_loss: torch.Tensor, row_valid: torch.Tensor) -> torch.Tensor:
    n = row_loss.numel()
    block = min(1024, max(128, _next_pow2(n)))
    warps = 1 if block <= 256 else 4
    out_buf = torch.empty((1,), device=row_loss.device, dtype=torch.float32)
    _masked_loss_mean_reduce_kernel[(1,)](
        row_loss,
        row_valid,
        out_buf,
        n,
        BLOCK=block,
        num_warps=warps,
        fast_math=True,
    )
    return out_buf.reshape(())


def _launch_linear_nt(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    m: int,
    n: int,
    k: int,
) -> None:
    a_c = a if (a.stride(1) == 1 and a.storage_offset() % 4 == 0 and a.stride(0) % 4 == 0) else a.contiguous()
    b_c = b if (b.stride(1) == 1 and b.storage_offset() % 4 == 0 and b.stride(0) % 4 == 0) else b.contiguous()
    bm, bn, bk, num_sg = 64, 64, 16, 4
    grid = (m1triton.cdiv(m, bm), m1triton.cdiv(n, bn))
    _tiled_linear_nt_kernel[grid](
        a_c,
        b_c,
        c,
        m,
        n,
        k,
        a_c.stride(0),
        b_c.stride(0),
        c.stride(0),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        NUM_SG=num_sg,
        num_warps=num_sg,
        fast_math=True,
    )


def op_15_fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    bt, h = hidden.shape
    v = weight.shape[0]
    dev = hidden.device
    chunk_v = min(8192, max(128, (v // 2) & ~63)) if v > 256 else max(1, v // 2)
    num_chunks = m1triton.cdiv(v, chunk_v)

    z_buf = torch.empty((bt, chunk_v), device=dev, dtype=torch.float32)
    row_m = torch.empty((bt,), device=dev, dtype=torch.float32)
    row_l = torch.empty((bt,), device=dev, dtype=torch.float32)
    row_picked = torch.empty((bt,), device=dev, dtype=torch.float32)
    row_loss = torch.empty((bt,), device=dev, dtype=torch.float32)
    row_valid = torch.empty((bt,), device=dev, dtype=torch.float32)

    ig = int(ignore_index)
    for c_idx in range(num_chunks):
        v0 = c_idx * chunk_v
        cur_v = min(chunk_v, v - v0)
        w_sub = weight[v0 : v0 + cur_v]
        _launch_linear_nt(hidden, w_sub, z_buf, bt, cur_v, h)
        _chunked_ce_row_kernel[(bt,)](
            z_buf,
            target,
            row_m,
            row_l,
            row_picked,
            row_loss,
            row_valid,
            v0,
            cur_v,
            ig,
            z_buf.stride(0),
            IS_FIRST_CHUNK=(c_idx == 0),
            IS_LAST_CHUNK=(c_idx == num_chunks - 1),
            BLOCK_V=1024,
            num_warps=8,
            fast_math=True,
        )
    return _reduce_masked_mean(row_loss, row_valid)


def op_16_fused_linear_jsd(
    student_hidden: torch.Tensor,
    student_weight: torch.Tensor,
    teacher_hidden: torch.Tensor,
    teacher_weight: torch.Tensor,
    shift_labels: torch.Tensor,
    beta: float,
    ignore_index: int,
) -> torch.Tensor:
    bt, h = student_hidden.shape
    v = student_weight.shape[0]
    dev = student_hidden.device
    chunk_t = min(max(1, bt // 2), 128) if bt > 1 else 1

    zq_buf = torch.empty((chunk_t, v), device=dev, dtype=torch.float32)
    zp_buf = torch.empty((chunk_t, v), device=dev, dtype=torch.float32)
    row_loss = torch.empty((bt,), device=dev, dtype=torch.float32)
    row_valid = torch.empty((bt,), device=dev, dtype=torch.float32)

    b_f = float(beta)
    omb_f = 1.0 - b_f
    ig = int(ignore_index)

    for s in range(0, bt, chunk_t):
        cur_m = min(chunk_t, bt - s)
        _launch_linear_nt(student_hidden[s : s + cur_m], student_weight, zq_buf, cur_m, v, h)
        _launch_linear_nt(teacher_hidden[s : s + cur_m], teacher_weight, zp_buf, cur_m, v, h)
        _chunked_jsd_logits_row_kernel[(cur_m,)](
            zq_buf,
            zp_buf,
            shift_labels,
            row_loss,
            row_valid,
            s,
            v,
            b_f,
            omb_f,
            ig,
            zq_buf.stride(0),
            BLOCK_V=1024,
            num_warps=8,
            fast_math=True,
        )
    return _reduce_masked_mean(row_loss, row_valid)


def op_17_fused_linear_kl_div(
    student_hidden: torch.Tensor,
    student_weight: torch.Tensor,
    teacher_hidden: torch.Tensor,
    teacher_weight: torch.Tensor,
    shift_labels: torch.Tensor,
    temperature: float,
    ignore_index: int,
) -> torch.Tensor:
    bt, h = student_hidden.shape
    v = student_weight.shape[0]
    dev = student_hidden.device
    inv_temp = 1.0 / float(temperature)
    temp_sq = float(temperature) * float(temperature)
    chunk_v = min(4096, max(128, (v // 2) & ~63)) if v > 256 else max(1, v // 2)
    num_chunks = m1triton.cdiv(v, chunk_v)

    zs_buf = torch.empty((bt, chunk_v), device=dev, dtype=torch.float32)
    zt_buf = torch.empty((bt, chunk_v), device=dev, dtype=torch.float32)
    row_ms = torch.empty((bt,), device=dev, dtype=torch.float32)
    row_ls = torch.empty((bt,), device=dev, dtype=torch.float32)
    row_mt = torch.empty((bt,), device=dev, dtype=torch.float32)
    row_lt = torch.empty((bt,), device=dev, dtype=torch.float32)
    row_wt = torch.empty((bt,), device=dev, dtype=torch.float32)
    row_loss = torch.empty((bt,), device=dev, dtype=torch.float32)
    row_valid = torch.empty((bt,), device=dev, dtype=torch.float32)

    ig = int(ignore_index)
    for c_idx in range(num_chunks):
        v0 = c_idx * chunk_v
        cur_v = min(chunk_v, v - v0)
        sw_sub = student_weight[v0 : v0 + cur_v]
        tw_sub = teacher_weight[v0 : v0 + cur_v]
        _launch_linear_nt(student_hidden, sw_sub, zs_buf, bt, cur_v, h)
        _launch_linear_nt(teacher_hidden, tw_sub, zt_buf, bt, cur_v, h)
        _chunked_kl_row_kernel[(bt,)](
            zs_buf,
            zt_buf,
            shift_labels,
            row_ms,
            row_ls,
            row_mt,
            row_lt,
            row_wt,
            row_loss,
            row_valid,
            cur_v,
            inv_temp,
            temp_sq,
            ig,
            zs_buf.stride(0),
            IS_FIRST_CHUNK=(c_idx == 0),
            IS_LAST_CHUNK=(c_idx == num_chunks - 1),
            BLOCK_V=1024,
            num_warps=8,
            fast_math=True,
        )
    return _reduce_masked_mean(row_loss, row_valid)


def op_24_cross_entropy_zloss_smooth(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
    label_smoothing: float,
    lse_square_scale: float,
    softcap: float,
) -> torch.Tensor:
    bt, v = logits.shape
    row_loss = torch.empty((bt,), device=logits.device, dtype=torch.float32)
    row_valid = torch.empty((bt,), device=logits.device, dtype=torch.float32)
    sc = float(softcap)
    inv_sc = (1.0 / sc) if sc > 0.0 else 1.0
    block_v = 1024
    _ce_zloss_smooth_row_kernel[(bt,)](
        logits,
        target,
        row_loss,
        row_valid,
        v,
        1.0 / float(v),
        int(ignore_index),
        float(label_smoothing),
        float(lse_square_scale),
        sc,
        inv_sc,
        logits.stride(0),
        HAS_SOFTCAP=sc > 0.0,
        IS_V_ALIGNED=(v % block_v == 0),
        BLOCK_V=block_v,
        num_warps=8,
        fast_math=True,
    )
    return _reduce_masked_mean(row_loss, row_valid)


def op_25_jsd_loss(
    log_q: torch.Tensor,
    log_p: torch.Tensor,
    shift_labels: torch.Tensor,
    beta: float,
    ignore_index: int,
) -> torch.Tensor:
    bt, v = log_q.shape
    row_loss = torch.empty((bt,), device=log_q.device, dtype=torch.float32)
    row_valid = torch.empty((bt,), device=log_q.device, dtype=torch.float32)
    b_f = float(beta)
    omb_f = 1.0 - b_f
    _jsd_logprob_row_kernel[(bt,)](
        log_q,
        log_p,
        shift_labels,
        row_loss,
        row_valid,
        v,
        b_f,
        omb_f,
        int(ignore_index),
        log_q.stride(0),
        log_p.stride(0),
        BLOCK_V=1024,
        num_warps=8,
        fast_math=True,
    )
    return _reduce_masked_mean(row_loss, row_valid)


def op_26_kl_div_loss(
    log_q: torch.Tensor,
    log_p: torch.Tensor,
    shift_labels: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    bt, v = log_q.shape
    row_loss = torch.empty((bt,), device=log_q.device, dtype=torch.float32)
    row_valid = torch.empty((bt,), device=log_q.device, dtype=torch.float32)
    _kl_div_logprob_row_kernel[(bt,)](
        log_q,
        log_p,
        shift_labels,
        row_loss,
        row_valid,
        v,
        int(ignore_index),
        log_q.stride(0),
        log_p.stride(0),
        BLOCK_V=1024,
        num_warps=8,
        fast_math=True,
    )
    return _reduce_masked_mean(row_loss, row_valid)


def op_27_tvd_loss(
    p: torch.Tensor,
    q: torch.Tensor,
    shift_labels: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    bt, v = p.shape
    rows_per_tg = 8 if bt >= 64 else 1
    num_groups = m1triton.cdiv(bt, rows_per_tg)
    part_loss = torch.empty((num_groups,), device=p.device, dtype=torch.float32)
    part_valid = torch.empty((num_groups,), device=p.device, dtype=torch.float32)
    _tvd_prob_multi_row_kernel[(num_groups,)](
        p,
        q,
        shift_labels,
        part_loss,
        part_valid,
        bt,
        v,
        int(ignore_index),
        p.stride(0),
        q.stride(0),
        ROWS_PER_TG=rows_per_tg,
        BLOCK_V=1024,
        num_warps=4,
        fast_math=True,
    )
    return _reduce_masked_mean(part_loss, part_valid)
