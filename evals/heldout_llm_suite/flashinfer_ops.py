"""14 FlashInfer-Bench inference operator specifications aligned with flashinfer-ai/flashinfer-trace."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .schema import OpSpec, acc_dtype, cpu_rng, l2_norm_randn, randn_tensor, sample_indptr


def _causal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    causal: bool,
) -> torch.Tensor:
    # q: [Lq, Hq, Dqk], k: [Lkv, Hkv, Dqk], v: [Lkv, Hkv, Dvo]
    adt = acc_dtype(q.dtype)
    qf = q.to(adt).transpose(0, 1)  # [Hq, Lq, Dqk]
    kf = k.to(adt).transpose(0, 1)  # [Hkv, Lkv, Dqk]
    vf = v.to(adt).transpose(0, 1)  # [Hkv, Lkv, Dvo]
    if qf.shape[0] != kf.shape[0]:
        rep = qf.shape[0] // kf.shape[0]
        kf = kf.repeat_interleave(rep, dim=0)
        vf = vf.repeat_interleave(rep, dim=0)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * float(sm_scale)
    if causal:
        lq, lkv = qf.shape[1], kf.shape[1]
        offset = lkv - lq
        qi = torch.arange(lq, device=q.device)[:, None]
        ki = torch.arange(lkv, device=q.device)[None, :]
        scores = scores.masked_fill(ki > (qi + offset), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vf).transpose(0, 1)
    return out.to(q.dtype).contiguous()


# 01: MLA ragged causal prefill (QK=192, VO=128)
def make_01_mla_ragged_prefill_causal(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    qo_lens, qo_indptr = sample_indptr(g, 4, (53, 64, 96, 128, 160), device)
    prefix_choices = (0, 32, 48, 64)
    p_idx = torch.randint(0, len(prefix_choices), (4,), generator=g).tolist()
    kv_lens = [ql + prefix_choices[i] for ql, i in zip(qo_lens, p_idx)]
    kv_indptr_list = [0]
    for ln in kv_lens:
        kv_indptr_list.append(kv_indptr_list[-1] + ln)
    kv_indptr = torch.tensor(kv_indptr_list, dtype=torch.int32, device=device)
    total_q, total_kv = sum(qo_lens), sum(kv_lens)
    q = randn_tensor((total_q, 16, 192), g, device, dtype, scale=0.2)
    k = randn_tensor((total_kv, 16, 192), g, device, dtype, scale=0.2)
    v = randn_tensor((total_kv, 16, 128), g, device, dtype, scale=0.2)
    return (q, k, v, qo_indptr, kv_indptr, 1.0 / math.sqrt(192.0))


def ref_01_mla_ragged_prefill_causal(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    qo_bounds = qo_indptr.to("cpu", dtype=torch.int64).tolist()
    kv_bounds = kv_indptr.to("cpu", dtype=torch.int64).tolist()
    outs = []
    for b in range(len(qo_bounds) - 1):
        qb = q[qo_bounds[b] : qo_bounds[b + 1]]
        kb = k[kv_bounds[b] : kv_bounds[b + 1]]
        vb = v[kv_bounds[b] : kv_bounds[b + 1]]
        outs.append(_causal_attn(qb, kb, vb, sm_scale, causal=True))
    return torch.cat(outs, dim=0)


# 02: Absorbed MLA paged decode (ckv=512, kpe=64, ps=1)
def make_02_mla_paged_decode_ps1(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bsz, hq, num_pages = 8, 16, 2048
    _, kv_indptr = sample_indptr(g, bsz, (97, 128, 160, 192, 224), device)
    total_pages = int(kv_indptr[-1].item())
    kv_indices = torch.randperm(num_pages, generator=g, dtype=torch.int32)[:total_pages].to(device)
    q_nope = randn_tensor((bsz, hq, 512), g, device, dtype, scale=0.2)
    q_pe = randn_tensor((bsz, hq, 64), g, device, dtype, scale=0.2)
    ckv_cache = randn_tensor((num_pages, 1, 512), g, device, dtype, scale=0.2)
    kpe_cache = randn_tensor((num_pages, 1, 64), g, device, dtype, scale=0.2)
    return (q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, 1.0 / math.sqrt(192.0))


def ref_02_mla_paged_decode_ps1(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    adt = acc_dtype(q_nope.dtype)
    bounds = kv_indptr.to("cpu", dtype=torch.int64).tolist()
    idx_long = kv_indices.to(torch.int64)
    outs = []
    for b in range(len(bounds) - 1):
        pages = idx_long[bounds[b] : bounds[b + 1]]
        c_b = ckv_cache[pages, 0, :].to(adt)  # [Lb, 512]
        kp_b = kpe_cache[pages, 0, :].to(adt)  # [Lb, 64]
        qn_b = q_nope[b].to(adt)  # [Hq, 512]
        qp_b = q_pe[b].to(adt)  # [Hq, 64]
        scores = (torch.matmul(qn_b, c_b.t()) + torch.matmul(qp_b, kp_b.t())) * float(sm_scale)
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(probs, c_b))
    return torch.stack(outs, dim=0).to(q_nope.dtype).contiguous()


# 03: Absorbed MLA paged decode (ckv=512, kpe=64, ps=64)
def make_03_mla_paged_decode_ps64(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bsz, hq, ps, num_pages = 8, 16, 64, 64
    _, kv_indptr = sample_indptr(g, bsz, (2, 3, 4, 5, 6), device)
    total_pages = int(kv_indptr[-1].item())
    kv_indices = torch.randperm(num_pages, generator=g, dtype=torch.int32)[:total_pages].to(device)
    kv_last_page_len = torch.randint(1, ps + 1, (bsz,), generator=g, dtype=torch.int32).to(device)
    q_nope = randn_tensor((bsz, hq, 512), g, device, dtype, scale=0.2)
    q_pe = randn_tensor((bsz, hq, 64), g, device, dtype, scale=0.2)
    ckv_cache = randn_tensor((num_pages, ps, 512), g, device, dtype, scale=0.2)
    kpe_cache = randn_tensor((num_pages, ps, 64), g, device, dtype, scale=0.2)
    return (q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, kv_last_page_len, 1.0 / math.sqrt(192.0))


def ref_03_mla_paged_decode_ps64(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    adt = acc_dtype(q_nope.dtype)
    ps = ckv_cache.shape[1]
    bounds = kv_indptr.to("cpu", dtype=torch.int64).tolist()
    last_lens = kv_last_page_len.to("cpu", dtype=torch.int64).tolist()
    idx_long = kv_indices.to(torch.int64)
    outs = []
    for b in range(len(bounds) - 1):
        pages = idx_long[bounds[b] : bounds[b + 1]]
        valid_len = (len(pages) - 1) * ps + last_lens[b]
        c_b = ckv_cache[pages].reshape(-1, 512)[:valid_len].to(adt)
        kp_b = kpe_cache[pages].reshape(-1, 64)[:valid_len].to(adt)
        scores = (torch.matmul(q_nope[b].to(adt), c_b.t()) + torch.matmul(q_pe[b].to(adt), kp_b.t())) * float(sm_scale)
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(probs, c_b))
    return torch.stack(outs, dim=0).to(q_nope.dtype).contiguous()


# 04: Absorbed MLA paged causal prefill (ckv=512, kpe=64, ps=16)
def make_04_mla_paged_prefill_causal(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bsz, hq, ps, num_pages = 4, 16, 16, 96
    qo_lens, qo_indptr = sample_indptr(g, bsz, (37, 48, 64, 80, 96), device)
    pref_idx = torch.randint(0, 4, (bsz,), generator=g).tolist()
    pref_choices = (0, 16, 29, 48)
    kv_lens = [ql + pref_choices[i] for ql, i in zip(qo_lens, pref_idx)]
    page_counts = [(kl + ps - 1) // ps for kl in kv_lens]
    last_lens = [(kl - 1) % ps + 1 for kl in kv_lens]
    kv_indptr_list = [0]
    for pc in page_counts:
        kv_indptr_list.append(kv_indptr_list[-1] + pc)
    total_pages = kv_indptr_list[-1]
    kv_indptr = torch.tensor(kv_indptr_list, dtype=torch.int32, device=device)
    kv_indices = torch.randperm(num_pages, generator=g, dtype=torch.int32)[:total_pages].to(device)
    kv_last_page_len = torch.tensor(last_lens, dtype=torch.int32, device=device)
    total_q = sum(qo_lens)
    q_nope = randn_tensor((total_q, hq, 512), g, device, dtype, scale=0.2)
    q_pe = randn_tensor((total_q, hq, 64), g, device, dtype, scale=0.2)
    ckv_cache = randn_tensor((num_pages, ps, 512), g, device, dtype, scale=0.2)
    kpe_cache = randn_tensor((num_pages, ps, 64), g, device, dtype, scale=0.2)
    return (
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        1.0 / math.sqrt(192.0),
    )


def ref_04_mla_paged_prefill_causal(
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
    adt = acc_dtype(q_nope.dtype)
    ps = ckv_cache.shape[1]
    qo_bounds = qo_indptr.to("cpu", dtype=torch.int64).tolist()
    kv_bounds = kv_indptr.to("cpu", dtype=torch.int64).tolist()
    last_lens = kv_last_page_len.to("cpu", dtype=torch.int64).tolist()
    idx_long = kv_indices.to(torch.int64)
    outs = []
    for b in range(len(qo_bounds) - 1):
        qn_b = q_nope[qo_bounds[b] : qo_bounds[b + 1]].to(adt).transpose(0, 1)  # [Hq, Lq, 512]
        qp_b = q_pe[qo_bounds[b] : qo_bounds[b + 1]].to(adt).transpose(0, 1)  # [Hq, Lq, 64]
        pages = idx_long[kv_bounds[b] : kv_bounds[b + 1]]
        lkv = (len(pages) - 1) * ps + last_lens[b]
        c_b = ckv_cache[pages].reshape(-1, 512)[:lkv].to(adt)  # [Lkv, 512]
        kp_b = kpe_cache[pages].reshape(-1, 64)[:lkv].to(adt)  # [Lkv, 64]
        lq = qn_b.shape[1]
        scores = (torch.matmul(qn_b, c_b.t()) + torch.matmul(qp_b, kp_b.t())) * float(sm_scale)
        qi = torch.arange(lq, device=q_nope.device)[:, None]
        ki = torch.arange(lkv, device=q_nope.device)[None, :]
        scores = scores.masked_fill(ki > (qi + (lkv - lq)), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(probs, c_b).transpose(0, 1))
    return torch.cat(outs, dim=0).to(q_nope.dtype).contiguous()


def _gdn_step_sequence(
    q_seq: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    a_seq: torch.Tensor,
    dt_bias: torch.Tensor,
    b_seq: torch.Tensor,
    scale: float,
    adt: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q_seq, k_seq: [T, Hqk, D], v_seq: [T, Hv, D], state: [Hv, Dv, Dk] (k_last)
    hv = v_seq.shape[1]
    hqk = q_seq.shape[1]
    rep = hv // hqk
    qf = q_seq.to(adt).repeat_interleave(rep, dim=1)  # [T, Hv, D]
    kf = k_seq.to(adt).repeat_interleave(rep, dim=1)  # [T, Hv, D]
    vf = v_seq.to(adt)
    st = state.to(adt).clone()  # [Hv, Dv, Dk]
    a_exp = torch.exp(a_log.to(adt))  # [Hv]
    dtb = dt_bias.to(adt)
    alpha_all = torch.exp(-a_exp[None, :] * F.softplus(a_seq.to(adt) + dtb[None, :]))  # [T, Hv]
    beta_all = torch.sigmoid(b_seq.to(adt))  # [T, Hv]
    outs = []
    for t in range(qf.shape[0]):
        st = st * alpha_all[t, :, None, None]
        kt = kf[t]  # [Hv, Dk]
        vt = vf[t]  # [Hv, Dv]
        v_pred = torch.einsum("hvk,hk->hv", st, kt)
        delta = beta_all[t, :, None] * (vt - v_pred)
        st = st + delta[:, :, None] * kt[:, None, :]
        ot = torch.einsum("hvk,hk->hv", st, qf[t]) * float(scale)
        outs.append(ot)
    return torch.stack(outs, dim=0), st


# 05: Gated DeltaNet ragged prefill (k_last state [B, Hv, Dv, Dk])
def make_05_gdn_prefill_k_last(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bsz, hqk, hv, d = 4, 4, 8, 128
    seq_lens, cu_seqlens = sample_indptr(g, bsz, (32, 45, 56, 64), device)
    total = sum(seq_lens)
    f32_state_dt = torch.float32
    q = l2_norm_randn((total, hqk, d), g, device, dtype)
    k = l2_norm_randn((total, hqk, d), g, device, dtype)
    v = randn_tensor((total, hv, d), g, device, dtype, scale=0.25)
    init_state = randn_tensor((bsz, hv, d, d), g, device, f32_state_dt, scale=0.05)
    a_log = randn_tensor((hv,), g, device, f32_state_dt, scale=0.25, bias=0.0)
    a = randn_tensor((total, hv), g, device, dtype, scale=0.5)
    dt_bias = randn_tensor((hv,), g, device, f32_state_dt, scale=0.2, bias=-1.2)
    b = randn_tensor((total, hv), g, device, dtype, scale=0.5, bias=-0.5)
    return (q, k, v, init_state, a_log, a, dt_bias, b, cu_seqlens, 1.0 / math.sqrt(float(d)))


def ref_05_gdn_prefill_k_last(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    init_state: torch.Tensor,
    a_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    adt = acc_dtype(q.dtype)
    bounds = cu_seqlens.to("cpu", dtype=torch.int64).tolist()
    outs, states = [], []
    for bi in range(len(bounds) - 1):
        s, e = bounds[bi], bounds[bi + 1]
        ob, sb = _gdn_step_sequence(q[s:e], k[s:e], v[s:e], init_state[bi], a_log, a[s:e], dt_bias, b[s:e], scale, adt)
        outs.append(ob)
        states.append(sb)
    return (
        torch.cat(outs, dim=0).to(q.dtype).contiguous(),
        torch.stack(states, dim=0).to(init_state.dtype).contiguous(),
    )


def _make_gdn_batched(
    seed: int,
    bsz: int,
    seq_len: int,
    device: torch.device | str,
    dtype: torch.dtype,
):
    g = cpu_rng(seed)
    hqk, hv, d = 4, 8, 128
    q = l2_norm_randn((bsz, seq_len, hqk, d), g, device, dtype)
    k = l2_norm_randn((bsz, seq_len, hqk, d), g, device, dtype)
    v = randn_tensor((bsz, seq_len, hv, d), g, device, dtype, scale=0.25)
    state = randn_tensor((bsz, hv, d, d), g, device, torch.float32, scale=0.05)
    a_log = randn_tensor((hv,), g, device, torch.float32, scale=0.25, bias=0.0)
    a = randn_tensor((bsz, seq_len, hv), g, device, dtype, scale=0.5)
    dt_bias = randn_tensor((hv,), g, device, torch.float32, scale=0.2, bias=-1.2)
    b = randn_tensor((bsz, seq_len, hv), g, device, dtype, scale=0.5, bias=-0.5)
    return (q, k, v, state, a_log, a, dt_bias, b, 1.0 / math.sqrt(float(d)))


def _ref_gdn_batched(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    adt = acc_dtype(q.dtype)
    bsz, seq_len, hqk, _ = q.shape
    hv = v.shape[2]
    rep = hv // hqk
    qf = q.to(adt).repeat_interleave(rep, dim=2)  # [B, T, Hv, D]
    kf = k.to(adt).repeat_interleave(rep, dim=2)
    vf = v.to(adt)
    st = state.to(adt).clone()
    a_exp = torch.exp(a_log.to(adt))[None, None, :]
    alpha_all = torch.exp(-a_exp * F.softplus(a.to(adt) + dt_bias.to(adt)[None, None, :]))
    beta_all = torch.sigmoid(b.to(adt))
    outs = []
    for t in range(seq_len):
        st = st * alpha_all[:, t, :, None, None]
        kt = kf[:, t]
        v_pred = torch.einsum("bhvk,bhk->bhv", st, kt)
        delta = beta_all[:, t, :, None] * (vf[:, t] - v_pred)
        st = st + delta[:, :, :, None] * kt[:, :, None, :]
        ot = torch.einsum("bhvk,bhk->bhv", st, qf[:, t]) * float(scale)
        outs.append(ot)
    return (
        torch.stack(outs, dim=1).to(q.dtype).contiguous(),
        st.to(state.dtype).contiguous(),
    )


# 06: Gated DeltaNet single-step decode (T=1, k_last)
def make_06_gdn_decode_k_last(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    return _make_gdn_batched(seed, bsz=16, seq_len=1, device=device, dtype=dtype)


def ref_06_gdn_decode_k_last(*inputs) -> tuple[torch.Tensor, torch.Tensor]:
    return _ref_gdn_batched(*inputs)


# 07: Gated DeltaNet multi-token speculative chunk (T=8, k_last)
def make_07_gdn_mtp_k_last(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    return _make_gdn_batched(seed, bsz=8, seq_len=8, device=device, dtype=dtype)


def ref_07_gdn_mtp_k_last(*inputs) -> tuple[torch.Tensor, torch.Tensor]:
    return _ref_gdn_batched(*inputs)


# 08: DeepSeek Sparse Attention (DSA) top-k paged sparse decode (ckv=512, kpe=64, ps=64, topk=128)
def make_08_dsa_paged_sparse_attn(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bsz, hq, ps, max_pages_per_seq, num_pages, topk = 8, 16, 64, 8, 80, 128
    page_table = torch.empty((bsz, max_pages_per_seq), dtype=torch.int32)
    topk_indices = torch.full((bsz, topk), -1, dtype=torch.int32)
    valid_counts = [128, 128, 96, 128, 84, 128, 113, 128]
    max_tok = max_pages_per_seq * ps
    for b in range(bsz):
        page_table[b] = torch.randperm(num_pages, generator=g, dtype=torch.int32)[:max_pages_per_seq]
        vc = valid_counts[(b + seed) % bsz]
        sel = torch.randperm(max_tok, generator=g, dtype=torch.int32)[:vc]
        sel_sorted, _ = torch.sort(sel)
        topk_indices[b, :vc] = sel_sorted
    q_nope = randn_tensor((bsz, hq, 512), g, device, dtype, scale=0.2)
    q_pe = randn_tensor((bsz, hq, 64), g, device, dtype, scale=0.2)
    ckv_cache = randn_tensor((num_pages, ps, 512), g, device, dtype, scale=0.2)
    kpe_cache = randn_tensor((num_pages, ps, 64), g, device, dtype, scale=0.2)
    return (
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        page_table.to(device),
        topk_indices.to(device),
        1.0 / math.sqrt(192.0),
    )


def ref_08_dsa_paged_sparse_attn(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    page_table: torch.Tensor,
    topk_indices: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    adt = acc_dtype(q_nope.dtype)
    ps = ckv_cache.shape[1]
    bsz = q_nope.shape[0]
    valid = topk_indices >= 0
    safe_tok = torch.where(valid, topk_indices, torch.zeros_like(topk_indices)).to(torch.int64)
    logical_page = safe_tok // ps
    page_off = safe_tok % ps
    batch_idx = torch.arange(bsz, device=q_nope.device, dtype=torch.int64)[:, None]
    phys_page = page_table.to(torch.int64)[batch_idx, logical_page]  # [B, topk]
    c_sel = ckv_cache[phys_page, page_off].to(adt)  # [B, topk, 512]
    kp_sel = kpe_cache[phys_page, page_off].to(adt)  # [B, topk, 64]
    scores = (
        torch.matmul(q_nope.to(adt), c_sel.transpose(-2, -1))
        + torch.matmul(q_pe.to(adt), kp_sel.transpose(-2, -1))
    ) * float(sm_scale)
    scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, c_sel)
    return out.to(q_nope.dtype).contiguous()


def _make_gqa_ragged(
    seed: int,
    hq: int,
    hkv: int,
    head_dim: int,
    device: torch.device | str,
    dtype: torch.dtype,
):
    g = cpu_rng(seed)
    qo_lens, cu_q = sample_indptr(g, 4, (64, 93, 128, 160, 192), device)
    pref_choices = (0, 32, 64)
    p_idx = torch.randint(0, len(pref_choices), (4,), generator=g).tolist()
    kv_lens = [ql + pref_choices[i] for ql, i in zip(qo_lens, p_idx)]
    cu_k_list = [0]
    for ln in kv_lens:
        cu_k_list.append(cu_k_list[-1] + ln)
    cu_k = torch.tensor(cu_k_list, dtype=torch.int32, device=device)
    q = randn_tensor((sum(qo_lens), hq, head_dim), g, device, dtype, scale=0.2)
    k = randn_tensor((sum(kv_lens), hkv, head_dim), g, device, dtype, scale=0.2)
    v = randn_tensor((sum(kv_lens), hkv, head_dim), g, device, dtype, scale=0.2)
    return (q, k, v, cu_q, cu_k, 1.0 / math.sqrt(float(head_dim)))


def _ref_gqa_ragged(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    qb = cu_seqlens_q.to("cpu", dtype=torch.int64).tolist()
    kb = cu_seqlens_k.to("cpu", dtype=torch.int64).tolist()
    outs = []
    for b in range(len(qb) - 1):
        outs.append(_causal_attn(q[qb[b] : qb[b + 1]], k[kb[b] : kb[b + 1]], v[kb[b] : kb[b + 1]], sm_scale, True))
    return torch.cat(outs, dim=0)


# 09: GQA ragged causal prefill (Hq=16, Hkv=2, D=128)
def make_09_gqa_ragged_prefill_d128(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    return _make_gqa_ragged(seed, hq=16, hkv=2, head_dim=128, device=device, dtype=dtype)


def ref_09_gqa_ragged_prefill_d128(*inputs) -> torch.Tensor:
    return _ref_gqa_ragged(*inputs)


# 10: GQA ragged causal prefill (Hq=32, Hkv=8, D=64)
def make_10_gqa_ragged_prefill_d64(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    return _make_gqa_ragged(seed, hq=32, hkv=8, head_dim=64, device=device, dtype=dtype)


def ref_10_gqa_ragged_prefill_d64(*inputs) -> torch.Tensor:
    return _ref_gqa_ragged(*inputs)


# 11: GQA paged decode (Hq=32, Hkv=8, D=128, ps=16)
def make_11_gqa_paged_decode_ps16(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bsz, hq, hkv, d, ps, num_pages = 16, 32, 8, 128, 16, 256
    _, kv_indptr = sample_indptr(g, bsz, (4, 6, 8, 11, 14), device)
    total_pages = int(kv_indptr[-1].item())
    kv_indices = torch.randperm(num_pages, generator=g, dtype=torch.int32)[:total_pages].to(device)
    kv_last_page_len = torch.randint(1, ps + 1, (bsz,), generator=g, dtype=torch.int32).to(device)
    q = randn_tensor((bsz, hq, d), g, device, dtype, scale=0.2)
    k_cache = randn_tensor((num_pages, ps, hkv, d), g, device, dtype, scale=0.2)
    v_cache = randn_tensor((num_pages, ps, hkv, d), g, device, dtype, scale=0.2)
    return (q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, 1.0 / math.sqrt(float(d)))


def ref_11_gqa_paged_decode_ps16(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    adt = acc_dtype(q.dtype)
    ps, hkv, d = k_cache.shape[1], k_cache.shape[2], k_cache.shape[3]
    hq = q.shape[1]
    rep = hq // hkv
    bounds = kv_indptr.to("cpu", dtype=torch.int64).tolist()
    last_lens = kv_last_page_len.to("cpu", dtype=torch.int64).tolist()
    idx_long = kv_indices.to(torch.int64)
    outs = []
    for b in range(len(bounds) - 1):
        pages = idx_long[bounds[b] : bounds[b + 1]]
        valid_len = (len(pages) - 1) * ps + last_lens[b]
        kb = k_cache[pages].reshape(-1, hkv, d)[:valid_len].to(adt).permute(1, 0, 2).repeat_interleave(rep, dim=0)
        vb = v_cache[pages].reshape(-1, hkv, d)[:valid_len].to(adt).permute(1, 0, 2).repeat_interleave(rep, dim=0)
        qb = q[b].to(adt)[:, None, :]  # [Hq, 1, D]
        scores = torch.matmul(qb, kb.transpose(-2, -1)) * float(sm_scale)
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(probs, vb).squeeze(1))
    return torch.stack(outs, dim=0).to(q.dtype).contiguous()


# 12: Mamba-2 selective state update (SSU) single-step decode
def make_12_mamba_ssu_decode(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bsz, h, p, n, ngroups = 32, 32, 64, 64, 4
    state = randn_tensor((bsz, h, p, n), g, device, torch.float32, scale=0.1)
    x = randn_tensor((bsz, h, p), g, device, dtype, scale=0.5)
    dt = randn_tensor((bsz, h), g, device, dtype, scale=0.5, bias=-1.0)
    a_raw = torch.rand((h,), generator=g, dtype=torch.float32) * 1.5 + 0.5
    a = (-a_raw).to(device=device, dtype=torch.float32).contiguous()
    b_ssm = randn_tensor((bsz, ngroups, n), g, device, dtype, scale=0.25)
    c_ssm = randn_tensor((bsz, ngroups, n), g, device, dtype, scale=0.25)
    d_skip = randn_tensor((h,), g, device, torch.float32, scale=0.25)
    z = randn_tensor((bsz, h, p), g, device, dtype, scale=0.5)
    dt_bias = randn_tensor((h,), g, device, torch.float32, scale=0.2, bias=-0.5)
    return (state, x, dt, a, b_ssm, c_ssm, d_skip, z, dt_bias)


def ref_12_mamba_ssu_decode(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    a: torch.Tensor,
    b_ssm: torch.Tensor,
    c_ssm: torch.Tensor,
    d_skip: torch.Tensor,
    z: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    adt = acc_dtype(x.dtype)
    rep = x.shape[1] // b_ssm.shape[1]
    dt_hat = F.softplus(dt.to(adt) + dt_bias.to(adt)[None, :])  # [B, H]
    da = torch.exp(dt_hat[:, :, None, None] * a.to(adt)[None, :, None, None])
    b_rep = b_ssm.to(adt).repeat_interleave(rep, dim=1)  # [B, H, N]
    c_rep = c_ssm.to(adt).repeat_interleave(rep, dim=1)  # [B, H, N]
    xf = x.to(adt)
    next_state = state.to(adt) * da + (dt_hat[:, :, None, None] * b_rep[:, :, None, :]) * xf[:, :, :, None]
    y = (next_state * c_rep[:, :, None, :]).sum(dim=-1) + d_skip.to(adt)[None, :, None] * xf
    zf = z.to(adt)
    out = y * (zf * torch.sigmoid(zf))
    return (out.to(x.dtype).contiguous(), next_state.to(state.dtype).contiguous())


# 13: Fused residual add + RMSNorm
def make_13_fused_add_rmsnorm(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    x = randn_tensor((2048, 4096), g, device, dtype, scale=0.5)
    residual = randn_tensor((2048, 4096), g, device, dtype, scale=0.5)
    weight = randn_tensor((4096,), g, device, dtype, scale=0.2, bias=1.0)
    return (x, residual, weight, 1e-6)


def ref_13_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    adt = acc_dtype(x.dtype)
    r = x.to(adt) + residual.to(adt)
    residual_out = r.to(x.dtype).contiguous()
    rms = torch.rsqrt((r * r).mean(dim=-1, keepdim=True) + float(eps))
    out = (r * rms * weight.to(adt)[None, :]).to(x.dtype).contiguous()
    return (out, residual_out)


# 14: Partial NeoX RoPE (head_dim=128, rotary_dim=64)
def make_14_partial_rope_neox(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    ntok, hq, hkv, d, rot, max_pos = 1024, 32, 8, 128, 64, 4096
    half = rot // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rot, 2, dtype=torch.float32) / float(rot)))
    positions = torch.arange(max_pos, dtype=torch.float32)[:, None]
    angles = positions * inv_freq[None, :]
    cos_cache = torch.cos(angles).to(device=device, dtype=torch.float32).contiguous()
    sin_cache = torch.sin(angles).to(device=device, dtype=torch.float32).contiguous()
    assert cos_cache.shape == (max_pos, half)
    pos_ids = torch.randint(0, max_pos, (ntok,), generator=g, dtype=torch.int32).to(device)
    q = randn_tensor((ntok, hq, d), g, device, dtype, scale=0.5)
    k = randn_tensor((ntok, hkv, d), g, device, dtype, scale=0.5)
    return (q, k, cos_cache, sin_cache, pos_ids)


def ref_14_partial_rope_neox(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    adt = acc_dtype(q.dtype)
    idx = position_ids.to(torch.int64)
    c = cos_cache[idx].to(adt)[:, None, :]  # [N, 1, 32]
    s = sin_cache[idx].to(adt)[:, None, :]  # [N, 1, 32]

    def _apply(x: torch.Tensor) -> torch.Tensor:
        xf = x.to(adt)
        x1, x2, xp = xf[..., :32], xf[..., 32:64], xf[..., 64:]
        r1 = x1 * c - x2 * s
        r2 = x2 * c + x1 * s
        return torch.cat((r1, r2, xp), dim=-1).to(x.dtype).contiguous()

    return (_apply(q), _apply(k))


FLASHINFER_OPS: tuple[OpSpec, ...] = (
    OpSpec(
        op_id="01_mla_ragged_prefill_causal",
        suite="flashinfer_bench",
        category="mla",
        signature="(q[Tq,16,192], k[Tkv,16,192], v[Tkv,16,128], qo_indptr[B+1]:i32, kv_indptr[B+1]:i32, sm_scale:float) -> out[Tq,16,128]",
        make_inputs=make_01_mla_ragged_prefill_causal,
        ref_fn=ref_01_mla_ragged_prefill_causal,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="02_mla_paged_decode_ps1",
        suite="flashinfer_bench",
        category="mla",
        signature="(q_nope[B,16,512], q_pe[B,16,64], ckv_cache[P,1,512], kpe_cache[P,1,64], kv_indptr[B+1]:i32, kv_indices[N]:i32, sm_scale:float) -> out[B,16,512]",
        make_inputs=make_02_mla_paged_decode_ps1,
        ref_fn=ref_02_mla_paged_decode_ps1,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="03_mla_paged_decode_ps64",
        suite="flashinfer_bench",
        category="mla",
        signature="(q_nope[B,16,512], q_pe[B,16,64], ckv_cache[P,64,512], kpe_cache[P,64,64], kv_indptr[B+1]:i32, kv_indices[N]:i32, kv_last_page_len[B]:i32, sm_scale:float) -> out[B,16,512]",
        make_inputs=make_03_mla_paged_decode_ps64,
        ref_fn=ref_03_mla_paged_decode_ps64,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="04_mla_paged_prefill_causal",
        suite="flashinfer_bench",
        category="mla",
        signature="(q_nope[Tq,16,512], q_pe[Tq,16,64], ckv_cache[P,16,512], kpe_cache[P,16,64], qo_indptr[B+1]:i32, kv_indptr[B+1]:i32, kv_indices[N]:i32, kv_last_page_len[B]:i32, sm_scale:float) -> out[Tq,16,512]",
        make_inputs=make_04_mla_paged_prefill_causal,
        ref_fn=ref_04_mla_paged_prefill_causal,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="05_gdn_prefill_k_last",
        suite="flashinfer_bench",
        category="gdn",
        signature="(q[T,4,128], k[T,4,128], v[T,8,128], init_state[B,8,128,128]:f32, A_log[8]:f32, a[T,8], dt_bias[8]:f32, b[T,8], cu_seqlens[B+1]:i32, scale:float) -> (out[T,8,128], final_state[B,8,128,128]:f32)",
        make_inputs=make_05_gdn_prefill_k_last,
        ref_fn=ref_05_gdn_prefill_k_last,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="06_gdn_decode_k_last",
        suite="flashinfer_bench",
        category="gdn",
        signature="(q[B,1,4,128], k[B,1,4,128], v[B,1,8,128], state[B,8,128,128]:f32, A_log[8]:f32, a[B,1,8], dt_bias[8]:f32, b[B,1,8], scale:float) -> (out[B,1,8,128], next_state[B,8,128,128]:f32)",
        make_inputs=make_06_gdn_decode_k_last,
        ref_fn=ref_06_gdn_decode_k_last,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="07_gdn_mtp_k_last",
        suite="flashinfer_bench",
        category="gdn",
        signature="(q[B,8,4,128], k[B,8,4,128], v[B,8,8,128], state[B,8,128,128]:f32, A_log[8]:f32, a[B,8,8], dt_bias[8]:f32, b[B,8,8], scale:float) -> (out[B,8,8,128], next_state[B,8,128,128]:f32)",
        make_inputs=make_07_gdn_mtp_k_last,
        ref_fn=ref_07_gdn_mtp_k_last,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="08_dsa_paged_sparse_attn",
        suite="flashinfer_bench",
        category="sparse_attn",
        signature="(q_nope[B,16,512], q_pe[B,16,64], ckv_cache[P,64,512], kpe_cache[P,64,64], page_table[B,M]:i32, topk_indices[B,128]:i32, sm_scale:float) -> out[B,16,512]",
        make_inputs=make_08_dsa_paged_sparse_attn,
        ref_fn=ref_08_dsa_paged_sparse_attn,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="09_gqa_ragged_prefill_d128",
        suite="flashinfer_bench",
        category="gqa",
        signature="(q[Tq,16,128], k[Tkv,2,128], v[Tkv,2,128], cu_seqlens_q[B+1]:i32, cu_seqlens_k[B+1]:i32, sm_scale:float) -> out[Tq,16,128]",
        make_inputs=make_09_gqa_ragged_prefill_d128,
        ref_fn=ref_09_gqa_ragged_prefill_d128,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="10_gqa_ragged_prefill_d64",
        suite="flashinfer_bench",
        category="gqa",
        signature="(q[Tq,32,64], k[Tkv,8,64], v[Tkv,8,64], cu_seqlens_q[B+1]:i32, cu_seqlens_k[B+1]:i32, sm_scale:float) -> out[Tq,32,64]",
        make_inputs=make_10_gqa_ragged_prefill_d64,
        ref_fn=ref_10_gqa_ragged_prefill_d64,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="11_gqa_paged_decode_ps16",
        suite="flashinfer_bench",
        category="gqa",
        signature="(q[B,32,128], k_cache[P,16,8,128], v_cache[P,16,8,128], kv_indptr[B+1]:i32, kv_indices[N]:i32, kv_last_page_len[B]:i32, sm_scale:float) -> out[B,32,128]",
        make_inputs=make_11_gqa_paged_decode_ps16,
        ref_fn=ref_11_gqa_paged_decode_ps16,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="12_mamba_ssu_decode",
        suite="flashinfer_bench",
        category="ssm",
        signature="(state[B,32,64,64]:f32, x[B,32,64], dt[B,32], A[32]:f32, B_ssm[B,4,64], C_ssm[B,4,64], D_skip[32]:f32, z[B,32,64], dt_bias[32]:f32) -> (out[B,32,64], next_state[B,32,64,64]:f32)",
        make_inputs=make_12_mamba_ssu_decode,
        ref_fn=ref_12_mamba_ssu_decode,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="13_fused_add_rmsnorm",
        suite="flashinfer_bench",
        category="norm_rope",
        signature="(x[2048,4096], residual[2048,4096], weight[4096], eps:float) -> (out[2048,4096], residual_out[2048,4096])",
        make_inputs=make_13_fused_add_rmsnorm,
        ref_fn=ref_13_fused_add_rmsnorm,
        fp32_atol=1e-4,
        fp32_rtol=1e-4,
        fp16_atol=5e-3,
        fp16_rtol=5e-3,
    ),
    OpSpec(
        op_id="14_partial_rope_neox",
        suite="flashinfer_bench",
        category="norm_rope",
        signature="(q[1024,32,128], k[1024,8,128], cos_cache[4096,32]:f32, sin_cache[4096,32]:f32, position_ids[1024]:i32) -> (q_out[1024,32,128], k_out[1024,8,128])",
        make_inputs=make_14_partial_rope_neox,
        ref_fn=ref_14_partial_rope_neox,
        fp32_atol=1e-4,
        fp32_rtol=1e-4,
        fp16_atol=5e-3,
        fp16_rtol=5e-3,
    ),
)
