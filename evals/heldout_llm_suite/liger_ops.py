"""20 Liger-Kernel post-training and alignment operator specifications aligned with linkedin/Liger-Kernel."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .schema import OpSpec, acc_dtype, cpu_rng, randn_tensor


def _loss_out_dtype(adt: torch.dtype) -> torch.dtype:
    return torch.float64 if adt == torch.float64 else torch.float32


def _sample_ignore_targets(
    gen: torch.Generator,
    num_tokens: int,
    vocab_size: int,
    device: torch.device | str,
    ignore_index: int = -100,
) -> torch.Tensor:
    targets = torch.randint(0, vocab_size, (num_tokens,), generator=gen, dtype=torch.int32)
    drop = torch.rand((num_tokens,), generator=gen) < 0.10
    drop[0] = False
    targets = torch.where(drop, torch.full_like(targets, ignore_index), targets)
    return targets.to(device).contiguous()


def _sample_completion_mask(
    gen: torch.Generator,
    bsz: int,
    seq_len: int,
    device: torch.device | str,
) -> torch.Tensor:
    mask = torch.zeros((bsz, seq_len), dtype=torch.int32)
    for b in range(bsz):
        p_len = int(torch.randint(6, 18, (1,), generator=gen).item())
        c_len = int(torch.randint(24, seq_len - p_len + 1, (1,), generator=gen).item())
        mask[b, p_len : p_len + c_len] = 1
    return mask.to(device).contiguous()


def _token_logps(logits: torch.Tensor, ids: torch.Tensor, adt: torch.dtype) -> torch.Tensor:
    zf = logits.to(adt)
    lse = torch.logsumexp(zf, dim=-1)
    picked = torch.gather(zf, dim=-1, index=ids.to(torch.int64).unsqueeze(-1)).squeeze(-1)
    return picked - lse


# 15: Fused Linear + Cross-Entropy (chunked hidden-to-vocab projection without materializing full [BT, V])
def make_15_fused_linear_cross_entropy(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bt, h, v, ignore_index = 512, 1024, 16384, -100
    hidden = randn_tensor((bt, h), g, device, dtype, scale=0.1)
    weight = randn_tensor((v, h), g, device, dtype, scale=0.05)
    target = _sample_ignore_targets(g, bt, v, device, ignore_index)
    return (hidden, weight, target, ignore_index)


def ref_15_fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    adt = acc_dtype(hidden.dtype)
    hf = hidden.to(adt)
    wf_t = weight.to(adt).t()
    tgt = target.to(torch.int64)
    valid = tgt != int(ignore_index)
    safe_tgt = torch.where(valid, tgt, torch.zeros_like(tgt))
    total_loss = torch.zeros((), device=hidden.device, dtype=adt)
    chunk = 128
    for s in range(0, hf.shape[0], chunk):
        e = min(s + chunk, hf.shape[0])
        z = torch.matmul(hf[s:e], wf_t)
        lse = torch.logsumexp(z, dim=-1)
        picked = torch.gather(z, dim=-1, index=safe_tgt[s:e].unsqueeze(-1)).squeeze(-1)
        nll = torch.where(valid[s:e], lse - picked, torch.zeros_like(lse))
        total_loss = total_loss + nll.sum()
    denom = valid.sum().to(adt).clamp_min(1.0)
    return (total_loss / denom).to(_loss_out_dtype(adt))


# 16: Fused Linear + Generalized Jensen-Shannon Divergence
def make_16_fused_linear_jsd(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bt, h, v, ignore_index = 256, 1024, 8192, -100
    s_hidden = randn_tensor((bt, h), g, device, dtype, scale=0.1)
    s_weight = randn_tensor((v, h), g, device, dtype, scale=0.05)
    t_hidden = randn_tensor((bt, h), g, device, dtype, scale=0.1)
    t_weight = randn_tensor((v, h), g, device, dtype, scale=0.05)
    shift_labels = _sample_ignore_targets(g, bt, v, device, ignore_index)
    return (s_hidden, s_weight, t_hidden, t_weight, shift_labels, 0.5, ignore_index)


def _jsd_rows(log_q: torch.Tensor, log_p: torch.Tensor, beta: float) -> torch.Tensor:
    p = torch.exp(log_p)
    q = torch.exp(log_q)
    log_b = math.log(float(beta))
    log_1mb = math.log(1.0 - float(beta))
    log_m = torch.logaddexp(log_p + log_b, log_q + log_1mb)
    term_p = torch.where(p > 0, p * (log_p - log_m), torch.zeros_like(p))
    term_q = torch.where(q > 0, q * (log_q - log_m), torch.zeros_like(q))
    return (float(beta) * term_p + (1.0 - float(beta)) * term_q).sum(dim=-1)


def ref_16_fused_linear_jsd(
    student_hidden: torch.Tensor,
    student_weight: torch.Tensor,
    teacher_hidden: torch.Tensor,
    teacher_weight: torch.Tensor,
    shift_labels: torch.Tensor,
    beta: float,
    ignore_index: int,
) -> torch.Tensor:
    adt = acc_dtype(student_hidden.dtype)
    sh, sw_t = student_hidden.to(adt), student_weight.to(adt).t()
    th, tw_t = teacher_hidden.to(adt), teacher_weight.to(adt).t()
    valid = shift_labels != int(ignore_index)
    total = torch.zeros((), device=student_hidden.device, dtype=adt)
    chunk = 64
    for s in range(0, sh.shape[0], chunk):
        e = min(s + chunk, sh.shape[0])
        log_q = F.log_softmax(torch.matmul(sh[s:e], sw_t), dim=-1)
        log_p = F.log_softmax(torch.matmul(th[s:e], tw_t), dim=-1)
        row_jsd = _jsd_rows(log_q, log_p, beta)
        total = total + torch.where(valid[s:e], row_jsd, torch.zeros_like(row_jsd)).sum()
    denom = valid.sum().to(adt).clamp_min(1.0)
    return (total / denom).to(_loss_out_dtype(adt))


# 17: Fused Linear + Temperature-Scaled KL Divergence
def make_17_fused_linear_kl_div(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bt, h, v, ignore_index = 256, 1024, 8192, -100
    s_hidden = randn_tensor((bt, h), g, device, dtype, scale=0.1)
    s_weight = randn_tensor((v, h), g, device, dtype, scale=0.05)
    t_hidden = randn_tensor((bt, h), g, device, dtype, scale=0.1)
    t_weight = randn_tensor((v, h), g, device, dtype, scale=0.05)
    shift_labels = _sample_ignore_targets(g, bt, v, device, ignore_index)
    return (s_hidden, s_weight, t_hidden, t_weight, shift_labels, 2.0, ignore_index)


def ref_17_fused_linear_kl_div(
    student_hidden: torch.Tensor,
    student_weight: torch.Tensor,
    teacher_hidden: torch.Tensor,
    teacher_weight: torch.Tensor,
    shift_labels: torch.Tensor,
    temperature: float,
    ignore_index: int,
) -> torch.Tensor:
    adt = acc_dtype(student_hidden.dtype)
    inv_t = 1.0 / float(temperature)
    t_sq = float(temperature) * float(temperature)
    sh, sw_t = student_hidden.to(adt), student_weight.to(adt).t()
    th, tw_t = teacher_hidden.to(adt), teacher_weight.to(adt).t()
    valid = shift_labels != int(ignore_index)
    total = torch.zeros((), device=student_hidden.device, dtype=adt)
    chunk = 64
    for s in range(0, sh.shape[0], chunk):
        e = min(s + chunk, sh.shape[0])
        log_q = F.log_softmax(torch.matmul(sh[s:e], sw_t) * inv_t, dim=-1)
        log_p = F.log_softmax(torch.matmul(th[s:e], tw_t) * inv_t, dim=-1)
        p = torch.exp(log_p)
        kl = torch.where(p > 0, p * (log_p - log_q), torch.zeros_like(p)).sum(dim=-1) * t_sq
        total = total + torch.where(valid[s:e], kl, torch.zeros_like(kl)).sum()
    denom = valid.sum().to(adt).clamp_min(1.0)
    return (total / denom).to(_loss_out_dtype(adt))


# 18: GRPO clipped policy gradient + Schulman KL3 penalty loss
def make_18_grpo_loss(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bsz, seq_len, vocab = 8, 64, 4096
    p_cpu = torch.randn((bsz, seq_len, vocab), generator=g, dtype=torch.float32) * 0.5
    ids_cpu = torch.randint(0, vocab, (bsz, seq_len), generator=g, dtype=torch.int32)
    old_logits = p_cpu + torch.randn((bsz, seq_len, vocab), generator=g, dtype=torch.float32) * 0.25
    ref_logits = p_cpu + torch.randn((bsz, seq_len, vocab), generator=g, dtype=torch.float32) * 0.30
    old_logps = _token_logps(old_logits, ids_cpu, torch.float32).to(device=device, dtype=torch.float32).contiguous()
    ref_logps = _token_logps(ref_logits, ids_cpu, torch.float32).to(device=device, dtype=torch.float32).contiguous()
    adv_raw = torch.randn((bsz,), generator=g, dtype=torch.float32)
    advantages = ((adv_raw - adv_raw.mean()) / (adv_raw.std() + 1e-5)).to(device=device, dtype=torch.float32).contiguous()
    mask = _sample_completion_mask(g, bsz, seq_len, device)
    policy_logits = p_cpu.to(device=device, dtype=dtype).contiguous()
    selected_ids = ids_cpu.to(device).contiguous()
    return (policy_logits, selected_ids, old_logps, ref_logps, advantages, mask, 0.2, 0.04)


def ref_18_grpo_loss(
    policy_logits: torch.Tensor,
    selected_ids: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    clip_eps: float,
    beta: float,
) -> torch.Tensor:
    adt = acc_dtype(policy_logits.dtype)
    logp = _token_logps(policy_logits, selected_ids, adt)
    ratio = torch.exp(logp - old_logps.to(adt))
    adv = advantages.to(adt)[:, None]
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
    pg_loss = -torch.minimum(unclipped, clipped)
    log_ref_diff = ref_logps.to(adt) - logp
    kl3 = torch.exp(log_ref_diff) - log_ref_diff - 1.0
    per_tok = pg_loss + float(beta) * kl3
    m = completion_mask.to(adt)
    return ((per_tok * m).sum() / m.sum().clamp_min(1.0)).to(_loss_out_dtype(adt))


def _make_paired_pref_inputs(
    seed: int,
    device: torch.device | str,
    dtype: torch.dtype,
    with_ref: bool,
):
    g = cpu_rng(seed)
    bsz, seq_len, vocab = 8, 64, 4096
    cw_cpu = torch.randn((bsz, seq_len, vocab), generator=g, dtype=torch.float32) * 0.5
    cl_cpu = torch.randn((bsz, seq_len, vocab), generator=g, dtype=torch.float32) * 0.5
    w_ids_cpu = torch.randint(0, vocab, (bsz, seq_len), generator=g, dtype=torch.int32)
    l_ids_cpu = torch.randint(0, vocab, (bsz, seq_len), generator=g, dtype=torch.int32)
    w_mask = _sample_completion_mask(g, bsz, seq_len, device)
    l_mask = _sample_completion_mask(g, bsz, seq_len, device)
    chosen_logits = cw_cpu.to(device=device, dtype=dtype).contiguous()
    rejected_logits = cl_cpu.to(device=device, dtype=dtype).contiguous()
    chosen_ids = w_ids_cpu.to(device).contiguous()
    rejected_ids = l_ids_cpu.to(device).contiguous()
    if not with_ref:
        return chosen_logits, rejected_logits, chosen_ids, rejected_ids, w_mask, l_mask
    rw_logits = cw_cpu + torch.randn((bsz, seq_len, vocab), generator=g, dtype=torch.float32) * 0.25
    rl_logits = cl_cpu + torch.randn((bsz, seq_len, vocab), generator=g, dtype=torch.float32) * 0.25
    w_mask_cpu = w_mask.to("cpu", dtype=torch.float32)
    l_mask_cpu = l_mask.to("cpu", dtype=torch.float32)
    ref_w = (_token_logps(rw_logits, w_ids_cpu, torch.float32) * w_mask_cpu).sum(dim=-1).to(device)
    ref_l = (_token_logps(rl_logits, l_ids_cpu, torch.float32) * l_mask_cpu).sum(dim=-1).to(device)
    return chosen_logits, rejected_logits, ref_w.contiguous(), ref_l.contiguous(), chosen_ids, rejected_ids, w_mask, l_mask


# 19: Direct Preference Optimization (DPO) loss
def make_19_dpo_loss(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    cw, cl, rw, rl, wid, lid, wm, lm = _make_paired_pref_inputs(seed, device, dtype, with_ref=True)
    return (cw, cl, rw, rl, wid, lid, wm, lm, 0.1)


def ref_19_dpo_loss(
    policy_chosen_logits: torch.Tensor,
    policy_rejected_logits: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    chosen_ids: torch.Tensor,
    rejected_ids: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_mask: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    adt = acc_dtype(policy_chosen_logits.dtype)
    pi_w = (_token_logps(policy_chosen_logits, chosen_ids, adt) * chosen_mask.to(adt)).sum(dim=-1)
    pi_l = (_token_logps(policy_rejected_logits, rejected_ids, adt) * rejected_mask.to(adt)).sum(dim=-1)
    u = float(beta) * ((pi_w - ref_chosen_logps.to(adt)) - (pi_l - ref_rejected_logps.to(adt)))
    return F.softplus(-u).mean().to(_loss_out_dtype(adt))


# 20: Odds Ratio Preference Optimization (ORPO) loss
def make_20_orpo_loss(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    cw, cl, wid, lid, wm, lm = _make_paired_pref_inputs(seed, device, dtype, with_ref=False)
    return (cw, cl, wid, lid, wm, lm, 0.1)


def ref_20_orpo_loss(
    chosen_logits: torch.Tensor,
    rejected_logits: torch.Tensor,
    chosen_ids: torch.Tensor,
    rejected_ids: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_mask: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    adt = acc_dtype(chosen_logits.dtype)
    wm, lm = chosen_mask.to(adt), rejected_mask.to(adt)
    avg_w = (_token_logps(chosen_logits, chosen_ids, adt) * wm).sum(dim=-1) / wm.sum(dim=-1).clamp_min(1.0)
    avg_l = (_token_logps(rejected_logits, rejected_ids, adt) * lm).sum(dim=-1) / lm.sum(dim=-1).clamp_min(1.0)
    safe_w = torch.clamp(avg_w, max=-1e-7)
    safe_l = torch.clamp(avg_l, max=-1e-7)
    log_odds_w = safe_w - torch.log1p(-torch.exp(safe_w))
    log_odds_l = safe_l - torch.log1p(-torch.exp(safe_l))
    or_loss = F.softplus(-(log_odds_w - log_odds_l))
    sft_loss = -avg_w
    return (sft_loss + float(beta) * or_loss).mean().to(_loss_out_dtype(adt))


# 21: Contrastive Preference Optimization (CPO) loss
def make_21_cpo_loss(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    cw, cl, wid, lid, wm, lm = _make_paired_pref_inputs(seed, device, dtype, with_ref=False)
    return (cw, cl, wid, lid, wm, lm, 0.1, 1.0)


def ref_21_cpo_loss(
    chosen_logits: torch.Tensor,
    rejected_logits: torch.Tensor,
    chosen_ids: torch.Tensor,
    rejected_ids: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_mask: torch.Tensor,
    beta: float,
    nll_weight: float,
) -> torch.Tensor:
    adt = acc_dtype(chosen_logits.dtype)
    wm, lm = chosen_mask.to(adt), rejected_mask.to(adt)
    sum_w = (_token_logps(chosen_logits, chosen_ids, adt) * wm).sum(dim=-1)
    sum_l = (_token_logps(rejected_logits, rejected_ids, adt) * lm).sum(dim=-1)
    pref_loss = F.softplus(-float(beta) * (sum_w - sum_l))
    sft_nll = -sum_w / wm.sum(dim=-1).clamp_min(1.0)
    return (pref_loss + float(nll_weight) * sft_nll).mean().to(_loss_out_dtype(adt))


# 22: Simple Preference Optimization (SimPO) loss
def make_22_simpo_loss(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    cw, cl, wid, lid, wm, lm = _make_paired_pref_inputs(seed, device, dtype, with_ref=False)
    return (cw, cl, wid, lid, wm, lm, 2.0, 0.5)


def ref_22_simpo_loss(
    chosen_logits: torch.Tensor,
    rejected_logits: torch.Tensor,
    chosen_ids: torch.Tensor,
    rejected_ids: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_mask: torch.Tensor,
    beta: float,
    gamma: float,
) -> torch.Tensor:
    adt = acc_dtype(chosen_logits.dtype)
    wm, lm = chosen_mask.to(adt), rejected_mask.to(adt)
    avg_w = (_token_logps(chosen_logits, chosen_ids, adt) * wm).sum(dim=-1) / wm.sum(dim=-1).clamp_min(1.0)
    avg_l = (_token_logps(rejected_logits, rejected_ids, adt) * lm).sum(dim=-1) / lm.sum(dim=-1).clamp_min(1.0)
    margin_diff = float(beta) * (avg_w - avg_l) - float(gamma)
    return F.softplus(-margin_diff).mean().to(_loss_out_dtype(adt))


# 23: Kahneman-Tversky Optimization (KTO) unpaired preference loss
def make_23_kto_loss(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bsz, seq_len, vocab = 16, 64, 4096
    p_cpu = torch.randn((bsz, seq_len, vocab), generator=g, dtype=torch.float32) * 0.5
    ids_cpu = torch.randint(0, vocab, (bsz, seq_len), generator=g, dtype=torch.int32)
    mask = _sample_completion_mask(g, bsz, seq_len, device)
    mask_cpu = mask.to("cpu", dtype=torch.float32)
    ref_cpu = p_cpu + torch.randn((bsz, seq_len, vocab), generator=g, dtype=torch.float32) * 0.25
    ref_logps = (_token_logps(ref_cpu, ids_cpu, torch.float32) * mask_cpu).sum(dim=-1).to(device).contiguous()
    desirable = torch.zeros((bsz,), dtype=torch.int32)
    desirable[: bsz // 2] = 1
    perm = torch.randperm(bsz, generator=g)
    is_desirable = desirable[perm].to(device).contiguous()
    return (
        p_cpu.to(device=device, dtype=dtype).contiguous(),
        ref_logps,
        ids_cpu.to(device).contiguous(),
        mask,
        is_desirable,
        0.1,
        0.1,
        1.0,
        1.0,
    )


def ref_23_kto_loss(
    policy_logits: torch.Tensor,
    ref_logps: torch.Tensor,
    target_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    is_desirable: torch.Tensor,
    kl_ref: float,
    beta: float,
    desirable_weight: float,
    undesirable_weight: float,
) -> torch.Tensor:
    adt = acc_dtype(policy_logits.dtype)
    m = completion_mask.to(adt)
    pi_logps = (_token_logps(policy_logits, target_ids, adt) * m).sum(dim=-1)
    log_ratio = pi_logps - ref_logps.to(adt)
    z0 = max(0.0, float(kl_ref))
    des_loss = float(desirable_weight) * (1.0 - torch.sigmoid(float(beta) * (log_ratio - z0)))
    undes_loss = float(undesirable_weight) * (1.0 - torch.sigmoid(float(beta) * (z0 - log_ratio)))
    per_sample = torch.where(is_desirable != 0, des_loss, undes_loss)
    return per_sample.mean().to(_loss_out_dtype(adt))


# 24: Cross-Entropy with softcap, label smoothing, and PaLM z-loss
def make_24_cross_entropy_zloss_smooth(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bt, v, ignore_index = 1024, 16384, -100
    logits = randn_tensor((bt, v), g, device, dtype, scale=2.0)
    target = _sample_ignore_targets(g, bt, v, device, ignore_index)
    return (logits, target, ignore_index, 0.1, 1e-4, 30.0)


def ref_24_cross_entropy_zloss_smooth(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
    label_smoothing: float,
    lse_square_scale: float,
    softcap: float,
) -> torch.Tensor:
    adt = acc_dtype(logits.dtype)
    z = logits.to(adt)
    if float(softcap) > 0.0:
        sc = float(softcap)
        z = sc * torch.tanh(z / sc)
    lse = torch.logsumexp(z, dim=-1)
    tgt = target.to(torch.int64)
    valid = tgt != int(ignore_index)
    safe_tgt = torch.where(valid, tgt, torch.zeros_like(tgt))
    picked = torch.gather(z, dim=-1, index=safe_tgt.unsqueeze(-1)).squeeze(-1)
    nll = lse - picked
    smooth = lse - z.mean(dim=-1)
    eps = float(label_smoothing)
    tok_loss = (1.0 - eps) * nll + eps * smooth + float(lse_square_scale) * (lse * lse)
    masked = torch.where(valid, tok_loss, torch.zeros_like(tok_loss))
    return (masked.sum() / valid.sum().to(adt).clamp_min(1.0)).to(_loss_out_dtype(adt))


# 25: Generalized Jensen-Shannon Divergence loss on log-probabilities
def make_25_jsd_loss(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bt, v, ignore_index = 1024, 16384, -100
    zq = torch.randn((bt, v), generator=g, dtype=torch.float32)
    zp = torch.randn((bt, v), generator=g, dtype=torch.float32)
    log_q = F.log_softmax(zq, dim=-1).to(device=device, dtype=dtype).contiguous()
    log_p = F.log_softmax(zp, dim=-1).to(device=device, dtype=dtype).contiguous()
    shift_labels = _sample_ignore_targets(g, bt, v, device, ignore_index)
    return (log_q, log_p, shift_labels, 0.5, ignore_index)


def ref_25_jsd_loss(
    log_q: torch.Tensor,
    log_p: torch.Tensor,
    shift_labels: torch.Tensor,
    beta: float,
    ignore_index: int,
) -> torch.Tensor:
    adt = acc_dtype(log_q.dtype)
    valid = shift_labels != int(ignore_index)
    row_jsd = _jsd_rows(log_q.to(adt), log_p.to(adt), beta)
    masked = torch.where(valid, row_jsd, torch.zeros_like(row_jsd))
    return (masked.sum() / valid.sum().to(adt).clamp_min(1.0)).to(_loss_out_dtype(adt))


# 26: Forward KL-Divergence loss on log-probabilities
def make_26_kl_div_loss(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bt, v, ignore_index = 1024, 16384, -100
    zq = torch.randn((bt, v), generator=g, dtype=torch.float32)
    zp = torch.randn((bt, v), generator=g, dtype=torch.float32)
    log_q = F.log_softmax(zq, dim=-1).to(device=device, dtype=dtype).contiguous()
    log_p = F.log_softmax(zp, dim=-1).to(device=device, dtype=dtype).contiguous()
    shift_labels = _sample_ignore_targets(g, bt, v, device, ignore_index)
    return (log_q, log_p, shift_labels, ignore_index)


def ref_26_kl_div_loss(
    log_q: torch.Tensor,
    log_p: torch.Tensor,
    shift_labels: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    adt = acc_dtype(log_q.dtype)
    lq, lp = log_q.to(adt), log_p.to(adt)
    p = torch.exp(lp)
    row_kl = torch.where(p > 0, p * (lp - lq), torch.zeros_like(p)).sum(dim=-1)
    valid = shift_labels != int(ignore_index)
    masked = torch.where(valid, row_kl, torch.zeros_like(row_kl))
    return (masked.sum() / valid.sum().to(adt).clamp_min(1.0)).to(_loss_out_dtype(adt))


# 27: Total Variation Distance (TVD) loss on probability distributions
def make_27_tvd_loss(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bt, v, ignore_index = 1024, 16384, -100
    zp = torch.randn((bt, v), generator=g, dtype=torch.float32)
    zq = torch.randn((bt, v), generator=g, dtype=torch.float32)
    p = torch.softmax(zp, dim=-1).to(device=device, dtype=dtype).contiguous()
    q = torch.softmax(zq, dim=-1).to(device=device, dtype=dtype).contiguous()
    shift_labels = _sample_ignore_targets(g, bt, v, device, ignore_index)
    return (p, q, shift_labels, ignore_index)


def ref_27_tvd_loss(
    p: torch.Tensor,
    q: torch.Tensor,
    shift_labels: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    adt = acc_dtype(p.dtype)
    row_tvd = 0.5 * (p.to(adt) - q.to(adt)).abs().sum(dim=-1)
    valid = shift_labels != int(ignore_index)
    masked = torch.where(valid, row_tvd, torch.zeros_like(row_tvd))
    return (masked.sum() / valid.sum().to(adt).clamp_min(1.0)).to(_loss_out_dtype(adt))


# 28: Sparsemax simplex projection
def make_28_sparsemax(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    x = randn_tensor((2048, 1024), g, device, dtype, scale=1.0)
    return (x,)


def ref_28_sparsemax(x: torch.Tensor) -> torch.Tensor:
    adt = acc_dtype(x.dtype)
    xf = x.to(adt)
    z_sorted, _ = torch.sort(xf, dim=-1, descending=True)
    z_cumsum = torch.cumsum(z_sorted, dim=-1)
    k = torch.arange(1, xf.shape[-1] + 1, device=x.device, dtype=adt)[None, :]
    support = (1.0 + k * z_sorted) > z_cumsum
    k_z = support.to(adt).sum(dim=-1, keepdim=True)
    tau_sum = torch.gather(z_cumsum, dim=-1, index=(k_z.to(torch.int64) - 1))
    tau = (tau_sum - 1.0) / k_z
    return torch.clamp(xf - tau, min=0.0).to(x.dtype).contiguous()


# 29: Qwen2-VL 3D Multimodal RoPE (mrope_section=(16, 24, 24), head_dim=128)
def make_29_qwen2vl_mrope_3d(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bsz, seq_len, hq, hkv, d = 2, 512, 16, 4, 128
    half = d // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float32) / float(d)))
    pos_3d = torch.randint(0, 2048, (3, bsz, seq_len), generator=g, dtype=torch.int32).to(torch.float32)
    angles_half = pos_3d[..., None] * inv_freq[None, None, None, :]  # [3, B, L, 64]
    angles = torch.cat((angles_half, angles_half), dim=-1)  # [3, B, L, 128]
    cos = torch.cos(angles).to(device=device, dtype=torch.float32).contiguous()
    sin = torch.sin(angles).to(device=device, dtype=torch.float32).contiguous()
    assert cos.shape == (3, bsz, seq_len, half * 2)
    q = randn_tensor((bsz, seq_len, hq, d), g, device, dtype, scale=0.5)
    k = randn_tensor((bsz, seq_len, hkv, d), g, device, dtype, scale=0.5)
    return (q, k, cos, sin)


def ref_29_qwen2vl_mrope_3d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # mrope_section = (16, 24, 24) across both NeoX halves [0:64] and [64:128]
    adt = acc_dtype(q.dtype)
    cf, sf = cos.to(adt), sin.to(adt)
    cos_m = torch.cat(
        (cf[0, ..., 0:16], cf[1, ..., 16:40], cf[2, ..., 40:64], cf[0, ..., 64:80], cf[1, ..., 80:104], cf[2, ..., 104:128]),
        dim=-1,
    )[:, :, None, :]
    sin_m = torch.cat(
        (sf[0, ..., 0:16], sf[1, ..., 16:40], sf[2, ..., 40:64], sf[0, ..., 64:80], sf[1, ..., 80:104], sf[2, ..., 104:128]),
        dim=-1,
    )[:, :, None, :]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        xf = x.to(adt)
        rot_half = torch.cat((-xf[..., 64:], xf[..., :64]), dim=-1)
        return (xf * cos_m + rot_half * sin_m).to(x.dtype).contiguous()

    return (_rot(q), _rot(k))


# 30: Llama-4 interleaved complex-pair RoPE
def make_30_llama4_rope(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bsz, seq_len, hq, hkv, d = 2, 512, 32, 8, 128
    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, d, 2, dtype=torch.float32) / float(d)))
    pos = torch.randint(0, 4096, (bsz, seq_len), generator=g, dtype=torch.int32).to(torch.float32)
    angles = pos[..., None] * inv_freq[None, None, :]  # [B, L, 64]
    freqs_cos = torch.cos(angles).to(device=device, dtype=torch.float32).contiguous()
    freqs_sin = torch.sin(angles).to(device=device, dtype=torch.float32).contiguous()
    q = randn_tensor((bsz, seq_len, hq, d), g, device, dtype, scale=0.5)
    k = randn_tensor((bsz, seq_len, hkv, d), g, device, dtype, scale=0.5)
    return (q, k, freqs_cos, freqs_sin)


def ref_30_llama4_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    adt = acc_dtype(q.dtype)
    c = freqs_cos.to(adt)[:, :, None, :]  # [B, L, 1, 64]
    s = freqs_sin.to(adt)[:, :, None, :]

    def _apply_interleaved(x: torch.Tensor) -> torch.Tensor:
        xf = x.to(adt)
        xe = xf[..., 0::2]
        xo = xf[..., 1::2]
        re = xe * c - xo * s
        ro = xe * s + xo * c
        return torch.stack((re, ro), dim=-1).flatten(-2).to(x.dtype).contiguous()

    return (_apply_interleaved(q), _apply_interleaved(k))


# 31: Dynamic Tanh (DyT) normalization-free layer
def make_31_dynamic_tanh_dyt(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    x = randn_tensor((4, 512, 4096), g, device, dtype, scale=1.0)
    alpha = torch.tensor([0.65], dtype=torch.float32).to(device=device, dtype=dtype).contiguous()
    weight = randn_tensor((4096,), g, device, dtype, scale=0.2, bias=1.0)
    bias = randn_tensor((4096,), g, device, dtype, scale=0.1)
    return (x, alpha, weight, bias)


def ref_31_dynamic_tanh_dyt(
    x: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    adt = acc_dtype(x.dtype)
    y = torch.tanh(x.to(adt) * alpha.to(adt)) * weight.to(adt) + bias.to(adt)
    return y.to(x.dtype).contiguous()


# 32: AdaLN / Gemma-style Modulated Offset RMSNorm
def make_32_modulated_rmsnorm(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bsz, seq_len, d = 4, 512, 2048
    x = randn_tensor((bsz, seq_len, d), g, device, dtype, scale=0.8)
    weight = randn_tensor((d,), g, device, dtype, scale=0.15)
    scale_mod = randn_tensor((bsz, d), g, device, dtype, scale=0.15)
    shift_mod = randn_tensor((bsz, d), g, device, dtype, scale=0.10)
    return (x, weight, scale_mod, shift_mod, 1e-6)


def ref_32_modulated_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_mod: torch.Tensor,
    shift_mod: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    adt = acc_dtype(x.dtype)
    xf = x.to(adt)
    rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + float(eps))
    normed = xf * rms
    gain = (1.0 + weight.to(adt)[None, None, :]) * (1.0 + scale_mod.to(adt)[:, None, :])
    out = normed * gain + shift_mod.to(adt)[:, None, :]
    return out.to(x.dtype).contiguous()


# 33: GeGLU (tanh-approximated GELU gated linear unit)
def make_33_geglu(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    a = randn_tensor((4, 512, 4096), g, device, dtype, scale=0.8)
    b = randn_tensor((4, 512, 4096), g, device, dtype, scale=0.8)
    return (a, b)


def ref_33_geglu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    adt = acc_dtype(a.dtype)
    af = a.to(adt)
    bf = b.to(adt)
    k0 = math.sqrt(2.0 / math.pi)
    gelu_a = 0.5 * af * (1.0 + torch.tanh(k0 * (af + 0.044715 * af * af * af)))
    return (gelu_a * bf).to(a.dtype).contiguous()


# 34: Multi-Token Attention (causal zero-mask -> 3x3 causal depthwise 2D conv -> causal inf-mask -> softmax)
def make_34_multi_token_attention(seed: int, device: torch.device | str = "mps", dtype: torch.dtype = torch.float32):
    g = cpu_rng(seed)
    bsz, heads, seq_len, kq, kk = 2, 16, 256, 3, 3
    scores = randn_tensor((bsz, heads, seq_len, seq_len), g, device, dtype, scale=0.5)
    conv_weight = randn_tensor((heads, 1, kq, kk), g, device, dtype, scale=0.25)
    conv_bias = randn_tensor((heads,), g, device, dtype, scale=0.1)
    return (scores, conv_weight, conv_bias)


def ref_34_multi_token_attention(
    scores: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
) -> torch.Tensor:
    adt = acc_dtype(scores.dtype)
    _, heads, lq, lk = scores.shape
    kq, kk = conv_weight.shape[2], conv_weight.shape[3]
    qi = torch.arange(lq, device=scores.device)[:, None]
    ki = torch.arange(lk, device=scores.device)[None, :]
    causal = ki <= qi
    sf = torch.where(causal[None, None, :, :], scores.to(adt), torch.zeros((), device=scores.device, dtype=adt))
    s_pad = F.pad(sf, (kk - 1, 0, kq - 1, 0), value=0.0)
    s_conv = F.conv2d(s_pad, conv_weight.to(adt), bias=conv_bias.to(adt), groups=heads)
    s_masked = s_conv.masked_fill(~causal[None, None, :, :], float("-inf"))
    probs = torch.softmax(s_masked, dim=-1)
    return probs.to(scores.dtype).contiguous()


LIGER_OPS: tuple[OpSpec, ...] = (
    OpSpec(
        op_id="15_fused_linear_cross_entropy",
        suite="liger_kernel",
        category="chunked_linear_loss",
        signature="(hidden[512,1024], weight[16384,1024], target[512]:i32, ignore_index:int) -> loss[]:f32",
        make_inputs=make_15_fused_linear_cross_entropy,
        ref_fn=ref_15_fused_linear_cross_entropy,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="16_fused_linear_jsd",
        suite="liger_kernel",
        category="chunked_linear_loss",
        signature="(student_hidden[256,1024], student_weight[8192,1024], teacher_hidden[256,1024], teacher_weight[8192,1024], shift_labels[256]:i32, beta:float, ignore_index:int) -> loss[]:f32",
        make_inputs=make_16_fused_linear_jsd,
        ref_fn=ref_16_fused_linear_jsd,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="17_fused_linear_kl_div",
        suite="liger_kernel",
        category="chunked_linear_loss",
        signature="(student_hidden[256,1024], student_weight[8192,1024], teacher_hidden[256,1024], teacher_weight[8192,1024], shift_labels[256]:i32, temperature:float, ignore_index:int) -> loss[]:f32",
        make_inputs=make_17_fused_linear_kl_div,
        ref_fn=ref_17_fused_linear_kl_div,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="18_grpo_loss",
        suite="liger_kernel",
        category="alignment_loss",
        signature="(policy_logits[8,64,4096], selected_ids[8,64]:i32, old_logps[8,64]:f32, ref_logps[8,64]:f32, advantages[8]:f32, completion_mask[8,64]:i32, clip_eps:float, beta:float) -> loss[]:f32",
        make_inputs=make_18_grpo_loss,
        ref_fn=ref_18_grpo_loss,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="19_dpo_loss",
        suite="liger_kernel",
        category="alignment_loss",
        signature="(policy_chosen_logits[8,64,4096], policy_rejected_logits[8,64,4096], ref_chosen_logps[8]:f32, ref_rejected_logps[8]:f32, chosen_ids[8,64]:i32, rejected_ids[8,64]:i32, chosen_mask[8,64]:i32, rejected_mask[8,64]:i32, beta:float) -> loss[]:f32",
        make_inputs=make_19_dpo_loss,
        ref_fn=ref_19_dpo_loss,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="20_orpo_loss",
        suite="liger_kernel",
        category="alignment_loss",
        signature="(chosen_logits[8,64,4096], rejected_logits[8,64,4096], chosen_ids[8,64]:i32, rejected_ids[8,64]:i32, chosen_mask[8,64]:i32, rejected_mask[8,64]:i32, beta:float) -> loss[]:f32",
        make_inputs=make_20_orpo_loss,
        ref_fn=ref_20_orpo_loss,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="21_cpo_loss",
        suite="liger_kernel",
        category="alignment_loss",
        signature="(chosen_logits[8,64,4096], rejected_logits[8,64,4096], chosen_ids[8,64]:i32, rejected_ids[8,64]:i32, chosen_mask[8,64]:i32, rejected_mask[8,64]:i32, beta:float, nll_weight:float) -> loss[]:f32",
        make_inputs=make_21_cpo_loss,
        ref_fn=ref_21_cpo_loss,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="22_simpo_loss",
        suite="liger_kernel",
        category="alignment_loss",
        signature="(chosen_logits[8,64,4096], rejected_logits[8,64,4096], chosen_ids[8,64]:i32, rejected_ids[8,64]:i32, chosen_mask[8,64]:i32, rejected_mask[8,64]:i32, beta:float, gamma:float) -> loss[]:f32",
        make_inputs=make_22_simpo_loss,
        ref_fn=ref_22_simpo_loss,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="23_kto_loss",
        suite="liger_kernel",
        category="alignment_loss",
        signature="(policy_logits[16,64,4096], ref_logps[16]:f32, target_ids[16,64]:i32, completion_mask[16,64]:i32, is_desirable[16]:i32, kl_ref:float, beta:float, desirable_weight:float, undesirable_weight:float) -> loss[]:f32",
        make_inputs=make_23_kto_loss,
        ref_fn=ref_23_kto_loss,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="24_cross_entropy_zloss_smooth",
        suite="liger_kernel",
        category="divergence_loss",
        signature="(logits[1024,16384], target[1024]:i32, ignore_index:int, label_smoothing:float, lse_square_scale:float, softcap:float) -> loss[]:f32",
        make_inputs=make_24_cross_entropy_zloss_smooth,
        ref_fn=ref_24_cross_entropy_zloss_smooth,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="25_jsd_loss",
        suite="liger_kernel",
        category="divergence_loss",
        signature="(log_q[1024,16384], log_p[1024,16384], shift_labels[1024]:i32, beta:float, ignore_index:int) -> loss[]:f32",
        make_inputs=make_25_jsd_loss,
        ref_fn=ref_25_jsd_loss,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="26_kl_div_loss",
        suite="liger_kernel",
        category="divergence_loss",
        signature="(log_q[1024,16384], log_p[1024,16384], shift_labels[1024]:i32, ignore_index:int) -> loss[]:f32",
        make_inputs=make_26_kl_div_loss,
        ref_fn=ref_26_kl_div_loss,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="27_tvd_loss",
        suite="liger_kernel",
        category="divergence_loss",
        signature="(p[1024,16384], q[1024,16384], shift_labels[1024]:i32, ignore_index:int) -> loss[]:f32",
        make_inputs=make_27_tvd_loss,
        ref_fn=ref_27_tvd_loss,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
    OpSpec(
        op_id="28_sparsemax",
        suite="liger_kernel",
        category="posttrain_norm_act_attn",
        signature="(x[2048,1024]) -> out[2048,1024]",
        make_inputs=make_28_sparsemax,
        ref_fn=ref_28_sparsemax,
        fp32_atol=1e-4,
        fp32_rtol=1e-4,
        fp16_atol=5e-3,
        fp16_rtol=5e-3,
    ),
    OpSpec(
        op_id="29_qwen2vl_mrope_3d",
        suite="liger_kernel",
        category="posttrain_norm_act_attn",
        signature="(q[2,512,16,128], k[2,512,4,128], cos[3,2,512,128]:f32, sin[3,2,512,128]:f32) -> (q_out[2,512,16,128], k_out[2,512,4,128])",
        make_inputs=make_29_qwen2vl_mrope_3d,
        ref_fn=ref_29_qwen2vl_mrope_3d,
        fp32_atol=1e-4,
        fp32_rtol=1e-4,
        fp16_atol=5e-3,
        fp16_rtol=5e-3,
    ),
    OpSpec(
        op_id="30_llama4_rope",
        suite="liger_kernel",
        category="posttrain_norm_act_attn",
        signature="(q[2,512,32,128], k[2,512,8,128], freqs_cos[2,512,64]:f32, freqs_sin[2,512,64]:f32) -> (q_out[2,512,32,128], k_out[2,512,8,128])",
        make_inputs=make_30_llama4_rope,
        ref_fn=ref_30_llama4_rope,
        fp32_atol=1e-4,
        fp32_rtol=1e-4,
        fp16_atol=5e-3,
        fp16_rtol=5e-3,
    ),
    OpSpec(
        op_id="31_dynamic_tanh_dyt",
        suite="liger_kernel",
        category="posttrain_norm_act_attn",
        signature="(x[4,512,4096], alpha[1], weight[4096], bias[4096]) -> out[4,512,4096]",
        make_inputs=make_31_dynamic_tanh_dyt,
        ref_fn=ref_31_dynamic_tanh_dyt,
        fp32_atol=1e-4,
        fp32_rtol=1e-4,
        fp16_atol=5e-3,
        fp16_rtol=5e-3,
    ),
    OpSpec(
        op_id="32_modulated_rmsnorm",
        suite="liger_kernel",
        category="posttrain_norm_act_attn",
        signature="(x[4,512,2048], weight[2048], scale_mod[4,2048], shift_mod[4,2048], eps:float) -> out[4,512,2048]",
        make_inputs=make_32_modulated_rmsnorm,
        ref_fn=ref_32_modulated_rmsnorm,
        fp32_atol=1e-4,
        fp32_rtol=1e-4,
        fp16_atol=5e-3,
        fp16_rtol=5e-3,
    ),
    OpSpec(
        op_id="33_geglu",
        suite="liger_kernel",
        category="posttrain_norm_act_attn",
        signature="(a[4,512,4096], b[4,512,4096]) -> out[4,512,4096]",
        make_inputs=make_33_geglu,
        ref_fn=ref_33_geglu,
        fp32_atol=1e-4,
        fp32_rtol=1e-4,
        fp16_atol=5e-3,
        fp16_rtol=5e-3,
    ),
    OpSpec(
        op_id="34_multi_token_attention",
        suite="liger_kernel",
        category="posttrain_norm_act_attn",
        signature="(scores[2,16,256,256], conv_weight[16,1,3,3], conv_bias[16]) -> probs[2,16,256,256]",
        make_inputs=make_34_multi_token_attention,
        ref_fn=ref_34_multi_token_attention,
        fp32_atol=1e-3,
        fp32_rtol=1e-3,
        fp16_atol=1e-2,
        fp16_rtol=1e-2,
    ),
)
