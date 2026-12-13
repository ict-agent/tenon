"""Apple MLX 0.32.x baseline runners for all 34 Held-Out LLM Suite operators.

Every operator uses native `mx.fast.*` primitives where supported and explicit-argument
`@mx.compile` graph compilation so Apple MLX runs at its full compiled Metal speed.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch


def _to_mx(x: Any, mx: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return mx.array(x.detach().to("cpu").numpy())
    return x


def build_mlx_runner(op_id: str, inputs: tuple[Any, ...]) -> Callable[[], Any]:
    """Convert PyTorch inputs once to MLX GPU arrays and return a zero-arg callable for timing/verification."""
    import mlx.core as mx

    mx_args = [_to_mx(x, mx) for x in inputs]
    mx.eval(*[a for a in mx_args if isinstance(a, mx.array)])

    if op_id == "01_mla_ragged_prefill_causal":
        q, k, v, _, _, sm_scale = mx_args
        qo_b = inputs[3].to("cpu").tolist()
        kv_b = inputs[4].to("cpu").tolist()
        sc_f = float(sm_scale)

        @mx.compile
        def _run(qv, kv, vv):
            outs = []
            for b in range(len(qo_b) - 1):
                qb = mx.transpose(qv[qo_b[b] : qo_b[b + 1]].astype(mx.float32), (1, 0, 2))
                kb = mx.transpose(kv[kv_b[b] : kv_b[b + 1]].astype(mx.float32), (1, 0, 2))
                vb = mx.transpose(vv[kv_b[b] : kv_b[b + 1]].astype(mx.float32), (1, 0, 2))
                lq, lkv = qb.shape[1], kb.shape[1]
                sc = (qb @ mx.transpose(kb, (0, 2, 1))) * sc_f
                mask = mx.arange(lkv)[None, :] <= (mx.arange(lq)[:, None] + (lkv - lq))
                sc = mx.where(mask[None, :, :], sc, -1e38)
                pr = mx.softmax(sc, axis=-1)
                outs.append(mx.transpose(pr @ vb, (1, 0, 2)).astype(qv.dtype))
            return mx.concatenate(outs, axis=0)

        return lambda: _run(q, k, v)

    if op_id == "02_mla_paged_decode_ps1":
        qn, qp, ckv, kpe, _, kv_idx, sm_scale = mx_args
        bounds = inputs[4].to("cpu").tolist()
        sc_f = float(sm_scale)

        @mx.compile
        def _run(qnv, qpv, ckvv, kpev, kv_idxv):
            outs = []
            for b in range(len(bounds) - 1):
                pg = kv_idxv[bounds[b] : bounds[b + 1]]
                cb = ckvv[pg, 0, :].astype(mx.float32)
                kpb = kpev[pg, 0, :].astype(mx.float32)
                sc = (qnv[b].astype(mx.float32) @ cb.T + qpv[b].astype(mx.float32) @ kpb.T) * sc_f
                outs.append((mx.softmax(sc, axis=-1) @ cb).astype(qnv.dtype))
            return mx.stack(outs, axis=0)

        return lambda: _run(qn, qp, ckv, kpe, kv_idx)

    if op_id == "03_mla_paged_decode_ps64":
        qn, qp, ckv, kpe, _, kv_idx, _, sm_scale = mx_args
        bounds = inputs[4].to("cpu").tolist()
        last_lens = inputs[6].to("cpu").tolist()
        ps = int(ckv.shape[1])
        sc_f = float(sm_scale)

        @mx.compile
        def _run(qnv, qpv, ckvv, kpev, kv_idxv):
            outs = []
            for b in range(len(bounds) - 1):
                pg = kv_idxv[bounds[b] : bounds[b + 1]]
                vlen = (len(pg) - 1) * ps + int(last_lens[b])
                cb = mx.reshape(ckvv[pg], (-1, 512))[:vlen].astype(mx.float32)
                kpb = mx.reshape(kpev[pg], (-1, 64))[:vlen].astype(mx.float32)
                sc = (qnv[b].astype(mx.float32) @ cb.T + qpv[b].astype(mx.float32) @ kpb.T) * sc_f
                outs.append((mx.softmax(sc, axis=-1) @ cb).astype(qnv.dtype))
            return mx.stack(outs, axis=0)

        return lambda: _run(qn, qp, ckv, kpe, kv_idx)

    if op_id == "04_mla_paged_prefill_causal":
        qn, qp, ckv, kpe, _, _, kv_idx, _, sm_scale = mx_args
        qo_b = inputs[4].to("cpu").tolist()
        kv_b = inputs[5].to("cpu").tolist()
        last_lens = inputs[7].to("cpu").tolist()
        ps = int(ckv.shape[1])
        sc_f = float(sm_scale)

        @mx.compile
        def _run(qnv, qpv, ckvv, kpev, kv_idxv):
            outs = []
            for b in range(len(qo_b) - 1):
                qnb = mx.transpose(qnv[qo_b[b] : qo_b[b + 1]].astype(mx.float32), (1, 0, 2))
                qpb = mx.transpose(qpv[qo_b[b] : qo_b[b + 1]].astype(mx.float32), (1, 0, 2))
                pg = kv_idxv[kv_b[b] : kv_b[b + 1]]
                lkv = (len(pg) - 1) * ps + int(last_lens[b])
                cb = mx.reshape(ckvv[pg], (-1, 512))[:lkv].astype(mx.float32)
                kpb = mx.reshape(kpev[pg], (-1, 64))[:lkv].astype(mx.float32)
                lq = qnb.shape[1]
                sc = (qnb @ cb.T + qpb @ kpb.T) * sc_f
                mask = mx.arange(lkv)[None, :] <= (mx.arange(lq)[:, None] + (lkv - lq))
                sc = mx.where(mask[None, :, :], sc, -1e38)
                outs.append(mx.transpose(mx.softmax(sc, axis=-1) @ cb, (1, 0, 2)).astype(qnv.dtype))
            return mx.concatenate(outs, axis=0)

        return lambda: _run(qn, qp, ckv, kpe, kv_idx)

    if op_id == "05_gdn_prefill_k_last":
        q, k, v, init_state, a_log, a, dt_bias, b_gate, _, scale = mx_args
        bounds = inputs[8].to("cpu").tolist()
        sc_f = float(scale)

        @mx.compile
        def _run(qv, kv, vv, stv, alogv, av, dtbv, bgv):
            a_exp = mx.exp(alogv)
            alpha_all = mx.exp(-a_exp[None, :] * mx.logaddexp(0.0, av.astype(mx.float32) + dtbv[None, :]))
            beta_all = mx.sigmoid(bgv.astype(mx.float32))
            q_scaled = (qv.astype(mx.float32) * sc_f).astype(qv.dtype)
            outs, states = [], []
            for bi in range(len(bounds) - 1):
                s, e = bounds[bi], bounds[bi + 1]
                ob, sb = mx.fast.gated_delta_update(
                    q_scaled[s:e][None],
                    kv[s:e][None],
                    vv[s:e][None],
                    alpha_all[s:e][None],
                    beta_all[s:e][None],
                    initial_state=stv[bi : bi + 1],
                )
                outs.append(ob[0].astype(qv.dtype))
                states.append(sb[0])
            return mx.concatenate(outs, axis=0), mx.stack(states, axis=0)

        return lambda: _run(q, k, v, init_state, a_log, a, dt_bias, b_gate)

    if op_id in ("06_gdn_decode_k_last", "07_gdn_mtp_k_last"):
        q, k, v, state, a_log, a, dt_bias, b_gate, scale = mx_args
        sc_f = float(scale)

        @mx.compile
        def _run(qv, kv, vv, stv, alogv, av, dtbv, bgv):
            a_exp = mx.exp(alogv)[None, None, :]
            alpha = mx.exp(-a_exp * mx.logaddexp(0.0, av.astype(mx.float32) + dtbv[None, None, :]))
            beta = mx.sigmoid(bgv.astype(mx.float32))
            q_scaled = (qv.astype(mx.float32) * sc_f).astype(qv.dtype)
            out, next_st = mx.fast.gated_delta_update(q_scaled, kv, vv, alpha, beta, initial_state=stv)
            return out.astype(qv.dtype), next_st

        return lambda: _run(q, k, v, state, a_log, a, dt_bias, b_gate)

    if op_id == "08_dsa_paged_sparse_attn":
        qn, qp, ckv, kpe, pt, topk_idx, sm_scale = mx_args
        ps = int(ckv.shape[1])
        bsz = int(qn.shape[0])
        sc_f = float(sm_scale)
        b_idx = mx.arange(bsz)[:, None]
        mx.eval(b_idx)

        @mx.compile
        def _run(qnv, qpv, ckvv, kpev, ptv, topkv, b_idxv):
            valid = topkv >= 0
            safe = mx.where(valid, topkv, 0)
            lp = safe // ps
            po = safe % ps
            pp = ptv[b_idxv, lp]
            cs = ckvv[pp, po].astype(mx.float32)
            kps = kpev[pp, po].astype(mx.float32)
            sc = (
                qnv.astype(mx.float32) @ mx.transpose(cs, (0, 2, 1))
                + qpv.astype(mx.float32) @ mx.transpose(kps, (0, 2, 1))
            ) * sc_f
            sc = mx.where(valid[:, None, :], sc, -1e38)
            return (mx.softmax(sc, axis=-1) @ cs).astype(qnv.dtype)

        return lambda: _run(qn, qp, ckv, kpe, pt, topk_idx, b_idx)

    if op_id in ("09_gqa_ragged_prefill_d128", "10_gqa_ragged_prefill_d64"):
        q, k, v, _, _, sm_scale = mx_args
        qb_list = inputs[3].to("cpu").tolist()
        kb_list = inputs[4].to("cpu").tolist()
        sc_f = float(sm_scale)

        @mx.compile
        def _run(qv, kv, vv):
            outs = []
            for b in range(len(qb_list) - 1):
                qb = mx.transpose(qv[qb_list[b] : qb_list[b + 1]], (1, 0, 2))[None]
                kb = mx.transpose(kv[kb_list[b] : kb_list[b + 1]], (1, 0, 2))[None]
                vb = mx.transpose(vv[kb_list[b] : kb_list[b + 1]], (1, 0, 2))[None]
                ob = mx.fast.scaled_dot_product_attention(qb, kb, vb, scale=sc_f, mask="causal")
                outs.append(mx.transpose(ob[0], (1, 0, 2)))
            return mx.concatenate(outs, axis=0)

        return lambda: _run(q, k, v)

    if op_id == "11_gqa_paged_decode_ps16":
        q, kc, vc, _, kv_idx, _, sm_scale = mx_args
        bounds = inputs[3].to("cpu").tolist()
        last_lens = inputs[5].to("cpu").tolist()
        ps, hkv, d = int(kc.shape[1]), int(kc.shape[2]), int(kc.shape[3])
        sc_f = float(sm_scale)

        @mx.compile
        def _run(qv, kcv, vcv, kv_idxv):
            outs = []
            for b in range(len(bounds) - 1):
                pg = kv_idxv[bounds[b] : bounds[b + 1]]
                vlen = (len(pg) - 1) * ps + int(last_lens[b])
                kb = mx.transpose(mx.reshape(kcv[pg], (-1, hkv, d))[:vlen], (1, 0, 2))[None]
                vb = mx.transpose(mx.reshape(vcv[pg], (-1, hkv, d))[:vlen], (1, 0, 2))[None]
                qb = qv[b : b + 1, :, None, :]
                ob = mx.fast.scaled_dot_product_attention(qb, kb, vb, scale=sc_f)
                outs.append(ob[0, :, 0, :])
            return mx.stack(outs, axis=0)

        return lambda: _run(q, kc, vc, kv_idx)

    if op_id == "12_mamba_ssu_decode":
        state, x, dt, a, b_ssm, c_ssm, d_skip, z, dt_bias = mx_args
        rep = int(x.shape[1]) // int(b_ssm.shape[1])

        @mx.compile
        def _step(st, xv, dtv, av, bv, cv, dv, zv, dtb):
            dt_hat = mx.logaddexp(0.0, dtv.astype(mx.float32) + dtb[None, :])
            da = mx.exp(dt_hat[:, :, None, None] * av[None, :, None, None])
            brep = mx.repeat(bv.astype(mx.float32), rep, axis=1)
            crep = mx.repeat(cv.astype(mx.float32), rep, axis=1)
            xf = xv.astype(mx.float32)
            nst = st * da + (dt_hat[:, :, None, None] * brep[:, :, None, :]) * xf[:, :, :, None]
            y = mx.sum(nst * crep[:, :, None, :], axis=-1) + dv[None, :, None] * xf
            zf = zv.astype(mx.float32)
            out = (y * (zf * mx.sigmoid(zf))).astype(xv.dtype)
            return out, nst

        return lambda: _step(state, x, dt, a, b_ssm, c_ssm, d_skip, z, dt_bias)

    if op_id == "13_fused_add_rmsnorm":
        x, residual, weight, eps = mx_args
        ef = float(eps)

        @mx.compile
        def _run(xv, rv, wv):
            r = (xv.astype(mx.float32) + rv.astype(mx.float32)).astype(xv.dtype)
            out = mx.fast.rms_norm(r, wv, ef)
            return out, r

        return lambda: _run(x, residual, weight)

    if op_id == "14_partial_rope_neox":
        q, k, cos_c, sin_c, pos_ids = mx_args

        @mx.compile
        def _rope(qv, kv, cc, sc, pids):
            c = cc[pids][:, None, :]
            s = sc[pids][:, None, :]
            qf, kf = qv.astype(mx.float32), kv.astype(mx.float32)
            qo = mx.concatenate([qf[..., :32] * c - qf[..., 32:64] * s, qf[..., 32:64] * c + qf[..., :32] * s, qf[..., 64:]], axis=-1).astype(qv.dtype)
            ko = mx.concatenate([kf[..., :32] * c - kf[..., 32:64] * s, kf[..., 32:64] * c + kf[..., :32] * s, kf[..., 64:]], axis=-1).astype(kv.dtype)
            return qo, ko

        return lambda: _rope(q, k, cos_c, sin_c, pos_ids)

    if op_id == "15_fused_linear_cross_entropy":
        hidden, weight, target, ignore_idx = mx_args
        ign = int(ignore_idx)

        @mx.compile
        def _run(hv, wv, tv):
            logits = hv.astype(mx.float32) @ wv.astype(mx.float32).T
            valid = tv != ign
            safe_t = mx.where(valid, tv, 0)
            ce = mx.fast.cross_entropy(logits, safe_t)
            return mx.sum(mx.where(valid, ce, 0.0)) / mx.maximum(mx.sum(valid.astype(mx.float32)), 1.0)

        return lambda: _run(hidden, weight, target)

    if op_id == "16_fused_linear_jsd":
        sh, sw, th, tw, labels, beta, ignore_idx = mx_args
        bf = float(beta)
        lb, l1mb = math.log(bf), math.log(1.0 - bf)
        ign = int(ignore_idx)

        @mx.compile
        def _run(shv, swv, thv, twv, lv):
            zs = shv.astype(mx.float32) @ swv.astype(mx.float32).T
            zt = thv.astype(mx.float32) @ twv.astype(mx.float32).T
            lq = zs - mx.logsumexp(zs, axis=-1, keepdims=True)
            lp = zt - mx.logsumexp(zt, axis=-1, keepdims=True)
            p, q = mx.exp(lp), mx.exp(lq)
            lm = mx.logaddexp(lp + lb, lq + l1mb)
            tp = mx.where(p > 0, p * (lp - lm), 0.0)
            tq = mx.where(q > 0, q * (lq - lm), 0.0)
            row = mx.sum(bf * tp + (1.0 - bf) * tq, axis=-1)
            valid = lv != ign
            return mx.sum(mx.where(valid, row, 0.0)) / mx.maximum(mx.sum(valid.astype(mx.float32)), 1.0)

        return lambda: _run(sh, sw, th, tw, labels)

    if op_id == "17_fused_linear_kl_div":
        sh, sw, th, tw, labels, temp, ignore_idx = mx_args
        inv_t = 1.0 / float(temp)
        t_sq = float(temp) * float(temp)
        ign = int(ignore_idx)

        @mx.compile
        def _run(shv, swv, thv, twv, lv):
            zs = (shv.astype(mx.float32) @ swv.astype(mx.float32).T) * inv_t
            zt = (thv.astype(mx.float32) @ twv.astype(mx.float32).T) * inv_t
            lq = zs - mx.logsumexp(zs, axis=-1, keepdims=True)
            lp = zt - mx.logsumexp(zt, axis=-1, keepdims=True)
            p = mx.exp(lp)
            row = mx.sum(mx.where(p > 0, p * (lp - lq), 0.0), axis=-1) * t_sq
            valid = lv != ign
            return mx.sum(mx.where(valid, row, 0.0)) / mx.maximum(mx.sum(valid.astype(mx.float32)), 1.0)

        return lambda: _run(sh, sw, th, tw, labels)

    if op_id == "18_grpo_loss":
        plogits, sids, old_lp, ref_lp, adv, mask, ceps, beta = mx_args
        ce_f, bf = float(ceps), float(beta)

        @mx.compile
        def _run(plv, sidv, oldv, refv, advv, mv):
            logp = -mx.fast.cross_entropy(plv.astype(mx.float32), sidv)
            ratio = mx.exp(logp - oldv)
            adv2 = advv[:, None]
            pg = -mx.minimum(ratio * adv2, mx.clip(ratio, 1.0 - ce_f, 1.0 + ce_f) * adv2)
            diff = refv - logp
            kl3 = mx.exp(diff) - diff - 1.0
            mf = mv.astype(mx.float32)
            return mx.sum((pg + bf * kl3) * mf) / mx.maximum(mx.sum(mf), 1.0)

        return lambda: _run(plogits, sids, old_lp, ref_lp, adv, mask)

    if op_id == "19_dpo_loss":
        cw, cl, rw, rl, wid, lid, wm, lm, beta = mx_args
        bf = float(beta)

        @mx.compile
        def _run(cwv, clv, rwv, rlv, widv, lidv, wmv, lmv):
            pw = mx.sum((-mx.fast.cross_entropy(cwv.astype(mx.float32), widv)) * wmv.astype(mx.float32), axis=-1)
            pl = mx.sum((-mx.fast.cross_entropy(clv.astype(mx.float32), lidv)) * lmv.astype(mx.float32), axis=-1)
            u = bf * ((pw - rwv) - (pl - rlv))
            return mx.mean(mx.logaddexp(0.0, -u))

        return lambda: _run(cw, cl, rw, rl, wid, lid, wm, lm)

    if op_id == "20_orpo_loss":
        cw, cl, wid, lid, wm, lm, beta = mx_args
        bf = float(beta)

        @mx.compile
        def _run(cwv, clv, widv, lidv, wmv, lmv):
            wmf, lmf = wmv.astype(mx.float32), lmv.astype(mx.float32)
            aw = mx.sum((-mx.fast.cross_entropy(cwv.astype(mx.float32), widv)) * wmf, axis=-1) / mx.maximum(mx.sum(wmf, axis=-1), 1.0)
            al = mx.sum((-mx.fast.cross_entropy(clv.astype(mx.float32), lidv)) * lmf, axis=-1) / mx.maximum(mx.sum(lmf, axis=-1), 1.0)
            sw = mx.minimum(aw, -1e-7)
            sl = mx.minimum(al, -1e-7)
            low = sw - mx.log(-mx.expm1(sw))
            lol = sl - mx.log(-mx.expm1(sl))
            return mx.mean(-aw + bf * mx.logaddexp(0.0, -(low - lol)))

        return lambda: _run(cw, cl, wid, lid, wm, lm)

    if op_id == "21_cpo_loss":
        cw, cl, wid, lid, wm, lm, beta, nll_w = mx_args
        bf, nf = float(beta), float(nll_w)

        @mx.compile
        def _run(cwv, clv, widv, lidv, wmv, lmv):
            wmf, lmf = wmv.astype(mx.float32), lmv.astype(mx.float32)
            sw = mx.sum((-mx.fast.cross_entropy(cwv.astype(mx.float32), widv)) * wmf, axis=-1)
            sl = mx.sum((-mx.fast.cross_entropy(clv.astype(mx.float32), lidv)) * lmf, axis=-1)
            pref = mx.logaddexp(0.0, -bf * (sw - sl))
            nll = -sw / mx.maximum(mx.sum(wmf, axis=-1), 1.0)
            return mx.mean(pref + nf * nll)

        return lambda: _run(cw, cl, wid, lid, wm, lm)

    if op_id == "22_simpo_loss":
        cw, cl, wid, lid, wm, lm, beta, gamma = mx_args
        bf, gf = float(beta), float(gamma)

        @mx.compile
        def _run(cwv, clv, widv, lidv, wmv, lmv):
            wmf, lmf = wmv.astype(mx.float32), lmv.astype(mx.float32)
            aw = mx.sum((-mx.fast.cross_entropy(cwv.astype(mx.float32), widv)) * wmf, axis=-1) / mx.maximum(mx.sum(wmf, axis=-1), 1.0)
            al = mx.sum((-mx.fast.cross_entropy(clv.astype(mx.float32), lidv)) * lmf, axis=-1) / mx.maximum(mx.sum(lmf, axis=-1), 1.0)
            return mx.mean(mx.logaddexp(0.0, -(bf * (aw - al) - gf)))

        return lambda: _run(cw, cl, wid, lid, wm, lm)

    if op_id == "23_kto_loss":
        plogits, ref_lp, tids, mask, is_des, kl_ref, beta, dw, uw = mx_args
        z0 = max(0.0, float(kl_ref))
        bf, df, uf = float(beta), float(dw), float(uw)

        @mx.compile
        def _run(plv, refv, tidv, mv, desv):
            mf = mv.astype(mx.float32)
            pi_lp = mx.sum((-mx.fast.cross_entropy(plv.astype(mx.float32), tidv)) * mf, axis=-1)
            lr = pi_lp - refv
            dl = df * (1.0 - mx.sigmoid(bf * (lr - z0)))
            ul = uf * (1.0 - mx.sigmoid(bf * (z0 - lr)))
            return mx.mean(mx.where(desv != 0, dl, ul))

        return lambda: _run(plogits, ref_lp, tids, mask, is_des)

    if op_id == "24_cross_entropy_zloss_smooth":
        logits, target, ignore_idx, eps, z_scale, softcap = mx_args
        sc, ef, zf = float(softcap), float(eps), float(z_scale)
        ign = int(ignore_idx)

        @mx.compile
        def _run(zv, tv):
            z = zv.astype(mx.float32)
            if sc > 0.0:
                z = sc * mx.tanh(z / sc)
            lse = mx.logsumexp(z, axis=-1)
            valid = tv != ign
            safe_t = mx.where(valid, tv, 0)
            picked = mx.take_along_axis(z, safe_t[:, None], axis=-1)[:, 0]
            nll = lse - picked
            smooth = lse - mx.mean(z, axis=-1)
            tl = (1.0 - ef) * nll + ef * smooth + zf * (lse * lse)
            return mx.sum(mx.where(valid, tl, 0.0)) / mx.maximum(mx.sum(valid.astype(mx.float32)), 1.0)

        return lambda: _run(logits, target)

    if op_id == "25_jsd_loss":
        log_q, log_p, labels, beta, ignore_idx = mx_args
        bf = float(beta)
        lb, l1mb = math.log(bf), math.log(1.0 - bf)
        ign = int(ignore_idx)

        @mx.compile
        def _run(lqv, lpv, lv):
            lq, lp = lqv.astype(mx.float32), lpv.astype(mx.float32)
            p, q = mx.exp(lp), mx.exp(lq)
            lm = mx.logaddexp(lp + lb, lq + l1mb)
            tp = mx.where(p > 0, p * (lp - lm), 0.0)
            tq = mx.where(q > 0, q * (lq - lm), 0.0)
            row = mx.sum(bf * tp + (1.0 - bf) * tq, axis=-1)
            valid = lv != ign
            return mx.sum(mx.where(valid, row, 0.0)) / mx.maximum(mx.sum(valid.astype(mx.float32)), 1.0)

        return lambda: _run(log_q, log_p, labels)

    if op_id == "26_kl_div_loss":
        log_q, log_p, labels, ignore_idx = mx_args
        ign = int(ignore_idx)

        @mx.compile
        def _run(lqv, lpv, lv):
            lq, lp = lqv.astype(mx.float32), lpv.astype(mx.float32)
            p = mx.exp(lp)
            row = mx.sum(mx.where(p > 0, p * (lp - lq), 0.0), axis=-1)
            valid = lv != ign
            return mx.sum(mx.where(valid, row, 0.0)) / mx.maximum(mx.sum(valid.astype(mx.float32)), 1.0)

        return lambda: _run(log_q, log_p, labels)

    if op_id == "27_tvd_loss":
        p, q, labels, ignore_idx = mx_args
        ign = int(ignore_idx)

        @mx.compile
        def _run(pv, qv, lv):
            row = 0.5 * mx.sum(mx.abs(pv.astype(mx.float32) - qv.astype(mx.float32)), axis=-1)
            valid = lv != ign
            return mx.sum(mx.where(valid, row, 0.0)) / mx.maximum(mx.sum(valid.astype(mx.float32)), 1.0)

        return lambda: _run(p, q, labels)

    if op_id == "28_sparsemax":
        (x,) = mx_args
        d = int(x.shape[-1])
        k_vec = mx.arange(1, d + 1, dtype=mx.float32)[None, :]
        mx.eval(k_vec)

        @mx.compile
        def _run(xv, kv):
            xf = xv.astype(mx.float32)
            zs = -mx.sort(-xf, axis=-1)
            zc = mx.cumsum(zs, axis=-1)
            sup = (1.0 + kv * zs) > zc
            kz = mx.sum(sup.astype(mx.int32), axis=-1, keepdims=True)
            ts = mx.take_along_axis(zc, kz - 1, axis=-1)
            tau = (ts - 1.0) / kz.astype(mx.float32)
            return mx.maximum(xf - tau, 0.0).astype(xv.dtype)

        return lambda: _run(x, k_vec)

    if op_id == "29_qwen2vl_mrope_3d":
        q, k, cos, sin = mx_args

        @mx.compile
        def _mrope(qv, kv, cv, sv):
            cm = mx.concatenate([cv[0, ..., 0:16], cv[1, ..., 16:40], cv[2, ..., 40:64], cv[0, ..., 64:80], cv[1, ..., 80:104], cv[2, ..., 104:128]], axis=-1)[:, :, None, :]
            sm = mx.concatenate([sv[0, ..., 0:16], sv[1, ..., 16:40], sv[2, ..., 40:64], sv[0, ..., 64:80], sv[1, ..., 80:104], sv[2, ..., 104:128]], axis=-1)[:, :, None, :]
            qf, kf = qv.astype(mx.float32), kv.astype(mx.float32)
            qr = mx.concatenate([-qf[..., 64:], qf[..., :64]], axis=-1)
            kr = mx.concatenate([-kf[..., 64:], kf[..., :64]], axis=-1)
            return (qf * cm + qr * sm).astype(qv.dtype), (kf * cm + kr * sm).astype(kv.dtype)

        return lambda: _mrope(q, k, cos, sin)

    if op_id == "30_llama4_rope":
        q, k, fc, fs = mx_args

        @mx.compile
        def _l4rope(qv, kv, c, s):
            c4, s4 = c[:, :, None, :], s[:, :, None, :]
            qf, kf = qv.astype(mx.float32), kv.astype(mx.float32)
            qe, qo = qf[..., 0::2], qf[..., 1::2]
            ke, ko = kf[..., 0::2], kf[..., 1::2]
            qout = mx.reshape(mx.stack([qe * c4 - qo * s4, qe * s4 + qo * c4], axis=-1), qv.shape).astype(qv.dtype)
            kout = mx.reshape(mx.stack([ke * c4 - ko * s4, ke * s4 + ko * c4], axis=-1), kv.shape).astype(kv.dtype)
            return qout, kout

        return lambda: _l4rope(q, k, fc, fs)

    if op_id == "31_dynamic_tanh_dyt":
        x, alpha, weight, bias = mx_args

        @mx.compile
        def _dyt(xv, av, wv, bv):
            return (mx.tanh(xv.astype(mx.float32) * av.astype(mx.float32)) * wv.astype(mx.float32) + bv.astype(mx.float32)).astype(xv.dtype)

        return lambda: _dyt(x, alpha, weight, bias)

    if op_id == "32_modulated_rmsnorm":
        x, weight, smod, shmod, eps = mx_args
        ef = float(eps)

        @mx.compile
        def _mrms(xv, wv, sm, shm):
            normed = mx.fast.rms_norm(xv.astype(mx.float32), None, ef)
            gain = (1.0 + wv.astype(mx.float32)[None, None, :]) * (1.0 + sm.astype(mx.float32)[:, None, :])
            return (normed * gain + shm.astype(mx.float32)[:, None, :]).astype(xv.dtype)

        return lambda: _mrms(x, weight, smod, shmod)

    if op_id == "33_geglu":
        a, b = mx_args
        k0 = math.sqrt(2.0 / math.pi)

        @mx.compile
        def _geglu(av, bv):
            af, bf = av.astype(mx.float32), bv.astype(mx.float32)
            g = 0.5 * af * (1.0 + mx.tanh(k0 * (af + 0.044715 * af * af * af)))
            return (g * bf).astype(av.dtype)

        return lambda: _geglu(a, b)

    if op_id == "34_multi_token_attention":
        scores, cw, cb = mx_args
        _, heads, lq, lk = scores.shape
        kq, kk = int(cw.shape[2]), int(cw.shape[3])
        causal = mx.arange(lk)[None, :] <= mx.arange(lq)[:, None]
        cw_nhwc = mx.transpose(cw.astype(mx.float32), (0, 2, 3, 1))
        cb_f = cb.astype(mx.float32)
        mx.eval(causal, cw_nhwc, cb_f)

        @mx.compile
        def _run(sv, cwv, cbv, cv):
            sf = mx.where(cv[None, None, :, :], sv.astype(mx.float32), 0.0)
            sp = mx.pad(sf, [(0, 0), (0, 0), (kq - 1, 0), (kk - 1, 0)])
            sp_nhwc = mx.transpose(sp, (0, 2, 3, 1))
            sc_nhwc = mx.conv2d(sp_nhwc, cwv, groups=int(heads)) + cbv[None, None, None, :]
            sc = mx.transpose(sc_nhwc, (0, 3, 1, 2))
            sm = mx.where(cv[None, None, :, :], sc, -1e38)
            return mx.softmax(sm, axis=-1).astype(sv.dtype)

        return lambda: _run(scores, cw_nhwc, cb_f, causal)

    raise KeyError(f"Unsupported MLX baseline op_id: {op_id}")


def mlx_output_to_numpy(out: Any) -> Any:
    import mlx.core as mx

    if isinstance(out, (tuple, list)):
        mx.eval(*out)
        return tuple(np.array(o.astype(mx.float32)) for o in out)
    mx.eval(out)
    return np.array(out.astype(mx.float32))
