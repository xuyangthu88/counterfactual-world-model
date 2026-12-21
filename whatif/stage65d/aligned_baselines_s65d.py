"""Stage 65d Phase 2A: Budget-Aligned & Matched-Fork-Data External World-Model Baselines (`CF-JEPA`, `LeWM`, `Fork-JEPA`).

Closes ALL Stage 65 external baseline alignment gaps cleanly WITHOUT touching `whatif/stage65/` or `ab_v92_no_inv`:
  1. Exact Optimizer-Update & Effective-Batch Parity with `ab_v92_no_inv`:
       - Main model `ab_v92_no_inv`: `steps=5000` optimizer updates, `bs_per_dom=8 × 8 domains × grad_accum=2 = 128` roots/update
         (`640,000` total root draws over 8 × 8,192 = 65,536 training roots = 9.766 epochs).
       - ALL aligned baselines (`cf_jepa_s65d_5k`, `lewm_s65d_5k`, `fork_jepa_s65d_5k_matched`,
         `fork_jepa_s65d_5k_matched_lam1`): `steps=5000` optimizer updates, `bs_per_dom=16 × 8 domains × grad_accum=1 = 128`
         roots/update (`640,000` total root draws, exact same Stage 65 8-way-disjoint `data/stage65/*_{train,val,test}.pt`).
       - Evaluates validation every `400` optimizer updates (`400, 800, ..., 4800, 5000`) matching `ab_v92_no_inv`,
         recording `val_curve` (native val loss and `val_l_fork`, keeping strictly val-loss-only checkpoint selection;
         full val/test `Passive_PosEff_R2` and test probes are computed in `evaluate_aligned_baselines_s65d`).
       - Uses the EXACT same root sampling RNG (`seed + 10007`) and `2 x (bs_per_dom=8)` microbatch draw order as
         `ab_v92_no_inv`, achieving bit-exact `batch_sha256` root-sampling parity at `seed=6501, steps=5000`!
  2. Matched Accessible Forked Environment Steps for `Fork-JEPA`:
       - Exact same accessible training transitions as `ab_v92_no_inv` on `data/stage65/*_train.pt`:
         ALL `K=3` branches (`k=0` factual + `k=1, 2` forked) × ALL `H=5` blocks (`982,158` valid blocks = `4,910,790`
         future native env steps, of which `3,273,255` are forked env steps on `k in {1, 2}`).
       - `L_pred`, `L_sig`, `L_look` sample valid 4-frame clips across ALL `K=3` branches (instead of discarding `k=1,2`
         continuation blocks 1..4!).
       - `L_fork` rolls out ONLY valid branch-horizon entries (`valid_step_fut > 0.5`) autoregressively across `H=1..5`
         and encodes ONLY valid target frames (`valid_step_fut > 0.5`), guaranteeing ZERO invalid/post-termination
         frame ever enters `encode_obs`, `predict_window`, or `BatchNorm1d`!
       - Runs BOTH paper weight `lam_fork=0.01` (`fork_jepa_s65d_5k_matched`) AND strong counterfactual weight
         `lam_fork=1.0` (`fork_jepa_s65d_5k_matched_lam1`) to transparently separate data-parity vs loss-weight effects!
       - Phase-2 frozen linear `RidgeCV` readout (`FrozenRidgeStateDecoderS63`) fit strictly on frozen TRAIN latents
         (0.0 backbone drift!) covering all 3 branches and multi-step rollout horizons `h in {0, 2, 4}` (for Fork-JEPA)
         or factual branch `h in {0, 2, 4}` (for LeWM), preventing H1-only readout covariate shift at H5.
  3. Complete, Transparent Sampling & Supervision Accounting Table recorded in every checkpoint and evaluation JSON.
"""
import argparse
import hashlib
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, MAX_OBS_DIM, OFFICIAL_DOMAINS_S54
from whatif.stage55.fork_jepa_s55 import OfficialLeWMSIGReg
from whatif.stage57.official_envs_s57 import BLOCK_FLAT_DIM_S57
from whatif.stage59.fork_jepa_s59 import PaperAlignedJEPAS59, flatten_action_block
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.baselines_s63 import (
    FrozenRidgeStateDecoderS63,
    compute_cf_jepa_factual_loss_s63,
    fit_jepa_norms_s63,
)
from whatif.stage63.train_and_eval_s63 import (
    _sample_balanced_batch_s63,
    compute_decomposed_metrics_s63,
)
from whatif.stage65.ablation_loss_s65 import _extra_subject_rmses, load_any_v92_model
from whatif.stage65.baselines_s65 import (
    PaperAlignedCFJEPAS65,
    rollout_jepa_grouped_s65,
)
from whatif.stage65.collect_official_s65 import RES_S65
from whatif.stage65.train_and_eval_s65 import (
    compute_mid_probes_s65,
    load_split_all8_s65,
    predict_cf_jepa_split_s65,
    predict_jepa_split_s65,
    predict_whatif_v92_split,
)

RES_S65D = ROOT / 'results/stage65d'
MAIN_REF_BATCH_SHA256_S65 = '29104094e928ec55fcfcee93e33b8785f1fec093be986c16f5c7803fdb94199b'

ALIGNED_BASELINES_S65D = {
    'cf_jepa_s65d_5k': dict(
        family='cf_jepa',
        steps=5000,
        bs_per_dom=16,
        grad_accum=1,
        lr=3e-4,
        wd=0.3,
        grad_clip=1.0,
        use_fork=False,
        accessible_branches=(0,),
        fork_horizons=(),
        fork_pairs=(),
        supervision_summary='Factual-only 1-step scaled displacement MSE on k=0 (H=1..5 clips); 0 forked env steps (verbatim CF-JEPA premise).',
    ),
    'lewm_s65d_5k': dict(
        family='lewm',
        steps=5000,
        bs_per_dom=16,
        grad_accum=1,
        lr=2e-4,
        wd=1e-3,
        grad_clip=0.5,
        use_fork=False,
        lam_sig=0.09,
        lam_fork=0.0,
        lam_look=0.0,
        accessible_branches=(0,),
        fork_horizons=(),
        fork_pairs=(),
        supervision_summary='Factual-only latent MSE + SIGReg (lam_sig=0.09) on k=0 (H=1..5 clips); 0 forked env steps (verbatim LeWM premise).',
    ),
    'fork_jepa_s65d_5k_matched': dict(
        family='fork_jepa',
        steps=5000,
        bs_per_dom=16,
        grad_accum=1,
        lr=2e-4,
        wd=1e-3,
        grad_clip=0.5,
        use_fork=True,
        lam_sig=0.09,
        lam_fork=0.01,
        lam_look=1.0,
        accessible_branches=(0, 1, 2),
        fork_horizons=(0, 1, 2, 3, 4),
        fork_pairs=((0, 1), (0, 2), (1, 2)),
        supervision_summary='Matched-fork-budget Fork-JEPA (paper weight lam_fork=0.01, lam_look=1.0, lam_sig=0.09): L_pred/L_sig/L_look over ALL K=3 branches + L_fork over ALL pairs {(0,1),(0,2),(1,2)} & ALL valid horizons H=1..5 (same ~3.27M forked env steps as ab_v92_no_inv).',
    ),
    'fork_jepa_s65d_5k_matched_lam1': dict(
        family='fork_jepa',
        steps=5000,
        bs_per_dom=16,
        grad_accum=1,
        lr=2e-4,
        wd=1e-3,
        grad_clip=0.5,
        use_fork=True,
        lam_sig=0.09,
        lam_fork=1.0,
        lam_look=1.0,
        accessible_branches=(0, 1, 2),
        fork_horizons=(0, 1, 2, 3, 4),
        fork_pairs=((0, 1), (0, 2), (1, 2)),
        supervision_summary='Matched-fork-budget Fork-JEPA (strong weight lam_fork=1.0, lam_look=1.0, lam_sig=0.09): L_pred/L_sig/L_look over ALL K=3 branches + L_fork over ALL pairs {(0,1),(0,2),(1,2)} & ALL valid horizons H=1..5 (same ~3.27M forked env steps as ab_v92_no_inv).',
    ),
}

ALIGNED_BASELINE_VARIANTS_S65D = ALIGNED_BASELINES_S65D
KEYS_B_S65D = ('obs_hist', 'act_hist_raw', 'hist_valid', 'a_raw_seq', 'obs_fut', 'valid_step_fut', 'obs_mask', 'domain_id')


def _sample_main_aligned_128_batch_s65d(train_data: dict, rng_batch, dev: torch.device, h_batch):
    """Draw 128 roots in the EXACT 2 x (bs_per_dom=8) order used by `ab_v92_no_inv` (`seed + 10007`)."""
    b1, idx1 = _sample_balanced_batch_s63(train_data, 8, rng_batch, dev, keys=KEYS_B_S65D)
    h_batch.update(json.dumps(idx1, separators=(',', ':')).encode('utf-8'))
    b2, idx2 = _sample_balanced_batch_s63(train_data, 8, rng_batch, dev, keys=KEYS_B_S65D)
    h_batch.update(json.dumps(idx2, separators=(',', ':')).encode('utf-8'))
    return {k: torch.cat([b1[k], b2[k]], dim=0) for k in KEYS_B_S65D}


def _rollout_jepa_valid_only_s65d(
    model: PaperAlignedJEPAS59,
    obs_hist: torch.Tensor,
    act_hist_raw: torch.Tensor,
    a_seq_raw_5d: torch.Tensor,
    obs_mask: torch.Tensor,
    dom_id: torch.Tensor,
    valid_step_fut: torch.Tensor,
    hist_valid=None,
):
    """Valid-only autoregressive latent rollout for `L_fork`: NEVER feeds invalid/post-termination frames into `BatchNorm1d`!

    At every horizon `hi = 0..H-1`, filters to ONLY active rows `valid_step_fut[:, :, hi] > 0.5` before calling
    `model.predict_window(...)`, preserving full autograd gradients on all valid predictions while ensuring zero
    invalid/post-termination sample ever touches `BatchNorm1d` batch statistics or running buffers.
    """
    b, k_cnt, h_len = a_seq_raw_5d.shape[:3]
    bk = b * k_cnt
    a_hist_f = flatten_action_block(act_hist_raw)
    a_seq_f = flatten_action_block(a_seq_raw_5d)

    if hist_valid is not None:
        t_lens = (hist_valid > 0.5).sum(dim=-1).clamp(1, model.history_size)
        same_t = bool((t_lens == t_lens[0]).all().item())
        t_init = int(t_lens[0].item()) if same_t else model.history_size
    else:
        same_t = True
        t_init = model.history_size

    if same_t and t_init < model.history_size:
        h_init = model.encode_obs(obs_hist[:, -t_init:], obs_mask, dom_id)
        a_init = a_hist_f[:, -(t_init - 1):] if t_init > 1 else a_hist_f[:, :0]
    else:
        h_init = model.encode_obs(obs_hist, obs_mask, dom_id)
        a_init = a_hist_f
        t_init = model.history_size

    h_buf = h_init[:, None].expand(b, k_cnt, t_init, model.embed_dim).reshape(bk, t_init, model.embed_dim)
    a_prev = a_init[:, None].expand(b, k_cnt, t_init - 1, model.act_dim).reshape(bk, t_init - 1, model.act_dim)
    dom_bk = dom_id[:, None].expand(b, k_cnt).reshape(bk)
    a_flat = a_seq_f.reshape(bk, h_len, model.act_dim)
    v_bk = (valid_step_fut > 0.5).reshape(bk, h_len)

    h_preds = []
    for hi in range(h_len):
        a_cur = a_flat[:, hi:hi + 1]
        a_win = torch.cat([a_prev, a_cur], dim=1)[:, -model.history_size:]
        h_win = h_buf[:, -model.history_size:]
        act_m = v_bk[:, hi]
        n_act = int(act_m.sum().item())
        if n_act >= 2 or (n_act == 1 and (not model.training)):
            h_next_act = model.predict_window(h_win[act_m], a_win[act_m], dom_bk[act_m])[:, -1]
            h_next = h_buf.new_zeros((bk, model.embed_dim), dtype=h_next_act.dtype)
            h_next = h_next.masked_scatter(act_m.unsqueeze(-1).expand_as(h_next), h_next_act)
        else:
            h_next = h_buf.new_zeros((bk, model.embed_dim))
        h_preds.append(h_next)
        h_buf = torch.cat([h_buf, h_next[:, None]], dim=1)[:, -model.history_size:]
        a_prev = torch.cat([a_prev, a_cur], dim=1)[:, -(model.history_size - 1):]

    return torch.stack(h_preds, dim=1).unflatten(0, (b, k_cnt))


@torch.no_grad()
def _encode_valid_obs_fut_no_bn_pollute_s65d(
    model: PaperAlignedJEPAS59,
    obs_fut: torch.Tensor,
    obs_mask: torch.Tensor,
    dom_id: torch.Tensor,
    valid_step_fut: torch.Tensor,
):
    """Encode ONLY valid `obs_fut` frames (`valid_step_fut > 0.5`) without touching `BatchNorm1d` running stats!"""
    b, k_cnt, h_len, d_obs = obs_fut.shape
    v_flat = (valid_step_fut > 0.5).reshape(-1)
    n_val = int(v_flat.sum().item())
    out_flat = obs_fut.new_zeros((b * k_cnt * h_len, model.embed_dim))
    if n_val == 0:
        return out_flat.reshape(b, k_cnt, h_len, model.embed_dim)

    o_sel = obs_fut.reshape(-1, d_obs)[v_flat]
    om_sel = obs_mask[:, None, None, :].expand(b, k_cnt, h_len, d_obs).reshape(-1, d_obs)[v_flat]
    dom_sel = dom_id[:, None, None].expand(b, k_cnt, h_len).reshape(-1)[v_flat]

    # Temporarily disable `track_running_stats` on `projector` BN during stop-grad target encoding so:
    # (1) zero invalid/post-termination frames ever enter BN, (2) zero double-counting of running stats,
    # and (3) zero in-place buffer mutation after `h_clips` autograd graph capture!
    bn_mods = [m for m in model.projector.modules() if isinstance(m, nn.BatchNorm1d)]
    saved_trs = [m.track_running_stats for m in bn_mods]
    was_train = [m.training for m in bn_mods]
    for m in bn_mods:
        m.track_running_stats = False
        if n_val == 1:
            m.eval()
    try:
        h_sel = model.encode_obs(o_sel, om_sel, dom_sel)
    finally:
        for m, trs, wt in zip(bn_mods, saved_trs, was_train):
            m.track_running_stats = trs
            m.train(wt)

    out_flat = out_flat.to(h_sel.dtype)
    out_flat[v_flat] = h_sel
    return out_flat.reshape(b, k_cnt, h_len, model.embed_dim)


def compute_dataset_step_accounting_s65d(train_data: dict) -> dict:
    """Compute exact valid blocks & native env steps in `data/stage65/*_train.pt` split by factual (k=0) vs forked (k=1,2)."""
    per_dom = {}
    tot_roots, tot_fact_blk, tot_fork_blk, tot_fork_h1_blk = 0, 0, 0, 0
    for dom in OFFICIAL_DOMAINS_S54:
        d = train_data[dom]
        v = (d['valid_step_fut'] > 0.5)
        n_r = int(v.shape[0])
        fb = int(v[:, 0].sum().item())
        kb = int(v[:, 1:].sum().item())
        kh1 = int(v[:, 1:, 0].sum().item())
        tot_roots += n_r
        tot_fact_blk += fb
        tot_fork_blk += kb
        tot_fork_h1_blk += kh1
        per_dom[dom] = dict(
            n_roots=n_r,
            factual_valid_blocks=fb,
            factual_native_steps=fb * BLOCK_STEPS_S59,
            forked_h1_valid_blocks=kh1,
            forked_h1_native_steps=kh1 * BLOCK_STEPS_S59,
            forked_all_h1_h5_valid_blocks=kb,
            forked_all_h1_h5_native_steps=kb * BLOCK_STEPS_S59,
            total_valid_blocks=fb + kb,
            total_native_steps=(fb + kb) * BLOCK_STEPS_S59,
        )
    return dict(
        total_roots=tot_roots,
        factual_valid_blocks=tot_fact_blk,
        factual_native_steps=tot_fact_blk * BLOCK_STEPS_S59,
        forked_h1_valid_blocks=tot_fork_h1_blk,
        forked_h1_native_steps=tot_fork_h1_blk * BLOCK_STEPS_S59,
        forked_all_h1_h5_valid_blocks=tot_fork_blk,
        forked_all_h1_h5_native_steps=tot_fork_blk * BLOCK_STEPS_S59,
        total_valid_blocks=tot_fact_blk + tot_fork_blk,
        total_native_steps=(tot_fact_blk + tot_fork_blk) * BLOCK_STEPS_S59,
        per_domain=per_dom,
    )


@torch.no_grad()
def fit_jepa_norms_matched_branches_s65d(model: PaperAlignedJEPAS59, train_data: dict, use_all_branches: bool):
    """Fit train-only obs & action norms strictly on `train` split (all K=3 branches if matched Fork-JEPA, k=0 if LeWM)."""
    n_dom = len(OFFICIAL_DOMAINS_S54)
    obs_m = torch.zeros(n_dom, MAX_OBS_DIM)
    obs_s = torch.ones(n_dom, MAX_OBS_DIM)
    act_m = torch.zeros(n_dom, BLOCK_FLAT_DIM_S57)
    act_s = torch.ones(n_dom, BLOCK_FLAT_DIM_S57)
    act_mk = torch.zeros(n_dom, BLOCK_FLAT_DIM_S57)

    for dom, d in train_data.items():
        did = DOMAIN_TO_ID[dom]
        om = d['obs_mask'][0] > 0.5
        if use_all_branches:
            v_o = d['valid_step_fut'] > 0.5
            o_fut_sel = d['obs_fut'].float()[v_o].reshape(-1, MAX_OBS_DIM)
            a_fut_sel = flatten_action_block(d['a_raw_seq'].float())[v_o].reshape(-1, BLOCK_FLAT_DIM_S57)
        else:
            v_o = d['valid_step_fut'][:, 0] > 0.5
            o_fut_sel = d['obs_fut'][:, 0].float()[v_o].reshape(-1, MAX_OBS_DIM)
            a_fut_sel = flatten_action_block(d['a_raw_seq'][:, 0].float())[v_o].reshape(-1, BLOCK_FLAT_DIM_S57)

        o_all = torch.cat([d['obs_hist'].float().reshape(-1, MAX_OBS_DIM), o_fut_sel], dim=0)
        obs_m[did] = o_all.mean(dim=0) * om.float()
        obs_s[did] = torch.where(om, o_all.std(dim=0).clamp_min(1e-3), torch.ones(MAX_OBS_DIM))

        a_h = flatten_action_block(d['act_hist_raw'].float()).reshape(-1, BLOCK_FLAT_DIM_S57)
        a_all = torch.cat([a_h, a_fut_sel], dim=0)
        am_raw = d['act_block_mask'][0]
        if am_raw.ndim == 3:
            am_raw = am_raw[0]
        am = am_raw.float().reshape(-1)
        act_m[did] = a_all.mean(dim=0) * am
        act_s[did] = torch.where(am > 0.5, a_all.std(dim=0).clamp_min(0.10), torch.ones_like(am))
        act_mk[did] = am

    model.set_obs_norm(obs_m, obs_s)
    model.set_act_norm(act_m, act_s, act_mk)


def compute_matched_jepa_loss_s65d(
    model: PaperAlignedJEPAS59,
    sigreg_mod: OfficialLeWMSIGReg,
    batch: dict,
    use_fork: bool = True,
    lam_sig: float = 0.09,
    lam_fork: float = 0.01,
    lam_look: float = 1.0,
    return_parts: bool = False,
):
    """Exact LeWM (factual k=0) OR Matched-Fork-Budget Fork-JEPA (ALL K=3 branches & ALL valid H=1..5 pairs).

    For `use_fork=True`:
      1. `L_pred`, `L_sig`, `L_look`: trains on 4-frame clips drawn across ALL `K=3` branches (`k in {0, 1, 2}`),
         giving Fork-JEPA access to 100% of the same `~4.91M` future env steps (`~3.27M` forked steps) as `ab_v92_no_inv`!
      2. `L_fork`: autoregressive latent rollout over ALL `K=3` branches and ALL `H=5` blocks (preserving gradients
         through predicted latents `h_pred`, stopping gradient ONLY on encoded targets `dh_true.detach()` per Alg. S2!),
         supervising ALL 3 pairs `(0,1), (0,2), (1,2)` masked by `valid_step_fut` across `H=1..5`!
    """
    obs_hist = batch['obs_hist']                           # (B, 3, 84)
    act_hist_raw = flatten_action_block(batch['act_hist_raw'])  # (B, 2, 45)
    a_raw_seq_5d = batch['a_raw_seq']                      # (B, 3, 5, 5, 9)
    a_raw_seq = flatten_action_block(a_raw_seq_5d)         # (B, 3, 5, 45)
    obs_fut = batch['obs_fut']                             # (B, 3, 5, 84)
    obs_mask = batch['obs_mask']                           # (B, 84)
    dom_id = batch['domain_id']                            # (B,)
    v_step = batch['valid_step_fut']                       # (B, 3, 5)
    hist_valid = batch.get('hist_valid', None)

    b, k_cnt, h_len = obs_fut.shape[:3]
    ar_b = torch.arange(b, device=obs_hist.device)

    if use_fork:
        # Sample valid 4-frame clips across ALL K=3 branches so Fork-JEPA trains on all ~4.91M env steps!
        o_clips_list, a_clips_list = [], []
        for ki in range(k_cnt):
            o_br = torch.cat([obs_hist, obs_fut[:, ki]], dim=1)          # (B, 8, 84)
            a_br = torch.cat([act_hist_raw, a_raw_seq[:, ki]], dim=1)    # (B, 7, 45)
            n_val_k = v_step[:, ki].sum(dim=-1).long().clamp(min=1, max=h_len)
            if model.training:
                starts = (torch.rand((b,), device=obs_hist.device) * n_val_k.float()).long().clamp(min=0)
                o_c = torch.stack([o_br[ar_b, starts + s] for s in range(4)], dim=1)
                a_c = torch.stack([a_br[ar_b, starts + s] for s in range(3)], dim=1)
            else:
                o_c = o_br[:, :4]
                a_c = a_br[:, :3]
            o_clips_list.append(o_c)
            a_clips_list.append(a_c)
        o_clips = torch.cat(o_clips_list, dim=0)                         # (3B, 4, 84)
        a_clips = torch.cat(a_clips_list, dim=0)                         # (3B, 3, 45)
        om_clips = obs_mask.repeat(k_cnt, 1)
        dom_clips = dom_id.repeat(k_cnt)
    else:
        # Factual-only k=0 (verbatim LeWM)
        o_beh = torch.cat([obs_hist, obs_fut[:, 0]], dim=1)
        a_beh = torch.cat([act_hist_raw, a_raw_seq[:, 0]], dim=1)
        n_val_k0 = v_step[:, 0].sum(dim=-1).long().clamp(min=1, max=h_len)
        if model.training:
            starts = (torch.rand((b,), device=obs_hist.device) * n_val_k0.float()).long().clamp(min=0)
            o_clips = torch.stack([o_beh[ar_b, starts + s] for s in range(4)], dim=1)
            a_clips = torch.stack([a_beh[ar_b, starts + s] for s in range(3)], dim=1)
        else:
            o_clips = o_beh[:, :4]
            a_clips = a_beh[:, :3]
        om_clips = obs_mask
        dom_clips = dom_id

    h_clips = model.encode_obs(o_clips, om_clips, dom_clips)
    h_pred = model.predict_window(h_clips[:, :3], a_clips, dom_clips)
    l_pred = F.mse_loss(h_pred, h_clips[:, 1:])

    sig_terms = []
    for d_val in dom_clips.unique():
        sel = (dom_clips == d_val)
        n_d = int(sel.sum().item())
        if n_d >= 4:
            sig_terms.append(sigreg_mod(h_clips[sel].transpose(0, 1)) * (128.0 / float(n_d)))
    l_sig = torch.stack(sig_terms).mean() if sig_terms else sigreg_mod(h_clips.transpose(0, 1))

    if not use_fork:
        loss = l_pred + float(lam_sig) * l_sig
        return (loss, dict(l_pred=l_pred, l_sig=l_sig)) if return_parts else loss

    # Verbatim Fork-JEPA Alg. S2 predecessor lookback (now spanning all K=3 branches!)
    if float(lam_look) > 0.0 and model.with_lookback:
        l_look = (
            F.mse_loss(model.lookback_predecessor(h_clips[:, 1:], a_clips, dom_clips), h_clips[:, :3])
            + F.mse_loss(model.lookback_predecessor(h_clips[:, 2:], a_clips[:, 1:], dom_clips), h_clips[:, 1:3])
        )
    else:
        l_look = l_pred.new_zeros(())

    # Matched-fork-budget multi-horizon L_fork across ALL 3 pairs {(0,1),(0,2),(1,2)} & ALL valid horizons H=1..5!
    # Preserves exact Fork-JEPA Alg. S2 stop-grad rule: gradient flows through `h_pred_seq` & context encoder,
    # stopped ONLY on encoded target differences `dh_true.detach()`, and NEVER feeds any invalid/post-termination
    # frame into `encode_obs`, `predict_window`, or `BatchNorm1d`!
    h_pred_seq = _rollout_jepa_valid_only_s65d(
        model, obs_hist, batch['act_hist_raw'], a_raw_seq_5d, obs_mask, dom_id, v_step, hist_valid=hist_valid,
    )  # (B, 3, 5, D) with grad on valid rows only!
    h_true_seq = _encode_valid_obs_fut_no_bn_pollute_s65d(model, obs_fut, obs_mask, dom_id, v_step).detach()

    pa = torch.tensor([0, 0, 1], device=obs_hist.device, dtype=torch.long)
    pb = torch.tensor([1, 2, 2], device=obs_hist.device, dtype=torch.long)
    dh_pred = h_pred_seq[:, pa] - h_pred_seq[:, pb]                  # (B, 3, 5, D)
    dh_true = (h_true_seq[:, pa] - h_true_seq[:, pb]).detach()       # (B, 3, 5, D)
    vp = ((v_step[:, pa] > 0.5) & (v_step[:, pb] > 0.5)).to(dh_pred.dtype)  # (B, 3, 5)
    err_sq = (dh_pred - dh_true).pow(2).mean(dim=-1)                 # (B, 3, 5)
    l_fork = (err_sq * vp).sum() / vp.sum().clamp_min(1.0)
    l_fork_h1 = (err_sq[:, :, 0] * vp[:, :, 0]).sum() / vp[:, :, 0].sum().clamp_min(1.0)
    l_fork_h25 = (err_sq[:, :, 1:] * vp[:, :, 1:]).sum() / vp[:, :, 1:].sum().clamp_min(1.0)

    loss = l_pred + float(lam_sig) * l_sig + float(lam_fork) * l_fork + float(lam_look) * l_look
    if return_parts:
        return loss, dict(
            l_pred=l_pred, l_sig=l_sig, l_fork=l_fork,
            l_fork_h1=l_fork_h1.detach(), l_fork_h25=l_fork_h25.detach(), l_look=l_look,
        )
    return loss


@torch.no_grad()
def fit_frozen_ridge_decoder_multihorizon_s65d(
    jepa_model: PaperAlignedJEPAS59,
    train_data: dict,
    device,
    use_all_branches: bool,
    max_roots_per_dom: int = 2048,
):
    """Strictly train-only frozen linear `RidgeCV` readout fit on measured + multi-horizon rollout latents (0.0 backbone drift!)."""
    jepa_model.eval()
    ridge_dec = FrozenRidgeStateDecoderS63().to(device)
    alphas = np.logspace(-2, 4, 13)
    branches = (0, 1, 2) if use_all_branches else (0,)
    horizons_fit = (0, 2, 4)  # H1, H3, H5 so H5 decoding has zero H1-only covariate shift!

    for dom in OFFICIAL_DOMAINS_S54:
        did = DOMAIN_TO_ID[dom]
        d = train_data[dom]
        n = min(len(d['domain_id']), max_roots_per_dom)
        idx = np.linspace(0, len(d['domain_id']) - 1, n).round().astype(int)
        om = d['obs_mask'][0] > 0.5
        h_list, y_list = [], []
        for lo in range(0, n, 128):
            sel = torch.from_numpy(idx[lo:lo + 128])
            o_hist = d['obs_hist'][sel].to(device)
            a_hist = d['act_hist_raw'][sel].to(device)
            a_seq = d['a_raw_seq'][sel].to(device)
            o_fut = d['obs_fut'][sel].to(device)
            v_fut = (d['valid_step_fut'][sel] > 0.5).to(device)
            hv = d['hist_valid'][sel].to(device)
            om_b = d['obs_mask'][sel].to(device)
            did_b = d['domain_id'][sel].to(device)

            if not use_all_branches:
                a_seq_in = a_seq[:, 0:1]
                o_fut_in = o_fut[:, 0:1]
                v_fut_in = v_fut[:, 0:1]
            else:
                a_seq_in = a_seq
                o_fut_in = o_fut
                v_fut_in = v_fut

            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                ro = rollout_jepa_grouped_s65(jepa_model, o_hist, a_hist, a_seq_in, om_b, did_b, hist_valid=hv)
                h_pred_seq = ro['h_seq'].float()
                h_meas_seq = jepa_model.encode_obs(o_fut_in, om_b, did_b).float()
            o_norm_seq = jepa_model.normalize_obs(o_fut_in, om_b, did_b).float()

            for hi in horizons_fit:
                vh = v_fut_in[:, :, hi]
                if not vh.any():
                    continue
                hp = h_pred_seq[:, :, hi][vh]
                hm = h_meas_seq[:, :, hi][vh]
                yn = o_norm_seq[:, :, hi][vh][:, om]
                h_list.append(hm.cpu().numpy())
                y_list.append(yn.cpu().numpy())
                h_list.append(hp.cpu().numpy())
                y_list.append(yn.cpu().numpy())

        H_np = np.concatenate(h_list, axis=0)
        Y_np = np.concatenate(y_list, axis=0)
        reg = RidgeCV(alphas=alphas).fit(H_np, Y_np)
        W_d = torch.zeros(H_np.shape[1], MAX_OBS_DIM, dtype=torch.float32)
        b_d = torch.zeros(MAX_OBS_DIM, dtype=torch.float32)
        W_d[:, om] = torch.from_numpy(reg.coef_.T.astype(np.float32))
        b_d[om] = torch.from_numpy(reg.intercept_.astype(np.float32))
        ridge_dec.W[did].copy_(W_d.to(ridge_dec.W.device))
        ridge_dec.b[did].copy_(b_d.to(ridge_dec.b.device))
        ridge_dec.alpha_used[did] = float(reg.alpha_)
    return ridge_dec.eval()


def train_aligned_baseline_s65d(variant: str, device: str = 'cuda:0', seed: int = 6501, eval_every: int = 400):
    assert variant in ALIGNED_BASELINES_S65D, f'Unknown aligned baseline: {variant}'
    cfg = ALIGNED_BASELINES_S65D[variant]
    RES_S65D.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')
    ds_acct = compute_dataset_step_accounting_s65d(train_data)

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(int(seed))

    steps = int(cfg['steps'])
    bs_per_dom = int(cfg['bs_per_dom'])
    grad_accum = int(cfg['grad_accum'])
    eff_roots = bs_per_dom * len(OFFICIAL_DOMAINS_S54) * grad_accum
    assert eff_roots == 128 and steps == 5000, f'Must match main 5000 updates x 128 roots, got {steps} x {eff_roots}'

    # Exact root-by-root sampling parity with `ab_v92_no_inv` (`seed + 10007`, 2 x bs_per_dom=8 draws per update)!
    rng_batch = np.random.default_rng(int(seed) + 10007)
    h_batch = hashlib.sha256()
    t0 = time.monotonic()

    accounting = dict(
        variant=variant,
        split='data/stage65/*_{train,val,test}.pt (exact 8-way-disjoint Stage 65 split)',
        optimizer_updates=steps,
        micro_batch_roots=bs_per_dom * len(OFFICIAL_DOMAINS_S54),
        grad_accum=grad_accum,
        effective_roots_per_update=eff_roots,
        total_root_draws=steps * eff_roots,
        matched_to_ab_v92_no_inv_updates=True,
        matched_to_ab_v92_no_inv_effective_batch=True,
        root_sampling_rng_seed=int(seed) + 10007,
        root_sampling_draw_order='2 x (8 roots/domain) per update concatenated to 128 roots (bit-exact ab_v92_no_inv parity)',
        accessible_factual_blocks=ds_acct['factual_valid_blocks'],
        accessible_factual_env_steps=ds_acct['factual_native_steps'],
        accessible_forked_blocks=(ds_acct['forked_all_h1_h5_valid_blocks'] if cfg['use_fork'] else 0),
        accessible_forked_env_steps=(ds_acct['forked_all_h1_h5_native_steps'] if cfg['use_fork'] else 0),
        matched_to_ab_v92_no_inv_forked_data_pool=bool(cfg['use_fork']),
        fork_pair_note=(
            'L_pred/L_sig/L_look sample valid clips across all K=3 branches; L_fork supervises all valid branch pairs '
            '(82 single-valid-branch root-horizon cells across 65,536 roots have no valid partner for L_fork while remaining in clip supervision).'
            if cfg['use_fork'] else 'Factual-only k=0 supervision (0 forked steps).'
        ),
        accessible_branches=list(cfg['accessible_branches']),
        fork_horizons_supervised=list(cfg['fork_horizons']),
        fork_pairs_supervised=[list(p) for p in cfg['fork_pairs']],
        supervision_summary=cfg['supervision_summary'],
    )

    if cfg['family'] == 'cf_jepa':
        model = PaperAlignedCFJEPAS65(act_block_dim=BLOCK_FLAT_DIM_S57).to(dev)
        model.fit_frozen_norms_s63(train_data)
        n_params = int(sum(p.numel() for p in model.parameters()))
        lr = float(cfg['lr'])
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(cfg['wd']))
        warmup = 200

        def _lr_m(st):
            if st <= warmup:
                return max(0.05, st / float(warmup))
            p = min(1.0, (st - warmup) / float(max(1, steps - warmup)))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

        best_val, best_step = 1e9, 0
        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        val_curve = []
        n_skipped_nonfinite = 0
        print(f'[TRAIN-ALIGNED-S65D] {variant} ({n_params:,} params) steps={steps} eff_bs={eff_roots}', flush=True)
        for st in range(1, steps + 1):
            model.train()
            for pg in opt.param_groups:
                pg['lr'] = lr * _lr_m(st)
            opt.zero_grad(set_to_none=True)
            b = _sample_main_aligned_128_batch_s65d(train_data, rng_batch, dev, h_batch)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                loss = compute_cf_jepa_factual_loss_s63(model, b)
            loss_acc = float(loss.item())
            if torch.isfinite(loss):
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg['grad_clip']))
                if torch.isfinite(gn):
                    opt.step()
                else:
                    n_skipped_nonfinite += 1
                    opt.zero_grad(set_to_none=True)
            else:
                n_skipped_nonfinite += 1
            if st in (1, 500, 1000, 2000, 3000, 4000, steps):
                print(f'  [{variant}] step={st:4d}/{steps} L_fact={loss_acc:.5f} skip={n_skipped_nonfinite} ({(time.monotonic()-t0)/st:.3f}s/step)', flush=True)
            if st % int(eval_every) == 0 or st == steps:
                model.eval()
                v_losses = []
                with torch.no_grad():
                    for dom in OFFICIAL_DOMAINS_S54:
                        d = val_data[dom]
                        for lo in range(0, len(d['domain_id']), 64):
                            bv = {k: d[k][lo:lo + 64].to(dev) for k in KEYS_B_S65D}
                            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                                v_losses.append(float(compute_cf_jepa_factual_loss_s63(model, bv).item()))
                vl = float(np.mean(v_losses))
                val_curve.append(dict(step=st, val_factual_mse_t2=vl))
                print(f'  [VAL {variant} @{st:4d}] val_factual_mse_t2={vl:.5f}', flush=True)
                if math.isfinite(vl) and vl < best_val:
                    best_val, best_step = vl, st
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        b_sha = h_batch.hexdigest()
        accounting['batch_sha256'] = b_sha
        accounting['batch_sha256_exact_match_main_ab_v92_no_inv'] = bool(b_sha == MAIN_REF_BATCH_SHA256_S65)
        accounting['n_skipped_nonfinite_steps'] = int(n_skipped_nonfinite)
        if steps == 5000 and int(seed) == 6501:
            assert b_sha == MAIN_REF_BATCH_SHA256_S65, f'Root sampling SHA mismatch vs ab_v92_no_inv: {b_sha}'

        out_p = RES_S65D / f'wm_s65d_{variant}.pt'
        torch.save(dict(
            variant=variant, config=dict(cfg), accounting=accounting,
            n_params=n_params, seed=int(seed), steps=steps, best_step=int(best_step),
            best_val_loss=float(best_val), batch_sha256=b_sha,
            wall_sec=float(time.monotonic() - t0), model_state=best_sd, val_curve=val_curve,
        ), out_p)
        print(f'[SAVED-ALIGNED-S65D] {out_p} (best_step={best_step}, val_mse={best_val:.5f}, sha_match={accounting["batch_sha256_exact_match_main_ab_v92_no_inv"]})', flush=True)
        return out_p

    # LeWM or Matched-Fork Fork-JEPA
    use_fork = bool(cfg['use_fork'])
    lam_sig = float(cfg['lam_sig'])
    lam_fork = float(cfg['lam_fork'])
    lam_look = float(cfg['lam_look'])
    model = PaperAlignedJEPAS59(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=use_fork).to(dev)
    fit_jepa_norms_matched_branches_s65d(model, train_data, use_all_branches=use_fork)
    sigreg = OfficialLeWMSIGReg().to(dev)
    n_params = int(sum(p.numel() for p in model.parameters()))
    lr = float(cfg['lr'])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(cfg['wd']))
    warmup = 200

    def _lr_m(st):
        if st <= warmup:
            return max(0.05, st / float(warmup))
        p = min(1.0, (st - warmup) / float(max(1, steps - warmup)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    best_val, best_step = 1e9, 0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    val_curve = []
    n_skipped_nonfinite = 0
    print(
        f'[TRAIN-ALIGNED-S65D] {variant} ({n_params:,} params, use_fork={use_fork}, lam_fork={lam_fork}) '
        f'steps={steps} eff_bs={eff_roots}',
        flush=True,
    )
    for st in range(1, steps + 1):
        model.train()
        for pg in opt.param_groups:
            pg['lr'] = lr * _lr_m(st)
        opt.zero_grad(set_to_none=True)
        b = _sample_main_aligned_128_batch_s65d(train_data, rng_batch, dev, h_batch)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            loss, parts = compute_matched_jepa_loss_s65d(
                model, sigreg, b, use_fork=use_fork, lam_sig=lam_sig, lam_fork=lam_fork, lam_look=lam_look, return_parts=True,
            )
        loss_acc = float(loss.item())
        parts_last = {k: float(v.item()) for k, v in parts.items()}
        if torch.isfinite(loss):
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg['grad_clip']))
            if torch.isfinite(gn):
                opt.step()
            else:
                n_skipped_nonfinite += 1
                opt.zero_grad(set_to_none=True)
        else:
            n_skipped_nonfinite += 1

        if st in (1, 500, 1000, 2000, 3000, 4000, steps):
            p_str = ' '.join(f'{k}={v:.4f}' for k, v in parts_last.items())
            print(f'  [{variant}] step={st:4d}/{steps} L={loss_acc:.4f} ({p_str}) skip={n_skipped_nonfinite} ({(time.monotonic()-t0)/st:.3f}s/step)', flush=True)

        if st % int(eval_every) == 0 or st == steps:
            model.eval()
            v_tot_l, v_fork_l = [], []
            with torch.no_grad(), torch.random.fork_rng(devices=([dev.index] if dev.type == 'cuda' else [])):
                torch.manual_seed(6599)
                if dev.type == 'cuda':
                    torch.cuda.manual_seed_all(6599)
                for dom in OFFICIAL_DOMAINS_S54:
                    d = val_data[dom]
                    for lo in range(0, len(d['domain_id']), 64):
                        bv = {k: d[k][lo:lo + 64].to(dev) for k in KEYS_B_S65D}
                        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                            vt, vp = compute_matched_jepa_loss_s65d(
                                model, sigreg, bv, use_fork=use_fork, lam_sig=lam_sig, lam_fork=lam_fork, lam_look=lam_look, return_parts=True,
                            )
                        v_tot_l.append(float(vt.item()))
                        if 'l_fork' in vp:
                            v_fork_l.append(float(vp['l_fork'].item()))
            vt_m = float(np.mean(v_tot_l))
            rec = dict(step=st, val_total=vt_m)
            if v_fork_l:
                rec['val_l_fork'] = float(np.mean(v_fork_l))
            val_curve.append(rec)
            print(f'  [VAL {variant} @{st:4d}] val_tot={vt_m:.4f}' + (f' val_fork={rec["val_l_fork"]:.4f}' if v_fork_l else ''), flush=True)
            if math.isfinite(vt_m) and vt_m < best_val:
                best_val, best_step = vt_m, st
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    b_sha = h_batch.hexdigest()
    accounting['batch_sha256'] = b_sha
    accounting['batch_sha256_exact_match_main_ab_v92_no_inv'] = bool(b_sha == MAIN_REF_BATCH_SHA256_S65)
    accounting['n_skipped_nonfinite_steps'] = int(n_skipped_nonfinite)
    if steps == 5000 and int(seed) == 6501:
        assert b_sha == MAIN_REF_BATCH_SHA256_S65, f'Root sampling SHA mismatch vs ab_v92_no_inv: {b_sha}'

    model.load_state_dict(best_sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ridge_dec = fit_frozen_ridge_decoder_multihorizon_s65d(model, train_data, dev, use_all_branches=use_fork)
    drift = max(float((best_sd[k] - v.detach().cpu()).abs().max().item()) for k, v in model.state_dict().items())
    assert drift == 0.0, f'Phase-2 readout leaked into backbone: drift={drift}'

    out_p = RES_S65D / f'wm_s65d_{variant}.pt'
    torch.save(dict(
        variant=variant,
        config=dict(cfg, with_lookback=use_fork),
        accounting=accounting,
        n_params=n_params, seed=int(seed), steps=steps, best_step=int(best_step),
        best_val_loss=float(best_val), phase1_drift=float(drift), batch_sha256=b_sha,
        wall_sec=float(time.monotonic() - t0), model_state=best_sd,
        ridge_decoder_state={k: v.detach().cpu().clone() for k, v in ridge_dec.state_dict().items()},
        val_curve=val_curve,
    ), out_p)
    print(f'[SAVED-ALIGNED-S65D] {out_p} (best_step={best_step}, drift={drift:.1e}, sha_match={accounting["batch_sha256_exact_match_main_ab_v92_no_inv"]})', flush=True)
    return out_p


def load_aligned_baseline_s65d(name: str, device):
    if name == 'ab_v92_no_inv':
        return load_any_v92_model(name, device)
    ckpt_key = 'cf_jepa_s65d_5k' if name.startswith('cf_jepa_s65d_5k') else name
    ck = torch.load(RES_S65D / f'wm_s65d_{ckpt_key}.pt', map_location='cpu', weights_only=False)
    if ckpt_key == 'cf_jepa_s65d_5k':
        m = PaperAlignedCFJEPAS65(act_block_dim=BLOCK_FLAT_DIM_S57).to(device)
        m.load_state_dict(ck['model_state'], strict=True)
        return m.eval(), None, ck
    m = PaperAlignedJEPAS59(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=bool(ck['config']['with_lookback'])).to(device)
    m.load_state_dict(ck['model_state'], strict=True)
    rd = FrozenRidgeStateDecoderS63().to(device)
    rd.load_state_dict(ck['ridge_decoder_state'], strict=True)
    return m.eval(), rd.eval(), ck


@torch.no_grad()
def evaluate_aligned_baselines_s65d(device: str = 'cuda:0', allow_partial: bool = False):
    """Evaluate read-only main `ab_v92_no_inv` vs all 5k-aligned & matched-fork baselines on Stage 65 val & test."""
    dev = torch.device(device)
    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')
    test_data = load_split_all8_s65('test')
    ds_acct = compute_dataset_step_accounting_s65d(train_data)

    eval_order = [
        'ab_v92_no_inv',
        'fork_jepa_s65d_5k_matched',
        'fork_jepa_s65d_5k_matched_lam1',
        'lewm_s65d_5k',
        'cf_jepa_s65d_5k_prospective',
        'cf_jepa_s65d_5k_eq6_hindsight',
    ]

    out = dict(
        dataset_accounting=ds_acct,
        budget_and_supervision_accounting={},
        meta={},
        val={},
        test={},
        mid_probes_test={},
        subject_rmses_test={},
    )
    for mk in eval_order:
        ckpt_key = 'cf_jepa_s65d_5k' if mk.startswith('cf_jepa_s65d_5k') else mk
        ckpt_path = RES_S65D / f'wm_s65d_{ckpt_key}.pt'
        if mk != 'ab_v92_no_inv' and not ckpt_path.exists():
            if not allow_partial:
                raise FileNotFoundError(f'Missing required aligned baseline checkpoint: {ckpt_path}')
            print(f'[SKIP-PARTIAL] missing {ckpt_path.name}', flush=True)
            continue
        m, rd, ck = load_aligned_baseline_s65d(mk, dev)
        if mk == 'ab_v92_no_inv':
            inv_p = sum(p.numel() for n, p in m.named_parameters() if 'inv_act_head' in n)
            n_act = int(ck['n_params'] - inv_p)
            out['budget_and_supervision_accounting'][mk] = dict(
                variant=mk,
                split='data/stage65/*_{train,val,test}.pt (exact 8-way-disjoint Stage 65 split)',
                optimizer_updates=int(ck['steps']),
                micro_batch_roots=int(ck['bs_per_dom']) * 8,
                grad_accum=int(ck['grad_accum']),
                effective_roots_per_update=int(ck['bs_per_dom']) * 8 * int(ck['grad_accum']),
                total_root_draws=int(ck['steps']) * int(ck['bs_per_dom']) * 8 * int(ck['grad_accum']),
                accessible_factual_blocks=ds_acct['factual_valid_blocks'],
                accessible_factual_env_steps=ds_acct['factual_native_steps'],
                accessible_forked_blocks=ds_acct['forked_all_h1_h5_valid_blocks'],
                accessible_forked_env_steps=ds_acct['forked_all_h1_h5_native_steps'],
                accessible_branches=[0, 1, 2],
                fork_horizons_supervised=[0, 1, 2, 3, 4],
                fork_pairs_supervised=[[0, 1], [0, 2], [1, 2]],
                supervision_summary='Main frozen Stage 65 ab_v92_no_inv (4-term Huber L_state+L_cf+L_ms+L_sp, w/o L_inv; 2.59M active params).',
            )
            out['meta'][mk] = dict(
                n_params_active=n_act, best_step=int(ck['best_step']), steps=int(ck['steps']),
                best_source=str(ck.get('best_source', 'ema')), wall_sec=float(ck.get('wall_sec', 0.0)),
            )
        else:
            out['budget_and_supervision_accounting'][mk] = ck['accounting']
            out['meta'][mk] = dict(
                n_params=int(ck['n_params']), best_step=int(ck['best_step']), steps=int(ck['steps']),
                best_val_loss=float(ck['best_val_loss']), wall_sec=float(ck.get('wall_sec', 0.0)),
                val_curve=ck.get('val_curve', []),
            )

        for sp_name, sp_data in (('val', val_data), ('test', test_data)):
            if mk == 'ab_v92_no_inv':
                pm, rm = predict_whatif_v92_split(m, sp_data, dev)
                disp_sl = slice(0, 3)
            elif mk.startswith('fork_jepa') or mk.startswith('lewm'):
                pm, rm = predict_jepa_split_s65(m, rd, sp_data, dev)
                disp_sl = slice(0, 3)
            elif mk.endswith('prospective'):
                pm, rm = predict_cf_jepa_split_s65(m, sp_data, dev, mode='prospective')
                disp_sl = slice(0, 3)
            else:
                pm, rm = predict_cf_jepa_split_s65(m, sp_data, dev, mode='eq6_hindsight')
                disp_sl = slice(1, 3)

            ev = compute_decomposed_metrics_s63(mk, sp_data, pm, disp_branch_slice=disp_sl)
            out[sp_name][mk] = ev
            if sp_name == 'test':
                probes = compute_mid_probes_s65(sp_data, rm, mid_branch_idx=(1 if mk.endswith('eq6_hindsight') else 0))
                out['mid_probes_test'][mk] = probes
                out['subject_rmses_test'][mk] = _extra_subject_rmses(sp_data, pm, disp_branch_slice=disp_sl)
                h1, h5 = ev['summary']['H1'], ev['summary']['H5']
                ph1, ph5 = probes['summary']['H1'], probes['summary']['H5']
                print(
                    f'[EVAL-ALIGNED-S65D] {mk:30s} | H1 PE={h1["Passive_PosEff_R2"]*100:+6.2f}% PD={h1["Passive_PosDisp_R2"]*100:+6.2f}% '
                    f'| H5 PE={h5["Passive_PosEff_R2"]*100:+6.2f}% PD={h5["Passive_PosDisp_R2"]*100:+6.2f}% '
                    f'| M-ID-d(Obj)={ph1["M_ID_DELTA_PassivePos3_R2"]*100:+6.2f}%/{ph5["M_ID_DELTA_PassivePos3_R2"]*100:+6.2f}%',
                    flush=True,
                )

    out_p = RES_S65D / 'aligned_baselines_eval_s65d.json'
    dump_strict_json(out_p, out)
    print(f'[SAVED-STRICT-JSON] {out_p}', flush=True)
    return out


def verify_aligned_baselines_s65d(device: str = 'cuda:0'):
    """Verify P0-2 exact batch_sha256 parity with `ab_v92_no_inv` AND P0-3 strict invalid-frame BN invariance."""
    dev = torch.device(device)
    train_data = load_split_all8_s65('train')

    # 1. Exact 5000-step batch SHA256 replay vs main `ab_v92_no_inv`
    rng = np.random.default_rng(6501 + 10007)
    hb = hashlib.sha256()
    for _ in range(5000):
        for _ga in range(2):
            idx_p = []
            for dom in OFFICIAL_DOMAINS_S54:
                n = len(train_data[dom]['domain_id'])
                idx = rng.integers(0, n, size=8)
                idx_p.append((dom, idx.tolist()))
            hb.update(json.dumps(idx_p, separators=(',', ':')).encode('utf-8'))
    sha_got = hb.hexdigest()
    assert sha_got == MAIN_REF_BATCH_SHA256_S65, f'SHA mismatch: {sha_got} != {MAIN_REF_BATCH_SHA256_S65}'

    # 2. Strict P0-3 invalid-frame invariance test on Fork-JEPA (corrupt invalid obs_fut & a_raw_seq by +1e6!)
    torch.manual_seed(1234)
    m1 = PaperAlignedJEPAS59(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=True).to(dev)
    fit_jepa_norms_matched_branches_s65d(m1, train_data, use_all_branches=True)
    m2 = PaperAlignedJEPAS59(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=True).to(dev)
    m2.load_state_dict(m1.state_dict(), strict=True)
    sig = OfficialLeWMSIGReg().to(dev)

    rng_b = np.random.default_rng(99)
    b_clean = _sample_main_aligned_128_batch_s65d(train_data, rng_b, dev, hashlib.sha256())
    # Force explicit invalid entries across H2..H5 so the invariance check is non-vacuous!
    b_clean['valid_step_fut'] = b_clean['valid_step_fut'].clone()
    b_clean['valid_step_fut'][:20, 1, 2:] = 0.0
    b_clean['valid_step_fut'][20:40, 2, 3:] = 0.0
    b_corrupt = {k: v.clone() for k, v in b_clean.items()}
    inv_m = (b_corrupt['valid_step_fut'] < 0.5)
    b_corrupt['obs_fut'][inv_m] = 1e6
    b_corrupt['a_raw_seq'][inv_m] = 1e6

    torch.manual_seed(777)
    l1, _ = compute_matched_jepa_loss_s65d(m1, sig, b_clean, use_fork=True, lam_fork=1.0, return_parts=True)
    l1.backward()
    torch.manual_seed(777)
    l2, _ = compute_matched_jepa_loss_s65d(m2, sig, b_corrupt, use_fork=True, lam_fork=1.0, return_parts=True)
    l2.backward()

    loss_diff = abs(float(l1.item()) - float(l2.item()))
    grad_diff = max(
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(m1.parameters(), m2.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    bn_diff = max(
        float((b1 - b2).abs().max().item())
        for (n1, b1), (n2, b2) in zip(m1.named_buffers(), m2.named_buffers())
        if 'running_' in n1
    )
    assert loss_diff == 0.0 and grad_diff == 0.0 and bn_diff == 0.0, (
        f'Invalid-frame pollution detected: loss={loss_diff}, grad={grad_diff}, bn={bn_diff}'
    )
    print(f'[VERIFY-ALIGNED-S65D] PASS! sha256={sha_got[:16]}... invalid_frame_diff=(loss={loss_diff}, grad={grad_diff}, bn={bn_diff})', flush=True)


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'eval', 'accounting', 'verify'])
    ap.add_argument('--variant', default='fork_jepa_s65d_5k_matched')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--eval-every', type=int, default=400)
    ap.add_argument('--allow-partial', action='store_true')
    args = ap.parse_args()

    if args.cmd == 'accounting':
        tr = load_split_all8_s65('train')
        print(json.dumps(compute_dataset_step_accounting_s65d(tr), indent=2))
    elif args.cmd == 'verify':
        verify_aligned_baselines_s65d(device=args.device)
    elif args.cmd == 'train':
        train_aligned_baseline_s65d(args.variant, device=args.device, seed=args.seed, eval_every=args.eval_every)
    elif args.cmd == 'eval':
        evaluate_aligned_baselines_s65d(device=args.device, allow_partial=args.allow_partial)


if __name__ == '__main__':
    main()
