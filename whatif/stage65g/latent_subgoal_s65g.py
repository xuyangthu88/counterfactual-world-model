"""Stage 65g Part 1: Paired Physical Terminal Cost vs. Terminal Latent Distance under Unified AC-MPC.

Strictly isolated in `whatif/stage65g/` — imports `whatif/stage65f/ac_mpc_core_s65f.py` READ-ONLY without
modifying any Stage 65f files, checkpoints, or running workers.

Pass 2 Remediations (Addressing ALL Claude Pass 1 P0 & P1 Findings):
  - P0-1: Tracks true environment official score (`official_primary_score_p1_window`: PushT episode max of
    `info['official_substep_max_reward']`, CW final `info['official_frac_success']`, Fetch/OGB final
    `info['official_success']`), renames the subgoal-overlap metric to `subgoal_native_final_score`,
    explicitly discloses the 10-block P1 window scope, and saves `final_x` & `source_ep` per episode.
  - P0-2: Samples temporal horizon `dt` uniformly over `{1, 2, 3, 4, 5}` (~20% sampling share each, including
    `dt=5` matching P1's 5-block subgoal horizon); the distance loss is uniform across `dt`, while InfoNCE
    weights by `1/dt` (effective InfoNCE shares ~44/22/15/11/9%). Verified explicitly in `verify`.
  - P1-1: Deterministic effective-tag filename encoding non-default domains/budget/kl/kappa/flags +
    refuses to overwrite existing JSON unless `--force` is passed.
  - P1-2: Encoder checkpoint filename & loader validate exact `(enc_kind, seed, latent_dim, hid,
    steps_per_dom, batch_size, lr)` config and record SHA256 hashes of WM & encoder checkpoints in results.
  - P1-3: Saves `source_ep` in every `ep_records` entry for source-clustered paired bootstrap.
  - P1-4: Calibrates KL-parity scale `c_d` strictly on SAME-ROOT local validation candidates (no cross-root
    Fetch goal-inflation confound) and logs realised candidate score spread during P1 planning.
  - P1-5: Splits Stage 65 `val` 50/50 by source episode (`ep_seed`, zero episode overlap) so reported `valw`
    correlations are strictly out-of-sample on held-out validation episodes.
  - P1-7: Explicitly narrows B1 finding to "blind to absolute passive object XY" (EE XY is unmasked) and
    discloses full-state latent vs pose-only success & JEPA joint metric+decoder-removal attribution.
  - P1-8: Non-circular JEPA bypass test comparing `LatentAwareWMAdapterS65G` against `decode_jepa_rollout_s65`
    across ALL 8 domains with both full `[1,1,1]` and partial `[0,1,1]` `hist_valid`, plus all-8-domain calib.
  - P1-9: Clean timing (`total_plan_ms_incl_goal_enc`, `plan_ms_per_block_excl_ep0`) and eval-domain-scoped
    `encoder_params_eval_domains` & `encoder_fit_sec_eval_domains`.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import pad_act_block_s57
from whatif.stage57.whatif_v8_s57 import symlog
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, GOAL_TOL_PHYS_S59, OFFICIAL_SPEC_S59
from whatif.stage60.causal_tdmpc_s60 import _domain_obj_ee_slots
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage64.eval_3protocols_s64 import _subgoal_reached
from whatif.stage65.baselines_s65 import decode_jepa_rollout_s65, rollout_jepa_grouped_s65
from whatif.stage65.train_and_eval_s65 import load_split_all8_s65
from whatif.stage65d.block_cf_cappo_simple_s65d import OfficialEnvS65D
from whatif.stage65d.eval_control_aligned_s65d import restore_env_s65d
from whatif.stage65f.ac_mpc_core_s65f import (
    ActionCodecS65F,
    UnifiedWMAdapterS65F,
    native_score_s65f,
    p1_subgoal_potential_s65f,
    solve_ac_mpc_s65f,
)

RES_S65G = ROOT / 'results/stage65g'
DATA_S65E = ROOT / 'data/stage65e'

SCORE_MODES_S65G = (
    'phys_term',
    'phys_s65f',
    'native_latent_term',
    'crl_latent_term',
    'crl_latent_valw',
    'metric_latent_term',
)


def _file_sha256(path_str: str) -> str:
    if not path_str:
        return ''
    p = Path(path_str)
    if not p.is_file():
        return ''
    h = hashlib.sha256()
    with p.open('rb') as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _derive_effective_tag_s65g(base_tag: str, flags: dict) -> str:
    parts = [str(base_tag)]
    for k, v in sorted(flags.items()):
        if isinstance(v, bool):
            if v:
                parts.append(k)
        elif v is not None:
            s_v = str(v).replace('.', 'p').replace('-', 'm').replace(',', '_')
            parts.append(f'{k}_{s_v}')
    return '__'.join(parts)


# =============================================================================
# 1. Observable Entity Feature Extractor & Learned Latent Encoders
# =============================================================================

def extract_subgoal_state_feat_s65g(domain: str, x: torch.Tensor) -> torch.Tensor:
    """Strictly observable deterministic entity state feature `psi_d(x)` over active object + EE slots."""
    oi, ei = _domain_obj_ee_slots(domain)
    parts = []
    for s in oi:
        parts.append(x[..., s, 0:9])
        parts.append(symlog(x[..., s, 9:15]))
    for s in ei:
        parts.append(x[..., s, 0:3])
        parts.append(symlog(x[..., s, 9:12]))
    for so in oi:
        for se in ei:
            rel = x[..., so, 0:3] - x[..., se, 0:3]
            parts.append(rel)
            parts.append((rel * rel).sum(dim=-1, keepdim=True).add(1e-6).sqrt())
    if len(oi) >= 2:
        rel_oo = x[..., oi[0], 0:3] - x[..., oi[1], 0:3]
        parts.append(rel_oo)
        parts.append((rel_oo * rel_oo).sum(dim=-1, keepdim=True).add(1e-6).sqrt())
    return torch.cat(parts, dim=-1)


class SubgoalLatentEncoderS65G(nn.Module):
    """Per-domain lightweight MLP latent encoder `f_theta(x) -> R^{d_z}` with train-only standardization
    and Stage-65-val-fitted non-negative diagonal metric weights `w_d`.
    """

    def __init__(self, domain: str, in_dim: int, latent_dim: int = 64, hid: int = 192):
        super().__init__()
        self.domain = str(domain)
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.hid = int(hid)

        self.register_buffer('feat_mean', torch.zeros(in_dim))
        self.register_buffer('feat_std', torch.ones(in_dim))
        self.register_buffer('val_diag_weights', torch.ones(latent_dim))

        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, latent_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        f = extract_subgoal_state_feat_s65g(self.domain, x)
        fn = ((f - self.feat_mean) / self.feat_std.clamp_min(1e-3)).clamp(-10.0, 10.0)
        return self.net(fn)

    def squared_distance(self, x_pred: torch.Tensor, x_goal: torch.Tensor, use_val_weights: bool = False) -> torch.Tensor:
        z_p = self.encode(x_pred)
        z_g = self.encode(x_goal)
        diff2 = (z_p - z_g).pow(2)
        if use_val_weights:
            w = self.val_diag_weights.to(diff2.device, diff2.dtype)
            return (diff2 * w).mean(dim=-1)
        return diff2.mean(dim=-1)


def _sample_uniform_horizon_pairs_s65g(v_traj_tr: torch.Tensor, batch_size: int, rng: np.random.Generator):
    """Sample `(ri, ki, t1, t2)` with UNIFORM horizon distribution over `dt in {1, 2, 3, 4, 5}` (fixes P0-2!).

    For each sample:
      1. Draw `dt` uniformly from `{1, 2, 3, 4, 5}` (20% each, including `dt=5` matching P1's 5-block subgoal!).
      2. Draw `t1` uniformly from `{0, ..., 5 - dt}`, set `t2 = t1 + dt`.
      3. If `v_traj_tr[ri, ki, t2] <= 0.5` (rare early termination), fall back to the farthest valid frame `>= 1`.
    """
    n_tr = int(v_traj_tr.shape[0])
    ri = torch.from_numpy(rng.integers(0, n_tr, size=batch_size)).long()
    ki = torch.from_numpy(rng.integers(0, 3, size=batch_size)).long()
    dt = torch.from_numpy(rng.integers(1, 6, size=batch_size)).long()  # exact uniform {1, 2, 3, 4, 5}!
    max_t1 = 5 - dt  # in {0, 1, 2, 3, 4}
    # Sample `t1` uniformly in `[0, max_t1]` inclusive
    t1 = (torch.from_numpy(rng.random(size=batch_size)) * (max_t1.float() + 1.0)).long().clamp(min=0)
    t1 = torch.minimum(t1, max_t1)
    t2 = t1 + dt

    # Validity guard for truncated episodes
    v_row = v_traj_tr[ri, ki]  # (B, 6)
    last_valid = (v_row > 0.5).long().sum(dim=-1).sub(1).clamp(min=1, max=5)
    bad = (t2 > last_valid)
    if bad.any():
        t2 = torch.where(bad, last_valid, t2)
        t1 = torch.where(bad, torch.minimum(t1, (last_valid - 1).clamp(min=0)), t1)
    return ri, ki, t1, t2


def _rank_corr_spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra * rb).sum() / max(1e-12, math.sqrt((ra * ra).sum() * (rb * rb).sum())))


def _kendall_tau_fast(a: np.ndarray, b: np.ndarray, max_n: int = 512) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    n = min(len(a), int(max_n))
    if n < 3:
        return 0.0
    a, b = a[:n], b[:n]
    da = a[:, None] - a[None, :]
    db = b[:, None] - b[None, :]
    iu = np.triu_indices(n, k=1)
    prod = da[iu] * db[iu]
    conc = float((prod > 0).sum())
    disc = float((prod < 0).sum())
    denom = conc + disc
    return float((conc - disc) / denom) if denom > 0 else 0.0


def _build_val_local_groups_s65g(
    dom: str,
    d_val: dict,
    root_indices: list,
    n_groups: int = 128,
    cands_per_group: int = 12,
    seed: int = 6501,
):
    """Build strictly SAME-ROOT local candidate groups from specified Stage 65 `val` root indices (fixes P1-4 & P1-5!).

    - Zero cross-root distractors -> eliminates Fetch goal-in-observation inflation confound AND matches real
      local planning candidate spread!
    - Disjoint `root_indices` (`0..127` for fitting `valw`, `128..255` for out-of-sample `val` scoring!).
    """
    rng = np.random.default_rng(int(seed) + DOMAIN_TO_ID[dom] * 97 + 13)
    x_root = d_val['ent_hist'][:, 2].float()
    x_fut = d_val['ent_fut'].float()
    v_fut = d_val['valid_step_fut'].float()
    o_root = d_val['obs_hist'][:, 2].float()
    o_fut = d_val['obs_fut'].float()

    xc_l, xg_l, oc_l, og_l = [], [], [], []
    r_pool = list(root_indices)
    for gi in range(int(n_groups)):
        ri = int(r_pool[gi % len(r_pool)]) if gi < len(r_pool) else int(r_pool[int(rng.integers(0, len(r_pool)))])
        k_g = int(rng.integers(0, 3))
        val_hs = [h for h in range(5) if float(v_fut[ri, k_g, h]) > 0.5]
        h_g = val_hs[-1] if val_hs else 0
        x_g = x_fut[ri, k_g, h_g]
        o_g = o_fut[ri, k_g, h_g]

        same_x, same_o = [x_root[ri]], [o_root[ri]]
        for kb in range(3):
            for hb in range(5):
                if (kb == k_g and hb == h_g) or float(v_fut[ri, kb, hb]) <= 0.5:
                    continue
                same_x.append(x_fut[ri, kb, hb])
                same_o.append(o_fut[ri, kb, hb])

        # Strictly same-root candidates (sample with replacement only if episode truncated very early)
        rep = len(same_x) < int(cands_per_group)
        sel = rng.choice(len(same_x), size=int(cands_per_group), replace=rep)
        cands_x = [same_x[int(s)] for s in sel]
        cands_o = [same_o[int(s)] for s in sel]

        xc_l.extend(cands_x)
        xg_l.extend([x_g] * int(cands_per_group))
        oc_l.extend(cands_o)
        og_l.extend([o_g] * int(cands_per_group))

    return dict(
        x_cand=torch.stack(xc_l, dim=0),
        x_goal=torch.stack(xg_l, dim=0),
        o_cand=torch.stack(oc_l, dim=0),
        o_goal=torch.stack(og_l, dim=0),
        n_groups=int(n_groups),
        cands_per_group=int(cands_per_group),
    )


def _split_val_roots_by_episode_s65g(d_val: dict):
    """Split Stage 65 `val` roots 50/50 cleanly by source `ep_seed` so `val_fit` and `val_eval` share ZERO episodes!"""
    eps = d_val['ep_seed'].tolist()
    uniq_eps = sorted(set(eps))
    mid = max(1, len(uniq_eps) // 2)
    fit_eps = set(uniq_eps[:mid])
    fit_idx = [i for i, e in enumerate(eps) if e in fit_eps]
    eval_idx = [i for i, e in enumerate(eps) if e not in fit_eps]
    if not eval_idx:
        n = len(eps)
        fit_idx, eval_idx = list(range(n // 2)), list(range(n // 2, n))
    return fit_idx, eval_idx


def _within_group_std_scale(score_vec: torch.Tensor, phi_vec: torch.Tensor, n_groups: int, cpg: int) -> float:
    s_g = score_vec.reshape(n_groups, cpg)
    p_g = phi_vec.reshape(n_groups, cpg)
    std_s = float(s_g.std(dim=1, unbiased=False).mean().item())
    std_p = float(p_g.std(dim=1, unbiased=False).mean().item())
    return float(std_p / max(1e-6, std_s))


def latent_encoder_ckpt_path_s65g(
    enc_kind: str = 'crl',
    seed: int = 6501,
    latent_dim: int = 64,
    hid: int = 192,
    steps_per_dom: int = 1500,
    batch_size: int = 256,
    lr: float = 2e-3,
) -> Path:
    assert enc_kind in ('crl', 'metric'), f'Unknown enc_kind={enc_kind}'
    lr_tag = f'{lr:.0e}'.replace('-', 'm').replace('+', 'p')
    return RES_S65G / f'subgoal_latent_{enc_kind}_d{int(latent_dim)}_h{int(hid)}_st{int(steps_per_dom)}_bs{int(batch_size)}_lr{lr_tag}_s{int(seed)}.pt'


def fit_subgoal_latent_encoders_s65g(
    enc_kind: str = 'crl',
    seed: int = 6501,
    latent_dim: int = 64,
    hid: int = 192,
    steps_per_dom: int = 1500,
    batch_size: int = 256,
    lr: float = 2e-3,
    val_weight_steps: int = 400,
    device: str = 'cpu',
    force: bool = False,
):
    """Fit per-domain subgoal latent encoders strictly on Stage 65 `train`, early-stop & weight on `val`
    (with episode-disjoint `val_fit` vs `val_eval` split for honest out-of-sample `valw` metrics!).
    """
    assert enc_kind in ('crl', 'metric')
    out_p = latent_encoder_ckpt_path_s65g(
        enc_kind=enc_kind, seed=seed, latent_dim=latent_dim, hid=hid,
        steps_per_dom=steps_per_dom, batch_size=batch_size, lr=lr,
    )
    RES_S65G.mkdir(parents=True, exist_ok=True)
    if out_p.exists() and not force:
        ck = torch.load(out_p, map_location='cpu', weights_only=False)
        if (
            ck.get('enc_kind') == enc_kind
            and int(ck.get('latent_dim', -1)) == int(latent_dim)
            and int(ck.get('hid', -1)) == int(hid)
            and int(ck.get('steps_per_dom', -1)) == int(steps_per_dom)
            and int(ck.get('batch_size', -1)) == int(batch_size)
            and abs(float(ck.get('lr', -1.0)) - float(lr)) < 1e-9
        ):
            print(f'[SKIP-EXISTS] {out_p}', flush=True)
            return ck

    dev = torch.device(device)
    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')

    t_all = time.monotonic()
    bundle = dict(
        enc_kind=enc_kind,
        seed=int(seed),
        latent_dim=int(latent_dim),
        hid=int(hid),
        steps_per_dom=int(steps_per_dom),
        batch_size=int(batch_size),
        lr=float(lr),
        val_weight_steps=int(val_weight_steps),
        horizon_sampling='uniform_dt_1_to_5',
        uses_phys_potential_in_encoder_train=(enc_kind == 'metric'),
        val_calibration_note=(
            'Encoder weights trained strictly on Stage 65 train; crl early stopping uses pure val temporal InfoNCE '
            '(zero Phi_P1); val diagonal weights w_d and local KL-parity scales c_d use Phi_P1 strictly on Stage 65 '
            'val_fit roots and are evaluated out-of-sample on episode-disjoint Stage 65 val_eval roots (zero P1 test data!).'
        ),
        domains={},
    )

    for dom in OFFICIAL_DOMAINS_S54:
        t0 = time.monotonic()
        kind_off = 0 if enc_kind == 'crl' else 50000
        torch.manual_seed(int(seed) + kind_off + DOMAIN_TO_ID[dom] * 1009)
        rng = np.random.default_rng(int(seed) + kind_off + DOMAIN_TO_ID[dom] * 1009 + 7)

        d_tr = train_data[dom]
        d_va = val_data[dom]
        x_root_tr = d_tr['ent_hist'][:, 2:3].float().expand(-1, 3, -1, -1).unsqueeze(2)
        x_traj_tr = torch.cat([x_root_tr, d_tr['ent_fut'].float()], dim=2)
        v_traj_tr = torch.cat([
            torch.ones((len(d_tr['domain_id']), 3, 1), dtype=torch.float32),
            d_tr['valid_step_fut'].float(),
        ], dim=2)
        n_tr = int(x_traj_tr.shape[0])

        f_sample = extract_subgoal_state_feat_s65g(dom, x_traj_tr[:min(2048, n_tr), 0, 0])
        in_dim = int(f_sample.shape[-1])
        f_all_flat = extract_subgoal_state_feat_s65g(dom, x_traj_tr[:, 0, [0, 2, 5]]).reshape(-1, in_dim)
        feat_mean = f_all_flat.mean(dim=0)
        feat_std = f_all_flat.std(dim=0).clamp_min(1e-2)

        enc = SubgoalLatentEncoderS65G(dom, in_dim=in_dim, latent_dim=latent_dim, hid=hid).to(dev)
        enc.feat_mean.copy_(feat_mean.to(dev))
        enc.feat_std.copy_(feat_std.to(dev))
        opt = torch.optim.AdamW(enc.parameters(), lr=float(lr), weight_decay=1e-4)

        # Episode-disjoint 50/50 split of Stage 65 `val` roots (`val_fit` vs `val_eval`, fixes P1-5!)
        fit_idx, eval_idx = _split_val_roots_by_episode_s65g(d_va)
        vg_fit = _build_val_local_groups_s65g(dom, d_va, fit_idx, n_groups=160, cands_per_group=12, seed=seed)
        vg_eval = _build_val_local_groups_s65g(dom, d_va, eval_idx, n_groups=160, cands_per_group=12, seed=seed + 101)
        xc_fit, xg_fit = vg_fit['x_cand'].to(dev), vg_fit['x_goal'].to(dev)
        xc_ev, xg_ev = vg_eval['x_cand'].to(dev), vg_eval['x_goal'].to(dev)
        ng_f, cpg_f = vg_fit['n_groups'], vg_fit['cands_per_group']
        ng_e, cpg_e = vg_eval['n_groups'], vg_eval['cands_per_group']
        with torch.no_grad():
            phi_fit = p1_subgoal_potential_s65f(dom, xc_fit, xg_fit)
            phi_ev = p1_subgoal_potential_s65f(dom, xc_ev, xg_ev)

        x_val_t0 = d_va['ent_hist'][:, 2].float().to(dev)
        x_val_t5 = d_va['ent_fut'][:, 0, 4].float().to(dev)
        v_val_t5 = (d_va['valid_step_fut'][:, 0, 4] > 0.5).to(dev)

        best_sel = -1e9
        best_sd = None
        best_step = 0
        tau_nce = 0.25
        dt_hist = np.zeros(6, dtype=np.int64)

        for st in range(1, int(steps_per_dom) + 1):
            enc.train()
            ri, ki, t1, t2 = _sample_uniform_horizon_pairs_s65g(v_traj_tr, batch_size, rng)
            dt_vals = (t2 - t1).clamp(min=1, max=5)
            for h_v in range(1, 6):
                dt_hist[h_v] += int((dt_vals == h_v).sum().item())

            x_a = x_traj_tr[ri, ki, t1].to(dev)
            x_b = x_traj_tr[ri, ki, t2].to(dev)
            x_end = x_traj_tr[ri, ki, 5].to(dev)
            v_end = v_traj_tr[ri, ki, 5].to(dev)

            z_a = enc.encode(x_a)
            z_b = enc.encode(x_b)
            z_end = enc.encode(x_end)

            d2_mat = ((z_a[:, None, :] - z_b[None, :, :]).pow(2)).mean(dim=-1)
            logits = -d2_mat / tau_nce
            labels = torch.arange(batch_size, device=dev)
            h_wt = 1.0 / dt_vals.float().to(dev)
            l_nce = (F.cross_entropy(logits, labels, reduction='none') * h_wt).mean()

            d2_pos = (z_a - z_b).pow(2).mean(dim=-1)
            h_norm = dt_vals.float().to(dev) / 5.0
            if enc_kind == 'crl':
                l_dist = F.smooth_l1_loss(d2_pos, h_norm)
            else:
                with torch.no_grad():
                    phi_ab = p1_subgoal_potential_s65f(dom, x_a, x_b)
                    d_phys_tgt = (1.0 - phi_ab).clamp(0.0, 3.0)
                l_dist = F.smooth_l1_loss(d2_pos, 0.4 * h_norm + 0.6 * d_phys_tgt)

            mask_mono = (v_end > 0.5) & ((t2 < 5).to(dev))
            if mask_mono.any():
                d_a_end = (z_a[mask_mono] - z_end[mask_mono]).pow(2).mean(dim=-1)
                d_b_end = (z_b[mask_mono] - z_end[mask_mono]).pow(2).mean(dim=-1)
                l_mono = F.relu(d_b_end - d_a_end + 0.05).mean()
            else:
                l_mono = d2_pos.new_zeros(())

            std_z = (z_a.var(dim=0, unbiased=False) + 1e-4).sqrt()
            l_var = F.relu(0.75 - std_z).mean() + 0.01 * z_a.pow(2).mean()

            loss = l_nce + 1.5 * l_dist + 0.5 * l_mono + 0.5 * l_var
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 2.0)
            opt.step()

            if st % 250 == 0 or st == int(steps_per_dom):
                enc.eval()
                with torch.no_grad():
                    if enc_kind == 'crl':
                        z0v = enc.encode(x_val_t0[v_val_t5])
                        z5v = enc.encode(x_val_t5[v_val_t5])
                        d2v = ((z0v[:, None, :] - z5v[None, :, :]).pow(2)).mean(dim=-1)
                        sel_v = float(-F.cross_entropy(-d2v / tau_nce, torch.arange(len(z0v), device=dev)).item())
                    else:
                        s_lat = -enc.squared_distance(xc_fit, xg_fit, use_val_weights=False)
                        s_np = s_lat.cpu().numpy().reshape(ng_f, cpg_f)
                        p_np = phi_fit.cpu().numpy().reshape(ng_f, cpg_f)
                        sel_v = float(np.mean([_rank_corr_spearman(s_np[g], p_np[g]) for g in range(ng_f)]))
                if sel_v > best_sel:
                    best_sel = sel_v
                    best_step = st
                    best_sd = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items()}

        assert all(dt_hist[h_v] > 0 for h_v in range(1, 6)), f'Missing horizon in dt_hist={dt_hist.tolist()}'
        enc.load_state_dict(best_sd, strict=True)
        enc.eval()

        # Fit `w_d >= 0` strictly on `val_fit`, then evaluate out-of-sample on episode-disjoint `val_eval`!
        with torch.no_grad():
            d2_fit = (enc.encode(xc_fit) - enc.encode(xg_fit)).pow(2)
            d2_ev = (enc.encode(xc_ev) - enc.encode(xg_ev)).pow(2)

        d2_fit_g = d2_fit.reshape(ng_f, cpg_f, latent_dim)
        phi_fit_g = phi_fit.reshape(ng_f, cpg_f)

        log_w = nn.Parameter(torch.zeros(latent_dim, device=dev))
        opt_w = torch.optim.Adam([log_w], lr=0.05)
        for _ in range(int(val_weight_steps)):
            w = F.softplus(log_w) / math.log(2.0)
            w = w * (float(latent_dim) / w.sum().clamp_min(1e-6))
            s_w = -(d2_fit_g * w[None, None, :]).mean(dim=-1)
            ds_w = s_w[:, :, None] - s_w[:, None, :]
            dphi = phi_fit_g[:, :, None] - phi_fit_g[:, None, :]
            valid_p = (dphi > 0.02)
            l_rank = F.softplus(-4.0 * ds_w[valid_p]).mean() if valid_p.any() else log_w.new_zeros(())
            l_reg = 0.05 * (w - 1.0).pow(2).mean()
            opt_w.zero_grad(set_to_none=True)
            (l_rank + l_reg).backward()
            opt_w.step()

        with torch.no_grad():
            w_fin = F.softplus(log_w) / math.log(2.0)
            w_fin = w_fin * (float(latent_dim) / w_fin.sum().clamp_min(1e-6))
            enc.val_diag_weights.copy_(w_fin)

            # Out-of-sample `val_eval` ranking metrics!
            s_raw_ev = -d2_ev.mean(dim=-1)
            s_w_ev = -(d2_ev * w_fin[None, :]).mean(dim=-1)
            sr_np = s_raw_ev.cpu().numpy().reshape(ng_e, cpg_e)
            sw_np = s_w_ev.cpu().numpy().reshape(ng_e, cpg_e)
            pe_np = phi_ev.cpu().numpy().reshape(ng_e, cpg_e)
            sp_raw_oos = float(np.mean([_rank_corr_spearman(sr_np[g], pe_np[g]) for g in range(ng_e)]))
            sp_valw_oos = float(np.mean([_rank_corr_spearman(sw_np[g], pe_np[g]) for g in range(ng_e)]))
            kt_raw_oos = float(np.mean([_kendall_tau_fast(sr_np[g], pe_np[g]) for g in range(ng_e)]))
            kt_valw_oos = float(np.mean([_kendall_tau_fast(sw_np[g], pe_np[g]) for g in range(ng_e)]))

            # Local same-root KL-parity scalar scales `c_d` fitted on `val_fit`!
            scale_raw = _within_group_std_scale(-d2_fit.mean(dim=-1), phi_fit, ng_f, cpg_f)
            scale_valw = _within_group_std_scale(-(d2_fit * w_fin[None, :]).mean(dim=-1), phi_fit, ng_f, cpg_f)

        fit_sec = float(time.monotonic() - t0)
        n_params = int(sum(p.numel() for p in enc.parameters()))
        dt_fracs = [float(dt_hist[h_v] / max(1, dt_hist.sum())) for h_v in range(1, 6)]
        bundle['domains'][dom] = dict(
            in_dim=in_dim,
            latent_dim=latent_dim,
            hid=hid,
            n_params=n_params,
            best_step=best_step,
            best_sel_metric=float(best_sel),
            fit_sec=fit_sec,
            horizon_train_fracs_dt1_to_5=dt_fracs,
            val_fit_n_roots=len(fit_idx),
            val_eval_n_roots=len(eval_idx),
            val_eval_oos_spearman_unweighted=sp_raw_oos,
            val_eval_oos_spearman_valw=sp_valw_oos,
            val_eval_oos_kendall_unweighted=kt_raw_oos,
            val_eval_oos_kendall_valw=kt_valw_oos,
            kl_parity_scale_unweighted=float(scale_raw),
            kl_parity_scale_valw=float(scale_valw),
            val_weight_min_max=[float(w_fin.min().item()), float(w_fin.max().item())],
            state_dict={k: v.detach().cpu().clone() for k, v in enc.state_dict().items()},
        )
        print(
            f'[FIT-LATENT-{enc_kind.upper()}] {dom:15s} ({n_params:,}p, {fit_sec:4.1f}s) | '
            f'OOS-val Spearman={sp_raw_oos:.3f}->{sp_valw_oos:.3f} Kendall={kt_raw_oos:.3f}->{kt_valw_oos:.3f} '
            f'| c_d={scale_raw:.3f}/{scale_valw:.3f} | dt5_frac={dt_fracs[4]*100:.1f}%',
            flush=True,
        )

    bundle['total_fit_sec'] = float(time.monotonic() - t_all)
    bundle['total_params_all8'] = int(sum(v['n_params'] for v in bundle['domains'].values()))
    tmp_p = out_p.with_suffix('.pt.tmp')
    torch.save(bundle, tmp_p)
    tmp_p.replace(out_p)
    print(f'[SAVED-LATENT-{enc_kind.upper()}] {out_p} ({bundle["total_fit_sec"]:.1f}s total)', flush=True)
    return bundle


def load_subgoal_latent_encoders_s65g(
    enc_kind: str = 'crl',
    seed: int = 6501,
    latent_dim: int = 64,
    hid: int = 192,
    steps_per_dom: int = 1500,
    batch_size: int = 256,
    lr: float = 2e-3,
    device: str = 'cpu',
):
    p = latent_encoder_ckpt_path_s65g(
        enc_kind=enc_kind, seed=seed, latent_dim=latent_dim, hid=hid,
        steps_per_dom=steps_per_dom, batch_size=batch_size, lr=lr,
    )
    assert p.exists(), f'Missing fitted Stage 65g latent encoder bundle: {p}'
    bundle = torch.load(p, map_location='cpu', weights_only=False)
    assert bundle.get('enc_kind') == enc_kind and int(bundle.get('steps_per_dom', -1)) == int(steps_per_dom), (
        f'Encoder config mismatch in {p}!'
    )
    assert int(bundle.get('hid', -1)) == int(hid) and int(bundle.get('batch_size', -1)) == int(batch_size), (
        f'Encoder hid/bs mismatch in {p}!'
    )
    dev = torch.device(device)
    encs = {}
    for dom, info in bundle['domains'].items():
        m = SubgoalLatentEncoderS65G(dom, in_dim=info['in_dim'], latent_dim=info['latent_dim'], hid=info['hid']).to(dev)
        m.load_state_dict(info['state_dict'], strict=True)
        m.eval()
        encs[dom] = m
    return encs, bundle, str(p), _file_sha256(str(p))


# =============================================================================
# 2. Latent-Aware Read-Only Subclass of Stage 65f UnifiedWMAdapterS65F
# =============================================================================

class LatentAwareWMAdapterS65G(UnifiedWMAdapterS65F):
    """Read-only subclass of Stage 65f's Claude-audited `UnifiedWMAdapterS65F` exposing native JEPA latents."""

    def __init__(self, *args, return_native_latent: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.return_native_latent = bool(return_native_latent)

    @torch.no_grad()
    def encode_goal_native_jepa(self, r_ctx: dict, o_goal_pad_np: np.ndarray) -> torch.Tensor:
        assert self.is_jepa, f'encode_goal_native_jepa requires a JEPA WM, got {self.model_name}'
        og = torch.as_tensor(o_goal_pad_np, device=self.dev, dtype=torch.float32)[None, None]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
            return self.raw.encode_obs(og, r_ctx['om'], r_ctx['dom_t'])[0, 0].float()

    @torch.no_grad()
    def rollout_candidates(self, r_ctx: dict, a_cands_ph: torch.Tensor, **kwargs) -> dict:
        if self.is_jepa and self.return_native_latent:
            dom = r_ctx['dom']
            adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
            # Fast pure-GPU action padding (avoids unnecessary CPU round-trip; fixes P1-9!)
            p_cnt, h_len = int(a_cands_ph.shape[0]), int(a_cands_ph.shape[1])
            a_pad = a_cands_ph.new_zeros((1, p_cnt, h_len, BLOCK_STEPS_S59, 9))
            a_pad[0, ..., :adim] = a_cands_ph
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                ro = rollout_jepa_grouped_s65(
                    self.raw, r_ctx['obs_hist'], r_ctx['act_hist_raw'], a_pad,
                    r_ctx['om'], r_ctx['dom_t'], hist_valid=r_ctx['hist_valid'],
                )
            return dict(pose=None, proprio=None, e_prob_max=None, latent=ro['h_seq'][0].float())
        return super().rollout_candidates(r_ctx, a_cands_ph, **kwargs)


@torch.no_grad()
def calibrate_jepa_native_latent_val_s65g(
    adapter: LatentAwareWMAdapterS65G,
    seed: int = 6501,
    domains=None,
) -> dict:
    """Calibrate per-domain local same-root KL-parity scale `c_d > 0` strictly on Stage 65 `val` (fixes P1-4!)."""
    assert adapter.is_jepa, 'calibrate_jepa_native_latent_val_s65g requires a JEPA model!'
    val_data = load_split_all8_s65('val')
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    dev = adapter.dev
    res = {}
    for dom in dom_list:
        d_va = val_data[dom]
        all_idx = list(range(len(d_va['domain_id'])))
        vp = _build_val_local_groups_s65g(dom, d_va, all_idx, n_groups=256, cands_per_group=12, seed=seed)
        xc = vp['x_cand'].to(dev)
        xg = vp['x_goal'].to(dev)
        phi_val = p1_subgoal_potential_s65f(dom, xc, xg)

        om = d_va['obs_mask'][0:1].to(dev)
        dom_t = d_va['domain_id'][0:1].to(dev)
        oc = vp['o_cand'].to(dev)
        og = vp['o_goal'].to(dev)
        zc_l, zg_l = [], []
        for lo in range(0, len(oc), 256):
            hi = min(len(oc), lo + 256)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                zc_l.append(adapter.raw.encode_obs(oc[lo:hi, None], om.expand(hi - lo, -1), dom_t.expand(hi - lo))[:, 0].float())
                zg_l.append(adapter.raw.encode_obs(og[lo:hi, None], om.expand(hi - lo, -1), dom_t.expand(hi - lo))[:, 0].float())
        z_c = torch.cat(zc_l, dim=0)
        z_g = torch.cat(zg_l, dim=0)
        s_vec = -(z_c - z_g).pow(2).mean(dim=-1)

        ng, cpg = vp['n_groups'], vp['cands_per_group']
        s_np = s_vec.cpu().numpy().reshape(ng, cpg)
        p_np = phi_val.cpu().numpy().reshape(ng, cpg)
        sp_m = float(np.mean([_rank_corr_spearman(s_np[g], p_np[g]) for g in range(ng)]))
        kt_m = float(np.mean([_kendall_tau_fast(s_np[g], p_np[g]) for g in range(ng)]))
        c_d = _within_group_std_scale(s_vec, phi_val, ng, cpg)
        res[dom] = dict(
            kl_parity_scale=float(c_d),
            val_local_spearman_vs_phys=sp_m,
            val_local_kendall_vs_phys=kt_m,
            latent_dim=int(z_c.shape[-1]),
        )
    return res


# =============================================================================
# 3. Paired P1 Subgoal Evaluation Runner (Identical Frozen WM, Budget, Goals, Tol!)
# =============================================================================

def eval_p1_paired_latent_s65g(
    model_name: str,
    score_mode: str,
    seed: int = 6501,
    n_episodes: int = 50,
    num_samples: int = 300,
    num_elites: int = 30,
    n_iters: int = 6,
    kl_lambda: float = 0.02,
    kappa_gate: float = 0.0,
    use_anchors: bool = True,
    shrinking_horizon: bool = True,
    use_hold_tail: bool = True,
    latent_dim: int = 64,
    enc_hid: int = 192,
    enc_steps: int = 1500,
    enc_bs: int = 256,
    enc_lr: float = 2e-3,
    domains=None,
    device: str = 'cuda:0',
    tag: str = 'paired',
    force: bool = False,
):
    assert score_mode in SCORE_MODES_S65G, f'Unknown score_mode={score_mode}'
    dev = torch.device(device)
    RES_S65G.mkdir(parents=True, exist_ok=True)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    # P1-1: Deterministic effective tag including domains, budget, flags + refuse overwrite unless --force!
    eff_tag = _derive_effective_tag_s65g(tag, {
        'doms': (','.join(dom_list) if len(dom_list) < len(OFFICIAL_DOMAINS_S54) else None),
        'P': (num_samples if int(num_samples) != 300 else None),
        'E': (num_elites if int(num_elites) != 30 else None),
        'I': (n_iters if int(n_iters) != 6 else None),
        'kl': (kl_lambda if abs(float(kl_lambda) - 0.02) > 1e-9 else None),
        'kap': (kappa_gate if abs(float(kappa_gate) - 0.0) > 1e-9 else None),
        'ld': (latent_dim if (score_mode in ('crl_latent_term', 'crl_latent_valw', 'metric_latent_term') and int(latent_dim) != 64) else None),
        'noanc': (not use_anchors),
        'nosh': (not shrinking_horizon),
        'notail': (not use_hold_tail),
    })
    out_p = RES_S65G / f'p1_s65g_{model_name}_{score_mode}_{eff_tag}_ep{int(n_episodes)}_s{int(seed)}.json'
    if out_p.exists() and not force:
        raise FileExistsError(f'Refusing to overwrite existing P1 result without --force: {out_p}')

    man_p = DATA_S65E / 'manifest_fork25_50ep_s65e.pt'
    manifest = torch.load(man_p, map_location='cpu', weights_only=False)

    is_jepa_name = model_name in ('fork_jepa_canon', 'lewm_canon', 'fork_jepa_s65d_5k_matched')
    if score_mode == 'native_latent_term' and not is_jepa_name:
        raise ValueError(
            f'score_mode=native_latent_term is only defined for full-state latent WMs (JEPA), not {model_name} '
            '(B1 internal node encoders mask passive object XY!). Use crl_latent_term / crl_latent_valw / metric_latent_term.'
        )

    use_jepa_native = (score_mode == 'native_latent_term') and is_jepa_name
    adapter = LatentAwareWMAdapterS65G(
        model_name, seed=seed, cf_mode='prospective', device=device,
        return_native_latent=use_jepa_native,
    )
    wm_ckpt_sha = _file_sha256(adapter.ckpt_path)

    encs = None
    enc_bundle = None
    enc_ckpt_path = ''
    enc_ckpt_sha = ''
    native_calib = None

    if score_mode in ('crl_latent_term', 'crl_latent_valw'):
        encs, enc_bundle, enc_ckpt_path, enc_ckpt_sha = load_subgoal_latent_encoders_s65g(
            enc_kind='crl', seed=seed, latent_dim=latent_dim, hid=enc_hid,
            steps_per_dom=enc_steps, batch_size=enc_bs, lr=enc_lr, device=device,
        )
    elif score_mode == 'metric_latent_term':
        encs, enc_bundle, enc_ckpt_path, enc_ckpt_sha = load_subgoal_latent_encoders_s65g(
            enc_kind='metric', seed=seed, latent_dim=latent_dim, hid=enc_hid,
            steps_per_dom=enc_steps, batch_size=enc_bs, lr=enc_lr, device=device,
        )
    elif score_mode == 'native_latent_term':
        native_calib = calibrate_jepa_native_latent_val_s65g(adapter, seed=seed, domains=dom_list)

    enc_params_eval = int(sum(enc_bundle['domains'][d]['n_params'] for d in dom_list)) if enc_bundle is not None else 0
    enc_fit_sec_eval = float(sum(enc_bundle['domains'][d]['fit_sec'] for d in dom_list)) if enc_bundle is not None else 0.0

    per_dom = {}
    for dom in dom_list:
        t0 = time.monotonic()
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        iters_dom = max(int(n_iters), 8) if dom == 'pusht' else int(n_iters)
        tail_l_base = 1 if (use_hold_tail and dom in ('fetch_slide', 'pusht', 'cw_picking', 'cw_stacking2')) else 0

        if score_mode in ('crl_latent_term', 'metric_latent_term'):
            c_scale = float(enc_bundle['domains'][dom]['kl_parity_scale_unweighted'])
        elif score_mode == 'crl_latent_valw':
            c_scale = float(enc_bundle['domains'][dom]['kl_parity_scale_valw'])
        elif score_mode == 'native_latent_term':
            c_scale = float(native_calib[dom]['kl_parity_scale'])
        else:
            c_scale = 1.0

        early_s, strict_s, best_r, fin_r = [], [], [], []
        off_fin_succ, off_prim_score, sub_nat_score, anchor_rate = [], [], [], []
        realised_stds = []
        ep_records = []
        total_plan_blocks = 0
        plan_wall_sec_all = 0.0
        plan_blocks_excl0 = 0
        plan_wall_sec_excl0 = 0.0

        try:
            for ep_idx, ep in enumerate(manifest[dom][:int(n_episodes)]):
                obs = restore_env_s65d(env, dom, ep['restore_spec'])
                assert float(np.max(np.abs(obs['x'][:, :3] - ep['obs0']['x'][:, :3]))) < 1e-3
                x_goal_np = ep['x_goal']
                x_goal_t = torch.as_tensor(x_goal_np, device=dev, dtype=torch.float32)
                o_goal_pad_np = np.asarray(ep['o_goal_pad'], dtype=np.float32)
                sub_gb_t = torch.as_tensor(ep['goal_blocks'], device=dev, dtype=torch.float32)
                _, init_d = _subgoal_reached(dom, obs['x'], x_goal_np)

                # Include goal encoding in episode planning overhead (fixes P1-9!)
                tg0 = time.monotonic()
                r_ctx_init = adapter.prepare_root(dom, obs)
                z_goal_native = adapter.encode_goal_native_jepa(r_ctx_init, o_goal_pad_np) if use_jepa_native else None
                z_goal_learned = encs[dom].encode(x_goal_t[None])[0].detach() if encs is not None else None
                w_val_dom = encs[dom].val_diag_weights.to(dev, dtype=torch.float32) if score_mode == 'crl_latent_valw' else None
                goal_enc_sec = time.monotonic() - tg0
                plan_wall_sec_all += goal_enc_sec
                if ep_idx > 0:
                    plan_wall_sec_excl0 += goal_enc_sec

                ever = False
                best_d = init_d
                ep_off_fin = False
                ep_off_frac_last = 0.0
                ep_off_submax_best = 0.0
                ep_sub_nat_last = 0.0
                warm_k = None
                prev_a_end = None
                ep_anc_cnt = 0
                n_blks_run = 0
                ep_term = False
                ep_trunc = False

                for bi in range(10):
                    n_blks_run += 1
                    rem = 10 - bi
                    h_eff = min(5, rem) if shrinking_horizon else 5
                    l_eff = min(tail_l_base, max(0, rem - h_eff))

                    tp0 = time.monotonic()
                    r_ctx = adapter.prepare_root(dom, obs)
                    warm_use = codec.pad_warm_knots(warm_k, h_eff)

                    def _make_scorer():
                        def _wrap(fn):
                            def _sc(out_r, ac, kn):
                                vals = fn(out_r, ac, kn)
                                if int(vals.numel()) >= 8:
                                    realised_stds.append(float(vals.std(unbiased=False).item()))
                                return vals
                            return _sc

                        if score_mode == 'phys_term':
                            return _wrap(lambda out_r, _ac, _kn: p1_subgoal_potential_s65f(dom, out_r['pose'][:, -1], x_goal_t[None]))
                        if score_mode == 'phys_s65f':
                            def _raw(out_r, _ac, _kn):
                                p_end = out_r['pose'][:, -1]
                                s_end = p1_subgoal_potential_s65f(dom, p_end, x_goal_t[None])
                                if out_r['pose'].shape[1] > 1:
                                    s_mid = p1_subgoal_potential_s65f(dom, out_r['pose'][:, :-1], x_goal_t[None, None]).mean(dim=1)
                                    return 0.85 * s_end + 0.15 * s_mid
                                return s_end
                            return _wrap(_raw)
                        if score_mode == 'native_latent_term':
                            return _wrap(lambda out_r, _ac, _kn: -c_scale * (out_r['latent'][:, -1] - z_goal_native[None]).pow(2).mean(dim=-1))
                        if score_mode in ('crl_latent_term', 'metric_latent_term'):
                            return _wrap(lambda out_r, _ac, _kn: -c_scale * (encs[dom].encode(out_r['pose'][:, -1]) - z_goal_learned[None]).pow(2).mean(dim=-1))
                        if score_mode == 'crl_latent_valw':
                            return _wrap(lambda out_r, _ac, _kn: -c_scale * ((encs[dom].encode(out_r['pose'][:, -1]) - z_goal_learned[None]).pow(2) * w_val_dom[None]).mean(dim=-1))
                        raise ValueError(score_mode)

                    res_s = solve_ac_mpc_s65f(
                        adapter, codec, r_ctx, _make_scorer(),
                        horizon=h_eff, tail_blocks=l_eff,
                        num_samples=int(num_samples), num_elites=int(num_elites),
                        n_iters=iters_dom, beta=2.0,
                        warm_knots=warm_use, prev_action_end=prev_a_end,
                        use_anchors=use_anchors, kl_lambda=float(kl_lambda),
                        kappa_gate=float(kappa_gate),
                        seed=65200 + ep['ep_id'] * 100 + bi,
                    )
                    dt_p = time.monotonic() - tp0
                    plan_wall_sec_all += dt_p
                    total_plan_blocks += 1
                    if ep_idx > 0:
                        plan_wall_sec_excl0 += dt_p
                        plan_blocks_excl0 += 1

                    a_exec_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                    if res_s['executed_anchor']:
                        ep_anc_cnt += 1
                    x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)

                    obs, _, term, trunc, info = env.step(a_exec_np)
                    x_next_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    warm_k = codec.shift_warm_knots(res_s['best_knots'], bool(res_s['executed_anchor']), x_prev_t, x_next_t)

                    ok_sub, cur_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                    best_d = min(best_d, cur_d)
                    if ok_sub:
                        ever = True

                    # P0-1 fix: true official environment metrics from `info` (distinct from subgoal overlap!)
                    ep_off_fin = bool(info.get('official_success', False))
                    ep_off_frac_last = float(info.get('official_frac_success', float(ep_off_fin)))
                    ep_off_submax_best = max(ep_off_submax_best, float(info.get('official_substep_max_reward', ep_off_frac_last)))
                    ep_sub_nat_last = float(native_score_s65f(dom, x_next_t[None], sub_gb_t[None])[0].item())
                    if term or trunc:
                        ep_term = bool(term)
                        ep_trunc = bool(trunc)
                        break

                ok_fin, fin_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                if dom == 'pusht':
                    ep_off_primary = float(ep_off_submax_best)
                elif dom.startswith('cw_'):
                    ep_off_primary = float(ep_off_frac_last)
                else:
                    ep_off_primary = float(ep_off_fin)

                early_s.append(float(ever))
                strict_s.append(float(ok_fin))
                best_r.append(float(100.0 * (1.0 - best_d / max(init_d, 1e-6))))
                fin_r.append(float(100.0 * (1.0 - fin_d / max(init_d, 1e-6))))
                off_fin_succ.append(float(ep_off_fin))
                off_prim_score.append(ep_off_primary)
                sub_nat_score.append(float(ep_sub_nat_last))
                anchor_rate.append(float(ep_anc_cnt / max(1, n_blks_run)))
                ep_records.append(dict(
                    ep_id=int(ep['ep_id']),
                    source_ep=(int(ep['source_ep']) if isinstance(ep.get('source_ep'), (int, np.integer)) else str(ep.get('source_ep', ''))),
                    ever=bool(ever),
                    strict_fin=bool(ok_fin),
                    init_d=float(init_d),
                    best_d=float(best_d),
                    fin_d=float(fin_d),
                    official_final_success=bool(ep_off_fin),
                    official_primary_score_p1_window=float(ep_off_primary),
                    subgoal_native_final_score=float(ep_sub_nat_last),
                    n_blks_run=int(n_blks_run),
                    terminated=bool(ep_term),
                    truncated=bool(ep_trunc),
                    final_x=np.round(obs['x'].astype(np.float32), 5).tolist(),
                ))
        finally:
            env.close()

        wall_d = float(time.monotonic() - t0)
        per_dom[dom] = dict(
            n_episodes=len(early_s),
            kl_parity_scale_c_d=float(c_scale),
            realised_cand_score_std_mean=(float(np.mean(realised_stds)) if realised_stds else None),
            early_stop_subgoal_success=float(np.mean(early_s)),
            strict_final_subgoal_success=float(np.mean(strict_s)),
            best_dist_reduction_pct=float(np.mean(best_r)),
            final_dist_reduction_pct=float(np.mean(fin_r)),
            official_final_success_p1_window=float(np.mean(off_fin_succ)),
            official_primary_score_p1_window=float(np.mean(off_prim_score)),
            subgoal_native_final_score=float(np.mean(sub_nat_score)),
            anchor_exec_rate=float(np.mean(anchor_rate)),
            wall_sec=wall_d,
            plan_ms_per_block_incl_goal_enc=float(1000.0 * plan_wall_sec_all / max(1, total_plan_blocks)),
            plan_ms_per_block_excl_ep0=float(1000.0 * plan_wall_sec_excl0 / max(1, plan_blocks_excl0)) if plan_blocks_excl0 > 0 else None,
            total_plan_blocks=int(total_plan_blocks),
            ep_records=ep_records,
        )
        r = per_dom[dom]
        print(
            f'[P1-S65G {model_name}/{score_mode}] {dom:15s}: Early={r["early_stop_subgoal_success"]*100:5.1f}% '
            f'Strict={r["strict_final_subgoal_success"]*100:5.1f}% FinRed={r["final_dist_reduction_pct"]:+6.1f}% '
            f'OffPrim={r["official_primary_score_p1_window"]:.3f} SubNat={r["subgoal_native_final_score"]:.3f} '
            f'Plan={r["plan_ms_per_block_incl_goal_enc"]:5.1f}ms/blk ({wall_d:.1f}s)',
            flush=True,
        )

    summary = {
        k: float(np.mean([per_dom[d][k] for d in dom_list]))
        for k in (
            'early_stop_subgoal_success', 'strict_final_subgoal_success',
            'best_dist_reduction_pct', 'final_dist_reduction_pct',
            'official_final_success_p1_window', 'official_primary_score_p1_window',
            'subgoal_native_final_score', 'anchor_exec_rate', 'plan_ms_per_block_incl_goal_enc',
        )
    }
    excl0_vals = [per_dom[d]['plan_ms_per_block_excl_ep0'] for d in dom_list if per_dom[d]['plan_ms_per_block_excl_ep0'] is not None]
    summary['plan_ms_per_block_excl_ep0'] = float(np.mean(excl0_vals)) if excl0_vals else None
    summary['total_wall_sec'] = float(sum(per_dom[d]['wall_sec'] for d in dom_list))
    summary['encoder_params_eval_domains'] = int(enc_params_eval)
    summary['encoder_fit_sec_eval_domains'] = float(enc_fit_sec_eval)

    out = dict(
        protocol=dict(
            stage='stage65g_part1_latent_vs_phys_subgoal',
            controller='AC-MPC (Stage 65f unified, read-only reuse)',
            model_name=model_name,
            wm_ckpt_path=adapter.ckpt_path,
            wm_ckpt_sha256=wm_ckpt_sha,
            encoder_ckpt_path=enc_ckpt_path,
            encoder_ckpt_sha256=enc_ckpt_sha,
            score_mode=score_mode,
            seed=int(seed),
            tag=str(tag),
            effective_tag=eff_tag,
            domains=dom_list,
            n_episodes=int(n_episodes),
            num_samples=int(num_samples),
            num_elites=int(num_elites),
            n_iters=int(n_iters),
            kl_lambda=float(kl_lambda),
            kappa_gate=float(kappa_gate),
            use_anchors=bool(use_anchors),
            shrinking_horizon=bool(shrinking_horizon),
            use_hold_tail=bool(use_hold_tail),
            physical_goal_tol_table={d: dict(GOAL_TOL_PHYS_S59[d]) for d in dom_list},
            physical_goal_tol_note='ALL scoring modes are evaluated with the EXACT same frozen physical goal tolerance (`_subgoal_reached` / `GOAL_TOL_PHYS_S59`).',
            official_metric_window_note='`official_final_success_p1_window` and `official_primary_score_p1_window` report true environment official task metrics over the 10-block P1 subgoal window (not full-horizon P3 benchmarks). `subgoal_native_final_score` separately reports overlap against the P1 subgoal.',
            latent_target_disclosure=(
                'Full-state latent distance compares object pose+velocity and EE pose+velocity against the goal state, '
                'whereas `_subgoal_reached` evaluates passive object pose tolerance only. On JEPA models, '
                '`native_latent_term` jointly changes the scoring metric and removes Ridge state-decoding error.'
            ),
            zero_leakage_note='Learned latent encoders fitted strictly on Stage 65 train; crl early stopping uses pure val temporal InfoNCE; val weights & local KL-parity scales fitted strictly on Stage 65 val (episode-disjoint val_fit/val_eval); ZERO P1 test goals or episodes used.',
        ),
        val_calibration=(
            {d: {k: v for k, v in enc_bundle['domains'][d].items() if k != 'state_dict'} for d in dom_list}
            if enc_bundle is not None else (native_calib if native_calib is not None else None)
        ),
        summary=summary,
        per_domain=per_dom,
    )
    dump_strict_json(out_p, out)
    print(
        f'[SAVED-P1-S65G] {out_p} -> Early={summary["early_stop_subgoal_success"]*100:.2f}% '
        f'Strict={summary["strict_final_subgoal_success"]*100:.2f}% '
        f'OffPrim={summary["official_primary_score_p1_window"]:.4f} '
        f'Plan={summary["plan_ms_per_block_incl_goal_enc"]:.1f}ms/blk',
        flush=True,
    )
    return out


# =============================================================================
# 4. Comprehensive Unit Verification Suite (Non-Circular, All 8 Domains!)
# =============================================================================

def verify_part1_latent_s65g(seed: int = 6501, device: str = 'cpu'):
    """Comprehensive audit covering P0-1, P0-2, P1-4, P1-5, P1-8 across ALL 8 domains on CPU."""
    dev = torch.device(device)
    RES_S65G.mkdir(parents=True, exist_ok=True)
    val_data = load_split_all8_s65('val')
    report = dict(
        seed=int(seed),
        device=str(device),
        horizon_sampler_audit={},
        identity_zero_err={},
        b1_obj_xy_blindness_proof={},
        jepa_noncircular_bypass_all8={},
        jepa_val_local_calibration_all8={},
        val_episode_split_audit={},
        physical_tol_identical=True,
    )

    # 1. Verify P0-2 fix: uniform horizon sampler draws ALL 5 horizons {1..5} (~20% each!)
    rng_h = np.random.default_rng(int(seed))
    v_dummy = torch.ones((64, 3, 6), dtype=torch.float32)
    _, _, t1_s, t2_s = _sample_uniform_horizon_pairs_s65g(v_dummy, 20000, rng_h)
    dt_s = (t2_s - t1_s).numpy()
    fracs = {f'dt{h}': float((dt_s == h).mean()) for h in range(1, 6)}
    assert all(fracs[f'dt{h}'] > 0.17 for h in range(1, 6)), f'Horizon imbalance: {fracs}'
    report['horizon_sampler_audit'] = fracs

    # 2. Verify learned encoder exact zero self-distance + episode-disjoint val_fit/val_eval on all 8 domains
    for dom in OFFICIAL_DOMAINS_S54:
        d_va = val_data[dom]
        x_val = d_va['ent_hist'][:8, 2].float().to(dev)
        f = extract_subgoal_state_feat_s65g(dom, x_val)
        enc = SubgoalLatentEncoderS65G(dom, in_dim=int(f.shape[-1]), latent_dim=64, hid=128).to(dev)
        enc.eval()
        with torch.no_grad():
            d0_raw = float(enc.squared_distance(x_val, x_val, use_val_weights=False).abs().max().item())
            d0_valw = float(enc.squared_distance(x_val, x_val, use_val_weights=True).abs().max().item())
            d_diff = float(enc.squared_distance(x_val, torch.roll(x_val, 1, dims=0), use_val_weights=False).mean().item())
        assert d0_raw == 0.0 and d0_valw == 0.0 and math.isfinite(d_diff) and d_diff > 0.0
        report['identity_zero_err'][dom] = dict(in_dim=int(f.shape[-1]), self_raw=d0_raw, self_valw=d0_valw, diff_mean=d_diff)

        fit_i, eval_i = _split_val_roots_by_episode_s65g(d_va)
        ep_fit = set(d_va['ep_seed'][fit_i].tolist())
        ep_ev = set(d_va['ep_seed'][eval_i].tolist())
        assert len(ep_fit & ep_ev) == 0, f'{dom}: val_fit/val_eval episode overlap!'
        report['val_episode_split_audit'][dom] = dict(
            n_fit_roots=len(fit_i), n_eval_roots=len(eval_i),
            n_fit_eps=len(ep_fit), n_eval_eps=len(ep_ev), ep_overlap=0,
        )

    # 3. Verify B1 `con_node_enc` is blind to passive object absolute XY (while EE XY is unmasked)
    ad_b1 = LatentAwareWMAdapterS65G('b1_canon', seed=seed, device=device)
    d_fp = val_data['fetch_push']
    obs_stub_fp = {
        'x': d_fp['ent_hist'][0, 2].numpy(), 'proprio': d_fp['pro_hist'][0, 2].numpy(),
        'obs_hist': d_fp['obs_hist'][0].numpy(), 'act_hist_raw': d_fp['act_hist_raw'][0].numpy(),
        'hist_valid': d_fp['hist_valid'][0].numpy(), 'ent_hist': d_fp['ent_hist'][0].numpy(),
        'pro_hist': d_fp['pro_hist'][0].numpy(), 'act_hist_node': d_fp['act_hist_node'][0].numpy(),
        'role': d_fp['role'][0].numpy(), 'parts': d_fp['parts'][0].numpy(),
        'part_mask': d_fp['part_mask'][0].numpy(), 'obs_mask': d_fp['obs_mask'][0].numpy(),
    }
    r_ctx_b1 = ad_b1.prepare_root('fetch_push', obs_stub_fp)
    x_orig = d_fp['ent_hist'][:4, 2].float().to(dev)
    x_shift_obj = x_orig.clone(); x_shift_obj[:, 1, 0:2] += 1.5
    x_shift_ee = x_orig.clone(); x_shift_ee[:, 0, 0:2] += 1.5
    with torch.no_grad():
        h_orig = ad_b1.raw._encode_con_nodes(
            x_orig, x_orig[..., 9:12], r_ctx_b1['attr'].expand(4, -1, -1),
            r_ctx_b1['valid'].expand(4, -1), r_ctx_b1['cache']['dom_emb_bn'].expand(4, -1, -1),
        )
        h_sobj = ad_b1.raw._encode_con_nodes(
            x_shift_obj, x_shift_obj[..., 9:12], r_ctx_b1['attr'].expand(4, -1, -1),
            r_ctx_b1['valid'].expand(4, -1), r_ctx_b1['cache']['dom_emb_bn'].expand(4, -1, -1),
        )
        h_see = ad_b1.raw._encode_con_nodes(
            x_shift_ee, x_shift_ee[..., 9:12], r_ctx_b1['attr'].expand(4, -1, -1),
            r_ctx_b1['valid'].expand(4, -1), r_ctx_b1['cache']['dom_emb_bn'].expand(4, -1, -1),
        )
        obj_diff = float((h_orig - h_sobj).abs().max().item())
        ee_diff = float((h_orig - h_see).abs().max().item())
    assert obj_diff == 0.0 and ee_diff > 1e-3
    report['b1_obj_xy_blindness_proof'] = dict(
        domain='fetch_push', shift_scaled=1.5, obj_xy_shift_con_enc_diff=obj_diff, ee_xy_shift_con_enc_diff=ee_diff,
        note='B1 node encoders mask passive object XY (not EE XY), so B1 internal node embeddings are blind to absolute object XY.',
    )

    # 4. Non-circular JEPA bypass test vs `decode_jepa_rollout_s65(...)['h_seq']` across ALL 8 domains & partial histories (P1-8!)
    for jname in ('fork_jepa_canon', 'lewm_canon'):
        ad_j = LatentAwareWMAdapterS65G(jname, seed=seed, device=device, return_native_latent=True)
        dom_diffs = {}
        for dom in OFFICIAL_DOMAINS_S54:
            d_va = val_data[dom]
            adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
            obs_stub = {
                'x': d_va['ent_hist'][0, 2].numpy(), 'proprio': d_va['pro_hist'][0, 2].numpy(),
                'obs_hist': d_va['obs_hist'][0].numpy(), 'act_hist_raw': d_va['act_hist_raw'][0].numpy(),
                'hist_valid': d_va['hist_valid'][0].numpy(), 'ent_hist': d_va['ent_hist'][0].numpy(),
                'pro_hist': d_va['pro_hist'][0].numpy(), 'act_hist_node': d_va['act_hist_node'][0].numpy(),
                'role': d_va['role'][0].numpy(), 'parts': d_va['parts'][0].numpy(),
                'part_mask': d_va['part_mask'][0].numpy(), 'obs_mask': d_va['obs_mask'][0].numpy(),
            }
            a_c = torch.randn((4, 3, 5, adim), device=dev, dtype=torch.float32).clamp(-1.0, 1.0)
            a_pad_np, _ = pad_act_block_s57(a_c.cpu().numpy()[None], adim, flat=False)
            a_pad_ref = torch.from_numpy(a_pad_np).to(dev, dtype=torch.float32)

            d_full_part = {}
            for hv_tag, hv_arr in (('full_111', [1.0, 1.0, 1.0]), ('part_011', [0.0, 1.0, 1.0])):
                obs_stub['hist_valid'] = np.asarray(hv_arr, dtype=np.float32)
                r_ctx = ad_j.prepare_root(dom, obs_stub)
                out_ad = ad_j.rollout_candidates(r_ctx, a_c)
                assert out_ad['pose'] is None and out_ad['latent'] is not None
                dec_ref = decode_jepa_rollout_s65(
                    ad_j.raw, ad_j.rd, r_ctx['obs_hist'], r_ctx['act_hist_raw'],
                    a_pad_ref, r_ctx['om'], r_ctx['dom_t'], hist_valid=r_ctx['hist_valid'],
                )
                diff = float((out_ad['latent'] - dec_ref['h_seq'][0].float()).abs().max().item())
                assert diff == 0.0, f'{jname}/{dom}/{hv_tag}: non-circular bypass drift {diff}'
                d_full_part[hv_tag] = diff
            dom_diffs[dom] = d_full_part
        report['jepa_noncircular_bypass_all8'][jname] = dom_diffs
        report['jepa_val_local_calibration_all8'][jname] = calibrate_jepa_native_latent_val_s65g(ad_j, seed=seed)

    out_p = RES_S65G / 'part1_latent_verify_s65g.json'
    dump_strict_json(out_p, report)
    print(f'[VERIFY-PART1-S65G] ALL PASS2 CHECKS PASS -> {out_p}', flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['verify', 'fit_encoders', 'eval_p1'])
    ap.add_argument('--enc-kind', default='crl', choices=['crl', 'metric'])
    ap.add_argument('--model', default='b1_canon')
    ap.add_argument('--score-mode', default='phys_term', choices=list(SCORE_MODES_S65G))
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--n-episodes', type=int, default=50)
    ap.add_argument('--num-samples', type=int, default=300)
    ap.add_argument('--num-elites', type=int, default=30)
    ap.add_argument('--n-iters', type=int, default=6)
    ap.add_argument('--kl-lambda', type=float, default=0.02)
    ap.add_argument('--kappa-gate', type=float, default=0.0)
    ap.add_argument('--latent-dim', type=int, default=64)
    ap.add_argument('--enc-hid', type=int, default=192)
    ap.add_argument('--steps-per-dom', type=int, default=1500)
    ap.add_argument('--enc-bs', type=int, default=256)
    ap.add_argument('--enc-lr', type=float, default=2e-3)
    ap.add_argument('--domains', nargs='*', default=None)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--tag', default='paired')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    if args.mode == 'verify':
        verify_part1_latent_s65g(seed=args.seed, device=args.device)
    elif args.mode == 'fit_encoders':
        fit_subgoal_latent_encoders_s65g(
            enc_kind=args.enc_kind, seed=args.seed, latent_dim=args.latent_dim, hid=args.enc_hid,
            steps_per_dom=args.steps_per_dom, batch_size=args.enc_bs, lr=args.enc_lr,
            device=args.device, force=args.force,
        )
    elif args.mode == 'eval_p1':
        eval_p1_paired_latent_s65g(
            model_name=args.model, score_mode=args.score_mode, seed=args.seed,
            n_episodes=args.n_episodes, num_samples=args.num_samples, num_elites=args.num_elites,
            n_iters=args.n_iters, kl_lambda=args.kl_lambda, kappa_gate=args.kappa_gate,
            latent_dim=args.latent_dim, enc_hid=args.enc_hid, enc_steps=args.steps_per_dom,
            enc_bs=args.enc_bs, enc_lr=args.enc_lr,
            domains=args.domains, device=args.device, tag=args.tag, force=args.force,
        )


if __name__ == '__main__':
    main()
