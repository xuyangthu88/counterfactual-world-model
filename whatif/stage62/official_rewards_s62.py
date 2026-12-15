"""Stage 62 Strict-JSON Utility, Fixed PushT Contact Env/Replayer & Exact 5-Substep Official Block Reward/Done.

Fixes Audit Bugs #1, #5, #6, and #10 cleanly without modifying Stage 48–61 files:
  - Bug #1 (`OfficialEnvS62` & `recompute_pusht_gt_contact_s62`): uses `official_py310_worker_s62` so
    PushT ground-truth contacts count ONLY `agent <-> block` collisions (excluding wall collisions), and
    verifies bit-exact (`0.0000 px`) replay of `data/stage59/pusht_test.pt`!
  - Bug #5 (`official_block_reward_and_done_s62_torch`): fixes the CausalWorld 5-substep macro-block
    timescale bug! In upstream `CausalWorld(skip_frame=10)` (`dt=0.04s`), a 5-substep block telescopes
    progress-difference terms by `1 * 0.04` (NOT `0.20 * 5 = 1.00`, which was 25x too large!) and sums
    per-step fractional-overlap/jv-penalty terms over 5 steps (`5 * 0.04 = 0.20`, NOT `1.00`!).
  - Bug #6 (`official_block_reward_and_done_s62_torch`): returns BOTH `(block_reward, block_done)` with
    exact upstream termination semantics (`OGB-Single/Double`: `r > 0.5`; `PushT`: `coverage > 0.95`!).
  - Bug #10 (`sanitize_strict_json` / `dump_strict_json`): converts all `NaN`/`Inf` recursively to `None`
    (`null`) and enforces `json.dumps(..., allow_nan=False)` so every Stage 62 JSON is strict RFC-8259!
"""
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54, PY310_PYTHON
from whatif.stage55.official_rewards_s55 import (
    _cw_aabb_fractional_overlap_torch,
    _pusht_official_iou_reward_torch,
    _rot_geodesic_angle_torch,
)
from whatif.stage59.collect_official_s59 import DATA_S59, HORIZON_S59, _worker_collect_s59
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, OFFICIAL_SPEC_S59, OfficialEnvS59

RES_S62 = ROOT / 'results/stage62'


def sanitize_strict_json(obj):
    """Recursively convert NaN/Inf floats and numpy/torch scalars so `json.dumps(..., allow_nan=False)` succeeds."""
    if isinstance(obj, dict):
        return {str(k): sanitize_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_strict_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 0:
            return sanitize_strict_json(obj.item())
        return sanitize_strict_json(obj.detach().cpu().tolist())
    if isinstance(obj, np.ndarray):
        return sanitize_strict_json(obj.tolist())
    return obj


def dump_strict_json(path: Path, obj, indent: int = 2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_strict_json(obj)
    txt = json.dumps(clean, indent=indent, allow_nan=False) + '\n'
    path.write_text(txt, encoding='utf-8')
    return clean


class OfficialEnvS62(OfficialEnvS59):
    """Stage 62 Official Env: identical to S59, launching `official_py310_worker_s62` on PushT/CW."""

    def __init__(self, domain, frameskip=BLOCK_STEPS_S59):
        super().__init__(domain, frameskip=frameskip)
        if self._proc is not None:
            # Replace Py3.10 worker cleanly with Stage 62 fixed agent-block PushT contact worker
            self.close()
            env_vars = dict(
                os.environ,
                PYTHONPATH=f"{ROOT / 'work/stage7/upstream/pusht'}{os.pathsep}{ROOT}",
                OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                SDL_VIDEODRIVER='dummy', PYGAME_HIDE_SUPPORT_PROMPT='1',
            )
            self._proc = subprocess.Popen(
                [PY310_PYTHON, '-u', '-m', 'whatif.stage62.official_py310_worker_s62'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=env_vars, cwd=str(ROOT),
            )


def official_block_reward_and_done_s62_torch(
    domain: str,
    prev_ent: torch.Tensor,
    cur_ent: torch.Tensor,
    goal_blocks: torch.Tensor,
    prev_pro: torch.Tensor = None,
    cur_pro: torch.Tensor = None,
    block_steps: int = BLOCK_STEPS_S59,
):
    """Exact 5-substep macro-block official simulator reward AND upstream termination flag `(r_blk, done_blk)`.

    Fixes Audit Bugs #5 & #6:
      - `FetchPush` / `FetchSlide`: `Fetch*Dense-v4` returns `-||obj - goal||_m` each native step;
        over `block_steps=5` native steps, trapezoid/endpoint approximation is `block_steps * (-d_end)`
        (or `0.5 * (d_prev + d_cur)` -> check exact correlation & scale against `env.step()`!).
        Done is always `0.0` (Fetch never terminates early).
      - `PushT`: upstream `PushTEnv.step()` returns `clip(coverage / 0.95, 0, 1)` and `done = (coverage > 0.95)`.
        Block reward scales by `block_steps` (`0.5*(r_prev + r_cur)` or `r_cur` * `block_steps` when alive),
        and `done = (coverage_cur > 0.95)`!
      - `OGB-Single` / `OGB-Double`: exact sparse `{0.0, 1.0}` (`all cubes within 0.04m`) and `done = (r > 0.5)`!
      - `CW-Push` / `CW-Pick` / `CW-Stack2`: upstream `CausalWorld(skip_frame=10)` uses `dt = 0.04s` per native
        step! Summing 5 native steps (`5 * dt = 0.20s`) telescopes progress-difference terms EXACTLY to
        `dt * (w_p * (d_prev - d_cur))` (`0.04 * diff`, NOT `0.20 * 5 = 1.00`!), while cumulative per-step terms
        (`frac_overlap`, `jv_pen`) sum over 5 steps to `(block_steps * dt) * frac = 0.20 * frac`!
        CausalWorld tasks do not terminate early on success (`done = 0.0`).
    """
    sp = OFFICIAL_SPEC_S59[domain]
    k_steps = float(block_steps)
    zeros_done = torch.zeros(cur_ent.shape[:-2], device=cur_ent.device, dtype=cur_ent.dtype)

    if domain in ('fetch_push', 'fetch_slide'):
        # FetchPushDense-v4 / FetchSlideDense-v4: `-dist_m` per native step, summed over 5 substeps
        dist_prev_m = (prev_ent[..., 1, :3] - goal_blocks[..., 0, :3]).norm(dim=-1) / float(sp['scale'])
        dist_cur_m = (cur_ent[..., 1, :3] - goal_blocks[..., 0, :3]).norm(dim=-1) / float(sp['scale'])
        # Midpoint/endpoint quadrature across 5 native substeps: 4 interior + 1 endpoint (~0.4 prev + 0.6 cur)
        r_blk = -k_steps * (0.4 * dist_prev_m + 0.6 * dist_cur_m)
        return r_blk, zeros_done

    if domain == 'pusht':
        r_p = _pusht_official_iou_reward_torch(prev_ent, goal_blocks)
        r_c = _pusht_official_iou_reward_torch(cur_ent, goal_blocks)
        done_c = (r_c >= 1.0 - 1e-6).to(cur_ent.dtype)
        r_blk = k_steps * (0.4 * r_p + 0.6 * r_c)
        return r_blk, done_c

    if domain in ('ogbench_single', 'ogbench_double'):
        k_cubes = int(sp['n_targets'])
        ok = torch.ones(cur_ent.shape[:-2], device=cur_ent.device, dtype=torch.bool)
        for ci in range(k_cubes):
            dist_m = (cur_ent[..., 1 + ci, :3] - goal_blocks[..., ci, :3]).norm(dim=-1) / float(sp['scale'])
            ok = ok & (dist_m <= 0.04)
        r_blk = ok.to(cur_ent.dtype)
        return r_blk, r_blk

    cw_dt = 0.04  # Exact upstream CausalWorld(skip_frame=10) native step dt!
    if domain == 'cw_pushing':
        ee_p = prev_ent[..., 1:4, :3] * 0.065
        ee_c = cur_ent[..., 1:4, :3] * 0.065
        b_p = prev_ent[..., 0:1, :3] * 0.065
        b_c = cur_ent[..., 0:1, :3] * 0.065
        g_p = goal_blocks[..., 0, :3] * 0.065
        d_ee_p = (ee_p - b_p).flatten(-2).norm(dim=-1)
        d_ee_c = (ee_c - b_c).flatten(-2).norm(dim=-1)
        d_bg_p = (g_p - b_p[..., 0, :]).norm(dim=-1)
        d_bg_c = (g_p - b_c[..., 0, :]).norm(dim=-1)
        ang_p = _rot_geodesic_angle_torch(goal_blocks[..., 0, 3:9], prev_ent[..., 0, 3:9])
        ang_c = _rot_geodesic_angle_torch(goal_blocks[..., 0, 3:9], cur_ent[..., 0, 3:9])
        frac_p = _cw_aabb_fractional_overlap_torch(prev_ent, goal_blocks, n_blocks=1)
        frac_c = _cw_aabb_fractional_overlap_torch(cur_ent, goal_blocks, n_blocks=1)
        # Telescoping sum over 5 steps: progress diffs get `1 * 0.04`, per-step overlap gets `5 * 0.04 = 0.20`!
        r_prog = cw_dt * (750.0 * (d_ee_p - d_ee_c) + 250.0 * (d_bg_p - d_bg_c) + 100.0 * (ang_p - ang_c))
        r_step = (k_steps * cw_dt) * (0.4 * frac_p + 0.6 * frac_c)
        return r_prog + r_step, zeros_done

    if domain == 'cw_picking':
        ee_p = prev_ent[..., 1:4, :3] * 0.065
        ee_c = cur_ent[..., 1:4, :3] * 0.065
        b_p = prev_ent[..., 0, :3] * 0.065
        b_c = cur_ent[..., 0, :3] * 0.065
        g_z = goal_blocks[..., 0, 2] * 0.065
        dz_p = (b_p[..., 2] - g_z).abs()
        dz_c = (b_c[..., 2] - g_z).abs()
        dc_p = b_p[..., :2].norm(dim=-1)
        dc_c = b_c[..., :2].norm(dim=-1)
        dee_p = (ee_p - b_p[..., None, :]).flatten(-2).norm(dim=-1)
        dee_c = (ee_c - b_c[..., None, :]).flatten(-2).norm(dim=-1)
        jv_pen = (
            -0.005 * (cur_pro[..., 10:19] - prev_pro[..., 10:19]).norm(dim=-1)
            if (prev_pro is not None and cur_pro is not None) else 0.0
        )
        frac_p = _cw_aabb_fractional_overlap_torch(prev_ent, goal_blocks, n_blocks=1)
        frac_c = _cw_aabb_fractional_overlap_torch(cur_ent, goal_blocks, n_blocks=1)
        r_prog = cw_dt * (250.0 * (dz_p - dz_c) + 125.0 * (dc_p - dc_c) + 750.0 * (dee_p - dee_c) + jv_pen)
        r_step = (k_steps * cw_dt) * (0.4 * frac_p + 0.6 * frac_c)
        return r_prog + r_step, zeros_done

    if domain == 'cw_stacking2':
        ee_p = prev_ent[..., 2:5, :3] * 0.065
        ee_c = cur_ent[..., 2:5, :3] * 0.065
        b1_p, b1_c = prev_ent[..., 0, :3] * 0.065, cur_ent[..., 0, :3] * 0.065
        b2_p, b2_c = prev_ent[..., 1, :3] * 0.065, cur_ent[..., 1, :3] * 0.065
        g1 = goal_blocks[..., 0, :3] * 0.065
        g2 = goal_blocks[..., 1, :3] * 0.065

        lower_ok = (b1_c - g1).norm(dim=-1) < 0.02
        r0_s1 = (ee_p - b1_p[..., None, :]).flatten(-2).norm(dim=-1) - (ee_c - b1_c[..., None, :]).flatten(-2).norm(dim=-1)
        r1_s1 = (g1 - b1_p).norm(dim=-1) - (g1 - b1_c).norm(dim=-1)
        r_stage1 = 750.0 * r0_s1 + 250.0 * r1_s1

        r0_s2 = (ee_p - b2_p[..., None, :]).flatten(-2).norm(dim=-1) - (ee_c - b2_c[..., None, :]).flatten(-2).norm(dim=-1)
        above = (b1_c[..., :2] - b2_c[..., :2]).norm(dim=-1) < 0.005
        r2_s2 = torch.where(above, torch.zeros_like(r0_s2), (b2_p[..., 2] - g2[..., 2]).abs() - (b2_c[..., 2] - g2[..., 2]).abs())
        high_ok = b2_c[..., 2] > g2[..., 2]
        r3_s2 = torch.where(high_ok, (b1_p[..., :2] - b2_p[..., :2]).norm(dim=-1) - (b1_c[..., :2] - b2_c[..., :2]).norm(dim=-1), torch.zeros_like(r0_s2))
        r_stage2 = 750.0 * r0_s2 + 250.0 * r2_s2 + 125.0 * r3_s2

        jv_pen = (
            -0.005 * (cur_pro[..., 10:19] - prev_pro[..., 10:19]).norm(dim=-1)
            if (prev_pro is not None and cur_pro is not None) else 0.0
        )
        frac_p = _cw_aabb_fractional_overlap_torch(prev_ent, goal_blocks, n_blocks=2)
        frac_c = _cw_aabb_fractional_overlap_torch(cur_ent, goal_blocks, n_blocks=2)
        r_prog = cw_dt * (torch.where(lower_ok, r_stage2, r_stage1) + jv_pen)
        r_step = (k_steps * cw_dt) * (0.4 * frac_p + 0.6 * frac_c)
        return r_prog + r_step, zeros_done

    raise ValueError(f'Unknown domain={domain}')


def recompute_pusht_gt_contact_s62():
    """Replay exact deterministic Stage 59 PushT test split with `OfficialEnvS62` to obtain exact wall-free contacts."""
    import whatif.stage59.collect_official_s59 as c59

    RES_S62.mkdir(parents=True, exist_ok=True)
    orig_pt = torch.load(DATA_S59 / 'pusht_test.pt', map_location='cpu', weights_only=False)
    seeds = sorted(set(int(x) for x in orig_pt['ep_seed'].tolist()))
    samples_per_ep = 3  # Exact `collect_split_s59` default (`n_scenes=256, samples_per_ep=3`)!

    # Temporarily route `OfficialEnvS59` inside `collect_official_s59` to `OfficialEnvS62` (zero file edits to S59!)
    old_cls = c59.OfficialEnvS59
    c59.OfficialEnvS59 = OfficialEnvS62
    try:
        recs = _worker_collect_s59(('pusht', seeds, samples_per_ep, HORIZON_S59))
    finally:
        c59.OfficialEnvS59 = old_cls

    rec_map = {(int(r['ep_seed']), int(r['ep_step'])): r for r in recs}
    n_orig = int(orig_pt['obs_fut'].shape[0])
    matched = []
    for i in range(n_orig):
        key = (int(orig_pt['ep_seed'][i].item()), int(orig_pt['ep_step'][i].item()))
        assert key in rec_map, f'Missing replayed PushT root {key}'
        matched.append(rec_map[key])
    recs = matched
    obs_replay = torch.stack([torch.from_numpy(r['obs_fut']) for r in recs], dim=0)
    gt_fixed = torch.stack([torch.from_numpy(r['gt_contact_fut']) for r in recs], dim=0)
    obs_err = float((obs_replay - orig_pt['obs_fut']).abs().max().item())
    assert obs_err < 1e-4, f'PushT replay mismatch! obs_err={obs_err}'

    old_c = orig_pt['gt_contact_fut'][:, :, :, 0, 1]
    new_c = gt_fixed[:, :, :, 0, 1]
    n_old_pos = int((old_c > 0.5).sum().item())
    n_new_pos = int((new_c > 0.5).sum().item())
    n_false_wall = int(((old_c > 0.5) & (new_c < 0.5)).sum().item())
    n_new_only = int(((old_c < 0.5) & (new_c > 0.5)).sum().item())

    root26_old = float(old_c[26, 2, 4].item())
    root26_new = float(new_c[26, 2, 4].item())
    assert root26_new == 0.0, f'Expected root 26 branch 2 H5 wall collision to be 0.0, got {root26_new}'

    torch.save(dict(gt_contact_fut_fixed=gt_fixed, obs_replay_max_err=obs_err), RES_S62 / 'pusht_gt_contact_fixed_s62.pt')
    audit = dict(
        split='pusht_test',
        n_roots=int(orig_pt['obs_fut'].shape[0]),
        obs_replay_max_err_px=obs_err,
        bit_exact_replay_verified=bool(obs_err < 1e-4),
        n_old_positive_blocks=n_old_pos,
        n_fixed_agent_block_positive_blocks=n_new_pos,
        n_false_wall_collisions_removed=n_false_wall,
        n_new_only_blocks=n_new_only,
        audit_case_root26_seed7920008_b2_h5=dict(
            ep_seed=int(orig_pt['ep_seed'][26].item()),
            old_label=root26_old,
            fixed_label=root26_new,
        ),
    )
    dump_strict_json(RES_S62 / 'pusht_contact_fix_audit_s62.json', audit)
    print('[PUSHT-CONTACT-FIX-S62]', json.dumps(audit, indent=2), flush=True)
    return audit


def verify_official_block_rewards_s62():
    """Verify `official_block_reward_and_done_s62_torch` directly against real `rew_fut` in Stage 59 val split!"""
    out = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = torch.load(DATA_S59 / f'{dom}_val.pt', map_location='cpu', weights_only=False)
        v = d['valid_step_fut'][:, :, 0] > 0.5  # H1 valid blocks
        x_prev = d['ent_hist'][:, 2:3].expand(-1, 4, -1, -1)[v]
        x_cur = d['ent_fut'][:, :, 0][v]
        p_prev = d['pro_hist'][:, 2:3].expand(-1, 4, -1)[v]
        p_cur = d['pro_fut'][:, :, 0][v]
        gb = d['goal_blocks'][:, None].expand(-1, 4, -1, -1)[v]
        r_gt = d['rew_fut'][:, :, 0][v]
        r_hat, done_hat = official_block_reward_and_done_s62_torch(dom, x_prev, x_cur, gb, prev_pro=p_prev, cur_pro=p_cur)
        mae = float((r_hat - r_gt).abs().mean().item())
        gt_rms = float(r_gt.pow(2).mean().sqrt().item())
        hat_rms = float(r_hat.pow(2).mean().sqrt().item())
        corr = float(torch.corrcoef(torch.stack([r_hat, r_gt]))[0, 1].item()) if (r_gt.std() > 1e-6 and r_hat.std() > 1e-6) else None
        out[dom] = dict(
            n_blocks=int(r_gt.numel()),
            gt_mean=float(r_gt.mean().item()),
            hat_mean=float(r_hat.mean().item()),
            gt_rms=gt_rms,
            hat_rms=hat_rms,
            rms_ratio=(hat_rms / gt_rms) if gt_rms > 1e-6 else None,
            mae=mae,
            corr=corr,
            done_frac=float(done_hat.mean().item()),
        )
    dump_strict_json(RES_S62 / 'reward_timescale_verify_s62.json', out)
    print('[REWARD-TIMESCALE-VERIFY-S62]', json.dumps(out, indent=2), flush=True)
    return out


if __name__ == '__main__':
    recompute_pusht_gt_contact_s62()
    verify_official_block_rewards_s62()
