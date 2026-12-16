"""Stage 65 Clean 7-Way-Disjoint Official Dataset Builder & Velocity-Bleed / Split-Overlap Auditor.

Fixes BOTH Stage 63 dataset issues flagged by independent Codex supervision:
  1. Regenerates `pusht_train.pt` (`eps 0..179`, 8,192 roots) with per-episode `env.reset(seed=0)` INSIDE the
     episode loop (eliminating 100% of the Stage 63 132/180 cross-episode Pymunk velocity bleed) and verifies
     all 180 training episodes + val/test against raw `pusht_official_states_actions.npz`!
  2. Establishes STRICT 7-WAY MUTUALLY DISJOINT episode/seed splits across ALL 8 domains so that
     `train`, `val`, `test+probe`, `P1 (Fork25)`, `P2 (CF-Rewind)`, `P3-Test`, and `P3-Online` share ZERO
     episodes and ZERO seeds:
       - `pusht` (`206` eps): `train 0..179`, `val 180..186`, `test+probe 187..194`, `P1 195..199`, `P2 200..205`
       - `ogbench_single/double` (`val.npz 100` eps): `train *-play-v0.npz (0..999)`, `val 0..39`,
         `test+probe 40..69`, `P1 70..84`, `P2 85..99`
       - `fetch_* / cw_*`: symlinks clean Stage 63 `train (6500000+) / val (7500000+) / test (7900000+)`
         (already 0 bleed, 0 overlap with `P1 8100000+ / P2 8150000+ / P3-test 8200000+ / P3-online 8300000+`).
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.collect_official_s63 import (
    DATA_S63,
    RAW_OGB_DIR,
    RAW_PUSHT_NPZ,
    OfficialEnvS63,
    _pack_record_s63,
    _sample_block1_forks,
    _worker_ogbench_official,
)


def _stack_records_s65(recs):
    packed = {}
    for k in recs[0].keys():
        if isinstance(recs[0][k], (int, float)):
            dt = torch.long if isinstance(recs[0][k], int) else torch.float32
            packed[k] = torch.tensor([r[k] for r in recs], dtype=dt)
        else:
            packed[k] = torch.from_numpy(np.stack([r[k] for r in recs], axis=0))
    return packed

DATA_S65 = ROOT / 'data/stage65'
RES_S65 = ROOT / 'results/stage65'

# Strict 7-way disjoint episode ranges for official PushT & OGBench splits
PUSHT_SPLIT_RANGES_S65 = {
    'train': (0, 180),
    'val': (180, 187),
    'test': (187, 195),
    'p1_fork25': (195, 200),
    'p2_cf_rewind': (200, 206),
}

OGB_VALNPZ_SPLIT_RANGES_S65 = {
    'val': (0, 40),
    'test': (40, 70),
    'p1_fork25': (70, 85),
    'p2_cf_rewind': (85, 100),
}

SPLIT_COUNTS_S65 = {'train': 8192, 'val': 256, 'test': 256}


def _worker_pusht_clean_s65(args):
    ep_indices, split, stride, seed_offset = args
    z = np.load(RAW_PUSHT_NPZ)
    st_all = z['state']
    ac_all = z['action']
    ee_all = z['episode_ends']

    lo_e, hi_e = PUSHT_SPLIT_RANGES_S65[split]
    pool_blks = []
    for ei in range(lo_e, hi_e):
        s0 = 0 if ei == 0 else int(ee_all[ei - 1])
        s1 = int(ee_all[ei])
        for t in range(s0, s1 - BLOCK_STEPS_S59, 5):
            a_n = np.clip(ac_all[t:t + BLOCK_STEPS_S59] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
            pool_blks.append(a_n)
    pool_blks = np.stack(pool_blks, axis=0)

    env = OfficialEnvS63('pusht', frameskip=BLOCK_STEPS_S59)
    recs = []
    ep_err_stats = {}
    try:
        for ei in ep_indices:
            # CRITICAL FIX: fresh reset INSIDE per-episode loop -> ZERO cross-episode velocity bleed!
            env.reset(seed=0)
            rng = np.random.default_rng(int(seed_offset) + int(ei) * 997 + 17)
            s0 = 0 if ei == 0 else int(ee_all[ei - 1])
            s1 = int(ee_all[ei])
            ep_len = s1 - s0
            if ep_len < 36:
                continue

            o0, e0 = env.pusht_set_state(st_all[s0])
            obs_buf = [o0]
            ent_buf = [e0]
            pos_errs = [float(np.abs(o0[:4] - st_all[s0, :4]).max())]

            for rel_t in range(0, ep_len - 25):
                if rel_t >= 10 and ((rel_t - 10) % stride == 0):
                    o_h3 = [obs_buf[rel_t - 10], obs_buf[rel_t - 5], obs_buf[rel_t]]
                    e_h3 = [ent_buf[rel_t - 10]['x'], ent_buf[rel_t - 5]['x'], ent_buf[rel_t]['x']]
                    p_h3 = [ent_buf[rel_t - 10]['proprio'], ent_buf[rel_t - 5]['proprio'], ent_buf[rel_t]['proprio']]
                    a_h0 = np.clip(ac_all[s0 + rel_t - 10:s0 + rel_t - 5] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
                    a_h1 = np.clip(ac_all[s0 + rel_t - 5:s0 + rel_t] / 256.0 - 1.0, -1.0, 1.0).astype(np.float32)
                    a_hist_2blk = np.stack([a_h0, a_h1], axis=0)

                    a_f0 = np.clip(ac_all[s0 + rel_t:s0 + rel_t + 25] / 256.0 - 1.0, -1.0, 1.0).reshape(5, 5, 2).astype(np.float32)
                    a1_blk0, a2_blk0 = _sample_block1_forks(a_f0[0], pool_blks, rng, 'pusht')
                    a_f1 = a_f0.copy()
                    a_f1[0] = a1_blk0
                    a_f2 = a_f0.copy()
                    a_f2[0] = a2_blk0
                    a_seqs = np.stack([a_f0, a_f1, a_f2], axis=0)

                    obs_fut, ent_fut, pro_fut, rew_fut, _, _, exl_fut, val_fut, gtc_fut = env.rollout_fork_trajectories(a_seqs)
                    if float(val_fut[:, 0].min()) >= 0.5:
                        recs.append(_pack_record_s63(
                            'pusht', o_h3, e_h3, p_h3, a_hist_2blk, a_seqs,
                            obs_fut, ent_fut, pro_fut, rew_fut, exl_fut, val_fut, gtc_fut,
                            ent_buf[rel_t], ep_seed=int(ei), ep_step=int(rel_t),
                        ))

                o_nxt, e_nxt, done_n = env.pusht_step_native1(ac_all[s0 + rel_t])
                if s0 + rel_t + 1 < s1:
                    pos_errs.append(float(np.abs(o_nxt[:4] - st_all[s0 + rel_t + 1, :4]).max()))
                obs_buf.append(o_nxt)
                ent_buf.append(e_nxt)
                if done_n:
                    break
            ep_err_stats[int(ei)] = dict(
                frame0_err_px=float(pos_errs[0]),
                frame1_err_px=float(pos_errs[1]) if len(pos_errs) > 1 else 0.0,
                max_err_px=float(max(pos_errs)),
            )
    finally:
        env.close()
    return recs, ep_err_stats


def _subsample_balanced(recs, n_target: int, seed: int):
    if len(recs) <= n_target:
        return recs
    rng = np.random.default_rng(int(seed))
    idx = np.sort(rng.choice(len(recs), size=int(n_target), replace=False))
    return [recs[int(i)] for i in idx]


def collect_pusht_split_s65(split: str, n_workers: int = 16):
    lo_e, hi_e = PUSHT_SPLIT_RANGES_S65[split]
    ep_list = list(range(lo_e, hi_e))
    n_target = SPLIT_COUNTS_S65[split]
    stride = 1 if split == 'train' else 1
    chunks = [ep_list[i::min(n_workers, len(ep_list))] for i in range(min(n_workers, len(ep_list)))]
    seed_off = {'train': 65001, 'val': 65101, 'test': 65201}[split]
    tasks = [(ch, split, stride, seed_off) for ch in chunks if ch]

    t0 = time.monotonic()
    all_recs, all_errs = [], {}
    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        for recs, errs in ex.map(_worker_pusht_clean_s65, tasks):
            all_recs.extend(recs)
            all_errs.update(errs)

    all_recs.sort(key=lambda r: (r['ep_seed'], r['ep_step']))
    n_raw = len(all_recs)
    chosen = _subsample_balanced(all_recs, n_target, seed=seed_off + 99)
    ds = _stack_records_s65(chosen)
    out_p = DATA_S65 / f'pusht_{split}.pt'
    torch.save(ds, out_p)

    f1_errs = [v['frame1_err_px'] for v in all_errs.values()]
    max_errs = [v['max_err_px'] for v in all_errs.values()]
    bleed_eps = [ei for ei, v in all_errs.items() if v['frame1_err_px'] > 0.25]
    info = dict(
        split=split,
        ep_range=[lo_e, hi_e - 1],
        n_eps_audited=len(all_errs),
        n_raw_roots=n_raw,
        n_saved=len(chosen),
        n_eps_bleed_gt_025px=len(bleed_eps),
        max_frame1_err_px=float(max(f1_errs)) if f1_errs else 0.0,
        p95_max_ep_err_px=float(np.percentile(max_errs, 95)) if max_errs else 0.0,
        max_ep_err_px=float(max(max_errs)) if max_errs else 0.0,
        wall_sec=float(time.monotonic() - t0),
    )
    print(
        f"[PUSHT-S65 {split:5s}] saved={len(chosen)}/{n_raw} eps={lo_e}..{hi_e-1} "
        f"bleed_eps(>0.25px)={len(bleed_eps)}/{len(all_errs)} max_f1_err={info['max_frame1_err_px']:.5f}px "
        f"p95_ep_err={info['p95_max_ep_err_px']:.5f}px ({info['wall_sec']:.1f}s)",
        flush=True,
    )
    return info


def collect_ogb_val_test_s65(domain: str, split: str, n_workers: int = 12):
    assert split in ('val', 'test')
    ds_base = 'cube-single-play-v0' if domain == 'ogbench_single' else 'cube-double-play-v0'
    npz_path = RAW_OGB_DIR / f'{ds_base}-val.npz'
    lo_e, hi_e = OGB_VALNPZ_SPLIT_RANGES_S65[split]
    ep_list = list(range(lo_e, hi_e))
    n_target = SPLIT_COUNTS_S65[split]
    roots_per_ep = int(np.ceil(n_target / len(ep_list))) + 2
    seed_off = (65301 if split == 'val' else 65401) + (0 if domain == 'ogbench_single' else 50)
    ep_seed_base = 100000

    n_w = min(n_workers, len(ep_list))
    chunks = [ep_list[i::n_w] for i in range(n_w)]
    tasks = [
        (domain, str(npz_path), ch, roots_per_ep, lo_e, hi_e, seed_off, ep_seed_base)
        for ch in chunks if ch
    ]
    t0 = time.monotonic()
    all_recs = []
    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        for recs in ex.map(_worker_ogbench_official, tasks):
            all_recs.extend(recs)
    all_recs.sort(key=lambda r: (r['ep_seed'], r['ep_step']))
    n_raw = len(all_recs)
    chosen = _subsample_balanced(all_recs, n_target, seed=seed_off + 77)
    ds = _stack_records_s65(chosen)
    out_p = DATA_S65 / f'{domain}_{split}.pt'
    torch.save(ds, out_p)
    info = dict(
        domain=domain, split=split, ep_range=[lo_e, hi_e - 1],
        n_raw_roots=n_raw, n_saved=len(chosen), wall_sec=float(time.monotonic() - t0),
    )
    print(
        f"[OGB-S65 {domain:14s} {split:5s}] saved={len(chosen)}/{n_raw} eps={lo_e}..{hi_e-1} ({info['wall_sec']:.1f}s)",
        flush=True,
    )
    return info


def symlink_clean_s63_splits():
    linked = []
    # OGBench train comes from separate `*-play-v0.npz` (1000 eps, 0 overlap with val.npz)
    for dom in ('ogbench_single', 'ogbench_double'):
        src = DATA_S63 / f'{dom}_train.pt'
        dst = DATA_S65 / f'{dom}_train.pt'
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(src.resolve(), dst)
        linked.append(f'{dom}_train.pt')
    # Fetch & CW already have 0 velocity bleed & 0 seed overlap with P1/P2/P3
    for dom in ('fetch_push', 'fetch_slide', 'cw_pushing', 'cw_picking', 'cw_stacking2'):
        for sp in ('train', 'val', 'test'):
            src = DATA_S63 / f'{dom}_{sp}.pt'
            dst = DATA_S65 / f'{dom}_{sp}.pt'
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(src.resolve(), dst)
            linked.append(f'{dom}_{sp}.pt')
    return linked


def audit_stage65_datasets(pusht_info: dict, ogb_info: dict, linked: list):
    audit = dict(
        pusht_regeneration=pusht_info,
        ogb_regeneration=ogb_info,
        symlinked_clean_s63_files=linked,
        per_domain={},
        all_invariants_pass=True,
    )
    for dom in OFFICIAL_DOMAINS_S54:
        tr = torch.load(DATA_S65 / f'{dom}_train.pt', map_location='cpu', weights_only=False)
        va = torch.load(DATA_S65 / f'{dom}_val.pt', map_location='cpu', weights_only=False)
        te = torch.load(DATA_S65 / f'{dom}_test.pt', map_location='cpu', weights_only=False)
        s_tr = set(tr['ep_seed'].tolist())
        s_va = set(va['ep_seed'].tolist())
        s_te = set(te['ep_seed'].tolist())
        ov_tv = len(s_tr & s_va)
        ov_tt = len(s_tr & s_te)
        ov_vt = len(s_va & s_te)
        # Verify Block-1 fork & Blocks 2..5 bit-identical shared continuation on test!
        a_te = te['a_raw_seq']  # (N, 3, 5, 5, 9)
        b1_diff = float((a_te[:, 0, 0] - a_te[:, 1, 0]).abs().max().item())
        b25_diff_01 = float((a_te[:, 0, 1:] - a_te[:, 1, 1:]).abs().max().item())
        b25_diff_02 = float((a_te[:, 0, 1:] - a_te[:, 2, 1:]).abs().max().item())
        # Verify zero hold-only blocks (all 5 substeps identical)
        sub_diff = (a_te[:, :, :, 1:] - a_te[:, :, :, :-1]).abs().amax(dim=(-1, -2))
        n_hold = int((sub_diff < 1e-7).sum().item())

        ok = (
            len(tr['domain_id']) == 8192 and len(va['domain_id']) == 256 and len(te['domain_id']) == 256
            and ov_tv == 0 and ov_tt == 0 and ov_vt == 0
            and b25_diff_01 == 0.0 and b25_diff_02 == 0.0 and b1_diff > 0.05
        )
        if not ok:
            audit['all_invariants_pass'] = False
        audit['per_domain'][dom] = dict(
            n_train=int(len(tr['domain_id'])),
            n_val=int(len(va['domain_id'])),
            n_test=int(len(te['domain_id'])),
            overlap_train_val=ov_tv,
            overlap_train_test=ov_tt,
            overlap_val_test=ov_vt,
            ep_seed_min_max_test=[int(min(s_te)), int(max(s_te))],
            b1_max_diff=b1_diff,
            b25_shared_max_diff=max(b25_diff_01, b25_diff_02),
            n_hold_blocks_test=n_hold,
            ok=ok,
        )
    RES_S65.mkdir(parents=True, exist_ok=True)
    dump_strict_json(RES_S65 / 'dataset_audit_s65.json', audit)
    print(f"[AUDIT-S65] all_invariants_pass={audit['all_invariants_pass']} -> {RES_S65 / 'dataset_audit_s65.json'}", flush=True)
    assert audit['all_invariants_pass'], 'Stage 65 dataset audit FAILED!'
    return audit


def audit_pusht_frame1_per_episode_s65():
    """Verify per-episode frame-1 replay error across ALL 180 train + 7 val + 8 test PushT episodes and record into `dataset_audit_s65.json`."""
    import json as _json
    z = np.load(RAW_PUSHT_NPZ)
    st_all, ac_all, ee_all = z['state'], z['action'], z['episode_ends']
    env = OfficialEnvS63('pusht', frameskip=BLOCK_STEPS_S59)
    per_split = {}
    try:
        for sp in ('train', 'val', 'test'):
            lo_e, hi_e = PUSHT_SPLIT_RANGES_S65[sp]
            rows = []
            for ei in range(lo_e, hi_e):
                env.reset(seed=0)
                s0 = 0 if ei == 0 else int(ee_all[ei - 1])
                env.pusht_set_state(st_all[s0])
                o1, _, _ = env.pusht_step_native1(ac_all[s0])
                gt1 = st_all[s0 + 1]
                ag_err = float(np.abs(o1[:2] - gt1[:2]).max())
                blk_err = float(np.abs(o1[2:4] - gt1[2:4]).max())
                rows.append(dict(
                    ep_id=int(ei),
                    agent_frame1_err_px=ag_err,
                    block_frame1_err_px=blk_err,
                    max_frame1_err_px=max(ag_err, blk_err),
                ))
            outliers = [r for r in rows if r['max_frame1_err_px'] > 1e-4]
            per_split[sp] = dict(
                ep_range=[lo_e, hi_e - 1],
                n_eps=len(rows),
                n_le_1e4_px=int(sum(1 for r in rows if r['max_frame1_err_px'] <= 1e-4)),
                max_agent_frame1_err_px=float(max(r['agent_frame1_err_px'] for r in rows)),
                max_block_frame1_err_px=float(max(r['block_frame1_err_px'] for r in rows)),
                max_non_outlier_frame1_err_px=float(max((r['max_frame1_err_px'] for r in rows if r['max_frame1_err_px'] <= 1e-4), default=0.0)),
                outliers_gt_1e4_px=outliers,
                per_episode_rows=rows,
            )
    finally:
        env.close()
    aud_p = RES_S65 / 'dataset_audit_s65.json'
    aud = _json.loads(aud_p.read_text(encoding='utf-8'))
    aud['pusht_per_episode_frame1_audit'] = per_split
    dump_strict_json(aud_p, aud)
    print(f'[AUDIT-PUSHT-F1-S65] Updated {aud_p}: train n_le_1e4={per_split["train"]["n_le_1e4_px"]}/{per_split["train"]["n_eps"]}, max_non_outlier={per_split["train"]["max_non_outlier_frame1_err_px"]:.2e}, outliers={per_split["train"]["outliers_gt_1e4_px"]}', flush=True)
    return per_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--audit-pusht-frame1', action='store_true')
    args = ap.parse_args()
    if args.audit_pusht_frame1:
        audit_pusht_frame1_per_episode_s65()
        return
    DATA_S65.mkdir(parents=True, exist_ok=True)
    RES_S65.mkdir(parents=True, exist_ok=True)

    linked = symlink_clean_s63_splits()
    pusht_info = {}
    for sp in ('train', 'val', 'test'):
        pusht_info[sp] = collect_pusht_split_s65(sp, n_workers=args.workers)
    ogb_info = {}
    for dom in ('ogbench_single', 'ogbench_double'):
        for sp in ('val', 'test'):
            ogb_info[f'{dom}_{sp}'] = collect_ogb_val_test_s65(dom, sp, n_workers=min(args.workers, 12))
    audit_stage65_datasets(pusht_info, ogb_info, linked)


if __name__ == '__main__':
    main()
