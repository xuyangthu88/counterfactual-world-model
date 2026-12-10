"""Stage 52 Automated Audit & Reproducible Results Summarizer.

Reads raw JSON outputs under `results/stage52/` (and read-only references from `results/stage51/`
for before/after fix comparison), verifies 100% manifest SHA-256 & initial-distance parity across
all compared methods, and prints exact Markdown-ready tables for `val` and `confirm_s52`.
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

from .manifest_s52 import OUT_S52

OFF8 = ('fetch_push', 'fetch_slide', 'ogbench_cube', 'causalworld', 'stacking2', 'pickandplace', 'picking', 'pusht')
FETCH2 = ('fetch_push', 'fetch_slide')
CW4 = ('causalworld', 'stacking2', 'pickandplace', 'picking')
NEW4 = ('fetch_push', 'fetch_slide', 'ogbench_cube', 'tworoom')


def audit_parity(split='val'):
    pattern = str(OUT_S52 / f'off8_*_{split}.json')
    sha_map = {}
    dist_map = {}
    n_eval_map = {}
    files = sorted(glob.glob(pattern))
    for f in files:
        d = json.loads(Path(f).read_text())
        for dom, v in d.items():
            if not isinstance(v, dict) or 'mean_init_dist' not in v:
                continue
            sha_map.setdefault(dom, set()).add(str(v.get('manifest_full_sha256')))
            dist_map.setdefault(dom, set()).add(round(float(v['mean_init_dist']), 6))
            n_eval_map.setdefault(dom, set()).add(int(v['n_eval']))
    ok = True
    print(f'\n=== [AUDIT] Manifest & Initial-State Parity ({split}, {len(files)} JSONs) ===')
    for dom in sorted(dist_map.keys()):
        n_sha = len(sha_map[dom])
        n_dst = len(dist_map[dom])
        n_ev = len(n_eval_map[dom])
        good = (n_sha == 1 and n_dst == 1 and n_ev == 1)
        ok = ok and good
        sha_s = list(sha_map[dom])[0][:16]
        print(
            f'  {dom:14s}: {"PASS" if good else "FAIL"} | '
            f'sha={sha_s} (uniq={n_sha}) | init_dist={list(dist_map[dom])} | n_eval={list(n_eval_map[dom])}'
        )
    return ok


def summarize_control(split='val'):
    def _dump(pattern, title, require_off8=True):
        files = sorted(glob.glob(str(OUT_S52 / pattern)))
        rows = []
        for f in files:
            d = json.loads(Path(f).read_text())
            if require_off8 and not all(dom in d for dom in OFF8):
                continue
            name = os.path.basename(f).replace('off8_', '').replace(f'_{split}.json', '')
            if require_off8:
                api8 = float(np.mean([d[k]['official_api_return'] for k in OFF8]))
                f2 = float(np.mean([d[k]['official_api_return'] for k in FETCH2]))
                cube_sp = float(d['ogbench_cube']['official_api_return'])
                cube_px = float(d['ogbench_cube']['neg_dist_phys_proxy'])
                cw4 = float(np.mean([d[k]['official_api_return'] for k in CW4]))
                pusht = float(d['pusht']['official_api_return'])
                suc8 = float(np.mean([d[k]['official_success_pct'] for k in OFF8]))
                frc8 = float(np.mean([d[k]['official_frac_success_pct'] for k in OFF8]))
                uni8 = float(np.mean([d[k]['universal_return'] for k in OFF8]))
                gdr8 = float(np.mean([d[k]['agg_gdr_pct'] for k in OFF8]))
                lat8 = float(np.mean([d[k].get('plan_ms_bs1', 0.0) for k in OFF8]))
                tr_u = float(d['tworoom']['universal_return']) if 'tworoom' in d else float('nan')
                tr_s = float(d['tworoom']['official_success_pct']) if 'tworoom' in d else float('nan')
                rows.append((name, api8, f2, cube_sp, cube_px, cw4, pusht, suc8, frc8, uni8, gdr8, tr_u, tr_s, lat8, d))
        if not rows:
            return
        print(f'\n=== {title} ({split}) ===')
        hdr = (
            f'{"Method":40s} | {"Api8":>7s} {"F2Api":>7s} {"CubeSp":>7s} {"CW4Api":>7s} {"PushT":>6s} | '
            f'{"OffSuc":>6s} {"Frac":>5s} | {"Univ8":>7s} {"GDR8":>6s} | {"2RmU":>7s} {"2RmS":>5s} | {"bs1ms":>6s}'
        )
        print(hdr)
        print('-' * len(hdr))
        for r in rows:
            tr_us = f'{r[11]:+7.3f}' if np.isfinite(r[11]) else '    n/a'
            tr_ss = f'{r[12]:4.1f}%' if np.isfinite(r[12]) else '  n/a'
            print(
                f'{r[0][:40]:40s} | {r[1]:+7.3f} {r[2]:+7.3f} {r[3]:+7.3f} {r[5]:+7.3f} {r[6]:+6.3f} | '
                f'{r[7]:5.2f}% {r[8]:4.1f}% | {r[9]:+7.3f} {r[10]:+5.1f}% | {tr_us} {tr_ss} | {r[13]:6.1f}'
            )

    _dump(f'off8_rl_*_{split}.json', 'Official-8 RL Baselines (True Official API Reward)')
    _dump(f'off8_cem_*_{split}.json', 'Protocol A: 0-ep CEM (Universal Utility)')
    _dump(f'off8_spu_*_learned_official_{split}.json', 'Protocol B1: 256-ep Pure learned_official SPU (ZERO universal mixing)')
    _dump(f'off8_spu_*_universal_{split}.json', 'Protocol B2: 256-ep Independent universal SPU')

    # TwoRoom complete comparison
    tr_rows = []
    for f in sorted(glob.glob(str(OUT_S52 / f'off8_*_{split}.json'))):
        d = json.loads(Path(f).read_text())
        if 'tworoom' in d:
            name = os.path.basename(f).replace('off8_', '').replace(f'_{split}.json', '')
            r = d['tworoom']
            tr_rows.append((name, r['universal_return'], r['agg_gdr_pct'], r['official_success_pct'], r.get('plan_ms_bs1', 0.0)))
    if tr_rows:
        print(f'\n=== TwoRoom Custom Hidden-Zone Control ({split}) ===')
        for nm, u, g, s, ms in sorted(tr_rows, key=lambda x: -x[1]):
            print(f'  {nm:48s} | Univ={u:+7.4f} | GDR={g:+6.1f}% | Succ={s:5.1f}% | bs1={ms:6.2f}ms')


def summarize_r2(r2_name='r2_all_s52_val.json'):
    p = OUT_S52 / r2_name
    if not p.exists():
        return
    r2 = json.loads(p.read_text())
    for proto in ('heldout_23', 'active_123'):
        if proto not in r2:
            continue
        all13_k = [k for k in r2[proto] if k.startswith('all13_')][0]
        new4_k = [k for k in r2[proto] if k.startswith('new4_')][0]
        s9_k = 'suite9_ood'
        all13, new4, s9 = r2[proto][all13_k], r2[proto][new4_k], r2[proto][s9_k]
        print(f'\n=== Unified R^2 ({r2_name} | {proto}) ===')
        hdr = f'{"Model":20s} | {"All13Out":>8s} {"All13Eff":>8s} {"TgtEff":>8s} {"CT":>7s} | {"New4Out":>8s} {"New4Tgt":>8s} {"2Room":>8s} | {"S9Out":>8s} {"S9Tgt":>8s}'
        print(hdr)
        print('-' * len(hdr))
        for m in all13:
            a, n, s = all13[m]['mean'], new4[m]['mean'], s9[m]['mean']
            tr = new4[m]['per_domain']['tworoom']
            print(
                f'{m:20s} | {a["cf_outcome_r2_pct"]:+7.2f}% {a["cf_effect_r2_pct"]:+7.2f}% '
                f'{a["target_eff_r2_pct"]:+7.2f}% {a["crosstalk_rmse"]:7.4f} | '
                f'{n["cf_outcome_r2_pct"]:+7.2f}% {n["target_eff_r2_pct"]:+7.2f}% {tr["target_eff_r2_pct"]:+7.2f}% | '
                f'{s["cf_outcome_r2_pct"]:+7.2f}% {s["target_eff_r2_pct"]:+7.2f}%'
            )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='val')
    ap.add_argument('--r2_name', default=None)
    args = ap.parse_args()
    ok = audit_parity(args.split)
    summarize_r2(args.r2_name or f'r2_all_s52_{args.split}.json')
    summarize_control(args.split)
    if not ok:
        raise SystemExit(1)
