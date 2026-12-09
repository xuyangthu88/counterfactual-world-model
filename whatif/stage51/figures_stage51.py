"""Stage 51 Publication-Quality Multi-Panel Figure Generator.

Reads strictly from verified JSON artifacts in `results/stage51/` (ZERO hardcoded numbers!)
and renders `reports/stages/assets/51-official8-lewm-causal-discovery.png`.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_S51 = ROOT / 'results' / 'stage51'
ASSET_OUT = ROOT / 'reports' / 'stages' / 'assets' / '51-official8-lewm-causal-discovery.png'

MUJOCO3 = ('fetch_push', 'fetch_slide', 'ogbench_cube')
SUITE5 = ('causalworld', 'stacking2', 'pickandplace', 'picking', 'pusht')
OFFICIAL8 = MUJOCO3 + SUITE5


def _load_json(name):
    p = OUT_S51 / name
    return json.loads(p.read_text()) if p.exists() else None


def _off8_summary(d):
    if d is None or not all(k in d for k in OFFICIAL8):
        return None
    return dict(
        ret8=float(np.mean([d[k]['official_return'] for k in OFFICIAL8])),
        ret_m3=float(np.mean([d[k]['official_return'] for k in MUJOCO3])),
        ret_s5=float(np.mean([d[k]['official_return'] for k in SUITE5])),
        succ=float(np.mean([d[k]['official_success_pct'] for k in OFFICIAL8])),
        frac=float(np.mean([d[k]['official_frac_success_pct'] for k in OFFICIAL8])),
        univ=float(np.mean([d[k]['universal_return'] for k in OFFICIAL8])),
        ms=float(np.mean([d[k]['plan_ms_per_step'] for k in OFFICIAL8])),
    )


def build_stage51_figure(out_path=ASSET_OUT):
    r2_c = _load_json('r2_all13_s51_confirm.json')
    cd = _load_json('causal_discovery_nri_acd.json')
    assert r2_c is not None and cd is not None, 'Missing r2_all13_s51_confirm.json or causal_discovery_nri_acd.json'

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.5,
        'axes.titlesize': 11,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9.5,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'legend.fontsize': 8.2,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
    })

    fig, axes = plt.subplots(2, 3, figsize=(20.5, 11.6), dpi=220)
    fig.patch.set_facecolor('white')

    # Colorblind-safe cohesive palette
    C_OURS = '#1B6CA8'
    C_OURS2 = '#2E9CCA'
    C_ABL = '#5DA5DA'
    C_LEWM = '#E07A5F'
    C_FORK = '#F2A65A'
    C_SSM = '#81B29A'
    C_DINO = '#9B72AA'
    C_CFJ = '#C8553D'
    C_EGNN = '#8D99AE'
    C_RL = '#6C757D'
    C_RL_HI = '#D95D39'

    # -------------------------------------------------------------------------
    # Panel (a): Unified 13-Domain Counterfactual Prediction (confirm_s51)
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    s9 = r2_c['suite9_ood']
    n4c = r2_c['new4_confirm_s51']
    wm_order = [
        ('whatif_v4_mem_r3', 'WhatIf-v4 Mem (2.87M)'),
        ('whatif_v4_no_exo', 'WhatIf-v4 No-Exo (2.85M)'),
        ('fork_jepa_adaln', 'Fork-JEPA AdaLN (4.17M)'),
        ('lewm_adaln_ar', 'LeWM-AdaLN-AR (4.17M)'),
        ('slot_ssm', 'Slot-SSM ICML\'24 (2.97M)'),
        ('cf_jepa_adaln', 'CF-JEPA AdaLN (4.17M)'),
        ('official_egnn', 'Official EGNN'),
        ('dino_wm_state', 'DINO-WM ICLR\'25 (2.77M)'),
    ]
    all13_te, s9_te, all13_ct = [], [], []
    for k, _ in wm_order:
        per13 = {**s9[k]['per_domain'], **n4c[k]['per_domain']}
        all13_te.append(np.mean([v['target_eff_r2_pct'] for v in per13.values()]))
        s9_te.append(s9[k]['mean']['target_eff_r2_pct'])
        all13_ct.append(np.mean([v['crosstalk_rmse'] for v in per13.values()]))

    x = np.arange(len(wm_order))
    w = 0.36
    b1 = ax.bar(x - w / 2, all13_te, width=w, color=C_OURS, alpha=0.92, label='All-13 TgtEff R² (%)')
    b2 = ax.bar(x + w / 2, s9_te, width=w, color=C_OURS2, alpha=0.88, label='Suite-9 OOD TgtEff R² (%)')
    for i, (r1, ct) in enumerate(zip(all13_te, all13_ct)):
        ax.text(i - w / 2, r1 + 1.0, f'{r1:.1f}', ha='center', va='bottom', fontsize=7.2, fontweight='bold' if i == 0 else 'normal')
        ax.text(i, 2.0, f'CT\n{ct:.2f}', ha='center', va='bottom', fontsize=6.6, color='#222222',
                bbox=dict(boxstyle='round,pad=0.14', fc='#F8F9FA', ec='#CCCCCC', lw=0.5))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in wm_order], fontsize=7.6, rotation=22, ha='right')
    ax.set_ylabel('Counterfactual Action-Effect R² (%)')
    ax.set_ylim(0, max(all13_te + s9_te) + 11)
    ax.set_title('(a) All-13 CF Prediction R² & Crosstalk (confirm_s51)')
    ax.legend(loc='upper right', frameon=True, framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel (b): 100% Unsupervised Causal Graph Discovery (NRI & ACD vs WhatIf)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    sp = cd['springcf']
    s9c = cd['suite9_contact_ood']
    cd_groups = [
        ('SpringCF OOD\nAUROC', [
            sp['whatif_unsup']['transfer']['graph_auroc'],
            sp['nri_unsup']['transfer']['graph_auroc'],
            sp['acd_unsup']['transfer']['graph_auroc'],
            sp['ncii_unsup']['transfer']['graph_auroc'],
        ]),
        ('SpringCF OOD\nAP', [
            sp['whatif_unsup']['transfer']['graph_ap'],
            sp['nri_unsup']['transfer']['graph_ap'],
            sp['acd_unsup']['transfer']['graph_ap'],
            sp['ncii_unsup']['transfer']['graph_ap'],
        ]),
        ('Suite-9 OOD\nAUROC (9-Dom)', [
            s9c['whatif_v4_mem_unsup']['mean']['graph_auroc'],
            s9c['nri_unsup']['mean']['graph_auroc'],
            s9c['acd_unsup']['mean']['graph_auroc'],
            np.nan,
        ]),
        ('Suite-9 OOD\nAP (9-Dom)', [
            s9c['whatif_v4_mem_unsup']['mean']['graph_ap'],
            s9c['nri_unsup']['mean']['graph_ap'],
            s9c['acd_unsup']['mean']['graph_ap'],
            np.nan,
        ]),
    ]
    m_names = ['WhatIf (Ours, Unsup)', 'NRI (ICML\'18, Unsup)', 'ACD (CLeaR\'22, Unsup)', 'NCII (SpringCF)']
    m_cols = [C_OURS, C_LEWM, C_FORK, C_EGNN]
    xg = np.arange(len(cd_groups))
    bw = 0.19
    for mi in range(4):
        vals = [g[1][mi] for g in cd_groups]
        pos = xg + (mi - 1.5) * bw
        for xi, v in zip(pos, vals):
            if np.isnan(v):
                continue
            ax.bar(xi, v, width=bw, color=m_cols[mi], alpha=0.92, label=m_names[mi] if xi == pos[0] else None)
            ax.text(xi, v + 0.018, f'{v:.2f}', ha='center', va='bottom', fontsize=7.2,
                    fontweight='bold' if mi == 0 else 'normal',
                    bbox=dict(boxstyle='square,pad=0.05', fc='white', ec='none', alpha=0.75))
    ax.axhline(0.5, color='#888888', linestyle=':', linewidth=1.0, label='Chance AUROC (0.50)')
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in cd_groups], fontsize=8.2)
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel('Unsupervised Graph Recovery Score')
    ax.set_title('(b) 100% Unsupervised Causal Graph Discovery (NRI & ACD)')
    ax.legend(loc='upper right', frameon=True, framealpha=0.9, fontsize=7.5)

    # -------------------------------------------------------------------------
    # Panel (c): Official-8 0-ep Zero-Shot CEM (confirm_s51)
    # -------------------------------------------------------------------------
    ax = axes[0, 2]
    cem_specs = [
        ('whatif_v4_mem', 'WhatIf-v4 Mem (Locked)', C_OURS),
        ('whatif_v4_mem_off', 'WhatIf-v4 Mem-Off', C_OURS2),
        ('whatif_v4_no_exo', 'WhatIf-v4 No-Exo', C_ABL),
        ('lewm_adaln_ar', 'LeWM-AdaLN-AR', C_LEWM),
        ('fork_jepa_adaln', 'Fork-JEPA AdaLN', C_FORK),
        ('slot_ssm', 'Slot-SSM ICML\'24', C_SSM),
        ('dino_wm_state', 'DINO-WM ICLR\'25', C_DINO),
        ('cf_jepa_adaln', 'CF-JEPA AdaLN', C_CFJ),
        ('official_egnn', 'Official EGNN', C_EGNN),
    ]
    c_labels, c_succ, c_frac = [], [], []
    for tag, lbl, _ in cem_specs:
        s = _off8_summary(_load_json(f'off8_cem_{tag}_universal_confirm_s51.json'))
        if s is None:
            continue
        c_labels.append(lbl); c_succ.append(s['succ']); c_frac.append(s['frac'])
    xc = np.arange(len(c_labels))
    w = 0.37
    ax.bar(xc - w / 2, c_succ, width=w, color=C_OURS, alpha=0.95, label='Official Binary Success (%)')
    ax.bar(xc + w / 2, c_frac, width=w, color='#4EA8DE', alpha=0.85, label='Official Frac / IoU (%)')
    for i, (su, fr) in enumerate(zip(c_succ, c_frac)):
        ax.text(i - w / 2, su + 0.35, f'{su:.1f}', ha='center', va='bottom', fontsize=7.0, fontweight='bold' if i == 0 else 'normal')
        ax.text(i + w / 2, fr + 0.35, f'{fr:.1f}', ha='center', va='bottom', fontsize=7.0, fontweight='bold' if i == 0 else 'normal')
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=7.6, rotation=22, ha='right')
    ax.set_ylabel('Official API Score (%) — 8-Benchmark Mean')
    ax.set_ylim(0, max(c_frac) + 4.0)
    ax.set_title('(c) Official-8 Zero-Shot CEM (0 Ep, confirm_s51)')
    ax.legend(loc='upper right', frameon=True, framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel (d): Official-8 Unified Official Native Return (256 eps, confirm_s51)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    ret_entries = [
        ('WhatIf-v4 Mem (Ours, OffHead)', 'off8_spu_v4_mem_learned_off_confirm_s51.json', C_OURS),
        ('WhatIf-v4 Mem-Off (Abl.)', 'off8_spu_v4_mem_off_learned_off_confirm_s51.json', C_OURS2),
        ('WhatIf-v4 No-Exo (Abl.)', 'off8_spu_v4_no_exo_learned_off_confirm_s51.json', C_ABL),
        ('WhatIf-v3 Unconstr (S50 Ref)', 'off8_spu_v3u_learned_off_confirm_s51.json', '#3B8EA5'),
        ('LeWM-AdaLN-AR (2026)', 'off8_spu_lewm_adaln_learned_off_confirm_s51.json', C_LEWM),
        ('Fork-JEPA AdaLN', 'off8_spu_fork_adaln_learned_off_confirm_s51.json', C_FORK),
        ('DINO-WM-State (ICLR\'25)', 'off8_spu_dino_wm_learned_off_confirm_s51.json', C_DINO),
        ('Slot-SSM (ICML\'24)', 'off8_spu_slot_ssm_learned_off_confirm_s51.json', C_SSM),
        ('CF-JEPA AdaLN', 'off8_spu_cf_jepa_adaln_learned_off_confirm_s51.json', C_CFJ),
        ('Official EGNN', 'off8_spu_egnn_learned_off_confirm_s51.json', C_EGNN),
        ('MR.Q (ICLR\'25, RL)', 'off8_rl_mrq_ep256_confirm_s51.json', C_RL_HI),
        ('TD-MPC2 (ICLR\'24, RL)', 'off8_rl_official_tdmpc2_ep256_confirm_s51.json', '#B56576'),
        ('SB3 PPO (RL)', 'off8_rl_sb3_ppo_ep256_confirm_s51.json', C_RL),
        ('Official CrossQ (ICLR\'24)', 'off8_rl_official_crossq_ep256_confirm_s51.json', C_RL),
        ('SimBa-SAC (ICLR\'25, RL)', 'off8_rl_simba_sac_ep256_confirm_s51.json', C_RL),
        ('Zero Action', 'off8_rl_zero_confirm_s51.json', '#ADB5BD'),
        ('Official FastTD3 (2025)', 'off8_rl_official_fasttd3_ep256_confirm_s51.json', C_RL),
    ]
    rows_d = []
    for lbl, fn, col in ret_entries:
        s = _off8_summary(_load_json(fn))
        if s is not None:
            rows_d.append((lbl, s['ret8'], col))
    rows_d.sort(key=lambda t: t[1])
    y_pos = np.arange(len(rows_d))
    ax.barh(y_pos, [r[1] for r in rows_d], color=[r[2] for r in rows_d], alpha=0.92, height=0.72)
    ax.axvline(0.0, color='#333333', linewidth=0.9)
    for yi, (lbl, val, _) in enumerate(rows_d):
        off = 0.015 if val >= 0 else -0.015
        ha = 'left' if val >= 0 else 'right'
        ax.text(val + off, yi, f'{val:+.3f}', va='center', ha=ha, fontsize=7.3,
                fontweight='bold' if 'WhatIf' in lbl else 'normal')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows_d], fontsize=7.4)
    ax.set_xlabel('8-Benchmark Mean Official Native Return (Higher is Better)')
    lo_x = min(r[1] for r in rows_d) - 0.14
    hi_x = max(r[1] for r in rows_d) + 0.14
    ax.set_xlim(lo_x, hi_x)
    ax.set_title('(d) Official-8 Unified Official Return (256 Ep)')

    # -------------------------------------------------------------------------
    # Panel (e): Official-8 Universal-Trained SPU Official Success & Frac/IoU (confirm_s51)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    u_specs = [
        ('WhatIf-v4 Mem (Ours)', 'off8_spu_v4_mem_univ_full2_confirm_s51.json'),
        ('WhatIf-v4 Mem-Off', 'off8_spu_v4_mem_off_univ_full2_confirm_s51.json'),
        ('WhatIf-v4 No-Exo', 'off8_spu_v4_no_exo_univ_full2_confirm_s51.json'),
        ('LeWM-AdaLN-AR', 'off8_spu_lewm_adaln_univ_full2_confirm_s51.json'),
        ('Fork-JEPA AdaLN', 'off8_spu_fork_adaln_univ_full2_confirm_s51.json'),
        ('Slot-SSM ICML\'24', 'off8_spu_slot_ssm_univ_full2_confirm_s51.json'),
        ('DINO-WM ICLR\'25', 'off8_spu_dino_wm_univ_full2_confirm_s51.json'),
        ('TD-MPC2 ICLR\'24', 'off8_rl_official_tdmpc2_ep256_confirm_s51.json'),
        ('MR.Q ICLR\'25', 'off8_rl_mrq_ep256_confirm_s51.json'),
        ('SimBa-SAC ICLR\'25', 'off8_rl_simba_sac_ep256_confirm_s51.json'),
    ]
    ul, us, uf = [], [], []
    for lbl, fn in u_specs:
        s = _off8_summary(_load_json(fn))
        if s is not None:
            ul.append(lbl); us.append(s['succ']); uf.append(s['frac'])
    xu = np.arange(len(ul))
    w = 0.37
    ax.bar(xu - w / 2, us, width=w, color=C_OURS, alpha=0.95, label='Official Binary Success (%)')
    ax.bar(xu + w / 2, uf, width=w, color='#52B788', alpha=0.88, label='Official Frac / IoU (%)')
    for i, (su, fr) in enumerate(zip(us, uf)):
        ax.text(i - w / 2, su + 0.35, f'{su:.1f}', ha='center', va='bottom', fontsize=6.9, fontweight='bold' if i == 0 else 'normal')
        ax.text(i + w / 2, fr + 0.35, f'{fr:.1f}', ha='center', va='bottom', fontsize=6.9, fontweight='bold' if i == 0 else 'normal')
    ax.set_xticks(xu)
    ax.set_xticklabels(ul, fontsize=7.5, rotation=24, ha='right')
    ax.set_ylabel('Official API Score (%) — 8-Benchmark Mean')
    ax.set_ylim(0, max(uf) + 4.5)
    ax.set_title('(e) Official-8 Completion: Universal SPU vs RL')
    ax.legend(loc='upper right', frameon=True, framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel (f): RecurrentZMemory (ctx1 -> ctx2 -> ctx2_null_ret) & Latency Audit
    # -------------------------------------------------------------------------
    ax = axes[1, 2]
    mem = r2_c['multistep_memory_r2']
    modes = ['ctx1', 'ctx2', 'ctx2_null_ret']
    mlbls = ['1-Step Context\n(ctx1)', '2-Step Memory\n(ctx2)', 'Null-Step Retention\n(ctx2_null_ret)']
    xm = np.arange(3)
    v4m_out = [mem['whatif_v4_mem'][m]['mean']['cf_outcome_r2_pct'] for m in modes]
    v4n_out = [mem['whatif_v4_no_exo'][m]['mean']['cf_outcome_r2_pct'] for m in modes]
    v4m_tr = [mem['whatif_v4_mem'][m]['per_domain']['tworoom']['target_dyn_r2_pct'] for m in modes]
    v4n_tr = [mem['whatif_v4_no_exo'][m]['per_domain']['tworoom']['target_dyn_r2_pct'] for m in modes]

    ax.plot(xm, v4n_out, '-o', color=C_OURS, lw=2.3, ms=7, label='WhatIf-v4 No-Exo: New-4 Out R²')
    ax.plot(xm, v4m_out, '-s', color=C_OURS2, lw=2.3, ms=7, label='WhatIf-v4 Mem: New-4 Out R²')
    ax.plot(xm, v4n_tr, '--o', color=C_LEWM, lw=2.0, ms=6.5, label='WhatIf-v4 No-Exo: TwoRoom TgtDyn R²')
    ax.plot(xm, v4m_tr, '--s', color=C_FORK, lw=2.0, ms=6.5, label='WhatIf-v4 Mem: TwoRoom TgtDyn R²')
    for i in range(3):
        ax.text(i, v4n_out[i] + 1.4, f'{v4n_out[i]:.2f}%', ha='center', va='bottom', fontsize=7.6, color=C_OURS, fontweight='bold')
        ax.text(i, v4m_out[i] - 3.6, f'{v4m_out[i]:.2f}%', ha='center', va='top', fontsize=7.4, color=C_OURS2)
        ax.text(i, v4n_tr[i] + 1.4, f'{v4n_tr[i]:.1f}%', ha='center', va='bottom', fontsize=7.4, color=C_LEWM, fontweight='bold')
        ax.text(i, v4m_tr[i] - 3.6, f'{v4m_tr[i]:.1f}%', ha='center', va='top', fontsize=7.2, color=C_FORK)

    # Latency speedup callout box from actual JSON
    cem_c = _load_json('ctrl_v4_cem_whatif_mem.json')
    cem_u = _load_json('ctrl_v4_cem_whatif_mem_uncached.json')
    if cem_c and cem_u and 'tworoom' in cem_c and 'confirm_s51' in cem_c['tworoom'] and 'tworoom' in cem_u and 'confirm_s51' in cem_u['tworoom']:
        ms_c = cem_c['tworoom']['confirm_s51']['plan_ms_per_step']
        ms_u = cem_u['tworoom']['confirm_s51']['plan_ms_per_step']
        note = f'Cached Graph Abduction Audit (confirm_s51):\nCached = {ms_c:.1f} ms/step vs Uncached = {ms_u:.1f} ms/step ({ms_u/ms_c:.2f}× speedup)'
    elif cem_c and cem_u and all(d in cem_c and 'val' in cem_c[d] for d in ('fetch_push', 'fetch_slide', 'ogbench_cube', 'tworoom')):
        ms_c = np.mean([cem_c[d]['val']['plan_ms_per_step'] for d in ('fetch_push', 'fetch_slide', 'ogbench_cube', 'tworoom')])
        ms_u = np.mean([cem_u[d]['val']['plan_ms_per_step'] for d in ('fetch_push', 'fetch_slide', 'ogbench_cube', 'tworoom')])
        note = f'Cached Graph Abduction Audit (New-4 val):\nCached = {ms_c:.1f} ms/step vs Uncached = {ms_u:.1f} ms/step ({ms_u/ms_c:.2f}× speedup)'
    else:
        note = ''
    if note:
        ax.text(0.5, 0.06, note, transform=ax.transAxes, ha='center', va='bottom', fontsize=7.6,
                bbox=dict(boxstyle='round,pad=0.35', fc='#FFF8E7', ec='#E0A800', lw=0.9))

    ax.set_xticks(xm)
    ax.set_xticklabels(mlbls, fontsize=8.2)
    ax.set_ylim(25, 88)
    ax.set_ylabel('Held-Out Counterfactual R² (%)')
    ax.set_title('(f) Recurrent Memory & Cache Audit (confirm_s51)')
    ax.legend(loc='center right', frameon=True, framealpha=0.92, fontsize=7.3)

    fig.suptitle(
        'Stage 51 Frozen Confirmation (confirm_s51): Pure-Neural WhatIf-v4 (2.87M) vs LeWM-AdaLN-AR / 2024–2026 World Models, NRI/ACD & Official-8 RL',
        fontsize=13, fontweight='bold', y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96], w_pad=2.2, h_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f'[SAVED FIGURE] {out_path}', flush=True)


if __name__ == '__main__':
    build_stage51_figure()
