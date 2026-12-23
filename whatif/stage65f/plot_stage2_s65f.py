"""Generate Stage 65f Staged Report #2 figures (`reports/stages/assets/65f-fig3*.png`, `65f-fig4*.png`)."""
import json
import re
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/NFS/T5/kailais/others/WM/whatif-pushing')
ASSETS = ROOT / 'reports/stages/assets'
ASSETS.mkdir(parents=True, exist_ok=True)

DOMAINS = [
    'fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double',
    'pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2',
]
DOM_SHORT = ['FPush', 'FSlide', 'OGB-1', 'OGB-2', 'PushT', 'CW-Push', 'CW-Pick', 'CW-Stk2']

plt.rcParams.update({
    'font.size': 9.5,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'legend.fontsize': 8.0,
    'figure.dpi': 160,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def fig3_p2_acmpc():
    arms = [
        ('WhatIf-B1 AC-MPC\n(Prosp, 5k)', 'p2_acmpc_b1_canon_full_ev48_s6501.json', '#1f77b4'),
        ('CF-JEPA 20k\n(8x + Eq.6 Hindsight)', 'p2_acmpc_cf_jepa_canon_20k_full_ev48_s6501.json', '#ff7f0e'),
        ('CF-JEPA 5k\n(Eq.6 Hindsight)', 'p2_acmpc_cf_jepa_canon_full_ev48_s6501.json', '#ffb347'),
        ('LeWM Canon\n(5k)', 'p2_acmpc_lewm_canon_full_ev48_s6501.json', '#2ca02c'),
        ('WhatIf-B1 Zero-Contact\n(e_con := 0)', 'p2_acmpc_b1_canon_full__z0con_ev48_s6501.json', '#9ecae1'),
        ('Physical Brake A^0\n(Semantic Hold)', 'p2_acmpc_semantic_hold_a0_full_ev48_s6501.json', '#7f7f7f'),
    ]
    data = [(lbl, json.load(open(ROOT / 'results/stage65f' / fn)), col) for lbl, fn, col in arms]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.7), gridspec_kw={'width_ratios': [1.65, 1.0]})

    # Left: Per-domain Non-Trivial (D_init >= 0.2) 1-Shot Success
    x = np.arange(len(DOMAINS))
    w = 0.13
    for i, (lbl, d, col) in enumerate(data):
        vals = [d['per_domain'][dom]['oneshot_nontrivial']['complete_only'] * 100.0 for dom in DOMAINS]
        offset = (i - (len(data) - 1) / 2.0) * w
        axes[0].bar(x + offset, vals, width=w, color=col, edgecolor='black', linewidth=0.35, label=lbl.replace('\n', ' '))
    axes[0].set_title('Protocol 2 (48 Events/Dom): Non-Trivial (D_init >= 0.2) 1-Shot Success (%)')
    axes[0].set_ylabel('1-Shot Success Rate (%)')
    axes[0].set_ylim(0, 108)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(DOM_SHORT, fontsize=9)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(loc='upper right', frameon=False, fontsize=7.5, ncol=2)

    # Right: 8-Domain Summary across 1S, NT-1S, T16-Any3, T17
    metrics = [
        ('1S (All)', 'oneshot_complete'),
        ('1S (NT)', 'oneshot_nontrivial_complete'),
        ('T16 Any3', 't16_any3_all'),
        ('T17 (3-Step)', 't17_complete'),
    ]
    xm = np.arange(len(metrics))
    wm = 0.13
    for i, (lbl, d, col) in enumerate(data):
        vals = [d['summary'][k] * 100.0 for _, k in metrics]
        offset = (i - (len(data) - 1) / 2.0) * wm
        bars = axes[1].bar(xm + offset, vals, width=wm, color=col, edgecolor='black', linewidth=0.35)
        if i == 0:
            for b_bar, v in zip(bars, vals):
                axes[1].text(b_bar.get_x() + b_bar.get_width() / 2, v + 1.2, f'{v:.1f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#0b559f')
    axes[1].set_title('Protocol 2: 8-Domain Mean Across All 4 Sub-Metrics')
    axes[1].set_ylabel('Success Rate (%)')
    axes[1].set_ylim(0, 82)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels([m[0] for m in metrics], fontsize=9)
    axes[1].grid(axis='y', alpha=0.25)

    plt.tight_layout()
    out_p = ASSETS / '65f-fig3-p2-acmpc-all8.png'
    plt.savefig(out_p)
    plt.close(fig)
    print('SAVED', out_p)


def _parse_val_log(log_path: Path):
    steps, h1s, cws = [], [], []
    if not log_path.exists():
        return steps, h1s, cws
    pat = re.compile(r'\[VAL\s+\S+\s+@\s*(\d+)\].*H1_PE=([+-]?\d+\.\d+)%.*CW=([+-]?\d+\.\d+)%')
    for line in log_path.read_text(encoding='utf-8', errors='ignore').splitlines():
        m = pat.search(line)
        if m:
            steps.append(int(m.group(1)))
            h1s.append(float(m.group(2)))
            cws.append(float(m.group(3)))
    return steps, h1s, cws


def fig4_p1_and_b1_curves():
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.5))

    # Left: P1 completed 6 domains (b1_canon vs Hold)
    d_hold = json.load(open(ROOT / 'results/stage65f/p1_acmpc_semantic_hold_a0_full_ep50_s6501.json'))['per_domain']
    p1_b1_log = (ROOT / 'results/stage65f/logs/p1_b1_canon_full_s6501.log').read_text(encoding='utf-8', errors='ignore')
    p1_pat = re.compile(r'\[P1-ACMPC b1_canon/full\]\s+(\S+)\s+:\s+Early=\s*([\d.]+)%\s+Strict=\s*([\d.]+)%')
    p1_b1 = {}
    for line in p1_b1_log.splitlines():
        m = p1_pat.search(line)
        if m:
            p1_b1[m.group(1)] = (float(m.group(2)), float(m.group(3)))

    doms_p1 = [d for d in DOMAINS if d in p1_b1]
    lbls_p1 = [DOM_SHORT[DOMAINS.index(d)] for d in doms_p1]
    x = np.arange(len(doms_p1))
    w = 0.24
    b1_early = [p1_b1[d][0] for d in doms_p1]
    b1_strict = [p1_b1[d][1] for d in doms_p1]
    hd_strict = [d_hold[d]['strict_final_subgoal_success'] * 100.0 for d in doms_p1]

    axes[0].bar(x - w, b1_early, width=w, color='#4e9af1', edgecolor='black', linewidth=0.4, label='WhatIf-B1 AC-MPC (EarlyStop)')
    axes[0].bar(x, b1_strict, width=w, color='#0b559f', edgecolor='black', linewidth=0.4, label='WhatIf-B1 AC-MPC (StrictFin)')
    axes[0].bar(x + w, hd_strict, width=w, color='#8c8c8c', edgecolor='black', linewidth=0.4, label='Semantic Hold A^0 (StrictFin)')
    for i, (e, s) in enumerate(zip(b1_early, b1_strict)):
        axes[0].text(i - w, e + 1.5, f'{e:.0f}', ha='center', va='bottom', fontsize=7.5)
        axes[0].text(i, s + 1.5, f'{s:.0f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')
    axes[0].set_title(f'Protocol 1 (50 Ep/Dom, {len(doms_p1)}/8 Done): WhatIf-B1 AC-MPC vs Hold')
    axes[0].set_ylabel('Subgoal Success Rate (%)')
    axes[0].set_ylim(0, 106)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lbls_p1, fontsize=9)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(loc='upper right', frameon=False, fontsize=8.0)

    # Right: Live Q1/Q5 B1 validation trajectories vs frozen b1_canon
    ck_b1 = torch.load(ROOT / 'results/stage65d/wm_s65d_tierB1_no_eng_geom_no_inv.pt', map_location='cpu', weights_only=False)
    vc = ck_b1.get('val_curve', [])
    axes[1].plot([r['step'] for r in vc], [r['h1_pe'] * 100.0 for r in vc], 'k--', linewidth=2.0, label='Frozen b1_canon (13-subterm + dom_emb)')

    curves = [
        ('b1_no_dom_emb (Q5: no dom_emb)', 'train_b1_no_dom_emb_s6501.log', '#1f77b4', 'o-'),
        ('b1_l4_true4loss (Q1: true 4-term loss)', 'train_b1_l4_true4loss_s6501.log', '#ff7f0e', 's-'),
        ('b1_no_dom_emb_phys_abd (Q5: phys abd)', 'train_b1_no_dom_emb_phys_abd_s6501.log', '#2ca02c', '^-'),
        ('b1_single_gru (Q1: single GRU)', 'train_b1_single_gru_s6501.log', '#9467bd', 'D-'),
    ]
    for lbl, fn, col, sty in curves:
        st, h1, _ = _parse_val_log(ROOT / 'results/stage65f/logs' / fn)
        if st:
            axes[1].plot(st, h1, sty, color=col, linewidth=1.8, markersize=4.5, label=lbl)

    axes[1].set_title('Q1 & Q5 Live Training Trajectories (Seed 6501, eff_bs=128)')
    axes[1].set_xlabel('Optimizer Steps (of 5,000)')
    axes[1].set_ylabel('Validation H1 Passive PosEff R² (%)')
    axes[1].set_xlim(200, 5100)
    axes[1].set_ylim(25, 64)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc='lower right', frameon=False, fontsize=7.8)

    plt.tight_layout()
    out_p = ASSETS / '65f-fig4-p1-and-b1-ablation-curves.png'
    plt.savefig(out_p)
    plt.close(fig)
    print('SAVED', out_p)


if __name__ == '__main__':
    fig3_p2_acmpc()
    fig4_p1_and_b1_curves()
