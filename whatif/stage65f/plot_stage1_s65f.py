"""Generate Stage 65f Staged Report #1 publication-grade plots (`reports/stages/assets/65f-fig*.png`)."""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/NFS/T5/kailais/others/WM/whatif-pushing')
ASSETS = ROOT / 'reports/stages/assets'
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'legend.fontsize': 8.5,
    'figure.dpi': 160,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def fig1_unified_contact():
    b = json.load(open(ROOT / 'results/stage65f/unified_contact_eval_baselines_s65f.json'))
    d1 = json.load(open(ROOT / 'results/stage65f/unified_contact_eval_delta1_s65f.json'))
    models = dict(b['models'])
    models['b1_canon_hard0'] = d1['models']['b1_canon_hard0']
    models['fork_jepa_canon'] = d1['models']['fork_jepa_canon']
    prox = b['proximity_reference']['summary']['H1']

    order = [
        ('b1_canon', 'WhatIf-B1\n(soft 0.25)', '#1f77b4'),
        ('b1_canon_hard0', 'WhatIf-B1\n(hard 0.0)', '#0b559f'),
        ('ab_v92_no_inv', 'WhatIf-v9.2\n(no-inv)', '#4e9af1'),
        ('spartan_h5fix', 'SPARTAN\n(H5-Fix)', '#9467bd'),
        ('cjepa_h5fix', 'C-JEPA\n(H5-Fix)', '#c5b0d5'),
        ('ncii_h5fix', 'NCII\n(H5-Fix)', '#8c564b'),
        ('cf_jepa_canon_5k_prospective', 'CF-JEPA 5k\n(Prosp, Prox)', '#ff7f0e'),
        ('cf_jepa_canon_5k_eq6', 'CF-JEPA 5k\n(Eq.6, Prox)', '#ffb347'),
        ('lewm_canon', 'LeWM\n(Canon, Prox)', '#2ca02c'),
        ('fork_jepa_s65d_5k_matched', 'Fork-JEPA\n(Matched, Prox)', '#d62728'),
        ('fork_jepa_canon', 'Fork-JEPA\n(Alg.S2, Prox)', '#990000'),
    ]

    labels, eo_ap, eo_au, oo_ap, h1_pe, colors = [], [], [], [], [], []
    for key, lbl, col in order:
        r = models[key]
        labels.append(lbl)
        colors.append(col)
        h1_pe.append(r['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100.0)
        if r['has_native_contact_gate']:
            cx = r['contact_native_max']['summary']['H1']
            eo_ap.append(cx['ee_to_obj_ap'])
            eo_au.append(cx['ee_to_obj_auroc'])
            oo_ap.append(cx['obj_obj_sym_ap'])
        else:
            pp = r['contact_pred_prox']['summary']['H1']
            eo_ap.append(pp['ee_obj_ap'])
            eo_au.append(pp['ee_obj_auroc'])
            oo_ap.append(pp['obj_obj_ap'])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    x = np.arange(len(labels))

    axes[0].bar(x, eo_ap, color=colors, edgecolor='black', linewidth=0.5)
    axes[0].axhline(prox['gt_pose_ee_obj_ap'], color='black', linestyle='--', linewidth=1.2, label=f"Oracle GT Pose Prox ({prox['gt_pose_ee_obj_ap']:.3f})")
    axes[0].axhline(prox['root_pose_ee_obj_ap'], color='gray', linestyle=':', linewidth=1.2, label=f"Root Pose Prox ({prox['root_pose_ee_obj_ap']:.3f})")
    axes[0].set_title('H1 EE->OBJ Contact AP (Max-aligned / PredProx)')
    axes[0].set_ylabel('Average Precision (AP)')
    axes[0].set_ylim(0, 0.90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=42, ha='right', fontsize=7.5)
    axes[0].legend(loc='upper right', frameon=False, fontsize=7.5)

    axes[1].bar(x, eo_au, color=colors, edgecolor='black', linewidth=0.5)
    axes[1].axhline(prox['gt_pose_ee_obj_auroc'], color='black', linestyle='--', linewidth=1.2, label=f"Oracle GT Pose Prox ({prox['gt_pose_ee_obj_auroc']:.3f})")
    axes[1].axhline(prox['root_pose_ee_obj_auroc'], color='gray', linestyle=':', linewidth=1.2, label=f"Root Pose Prox ({prox['root_pose_ee_obj_auroc']:.3f})")
    axes[1].set_title('H1 EE->OBJ Contact AUROC (Max-aligned / PredProx)')
    axes[1].set_ylabel('AUROC')
    axes[1].set_ylim(0.45, 1.06)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=42, ha='right', fontsize=7.5)
    axes[1].legend(loc='upper right', frameon=False, fontsize=7.5)

    axes[2].bar(x, oo_ap, color=colors, edgecolor='black', linewidth=0.5)
    axes[2].axhline(prox['gt_pose_obj_obj_ap'], color='black', linestyle='--', linewidth=1.2, label=f"Oracle GT Pose Prox ({prox['gt_pose_obj_obj_ap']:.3f})")
    axes[2].set_title('H1 Sym OBJ<->OBJ Contact AP (2-Obj Domains)')
    axes[2].set_ylabel('Average Precision (AP)')
    axes[2].set_ylim(0, 0.95)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=42, ha='right', fontsize=7.5)
    axes[2].legend(loc='upper left', frameon=False, fontsize=7.5)

    plt.tight_layout()
    out_p = ASSETS / '65f-fig1-unified-contact-baselines.png'
    plt.savefig(out_p)
    plt.close(fig)
    print('SAVED', out_p)


def fig2_e5_and_convergence():
    # Load B1 val_curve + E5 val_calib JSONs
    ck_b1 = torch.load(ROOT / 'results/stage65d/wm_s65d_tierB1_no_eng_geom_no_inv.pt', map_location='cpu', weights_only=False)
    vc = ck_b1.get('val_curve', [])
    steps = [r['step'] for r in vc]
    h1_pe = [r['h1_pe'] * 100.0 for r in vc]
    h5_pe = [r['h5_pe'] * 100.0 for r in vc]

    e5_specs = [
        ('WhatIf-B1\n(Canon)', 'val_calib_b1_canon_s6501.json', '#1f77b4'),
        ('WhatIf-B1\n(Zero-Contact)', 'val_calib_b1_canon_z0con_s6501.json', '#6baed6'),
        ('CF-JEPA 5k\n(Prosp)', 'val_calib_cf_jepa_canon_s6501.json', '#ff7f0e'),
        ('LeWM\n(Canon)', 'val_calib_lewm_canon_s6501.json', '#2ca02c'),
        ('Fork-JEPA\n(Canon Alg.S2)', 'val_calib_fork_jepa_canon_s6501.json', '#d62728'),
    ]
    e5_names, rmse_d, rmse_a, rhos, cols = [], [], [], [], []
    for lbl, fname, col in e5_specs:
        d = json.load(open(ROOT / 'results/stage65f' / fname))['summary']
        e5_names.append(lbl)
        rmse_d.append(d['mean_rmse_contrast_scaled'])
        rmse_a.append(d['mean_rmse_abs_scaled'])
        rhos.append(d['mean_rho_contrast_var_ratio'])
        cols.append(col)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

    axes[0].plot(steps, h1_pe, 'o-', color='#1f77b4', linewidth=2.0, markersize=4.5, label='H1 Passive PosEff R² (%)')
    axes[0].plot(steps, h5_pe, 's--', color='#ff7f0e', linewidth=2.0, markersize=4.5, label='H5 Passive PosEff R² (%)')
    axes[0].axvline(ck_b1.get('best_step', 5000), color='gray', linestyle=':', linewidth=1.1, label=f"Best checkpoint @ step {ck_b1.get('best_step', 5000)}")
    axes[0].set_title('Q3: WhatIf-B1 Validation Convergence Curve (5k Steps, eff_bs=128)')
    axes[0].set_xlabel('Optimizer Steps')
    axes[0].set_ylabel('Passive PosEff R² (%)')
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc='lower right', frameon=False)

    x = np.arange(len(e5_names))
    w = 0.36
    b1 = axes[1].bar(x - w / 2, rmse_d, width=w, color=cols, edgecolor='black', linewidth=0.5, label='Paired Contrast RMSE (e_k - e_0)')
    b2 = axes[1].bar(x + w / 2, rmse_a, width=w, color=cols, alpha=0.45, edgecolor='black', linewidth=0.5, hatch='//', label='Single-Branch Abs RMSE')
    for i, (rd, rh) in enumerate(zip(rmse_d, rhos)):
        axes[1].text(i - w / 2, rd + 0.015, f'{rd:.3f}\n(ρ={rh:.2f})', ha='center', va='bottom', fontsize=7.5)
    axes[1].set_title('E5 Audit (Stage 65 val): Contrast Error vs Zero-Contact & Baselines')
    axes[1].set_ylabel('Scaled H1 Position Error (Lower is Better)')
    axes[1].set_ylim(0, max(rmse_a) * 1.18)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(e5_names, fontsize=8.5)
    axes[1].legend(loc='upper left', frameon=False, fontsize=8.0)

    plt.tight_layout()
    out_p = ASSETS / '65f-fig2-convergence-and-e5-contrast.png'
    plt.savefig(out_p)
    plt.close(fig)
    print('SAVED', out_p)


if __name__ == '__main__':
    fig1_unified_contact()
    fig2_e5_and_convergence()
