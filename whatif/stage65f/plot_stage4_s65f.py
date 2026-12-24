"""Generate Stage 65f Staged Report #4 figure (`65f-fig7-all7-b1-ablations-and-q5-expB.png`) & merged JSON."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/NFS/T5/kailais/others/WM/whatif-pushing')
RES = ROOT / 'results/stage65f'
ASSETS = ROOT / 'reports/stages/assets'
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.size': 9.2,
    'axes.titlesize': 10.6,
    'axes.labelsize': 9.5,
    'legend.fontsize': 7.5,
    'figure.dpi': 160,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def build_merged_all7_json():
    base = json.loads((RES / 'unified_contact_eval_baselines_s65f.json').read_text(encoding='utf-8'))
    merged = dict(protocol=base.get('protocol', {}), models={})
    for k in ('b1_canon', 'b1_canon_hard0'):
        if k in base['models']:
            merged['models'][k] = base['models'][k]
    for v in (
        'b1_numerics_min', 'b1_single_gru', 'b1_l4_true4loss', 'b1_simple_gate_noprior',
        'b1_no_dom_emb', 'b1_no_dom_emb_hdrop', 'b1_no_dom_emb_phys_abd',
    ):
        d = json.loads((RES / f'unified_contact_eval_{v}_s65f.json').read_text(encoding='utf-8'))
        merged['models'][v] = d['models'][v]
    out_p = RES / 'unified_contact_eval_all7_b1_s65f.json'
    out_p.write_text(json.dumps(merged, indent=2), encoding='utf-8')
    print('SAVED', out_p, list(merged['models'].keys()))
    return merged


def fig7_all7_and_q5(merged):
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 4.9), gridspec_kw={'width_ratios': [1.35, 1.0]})

    # Left: ALL 7 Stage 65f B1 Variants vs Frozen b1_canon on Held-Out Stage 65 Test
    order = [
        ('b1_canon\n(Ref)', 'b1_canon', '#7f7f7f'),
        ('b1_numerics\n_min (P2)', 'b1_numerics_min', '#1f77b4'),
        ('b1_single\n_gru (P0)', 'b1_single_gru', '#2ca02c'),
        ('b1_l4_true\n4loss (P0)', 'b1_l4_true4loss', '#ff7f0e'),
        ('b1_simple\ngate (P1)', 'b1_simple_gate_noprior', '#d62728'),
        ('b1_no_dom\n_emb (Q5)', 'b1_no_dom_emb', '#9467bd'),
        ('no_dom+\nhdrop (Q5)', 'b1_no_dom_emb_hdrop', '#17becf'),
        ('no_dom+\nphys_abd', 'b1_no_dom_emb_phys_abd', '#e377c2'),
    ]
    x = np.arange(len(order))
    w = 0.19
    h1_v, h5_v, eo_v, oo_v = [], [], [], []
    for _, k, _ in order:
        m = merged['models'][k]
        h1_v.append(m['dynamics_summary']['H1']['Passive_PosEff_R2'] * 100.0)
        h5_v.append(m['dynamics_summary']['H5']['Passive_PosEff_R2'] * 100.0)
        eo_v.append(m['contact_native_mean']['summary']['H1']['ee_to_obj_ap'] * 100.0)
        oo_v.append(m['contact_native_max']['summary']['H1']['obj_obj_sym_ap'] * 100.0)

    b1 = axes[0].bar(x - 1.5 * w, h1_v, width=w, color='#1f77b4', edgecolor='black', linewidth=0.35, label='H1 PE R² (%)')
    b2 = axes[0].bar(x - 0.5 * w, h5_v, width=w, color='#ff7f0e', edgecolor='black', linewidth=0.35, label='H5 PE R² (%)')
    b3 = axes[0].bar(x + 0.5 * w, eo_v, width=w, color='#2ca02c', edgecolor='black', linewidth=0.35, label='EE->OBJ Mean AP x100')
    b4 = axes[0].bar(x + 1.5 * w, oo_v, width=w, color='#9467bd', edgecolor='black', linewidth=0.35, label='OBJ<->OBJ Max AP x100')
    for bars in (b1, b3, b4):
        for bar in bars:
            v = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.8, f'{v:.1f}', ha='center', va='bottom', fontsize=6.2, rotation=90)
    axes[0].axhline(h1_v[0], color='#1f77b4', linestyle=':', linewidth=0.9, alpha=0.55)
    axes[0].set_title('ALL 7 Stage 65f B1 Variants vs Frozen b1_canon (Held-Out Stage 65 Test)')
    axes[0].set_ylabel('Score (% or AP x 100)')
    axes[0].set_ylim(0, 96)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([o[0] for o in order], fontsize=8.0)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(loc='upper right', frameon=False, ncol=2)

    # Right: Q5 Exp B v2 (4-Way Hidden-Physics Comparison: H5 OOD Phys R² & De-Confounded ID-Twin I_z)
    eb = json.loads((RES / 'expB_v2_b1_variants_s65f.json').read_text(encoding='utf-8'))['models']
    q5_order = [
        ('b1_canon\n(with dom_emb)', 'b1_canon', '#7f7f7f'),
        ('b1_no_dom\n(plain)', 'b1_no_dom_emb', '#9467bd'),
        ('b1_no_dom\n+hdrop (10%)', 'b1_no_dom_emb_hdrop', '#17becf'),
        ('b1_no_dom\n+phys_abd', 'b1_no_dom_emb_phys_abd', '#e377c2'),
    ]
    xq = np.arange(len(q5_order))
    r2_h5 = [eb[k]['interaction_summary']['H5']['frozen_phys_mean_full_obj_eff_r2'] * 100.0 for _, k, _ in q5_order]
    iz_h1 = [eb[k]['interaction_summary']['H1']['I_z_idtwin_phys_obj_eff'] * 1000.0 for _, k, _ in q5_order]
    iz_h5 = [eb[k]['interaction_summary']['H5']['I_z_idtwin_phys_obj_eff'] * 1000.0 for _, k, _ in q5_order]
    iz_g5 = [eb[k]['interaction_summary']['H5']['I_z_idtwin_gain_ee_disp'] * 1000.0 for _, k, _ in q5_order]

    ax_top = axes[1]
    ax_twin = ax_top.twinx()
    ax_twin.spines['top'].set_visible(False)
    wq = 0.22
    br = ax_top.bar(xq - wq, r2_h5, width=wq, color='#1f77b4', edgecolor='black', linewidth=0.35, label='H5 OOD Phys R² (%) [Left]')
    for bar, v in zip(br, r2_h5):
        ax_top.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f'{v:.1f}%', ha='center', va='bottom', fontsize=7.3, fontweight='bold', color='#0b559f')
    ax_twin.axhline(0.0, color='black', linewidth=0.7, linestyle='--', alpha=0.6)
    ax_twin.bar(xq, iz_h5, width=wq, color='#2ca02c', edgecolor='black', linewidth=0.35, label='H5 I_z ID-Twin Phys (x1e-3) [Right]')
    ax_twin.bar(xq + wq, iz_g5, width=wq, color='#ff7f0e', edgecolor='black', linewidth=0.35, label='H5 I_z ID-Twin Gain EE (x1e-3) [Right]')

    ax_top.set_title('Q5 Exp B v2 Hidden-Physics Abduction (N=128, De-Confounded I_z)')
    ax_top.set_ylabel('H5 OOD Frozen-Physics R² (%)', color='#1f77b4')
    ax_twin.set_ylabel('De-Confounded Latent Swap I_z (x1e-3)', color='#2ca02c')
    ax_top.set_ylim(0, 32)
    ax_twin.set_ylim(-7.5, 9.5)
    ax_top.set_xticks(xq)
    ax_top.set_xticklabels([q[0] for q in q5_order], fontsize=8.1)
    ax_top.grid(axis='y', alpha=0.2)
    h_l, l_l = ax_top.get_legend_handles_labels()
    h_r, l_r = ax_twin.get_legend_handles_labels()
    ax_top.legend(h_l + h_r, l_l + l_r, loc='upper left', frameon=False, fontsize=7.0)

    plt.tight_layout()
    out_p = ASSETS / '65f-fig7-all7-b1-ablations-and-q5-expB.png'
    plt.savefig(out_p)
    plt.close(fig)
    print('SAVED', out_p)


if __name__ == '__main__':
    m = build_merged_all7_json()
    fig7_all7_and_q5(m)
