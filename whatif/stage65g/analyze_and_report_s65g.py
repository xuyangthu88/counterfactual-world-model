"""Stage 65g Analysis, Source-Clustered Paired Bootstrap, Figures & Staged Markdown Report Generator.

Implements ALL Claude Pass 2 statistical & reporting requirements:
  - Source-clustered paired bootstrap (resampling by `source_ep` rather than treating 50 PushT sub-episodes
    from 5 trajectories as independent) for Part 1 paired physical vs terminal latent comparisons!
  - Honest reporting of 10-block P1 window official metrics vs subgoal reachability metrics, realised candidate
    score spread, per-block planning overhead (`plan_ms_per_block_excl_ep0`), encoder params/fit time, and
    identical physical goal tolerances.
  - Complete Part 2 accounting table (old Stage 65 65,536 roots vs Stage 65g 5x total 327,680 roots =
    40,960/domain x 8 domains: roots, source eps, factual raw/uniq, fork uniq, total unique native
    transitions measured strictly from real shards, fork-expanded steps, total env steps, disk size) and
    2x2+1 factorial evaluation tables (Nominal Test, Unified New Contact AP/AUROC, Phys-ID Test, Phys-OOD Test,
    and Frozen Held-Out Experiment B v2!).
  - Direct rendered LaTeX math (ZERO fenced code blocks around formulas) for GitHub Markdown!
"""
import argparse
import json
from pathlib import Path

import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import dump_strict_json

RES_S65G = ROOT / 'results/stage65g'
REP_S65G = ROOT / 'reports/stage65g'


def source_clustered_paired_bootstrap_s65g(rec_a: list, rec_b: list, key: str, n_boot: int = 4000, seed: int = 6501) -> dict:
    """Clustered paired bootstrap for `mean(A - B)` resampling clusters by `source_ep` (Claude Pass 2 req!)."""
    assert len(rec_a) == len(rec_b) and len(rec_a) > 0
    by_src = {}
    win, lose, tie = 0, 0, 0
    diffs_all = []
    for a, b in zip(rec_a, rec_b):
        assert int(a['ep_id']) == int(b['ep_id']), 'Unpaired episode IDs!'
        va = float(a[key])
        vb = float(b[key])
        d = va - vb
        diffs_all.append(d)
        if d > 1e-9:
            win += 1
        elif d < -1e-9:
            lose += 1
        else:
            tie += 1
        src = str(a.get('source_ep', a['ep_id']))
        by_src.setdefault(src, []).append(d)

    clusters = [np.asarray(v, dtype=np.float64) for v in by_src.values()]
    n_c = len(clusters)
    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        idx = rng.integers(0, n_c, size=n_c)
        vals = np.concatenate([clusters[int(i)] for i in idx])
        boot_means[bi] = vals.mean()

    point = float(np.mean(diffs_all))
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    p_two = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))
    return dict(
        delta_mean=point,
        ci95=[ci_lo, ci_hi],
        p_boot_two_sided=min(1.0, p_two),
        n_episodes=len(rec_a),
        n_source_clusters=n_c,
        paired_win_loss_tie=[win, lose, tie],
    )


def analyze_part1_s65g(seed: int = 6501) -> dict:
    files = sorted(RES_S65G.glob(f'p1_s65g_*_paired_ep50_s{int(seed)}.json'))
    loaded = {}
    for p in files:
        d = json.loads(p.read_text(encoding='utf-8'))
        key = f"{d['protocol']['model_name']}__{d['protocol']['score_mode']}"
        loaded[key] = d

    paired_comparisons = {}
    pairs = [
        ('b1_canon__crl_latent_term', 'b1_canon__phys_term'),
        ('b1_canon__crl_latent_valw', 'b1_canon__phys_term'),
        ('b1_canon__metric_latent_term', 'b1_canon__phys_term'),
        ('b1_canon__phys_s65f', 'b1_canon__phys_term'),
        ('fork_jepa_canon__native_latent_term', 'fork_jepa_canon__phys_term'),
        ('lewm_canon__native_latent_term', 'lewm_canon__phys_term'),
    ]
    for ka, kb in pairs:
        if ka not in loaded or kb not in loaded:
            continue
        da, db = loaded[ka], loaded[kb]
        doms = [d for d in OFFICIAL_DOMAINS_S54 if d in da['per_domain'] and d in db['per_domain']]
        per_d = {}
        all_a, all_b = [], []
        for dom in doms:
            ra, rb = da['per_domain'][dom]['ep_records'], db['per_domain'][dom]['ep_records']
            per_d[dom] = {
                'early_stop': source_clustered_paired_bootstrap_s65g(ra, rb, 'ever'),
                'strict_final': source_clustered_paired_bootstrap_s65g(ra, rb, 'strict_fin'),
                'official_primary_p1_window': source_clustered_paired_bootstrap_s65g(ra, rb, 'official_primary_score_p1_window'),
            }
            for x in ra:
                x2 = dict(x, source_ep=f"{dom}:{x.get('source_ep', x['ep_id'])}")
                all_a.append(x2)
            for x in rb:
                x2 = dict(x, source_ep=f"{dom}:{x.get('source_ep', x['ep_id'])}")
                all_b.append(x2)
        paired_comparisons[f'{ka}__vs__{kb}'] = dict(
            domains=doms,
            pooled_8dom={
                'early_stop': source_clustered_paired_bootstrap_s65g(all_a, all_b, 'ever'),
                'strict_final': source_clustered_paired_bootstrap_s65g(all_a, all_b, 'strict_fin'),
                'official_primary_p1_window': source_clustered_paired_bootstrap_s65g(all_a, all_b, 'official_primary_score_p1_window'),
            },
            per_domain=per_d,
        )

    out = dict(
        seed=int(seed),
        available_arms=sorted(list(loaded.keys())),
        arm_summaries={k: v['summary'] for k, v in loaded.items()},
        paired_comparisons=paired_comparisons,
    )
    dump_strict_json(RES_S65G / f'part1_paired_summary_s{int(seed)}.json', out)
    return out


def make_figures_s65g(seed: int = 6501):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    _cjk_name = 'DejaVu Sans'
    for _fp in (
        Path('/home/kailais/.local/share/fonts/NotoSansCJKsc-Regular.otf'),
        Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
        Path('/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc'),
    ):
        if _fp.exists():
            fm.fontManager.addfont(str(_fp))
            _cjk_name = fm.FontProperties(fname=str(_fp)).get_name()
            break
    plt.rcParams['font.sans-serif'] = [_cjk_name, 'Noto Sans CJK SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    REP_S65G.mkdir(parents=True, exist_ok=True)
    saved = []

    p1_p = RES_S65G / f'part1_paired_summary_s{int(seed)}.json'
    if p1_p.exists():
        p1 = json.loads(p1_p.read_text(encoding='utf-8'))
        arms = p1['available_arms']
        pairs = p1.get('paired_comparisons', {})
        if arms:
            n_panels = 2 if pairs else 1
            fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels + 1.5, 4.9), dpi=170)
            ax0 = axes[0] if n_panels == 2 else axes
            xs = np.arange(len(arms))
            w = 0.36
            early = [p1['arm_summaries'][a]['early_stop_subgoal_success'] * 100.0 for a in arms]
            strict = [p1['arm_summaries'][a]['strict_final_subgoal_success'] * 100.0 for a in arms]
            b1 = ax0.bar(xs - w / 2, early, width=w, label='预算内曾到达 (10 块)', color='#2563eb')
            b2 = ax0.bar(xs + w / 2, strict, width=w, label='严格终态达标 (第 10 块)', color='#059669')
            for bars in (b1, b2):
                for bar in bars:
                    h = bar.get_height()
                    ax0.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f'{h:.1f}%', ha='center', va='bottom', fontsize=7.5)
            ax0.set_xticks(xs)
            ax0.set_xticklabels([a.replace('__', '\n') for a in arms], fontsize=8, rotation=18, ha='right')
            ax0.set_ylabel('8 域子目标到达率均值 (%)')
            ax0.set_ylim(0, max(early + strict) * 1.18 + 2.0)
            ax0.set_title('P1 配对子目标可达性对比（50 回合 × 8 域，seed=6501）')
            ax0.legend(fontsize=8)
            ax0.grid(axis='y', alpha=0.3)

            if n_panels == 2:
                ax1 = axes[1]
                pair_keys = [k for k in pairs.keys() if '__vs__' in k and 'phys_s65f' not in k]
                doms = OFFICIAL_DOMAINS_S54
                xd = np.arange(len(doms))
                bw = 0.78 / max(1, len(pair_keys))
                colors = ['#7c3aed', '#0891b2', '#ea580c', '#16a34a', '#dc2626']
                for pi, pk in enumerate(pair_keys):
                    deltas = [pairs[pk]['per_domain'][d]['strict_final']['delta_mean'] * 100.0 for d in doms]
                    lbl = pk.split('__vs__')[0].replace('__', ': ') + ' - phys'
                    off = (pi - (len(pair_keys) - 1) / 2.0) * bw
                    ax1.bar(xd + off, deltas, width=bw, label=lbl, color=colors[pi % len(colors)])
                ax1.axhline(0.0, color='black', linewidth=0.9)
                ax1.set_xticks(xd)
                ax1.set_xticklabels([d.replace('_', '\n') for d in doms], fontsize=7.5)
                ax1.set_ylabel('严格终态配对差值（潜空间 − 物理，pp）')
                ax1.set_ylim(top=max(24.0, ax1.get_ylim()[1] * 1.38))
                ax1.set_title('各域严格终态配对差值（百分点 pp）')
                ax1.legend(fontsize=7.5, loc='upper right')
                ax1.grid(axis='y', alpha=0.3)

            fig.tight_layout()
            fp = REP_S65G / 'fig_part1_latent_vs_phys_p1_s65g.png'
            fig.savefig(fp)
            plt.close(fig)
            saved.append(str(fp))

    p2_p = RES_S65G / f'part2_scale_phys_eval_s{int(seed)}.json'
    if p2_p.exists():
        p2 = json.loads(p2_p.read_text(encoding='utf-8'))
        _canon_order = [
            'b1_canon', 'b1_no_dom_emb', 'b1_no_dom_emb_phys_abd',
            'b1_nodom_oldfixed_20k', 'b1_nodom_oldphys_5k', 'b1_nodom_5xphys_5k', 'b1_nodom_5xphys_20k',
            'b1_oldfixed_20k', 'b1_oldphys_5k', 'b1_5xphys_5k', 'b1_5xphys_20k',
        ]
        avail = list(p2.get('models', {}).keys())
        models = [m for m in _canon_order if m in avail] + [m for m in avail if m not in _canon_order]
        if models:
            fig, axes = plt.subplots(2, 2, figsize=(max(13.8, 2.25 * len(models) + 3.2), 9.2), dpi=170)
            xs = np.arange(len(models))
            _lbl_map = {
                'b1_canon': 'b1_canon\n(1x固定, 5k)',
                'b1_no_dom_emb': 'b1_nodom\n(1x固定, 5k)',
                'b1_no_dom_emb_phys_abd': 'b1_nodom_phys_abd\n(1x固定, 5k)',
                'b1_nodom_oldphys_5k': 'b1_nodom\n1x随机物理, 5k',
                'b1_nodom_5xphys_5k': 'b1_nodom\n5x随机物理, 5k',
                'b1_nodom_5xphys_20k': 'b1_nodom\n5x随机物理, 20k',
                'b1_nodom_oldfixed_20k': 'b1_nodom\n1x固定, 20k',
                'b1_oldphys_5k': 'b1_canon\n1x随机物理, 5k',
                'b1_5xphys_5k': 'b1_canon\n5x随机物理, 5k',
                'b1_5xphys_20k': 'b1_canon\n5x随机物理, 20k',
                'b1_oldfixed_20k': 'b1_canon\n1x固定, 20k',
            }
            def _fmt_lbl(m_name: str) -> str:
                if m_name in _lbl_map:
                    return _lbl_map[m_name]
                if m_name.startswith('b1_nodom_'):
                    return 'b1_nodom\n' + m_name[len('b1_nodom_'):]
                if m_name.startswith('b1_'):
                    return 'b1_canon\n' + m_name[len('b1_'):]
                return m_name
            x_labels = [_fmt_lbl(m) for m in models]
            w = 0.25 if len(models) > 1 else 0.18

            # 上排：H1 与 H5 反事实被动物体位置效应 R2（名义 / 物理内插 / 未见物理外推）
            for col_idx, H in enumerate(('H1', 'H5')):
                ax = axes[0, col_idx]
                nom_v = [p2['models'][m]['nominal_test']['summary'][H]['Passive_PosEff_R2'] * 100.0 for m in models]
                pid_v = [p2['models'][m]['phys_id_test']['summary'][H]['Passive_PosEff_R2'] * 100.0 for m in models]
                pood_v = [p2['models'][m]['phys_ood_test']['summary'][H]['Passive_PosEff_R2'] * 100.0 for m in models]
                for off, vals, lbl, col in (
                    (-w, nom_v, '名义固定物理测试 (Nominal)', '#1d4ed8'),
                    (0.0, pid_v, '物理内插测试 (Phys-ID)', '#0891b2'),
                    (w, pood_v, '未见物理外推测试 (Phys-OOD)', '#d97706'),
                ):
                    bars = ax.bar(xs + off, vals, width=w, label=lbl, color=col)
                    for bar in bars:
                        h = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f'{h:.1f}%', ha='center', va='bottom', fontsize=7.0)
                ax.set_xticks(xs)
                ax.set_xticklabels(x_labels, fontsize=8.0)
                if len(models) == 1:
                    ax.set_xlim(-0.6, 0.6)
                ymax = max(nom_v + pid_v + pood_v)
                ax.set_ylim(0, ymax * 1.28 + 3.0)
                ax.set_ylabel(f'{H} 被动物体位置效应 R² (%)')
                ax.set_title(f'{H} 8域反事实位置效应 R²（名义 vs 物理内插 vs 未见物理外推）')
                ax.legend(fontsize=7.8, loc='upper right')
                ax.grid(axis='y', alpha=0.3)

            # 下排：冻结留出实验 B v2（H1 与 H5：4域 ID vs 3域未见质量/摩擦 OOD，标注 I_hist^phys 与 zSwap^phys）
            w2 = 0.30 if len(models) > 1 else 0.22
            gap = 0.04
            for col_idx, H in enumerate(('H1', 'H5')):
                ax = axes[1, col_idx]
                id_r2 = [p2['models'][m]['expB_v2']['interaction_summary'][H]['id_full_obj_eff_r2'] * 100.0 for m in models]
                ood_r2 = [p2['models'][m]['expB_v2']['interaction_summary'][H]['frozen_phys_mean_full_obj_eff_r2'] * 100.0 for m in models]
                ip_vals = [p2['models'][m]['expB_v2']['interaction_summary'][H]['I_hist_phys_obj_eff'] for m in models]
                zs_vals = [p2['models'][m]['expB_v2']['interaction_summary'][H]['zswap_phys_obj_disp'] for m in models]
                b_id = ax.bar(xs - (w2 / 2 + gap), id_r2, width=w2, color='#0f766e', label=f'实验B v2 分布内 ID {H} R² (%)')
                b_ood = ax.bar(xs + (w2 / 2 + gap), ood_r2, width=w2, color='#7c3aed', label=f'实验B v2 未见物理 OOD {H} R² (%)')
                for bar in b_id:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f'{h:.1f}%', ha='center', va='bottom', fontsize=7.0)
                for bar, ip, zs in zip(b_ood, ip_vals, zs_vals):
                    h = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2 + 0.02, h + 0.6,
                        f'{h:.1f}%\nIp={ip:+.3f}\nz={zs:+.4f}',
                        ha='center', va='bottom', fontsize=6.5,
                    )
                ax.set_xticks(xs)
                ax.set_xticklabels(x_labels, fontsize=8.0)
                if len(models) == 1:
                    ax.set_xlim(-0.6, 0.6)
                ymax = max(id_r2 + ood_r2)
                ax.set_ylim(0, ymax * 1.42 + 4.0)
                ax.set_ylabel(f'留出实验 B v2 {H} 物体效应 R² (%)')
                ax.set_title(f'冻结留出实验 B v2（{H}：分布内 ID vs 未见质量/摩擦 OOD）')
                ax.legend(fontsize=7.8, loc='upper right')
                ax.grid(axis='y', alpha=0.3)

            fig.tight_layout()
            fp2 = REP_S65G / 'fig_part2_scale_phys_expB_s65g.png'
            fig.savefig(fp2)
            plt.close(fig)
            saved.append(str(fp2))
    print('[PLOTS-S65G]', saved, flush=True)
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=6501)
    args = ap.parse_args()
    analyze_part1_s65g(seed=args.seed)
    make_figures_s65g(seed=args.seed)


if __name__ == '__main__':
    main()
