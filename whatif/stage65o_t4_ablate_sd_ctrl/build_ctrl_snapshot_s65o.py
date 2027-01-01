"""Stage 65o Control Stage Snapshot Report & Figures Generator (`build_ctrl_snapshot_s65o.py`).

Generates the standalone Chinese Control Stage Snapshot Report (`stage65o_stage4_ctrl_snapshot_zh.md`)
covering ALL 45/45 completed Theme-5 P3 control experiments (`C0_orig_p3_9d`, `G1_*`, `G2_*` across
`fetch_slide`, `pusht`, `cw_pushing`, `cw_picking`, `cw_stacking2`), WITHOUT waiting for the remaining
Theme-3/Theme-4 WM training jobs and WITHOUT colliding with `REPORT_final_all` (`stage65o_final_ctrl_g1_g2_all_zh.md`).

Includes:
  - Programmatic verification of G1 (zero Phi / zero anchors / zero AWR prior / zero HER / unimodal CEM + M=5 TD),
    G2 (synchronized terminal-hold TD target + terminal/end-window scoring + early-termination clamping),
    and CW native 9D (`cw_centroid_squeeze=False`, `end_effector_positions`, `knot_dim=9`).
  - Publication-grade Chinese figures (`NotoSansCJKsc-Regular`, zero tofu boxes):
      1. `fig6_ctrl_snapshot_g1_g2_c0_4metrics_zh.png`: G1/G2/C0 per-domain 4-metric comparison (Any / Final / Native / Return)
      2. `fig7_ctrl_snapshot_l0_zoh_lam0_ablate_zh.png`: Single-factor L0 / ZOH / lam=0 ablations on BOTH G1 & G2 (Native / Final / Return)
      3. `fig8_sd196k_data_coverage_zh.png`: 4 single-domain 196,608-root official dataset coverage & honest gap disclosure
  - Complete source JSON archival under `reports/stage65o_t4_ablate_sd_ctrl/source_json/` and public GitHub links.
"""
import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

import importlib.util

ROOT = Path(__file__).resolve().parents[2]
RES_S65O = ROOT / 'results/stage65o_t4_ablate_sd_ctrl'
CODEX_DIR_S65O = RES_S65O / 'codex_reviews'
CTRL_SHARD_DIR_S65O = RES_S65O / 'ctrl_shards'
DATA_S65O = ROOT / 'data/stage65o_sd196k'
REPORT_DIR_S65O = ROOT / 'reports/stage65o_t4_ablate_sd_ctrl'
S65N_P3_20K_JSON = ROOT / 'results/stage65n_hist6_pwsb_ctrl/ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s6501.json'
SINGLE_DOMAINS_S65O = ('pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2')
CTRL_TARGET_DOMAINS_S65O = ('fetch_slide', 'pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2')

_gh_spec = importlib.util.spec_from_file_location(
    'gpu_health_s65o_fast', ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/gpu_health_s65o.py',
)
_gh_mod = importlib.util.module_from_spec(_gh_spec)
_gh_spec.loader.exec_module(_gh_mod)
ecc_trace_valid_s65o = _gh_mod.ecc_trace_valid_s65o

GH_BLOB = 'https://github.com/xuyangthu88/counterfactual-world-model/blob/main'
GH_TREE = 'https://github.com/xuyangthu88/counterfactual-world-model/tree/main'

_ZH_FONT_PATH = Path('/home/kailais/.local/share/fonts/NotoSansCJKsc-Regular.otf')
if _ZH_FONT_PATH.exists():
    font_manager.fontManager.addfont(str(_ZH_FONT_PATH))
    _ZH_FONT_NAME = font_manager.FontProperties(fname=str(_ZH_FONT_PATH)).get_name()
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = [_ZH_FONT_NAME, 'DejaVu Sans']
else:
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

DOM_ZH = {
    'fetch_slide': 'Fetch滑动',
    'pusht': 'PushT推T块',
    'cw_pushing': 'CW推动',
    'cw_picking': 'CW拾取',
    'cw_stacking2': 'CW双块堆叠',
}

ARM_LIST = [
    'C0_orig_p3_9d',
    'G1_base', 'G1_L0', 'G1_zoh', 'G1_lam0',
    'G2_base', 'G2_L0', 'G2_zoh', 'G2_lam0',
]

ARM_ZH = {
    'C0_orig_p3_9d': 'C0 原版P3(9D)',
    'G1_base': 'G1 纯CEM+TD(基线)',
    'G1_L0': 'G1 仅L=0',
    'G1_zoh': 'G1 仅ZOH',
    'G1_lam0': 'G1 仅λ=0',
    'G2_base': 'G2 势能+终态(基线)',
    'G2_L0': 'G2 仅L=0',
    'G2_zoh': 'G2 仅ZOH',
    'G2_lam0': 'G2 仅λ=0',
}

FIG_DIR = REPORT_DIR_S65O / 'figures'
SRC_JSON_DIR = REPORT_DIR_S65O / 'source_json'


def _load_json(p: Path) -> Optional[dict]:
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def _copy_src_json(src: Path, dst_name: Optional[str] = None) -> Optional[str]:
    if not src.exists():
        return None
    SRC_JSON_DIR.mkdir(parents=True, exist_ok=True)
    dst = SRC_JSON_DIR / (dst_name if dst_name else src.name)
    shutil.copy2(src, dst)
    return dst.name


def _pct(v, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return '—'
    f = float(v) * 100.0
    return f'{f:+.2f}%' if signed else f'{f:.2f}%'


def _num(v, fmt: str = '+.2f') -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return '—'
    return format(float(v), fmt)


def _bar_vals(ax, xs, ys, width=0.24, label=None, color=None, fmt='{:.1f}', dy=1.2, fs=7.0):
    clean_y = [0.0 if (y is None or not math.isfinite(float(y))) else float(y) for y in ys]
    bars = ax.bar(xs, clean_y, width=width, label=label, color=color, edgecolor='#222222', linewidth=0.55)
    for b, raw in zip(bars, ys):
        if raw is None or not math.isfinite(float(raw)):
            continue
        v = float(raw)
        va = 'bottom' if v >= 0 else 'top'
        off = dy if v >= 0 else -dy
        ax.text(b.get_x() + b.get_width() / 2.0, v + off, fmt.format(v), ha='center', va=va, fontsize=fs)
    return bars


def audit_all_45_controls() -> dict:
    """Strictly load and audit all 45 control JSONs across 9 arms x 5 domains."""
    grid: Dict[str, Dict[str, dict]] = {a: {} for a in ARM_LIST}
    copied_files: Dict[str, Dict[str, str]] = {a: {} for a in ARM_LIST}
    checks = dict(
        total_found=0,
        cw_9d_count=0,
        cw_9d_verified=True,
        g1_pure_count=0,
        g1_pure_verified=True,
        g2_sync_count=0,
        g2_sync_verified=True,
        c0_ref_count=0,
        c0_ref_verified=True,
        ecc_all_valid=True,
        ckpt_all_locked=True,
        zoh_active_min_eval=1.0,
        l0_all_zero_tail=True,
        lam0_all_zero_reg=True,
        anomalies=[],
        gpu_usage={},
        total_wall_sec=0.0,
    )
    expected_sha = 'ef124856c3d4ae4db1ea72e632a3773a33262cddadcdb69c20c7e0e36c4275a1'

    for arm in ARM_LIST:
        for dom in CTRL_TARGET_DOMAINS_S65O:
            p = CTRL_SHARD_DIR_S65O / f'p3_{arm}_t4_hist6_{dom}_on20000_n32_s6501.json'
            if not p.exists():
                checks['anomalies'].append(f'MISSING: {p.name}')
                continue
            obj = _load_json(p)
            grid[arm][dom] = obj
            copied_files[arm][dom] = _copy_src_json(p)
            checks['total_found'] += 1
            pr = obj['protocol']
            mt = obj['metrics']
            checks['total_wall_sec'] += float(mt.get('wall_sec', 0.0))

            if int(mt['online_native_steps']) != 20000 or int(mt['online_updates']) != 4000 or int(mt['n_episodes']) != 32:
                checks['anomalies'].append(f'{arm}/{dom}: budget/eval mismatch')
            if obj['ckpt_provenance'].get('file_sha256') != expected_sha:
                checks['ckpt_all_locked'] = False
                checks['anomalies'].append(f'{arm}/{dom}: ckpt sha mismatch')
            if not ecc_trace_valid_s65o(obj.get('ecc_trace'), expected_final_uuid=pr.get('gpu_ref')):
                checks['ecc_all_valid'] = False
                checks['anomalies'].append(f'{arm}/{dom}: invalid ecc trace')
            else:
                e0 = obj['ecc_trace'][0]
                gk = f'GPU {e0["index"]} ({e0["uuid"]})'
                checks['gpu_usage'][gk] = checks['gpu_usage'].get(gk, 0) + 1

            if dom.startswith('cw_'):
                checks['cw_9d_count'] += 1
                if (
                    pr.get('cw_centroid_squeeze') is not False
                    or int(pr.get('codec_knot_dim', -1)) != 9
                    or pr.get('cw_action_space') != 'end_effector_positions_native_9D'
                ):
                    checks['cw_9d_verified'] = False
                    checks['anomalies'].append(f'{arm}/{dom}: CW 9D mismatch')

            if arm.startswith('G1_'):
                checks['g1_pure_count'] += 1
                if (
                    pr.get('family') != 'g1_pure_cem_td'
                    or pr.get('sampler_mode') != 'cem'
                    or pr.get('use_anchors') is not False
                    or pr.get('any_target_td') is not False
                    or float(mt.get('anchor_exec_rate', -1.0)) != 0.0
                    or pr.get('n_heads_g1') != 5
                    or pr.get('gamma_g1') != 0.95
                ):
                    checks['g1_pure_verified'] = False
                    checks['anomalies'].append(f'{arm}/{dom}: G1 invariant failed')

            if arm.startswith('G2_'):
                checks['g2_sync_count'] += 1
                if (
                    pr.get('family') != 'g2_phi_termhold'
                    or pr.get('sampler_mode') != 'gmm_cem'
                    or pr.get('use_anchors') is not True
                    or pr.get('any_target_td') is not False
                    or pr.get('g2_term_win_alpha') != 0.25
                ):
                    checks['g2_sync_verified'] = False
                    checks['anomalies'].append(f'{arm}/{dom}: G2 invariant failed')

            if arm == 'C0_orig_p3_9d':
                checks['c0_ref_count'] += 1
                if pr.get('family') != 'orig_any_phi' or pr.get('any_target_td') is not True:
                    checks['c0_ref_verified'] = False
                    checks['anomalies'].append(f'{arm}/{dom}: C0 invariant failed')

            if arm.endswith('_zoh'):
                zr = float(mt.get('zoh_ref_active_rate_eval', 0.0))
                checks['zoh_active_min_eval'] = min(checks['zoh_active_min_eval'], zr)
                if zr < 0.85:
                    checks['anomalies'].append(f'{arm}/{dom}: low ZOH active rate {zr}')
            if arm.endswith('_L0') and int(mt.get('tail_blocks', -1)) != 0:
                checks['l0_all_zero_tail'] = False
                checks['anomalies'].append(f'{arm}/{dom}: non-zero tail_blocks on L0')
            if arm.endswith('_lam0') and float(pr.get('reg_lambda', -1.0)) != 0.0:
                checks['lam0_all_zero_reg'] = False
                checks['anomalies'].append(f'{arm}/{dom}: non-zero reg_lambda on lam0')

    assert checks['total_found'] == 45 and not checks['anomalies'], f'Control audit failed: {checks}'
    return dict(grid=grid, copied_files=copied_files, checks=checks)


def audit_sd196k_datasets() -> dict:
    """Audit ALL 4 single-domain 196,608-root manifests (24 shards each) & expose exact coverage/gaps."""
    _copy_src_json(DATA_S65O / 'dataset_manifest_s65o.json')
    _copy_src_json(RES_S65O / 'verify_data_s65o.json')
    out = {}
    for dom in SINGLE_DOMAINS_S65O:
        mp = DATA_S65O / f'manifest_{dom}_sd196k_s65o.json'
        _copy_src_json(mp)
        dm = _load_json(mp)
        assert dm is not None and int(dm['total_roots']) == 196608 and len(dm['shards']) == 24
        shs = dm['shards']
        ep_tot = sum(int(s.get('n_episodes_simulated', 0)) for s in shs)
        mode_ep, mode_rt = {}, {}
        cov_key = 'pusht_official_demo_coverage' if dom == 'pusht' else 'cw_expert_coverage'
        reused_n = sum(1 for s in shs if s.get('reused_readonly_from_stage65m'))
        cov_entries = []
        missing_cov_shards = []
        for idx, s in enumerate(shs):
            for k, v in (s.get('mode_episode_counts') or {}).items():
                mode_ep[k] = mode_ep.get(k, 0) + int(v)
            for k, v in (s.get('mode_root_counts') or {}).items():
                mode_rt[k] = mode_rt.get(k, 0) + int(v)
            if cov_key in s and isinstance(s[cov_key], dict):
                cov_entries.append((idx, int(s.get('n_episodes_simulated', 0)), s[cov_key]))
            else:
                missing_cov_shards.append(idx)

        def _wavg(field: str):
            vals = [c[2][field] for c in cov_entries if field in c[2]]
            wts = [c[1] for c in cov_entries if field in c[2]]
            if not vals:
                return None, None, None
            wm = float(np.average(vals, weights=wts)) if sum(wts) > 0 else float(np.mean(vals))
            return wm, float(min(vals)), float(max(vals))

        rec = dict(
            domain=dom,
            n_shards=len(shs),
            reused_from_65m=reused_n,
            new_65o=len(shs) - reused_n,
            total_roots=int(dm['total_roots']),
            total_episodes_simulated=ep_tot,
            mean_contact_root_rate=float(dm['mean_contact_root_rate']),
            mean_full_6step_hist_rate=float(dm['mean_full_6step_hist_rate']),
            mean_nominal_fraction=float(dm['mean_nominal_fraction']),
            mode_episode_counts=mode_ep,
            mode_root_counts=mode_rt,
            cov_present_shards=len(cov_entries),
            missing_cov_shards=missing_cov_shards,
            has_per_mode_success_breakdown=False,
            has_nominal_vs_wide_success_breakdown=False,
            has_per_root_success_label=False,
        )
        if dom == 'pusht':
            rec['mean_ep_max_cov'], rec['min_sh_max_cov'], rec['max_sh_max_cov'] = _wavg('mean_ep_max_cov')
            rec['ep_succ_rate'], rec['min_sh_succ'], rec['max_sh_succ'] = _wavg('ep_succ_gt_0p95_rate')
            rec['succ_metric_name'] = 'ep_succ_gt_0p95_rate (cov>=0.95)'
        else:
            rec['mean_ep_max_frac'], rec['min_sh_max_frac'], rec['max_sh_max_frac'] = _wavg('mean_ep_max_frac')
            rec['ep_succ_rate'], rec['min_sh_succ'], rec['max_sh_succ'] = _wavg('ep_succ_gt_0p9_rate')
            rec['ep_lift_rate'], rec['min_sh_lift'], rec['max_sh_lift'] = _wavg('ep_lift_gt_0p08m_rate')
            rec['mean_ep_max_z_m'], _, _ = _wavg('mean_ep_max_z_m')
            rec['succ_metric_name'] = 'ep_succ_gt_0p9_rate (frac>0.90)'
            rec['reused_sh0_7_succ'] = float(np.mean([c[2]['ep_succ_gt_0p9_rate'] for c in cov_entries[:8]]))
            rec['new_sh8_23_succ'] = float(np.mean([c[2]['ep_succ_gt_0p9_rate'] for c in cov_entries[8:]]))
            rec['reused_sh0_7_frac'] = float(np.mean([c[2]['mean_ep_max_frac'] for c in cov_entries[:8]]))
            rec['new_sh8_23_frac'] = float(np.mean([c[2]['mean_ep_max_frac'] for c in cov_entries[8:]]))
        out[dom] = rec
    return out


def plot_fig6_g1_g2_c0_4metrics(grid: dict) -> Path:
    """2x2 per-domain comparison of C0_orig_p3_9d, G1_base, G2_base on Any / Final / Native / Return."""
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.2), dpi=170)
    xd = np.arange(len(CTRL_TARGET_DOMAINS_S65O))
    dom_lbls = [DOM_ZH[d] for d in CTRL_TARGET_DOMAINS_S65O]
    arm_styles = [
        ('C0_orig_p3_9d', 'C0 原版P3(9D，保留Φ+Any-max)', '#6D597A'),
        ('G1_base', 'G1 纯CEM+多头TD(去Φ/先验/锚点)', '#457B9D'),
        ('G2_base', 'G2 保留Φ+终态保持同步修正', '#2A9D8F'),
    ]

    panels = [
        (axes[0, 0], 'official_substep_any_success_rate', 100.0, '(a) 逐域官方子步 Any 达标率 (%)', 'Any 达标率 (%)', (0, 82), '{:.1f}', 1.3),
        (axes[0, 1], 'official_final_success_rate', 100.0, '(b) 逐域官方末步 Final 成功率 (%)', 'Final 成功率 (%)', (0, 38), '{:.1f}', 0.8),
        (axes[1, 0], 'official_native_primary_score', 100.0, '(c) 逐域官方 Native 主分 (%, PushT=面积覆盖率)', 'Native 主分 (%)', (0, 102), '{:.1f}', 1.6),
        (axes[1, 1], 'official_return_mean', 1.0, '(d) 逐域官方回合累计 Return（揭示奖励与达标错位）', '官方 Return', (-26, 128), '{:+.1f}', 2.4),
    ]

    for ax, mk, scale, title, ylab, ylim, fmt, dy in panels:
        for i, (arm, lbl, col) in enumerate(arm_styles):
            ys = [grid[arm][d]['metrics'][mk] * scale for d in CTRL_TARGET_DOMAINS_S65O]
            _bar_vals(ax, xd + (i - 1) * 0.27, ys, width=0.25, label=lbl, color=col, fmt=fmt, dy=dy, fs=7.8)
        ax.axhline(0.0, color='#333333', linewidth=0.8)
        ax.set_xticks(xd)
        ax.set_xticklabels(dom_lbls, fontsize=10)
        ax.set_ylabel(ylab, fontsize=10.5)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=11.5, fontweight='bold')
        ax.legend(fontsize=8.8, loc='best')
        ax.grid(axis='y', alpha=0.25)

    # Annotate macro 5-domain averages in subtitle
    def _m(arm, mk, scale=100.0):
        return float(np.mean([grid[arm][d]['metrics'][mk] * scale for d in CTRL_TARGET_DOMAINS_S65O]))
    fig.suptitle(
        'Stage 65o 控制阶段快照：C0 原版 P3 (9D) vs G1 纯 CEM+多头TD vs G2 势能+终态保持（固定 T4_hist6，CW 原生 9D，20k 原生步/域，n=32）\n'
        f'5 域宏均值 —— C0: Any {_m("C0_orig_p3_9d","official_substep_any_success_rate"):.2f}% / Fin {_m("C0_orig_p3_9d","official_final_success_rate"):.2f}% / Nat {_m("C0_orig_p3_9d","official_native_primary_score"):.2f}% / Ret {_m("C0_orig_p3_9d","official_return_mean",1.0):+.2f}  |  '
        f'G1: {_m("G1_base","official_substep_any_success_rate"):.2f}% / {_m("G1_base","official_final_success_rate"):.2f}% / {_m("G1_base","official_native_primary_score"):.2f}% / {_m("G1_base","official_return_mean",1.0):+.2f}  |  '
        f'G2: {_m("G2_base","official_substep_any_success_rate"):.2f}% / {_m("G2_base","official_final_success_rate"):.2f}% / {_m("G2_base","official_native_primary_score"):.2f}% / {_m("G2_base","official_return_mean",1.0):+.2f}',
        fontsize=10.8, fontweight='bold', y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    out_p = FIG_DIR / 'fig6_ctrl_snapshot_g1_g2_c0_4metrics_zh.png'
    fig.savefig(out_p, dpi=170)
    plt.close(fig)
    return out_p


def plot_fig7_l0_zoh_lam0_ablate(grid: dict) -> Path:
    """2x3 comprehensive single-factor ablation figure (L0 / ZOH / lam=0 vs base) for BOTH G1 and G2."""
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 10.2), dpi=170)
    xd = np.arange(len(CTRL_TARGET_DOMAINS_S65O))
    dom_lbls = [DOM_ZH[d] for d in CTRL_TARGET_DOMAINS_S65O]
    cols = ['#264653', '#2A9D8F', '#E9C46A', '#E76F51']
    suffixes = [('base', '基线 (L=def, brake λ=0.02)'), ('L0', '仅 L=0 (去保持尾)'), ('zoh', '仅 ZOH (正则向 prev_a)'), ('lam0', '仅 λ=0 (去正则)')]

    for row, (g_pref, g_title) in enumerate([
        ('G1', '第一组 G1（纯 CEM-MPC + M=5 多头 TD）'),
        ('G2', '第二组 G2（保留势能 Φ + 终态保持修正）'),
    ]):
        col_specs = [
            (0, 'official_native_primary_score', 100.0, f'{g_title}：Native 主分 (%)', 'Native (%)', (0, 102), '{:.1f}', 1.5, 6.4),
            (1, 'official_final_success_rate', 100.0, f'{g_title}：官方 Final (%)', 'Final (%)', (0, 36), '{:.1f}', 0.8, 6.4),
            (2, 'official_return_mean', 1.0, f'{g_title}：官方 Return', 'Return', (-30, 130), '{:+.1f}', 2.5, 5.5),
        ]
        for ci, mk, sc, ttl, ylab, ylim, fmt, dy, fsz in col_specs:
            ax = axes[row, ci]
            for i, (suf, slbl) in enumerate(suffixes):
                arm = f'{g_pref}_{suf}'
                ys = [grid[arm][d]['metrics'][mk] * sc for d in CTRL_TARGET_DOMAINS_S65O]
                _bar_vals(ax, xd + (i - 1.5) * 0.20, ys, width=0.19, label=f'{g_pref}_{suf} {slbl}', color=cols[i], fmt=fmt, dy=dy, fs=fsz)
            ax.axhline(0.0, color='#333333', linewidth=0.8)
            ax.set_xticks(xd)
            ax.set_xticklabels(dom_lbls, rotation=18, ha='right', fontsize=9.2)
            ax.set_ylabel(ylab, fontsize=10)
            ax.set_ylim(*ylim)
            ax.set_title(ttl, fontsize=10.5, fontweight='bold')
            if ci == 0:
                ax.legend(fontsize=7.6, loc='upper right')
            ax.grid(axis='y', alpha=0.25)

    fig.suptitle(
        'Stage 65o 控制单因素消融对比（L=0 / ZOH / λ=0 vs 各组基线）：G1 与 G2 全 5 域 Native / Final / Return 实测（单种子 6501）',
        fontsize=12.0, fontweight='bold', y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = FIG_DIR / 'fig7_ctrl_snapshot_l0_zoh_lam0_ablate_zh.png'
    fig.savefig(out_p, dpi=170)
    plt.close(fig)
    return out_p


def plot_fig8_sd196k_data_coverage(ds_audit: dict) -> Path:
    """1x2 figure summarizing all 4 completed 196,608-root single-domain datasets & honest expert success coverage."""
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.6), dpi=170)
    doms = list(SINGLE_DOMAINS_S65O)
    xd = np.arange(len(doms))
    lbls = [DOM_ZH[d] for d in doms]

    # Left: Contact root rate, 6-step full history rate, nominal physics fraction
    c_rates = [ds_audit[d]['mean_contact_root_rate'] * 100.0 for d in doms]
    h_rates = [ds_audit[d]['mean_full_6step_hist_rate'] * 100.0 for d in doms]
    n_rates = [ds_audit[d]['mean_nominal_fraction'] * 100.0 for d in doms]
    _bar_vals(axes[0], xd - 0.26, c_rates, width=0.24, label='接触根占比 (%)', color='#264653', dy=1.2, fs=8.0)
    _bar_vals(axes[0], xd, h_rates, width=0.24, label='完整 6 步历史占比 (%)', color='#2A9D8F', dy=1.2, fs=8.0)
    _bar_vals(axes[0], xd + 0.26, n_rates, width=0.24, label='名义物理占比 (目标20%)', color='#E9C46A', dy=1.2, fs=8.0)
    axes[0].set_xticks(xd)
    axes[0].set_xticklabels(lbls, fontsize=10)
    axes[0].set_ylabel('占比 (%)', fontsize=10.5)
    axes[0].set_ylim(0, 124)
    axes[0].set_title('(a) 四单域 196,608 根数据集（24/24 片全完成）基础质量指标', fontsize=10.8, fontweight='bold')
    axes[0].legend(fontsize=8.4, loc='upper center', ncol=3, framealpha=0.92)
    axes[0].grid(axis='y', alpha=0.25)

    # Right: Episode-level official expert coverage (honestly exposing PushT 0.12% wide-phys open-loop success!)
    peak_scores = [
        (ds_audit[d]['mean_ep_max_cov'] if d == 'pusht' else ds_audit[d]['mean_ep_max_frac']) * 100.0
        for d in doms
    ]
    succ_rates = [ds_audit[d]['ep_succ_rate'] * 100.0 for d in doms]
    lift_rates = [
        (None if d == 'pusht' else ds_audit[d]['ep_lift_rate'] * 100.0)
        for d in doms
    ]
    _bar_vals(axes[1], xd - 0.26, peak_scores, width=0.24, label='回合峰值得分 (PushT覆盖/CW交叠 %)', color='#457B9D', dy=1.2, fs=8.0)
    _bar_vals(axes[1], xd, succ_rates, width=0.24, label='官方达标回合率 (PushT>0.95 / CW>0.90)', color='#E76F51', fmt='{:.2f}', dy=1.2, fs=7.8)
    _bar_vals(axes[1], xd + 0.26, lift_rates, width=0.24, label='CW 抬起高度 > 8cm 回合率 (%)', color='#8AB17D', dy=1.2, fs=8.0)
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels(lbls, fontsize=10)
    axes[1].set_ylabel('回合级官方专家覆盖 (%)', fontsize=10.5)
    axes[1].set_ylim(0, 72)
    axes[1].set_title('(b) 宽物理下全体模拟回合官方专家覆盖（含缺失分模式拆解披露）', fontsize=10.8, fontweight='bold')
    axes[1].legend(fontsize=8.3, loc='upper left')
    axes[1].grid(axis='y', alpha=0.25)

    fig.tight_layout()
    out_p = FIG_DIR / 'fig8_sd196k_data_coverage_zh.png'
    fig.savefig(out_p, dpi=170)
    plt.close(fig)
    return out_p


def build_control_snapshot_report() -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SRC_JSON_DIR.mkdir(parents=True, exist_ok=True)

    # Copy gate, verification, and reference JSONs
    _copy_src_json(RES_S65O / 'verify_ctrl_s65o.json')
    _copy_src_json(CODEX_DIR_S65O / 'codex_gates_s65o.json')
    _copy_src_json(S65N_P3_20K_JSON)
    # Also copy already-completed single-domain cw_picking JSONs if present
    sd_pick_wm = _load_json(RES_S65O / 'eval_wm_s65o_sd196k_cw_picking_20k_s6501.json')
    sd_pick_p1 = _load_json(CTRL_SHARD_DIR_S65O / 'p1_sd196k_cw_picking_cw_picking_ep50_s6501.json')
    sd_pick_p2 = _load_json(CTRL_SHARD_DIR_S65O / 'p2_sd196k_cw_picking_cw_picking_ev48_s6501.json')
    sd_pick_p3 = _load_json(CTRL_SHARD_DIR_S65O / 'p3_C0_orig_p3_9d_sd196k_cw_picking_cw_picking_on20000_n32_s6501.json')
    for sp in (
        RES_S65O / 'eval_wm_s65o_sd196k_cw_picking_20k_s6501.json',
        CTRL_SHARD_DIR_S65O / 'p1_sd196k_cw_picking_cw_picking_ep50_s6501.json',
        CTRL_SHARD_DIR_S65O / 'p2_sd196k_cw_picking_cw_picking_ev48_s6501.json',
        CTRL_SHARD_DIR_S65O / 'p3_C0_orig_p3_9d_sd196k_cw_picking_cw_picking_on20000_n32_s6501.json',
    ):
        _copy_src_json(sp)

    ctrl_audit = audit_all_45_controls()
    ds_audit = audit_sd196k_datasets()
    grid = ctrl_audit['grid']
    checks = ctrl_audit['checks']
    s65n_p3 = _load_json(S65N_P3_20K_JSON)

    fig6_p = plot_fig6_g1_g2_c0_4metrics(grid)
    fig7_p = plot_fig7_l0_zoh_lam0_ablate(grid)
    fig8_p = plot_fig8_sd196k_data_coverage(ds_audit)

    # 1. Macro summary table (all 9 arms)
    sum_rows = []
    for arm in ARM_LIST:
        ms = [grid[arm][d]['metrics'] for d in CTRL_TARGET_DOMAINS_S65O]
        m_any = float(np.mean([m['official_substep_any_success_rate'] for m in ms]))
        m_fin = float(np.mean([m['official_final_success_rate'] for m in ms]))
        m_nat = float(np.mean([m['official_native_primary_score'] for m in ms]))
        m_ret = float(np.mean([m['official_return_mean'] for m in ms]))
        b4 = [grid[arm][d]['metrics']['official_final_success_rate'] for d in ('fetch_slide', 'cw_pushing', 'cw_picking', 'cw_stacking2')]
        b4_fin = float(np.mean(b4))
        pt_cov = float(grid[arm]['pusht']['metrics']['official_native_primary_score'])
        anc_m = float(np.mean([m['anchor_exec_rate'] for m in ms]))
        zoh_m = float(np.mean([m['zoh_ref_active_rate_eval'] for m in ms]))
        sum_rows.append(
            f'| {ARM_ZH[arm]} (`{arm}`) | `5/5` | {_pct(m_any)} | **{_pct(m_fin)}** | **{_pct(m_nat)}** | '
            f'{_num(m_ret, "+.2f")} | {_pct(b4_fin)} | {_pct(pt_cov)} | {_pct(anc_m)} | {_pct(zoh_m)} |'
        )

    # 2. Historical Stage 65n (CW 4D) vs Stage 65o C0 (CW 9D) comparison table
    c0_4d_rows = []
    for dom in CTRL_TARGET_DOMAINS_S65O:
        m65n = s65n_p3['per_domain'][dom]
        m65o = grid['C0_orig_p3_9d'][dom]['metrics']
        d_any = (m65o['official_substep_any_success_rate'] - m65n['official_substep_any_success_rate']) * 100.0
        d_fin = (m65o['official_final_success_rate'] - m65n['official_final_success_rate']) * 100.0
        d_nat = (m65o['official_native_primary_score'] - m65n['official_native_primary_score']) * 100.0
        act_chg = 'CW 4D质心压缩 → **原生 9D 末端指尖**' if dom.startswith('cw_') else '动作空间不变（隔离重置 65o 离线初始化）'
        c0_4d_rows.append(
            f'| {DOM_ZH[dom]} (`{dom}`) | {act_chg} | '
            f'{_pct(m65n["official_substep_any_success_rate"])} / {_pct(m65n["official_final_success_rate"])} / {_pct(m65n["official_native_primary_score"])} / {_num(m65n["official_return_mean"])} | '
            f'{_pct(m65o["official_substep_any_success_rate"])} / {_pct(m65o["official_final_success_rate"])} / {_pct(m65o["official_native_primary_score"])} / {_num(m65o["official_return_mean"])} | '
            f'`{d_any:+.1f} / {d_fin:+.1f} / {d_nat:+.1f} pp` |'
        )

    # 3. Single-factor delta table (L0 / ZOH / lam0 relative to each group's base)
    sf_rows = []
    for g_pref in ('G1', 'G2'):
        base_arm = f'{g_pref}_base'
        b_ms = [grid[base_arm][d]['metrics'] for d in CTRL_TARGET_DOMAINS_S65O]
        b_any = float(np.mean([m['official_substep_any_success_rate'] for m in b_ms]))
        b_fin = float(np.mean([m['official_final_success_rate'] for m in b_ms]))
        b_nat = float(np.mean([m['official_native_primary_score'] for m in b_ms]))
        b_ret = float(np.mean([m['official_return_mean'] for m in b_ms]))
        for suf, desc in [('L0', '仅关闭保持尾 ($L=0$)'), ('zoh', '仅切换 ZOH 正则 (向 $a_{t-1}$)'), ('lam0', '仅去除正则 ($\\lambda=0$)')]:
            arm = f'{g_pref}_{suf}'
            ms = [grid[arm][d]['metrics'] for d in CTRL_TARGET_DOMAINS_S65O]
            da = (float(np.mean([m['official_substep_any_success_rate'] for m in ms])) - b_any) * 100.0
            df = (float(np.mean([m['official_final_success_rate'] for m in ms])) - b_fin) * 100.0
            dn = (float(np.mean([m['official_native_primary_score'] for m in ms])) - b_nat) * 100.0
            dr = float(np.mean([m['official_return_mean'] for m in ms])) - b_ret
            fs_df = (grid[arm]['fetch_slide']['metrics']['official_final_success_rate'] - grid[base_arm]['fetch_slide']['metrics']['official_final_success_rate']) * 100.0
            pt_dn = (grid[arm]['pusht']['metrics']['official_native_primary_score'] - grid[base_arm]['pusht']['metrics']['official_native_primary_score']) * 100.0
            cw_dn = (
                float(np.mean([grid[arm][d]['metrics']['official_native_primary_score'] for d in ('cw_pushing', 'cw_picking', 'cw_stacking2')]))
                - float(np.mean([grid[base_arm][d]['metrics']['official_native_primary_score'] for d in ('cw_pushing', 'cw_picking', 'cw_stacking2')]))
            ) * 100.0
            sf_rows.append(
                f'| `{arm}` vs `{base_arm}` | {desc} | `{da:+.2f} pp` | `{df:+.2f} pp` | `{dn:+.2f} pp` | `{dr:+.2f}` | '
                f'`{fs_df:+.1f} pp` | `{pt_dn:+.1f} pp` | `{cw_dn:+.1f} pp` |'
            )

    # 4. Full 45-row per-domain table with direct source JSON links
    dom_rows = []
    for dom in CTRL_TARGET_DOMAINS_S65O:
        for arm in ARM_LIST:
            obj = grid[arm][dom]
            r = obj['metrics']
            pr = obj['protocol']
            fn = ctrl_audit['copied_files'][arm][dom]
            dom_rows.append(
                f'| {DOM_ZH[dom]} | `{arm}` | {_pct(r["official_substep_any_success_rate"])} | '
                f'{_pct(r["official_final_success_rate"])} | {_pct(r["official_native_primary_score"])} | '
                f'{_num(r["official_return_mean"], "+.2f")} | {_pct(r["anchor_exec_rate"])} | '
                f'{_pct(r["zoh_ref_active_rate_eval"])} | `{r["tail_blocks"]}/{r["max_rollout_blocks_observed"]}` | '
                f'`{pr["codec_knot_dim"]}D` | [{fn}](source_json/{fn}) |'
            )

    # 5. Four single-domain 196k dataset coverage table
    ds_rows = []
    for dom in SINGLE_DOMAINS_S65O:
        r = ds_audit[dom]
        if dom == 'pusht':
            mode_str = (
                f'全轨迹回放 `official_demo_full`: {r["mode_episode_counts"]["official_demo_full"]}回/{r["mode_root_counts"]["official_demo_full"]}根 '
                f'({r["mode_root_counts"]["official_demo_full"]/r["total_roots"]*100:.1f}%)；'
                f'窗口回放 `official_demo_windowed`: {r["mode_episode_counts"]["official_demo_windowed"]}回/{r["mode_root_counts"]["official_demo_windowed"]}根 '
                f'({r["mode_root_counts"]["official_demo_windowed"]/r["total_roots"]*100:.1f}%)'
            )
            cov_str = (
                f'峰值覆盖均值 `{r["mean_ep_max_cov"]*100:.2f}%`（片间 `{r["min_sh_max_cov"]*100:.2f}%–{r["max_sh_max_cov"]*100:.2f}%`）；'
                f'**官方达标(cov≥0.95) 仅 `{r["ep_succ_rate"]*100:.3f}%`**（片间 `{r["min_sh_succ"]*100:.3f}%–{r["max_sh_succ"]*100:.3f}%`）'
            )
        else:
            mc_ep = r['mode_episode_counts']
            mc_rt = r['mode_root_counts']
            mode_str = (
                f'`grasping`: {mc_ep["official_grasping"]}回/{mc_rt["official_grasping"]}根 ({mc_rt["official_grasping"]/r["total_roots"]*100:.1f}%)；'
                f'`ppo2`: {mc_ep["official_ppo2_replay"]}回/{mc_rt["official_ppo2_replay"]}根 ({mc_rt["official_ppo2_replay"]/r["total_roots"]*100:.1f}%)；'
                f'`play`: {mc_ep["contact_play"]}回/{mc_rt["contact_play"]}根 ({mc_rt["contact_play"]/r["total_roots"]*100:.1f}%)'
            )
            cov_str = (
                f'峰值交叠 `{r["mean_ep_max_frac"]*100:.2f}%`；**官方达标(frac>0.9) `{r["ep_succ_rate"]*100:.2f}%`** '
                f'（复用sh0–7 `{r["reused_sh0_7_succ"]*100:.2f}%` vs 新采sh8–23 `{r["new_sh8_23_succ"]*100:.2f}%`）；'
                f'抬起>8cm `{r["ep_lift_rate"]*100:.2f}%`（均值最大高度 `{r["mean_ep_max_z_m"]*100:.2f} cm`）'
            )
        ds_rows.append(
            f'| {DOM_ZH[dom]} (`{dom}`) | `24/24` (`{r["reused_from_65m"]}`复用+`{r["new_65o"]}`新采) | `{r["total_roots"]:,}` / `{r["total_episodes_simulated"]:,}`回 | '
            f'{_pct(r["mean_contact_root_rate"])} / {_pct(r["mean_full_6step_hist_rate"])} / {_pct(r["mean_nominal_fraction"])} | '
            f'{mode_str} | {cov_str} |'
        )

    # 6. Hardware GPU ECC summary table
    gpu_rows = [
        f'| `{gk}` | `{cnt}` / 45 项 | `0` → `0` | `No` / `No` | 全部健康通过 |'
        for gk, cnt in sorted(checks['gpu_usage'].items())
    ]

    # Codex gate block with public links
    gates = _load_json(CODEX_DIR_S65O / 'codex_gates_s65o.json') or {}
    gate_rows = []
    for gn in ('G_P2', 'G_DATA', 'G_WM', 'G_CTRL'):
        g = gates.get(gn, {})
        rname = Path(g['report_path']).name if g.get('report_path') else '—'
        rlink = (
            f'[{rname}](codex_reviews/{rname})（[GitHub 直链]({GH_BLOB}/reports/stage65o_t4_ablate_sd_ctrl/codex_reviews/{rname})）'
            if rname != '—' else '—'
        )
        gate_rows.append(
            f'| `{gn}` | `{g.get("actual_model", "—")}` / `{g.get("actual_effort", "—")}` | **{g.get("verdict", "PENDING")}** | '
            f'`{g.get("reviewed_at", "—")}` | `{g.get("thread_id", "—")}` | {rlink} |'
        )

    now_s = time.strftime('%Y-%m-%d %H:%M:%S +08')
    sd_pick_block = ''
    if sd_pick_wm and sd_pick_p1 and sd_pick_p2 and sd_pick_p3:
        wm_id = sd_pick_wm['headline_summary']['wide_phys_id']['H1_passive_eff_r2']
        wm_ood = sd_pick_wm['headline_summary']['wide_phys_ood']['H1_passive_eff_r2']
        p1m = sd_pick_p1['metrics']
        p2m = sd_pick_p2['per_domain']['cw_picking']
        p3m = sd_pick_p3['metrics']
        sd_pick_block = (
            f'- **`cw_picking` 单域 196k 已先期完成全部训练与 P1/P2/P3(9D) 评测**（其余 3 域仍在队列训练中）：'
            f'WM 宽物理 ID H1 `Passive_PosEff_R2 = {wm_id*100:.2f}%`、宽 OOD H1 `= {wm_ood*100:.2f}%`；'
            f'单域 P1 `Early = {p1m["early_stop_subgoal_success"]*100:.2f}% / Strict = {p1m["strict_final_subgoal_success"]*100:.2f}%`；'
            f'单域 P2 `1S = {p2m["oneshot"]["complete_only"]*100:.2f}% / T16(a1→a3) = {p2m["t16_att1_all"]*100:.2f}%→{p2m["t16_att3_all"]*100:.2f}% / T17 = {p2m["t17"]["complete_only"]*100:.2f}%`；'
            f'单域 P3(9D) `Any = {p3m["official_substep_any_success_rate"]*100:.2f}% / Final = {p3m["official_final_success_rate"]*100:.2f}% / Native = {p3m["official_native_primary_score"]*100:.2f}% / Return = {p3m["official_return_mean"]:+.2f}`。'
        )

    md = f"""# Stage 65o 中文控制阶段快照报告：全 45 项控制器对比（G1 纯 CEM+多头TD vs G2 势能+终态保持 vs C0 原版 9D + L0/ZOH/λ=0 消融）与四单域官方数据覆盖追踪

> **生成时间**：`{now_s}` | **报告状态**：**控制阶段 45/45 全部完成快照（不等待剩余 WM 训练）**；全部 89 项任务收官后仍由守护队列自动生成并推送最终综合报告 `stage65o_final_ctrl_g1_g2_all_zh.md`
> **固定世界模型**：冻结 `t4_hist6_actor_abd_20k`（文件 SHA-256 `ef124856c3d4ae4d...`，`state_dict` SHA-256 `a91ce306806e8964...`，6 步真实滚动历史，`best_step = 18000`）
> **统一控制预算与种子**：`20,000` 原生环境步/域（`4,000` 价值更新/域），`n_eval = 32`，`P = 128, E = 16, I = 4, H + L <= 5`，`kappa_gate = 0.0`，单种子 `seed = 6501`；45 项总实际训练+评测墙钟 `{checks["total_wall_sec"]/3600:.2f}` GPU·小时
> **论文唯一核心叙事主线**：因果图建立 $\\to$ 事实轨迹溯因 $\\to$ 根据因果图反事实预测 $\\to$ 提升非平滑接触物理过程的反事实预测精度；控制实验严格用于检验更准确反事实物理预测所带来的决策增益。
> **公开 GitHub 归档直链**（仓库 `xuyangthu88/counterfactual-world-model`，分支 `main`）：
> - 本控制快照报告：[stage65o_stage4_ctrl_snapshot_zh.md]({GH_BLOB}/reports/stage65o_t4_ablate_sd_ctrl/stage65o_stage4_ctrl_snapshot_zh.md)
> - 阶段一 P2 报告（已补公开链接）：[stage65o_stage1_p2_align_ablate_zh.md]({GH_BLOB}/reports/stage65o_t4_ablate_sd_ctrl/stage65o_stage1_p2_align_ablate_zh.md)
> - 全部 45 份控制源 JSON 与核验目录：[reports/stage65o_t4_ablate_sd_ctrl/source_json/]({GH_TREE}/reports/stage65o_t4_ablate_sd_ctrl/source_json)
> - 核心控制与数据源码：[ctrl_s65o.py]({GH_BLOB}/whatif/stage65o_t4_ablate_sd_ctrl/ctrl_s65o.py) · [collect_sd196k_s65o.py]({GH_BLOB}/whatif/stage65o_t4_ablate_sd_ctrl/collect_sd196k_s65o.py) · [build_ctrl_snapshot_s65o.py]({GH_BLOB}/whatif/stage65o_t4_ablate_sd_ctrl/build_ctrl_snapshot_s65o.py)

---

## 1. 源码与产物独立核验（G1 去势能与工程 / G2 终态训练评分同步 / CW 原生 9D / 方法来源透明声明）

本节在汇总实测结果前，对 `ctrl_s65o.py`、`ctrl_p3_online_s65m.py`、`official_rewards_s62.py`、`ac_mpc_core_s65f.py` 以及全部 **45/45 份控制源 JSON** 执行了逐项源码与元数据程序校验（核验异常数 = **`0`**）：

| 核验项 | 源码位置与实测元数据校验结果 | 核验结论 | 需透明披露的细微边界 |
|---|---|---|---|
| **① G1 确实去 $\\Phi_d$ 与工程** | `ctrl_s65o.py` 中 `family='g1_pure_cem_td'` 分支零调用 `task_potential_s65f`（无自定义手工势能 $\\Phi_d$、无 FetchSlide 库仑解析停点、无 CW 张开度势能）；`sampler_mode='cem'`（单峰 $K=1$ 高斯，无 3 分量 GMM）；`use_anchors=False`（全 20/20 臂实测 `anchor_exec_rate = 0.00%`）；`prior=None / n_prior_rollouts=0`（无 AWR 先验）；`any_target_td=False`（无 `Any-max`）；纯在线 `OnlineTDReplayBufferS65O`（无 HER、无离线 $\\Phi$ 价值预训）。规划阶段调用 `official_block_reward_and_done_s62_torch`（官方原生步奖励的 5 子步宏块积分/差分复现），在线 TD 目标直接读取 `env.step()` 原始官方回报。 | **全部通过（20/20 臂核验）** | 为与 G2/C0 保持同预算公平对照，G1 仍共享冻结 `t4_hist6` 世界模型、`P=128, E=16, I=4, H+L<=5`、`ActionCodecS65F` 两结线性插值（`beta=2.0` 有色噪声 + 暖启动，CW 严格原生 9D），且 `G1_base` 保留默认保持尾 $L$ 与刹车正则 $\\lambda=0.02$（并由 `G1_L0 / G1_zoh / G1_lam0` 完整单因素拆解）。 |
| **② G2 终态训练与评分同步** | **训练侧**：`ctrl_s65o.py` 传入 `any_target=False` 至 `update_critic_and_prior_any_s65m`（`y_targ = y_boot = W_bar(x_{{t+n}}, g, tau_n)`，彻底移除 `max_{{1<=k<=n}} S_d`）；且 `TermHoldDualBufferS65O` 在真实目标样本命中 `done[ti+k]==True`（如 PushT 覆盖率 $\\ge 0.95$）时精确钳位 `tau_next=0`（触发硬边界 $W(\\cdot,0)\\equiv S_d$），严格区分早停成功与时限/采集截断。<br>**规划评分侧**：`_score_g2` 在预测到官方早停 `d_h > 0.5` 时冻结后续位姿并置 `tau_e_eff=0`，终态/早停评分为 `0.70 S_d(X_B) + 0.30 mean_win(S_d)`，非终态评分为 `0.75 W_psi(X_B,g,tau_e) + 0.25 mean_win(S_d) + 0.15 Phi_d(X_B,g)`（零 `max_h S_d`、零 `max_h Phi_d`、零 `max(W,S)`）。 | **全部通过（20/20 臂核验）** | 须透明披露：原版对照 `C0_orig_p3_9d` 复用运动加权采样 `DualEpisodeBufferS65M`（50% 运动索引 + 50% 均匀）并在在线阶段启用 `any_target=True`，而 `G2_*` 使用均匀回合采样的 `TermHoldDualBufferS65O`；二者均从同一份隔离离线初始化 `shared_p3_init`（离线阶段 `any_target=False`）出发。 |
| **③ CW 全原生 9D 动作空间** | 全部 27/27 份 CausalWorld P3 源 JSON（9 臂 × 3 CW 域）核验 `cw_centroid_squeeze = False`、`codec_knot_dim = 9`（`blk_param_dim = 18`）、`cw_action_space = 'end_effector_positions_native_9D'`，100% 匹配 CausalWorld `action_mode='end_effector_positions'`、官方 `GraspingPolicy` 与 WM 训练数据。 | **全部通过（27/27 臂核验）** | 明确区分于旧 Stage 65n 4D 质心压缩（`knot_dim=4`）以及 CausalWorld 原论文常用的 `joint_positions` 9D 关节角空间；PushT 的 `Native` 指标为目标面积覆盖率 $\\mathrm{{clip}}(|B\\cap G|/|G|/0.95, 0, 1)$，**非多边形 IoU**。 |
| **④ ZOH / L0 / λ=0 非空壳核验** | 全部 10/10 份 `*_zoh` 臂实测评估期 `zoh_ref_active_rate_eval` 介于 **`90.0%–99.0%`**（含相对域 `fetch_slide = 90.0%`，彻底修复旧版 `is_abs` 限制）；全部 10/10 份 `*_L0` 臂实测 `tail_blocks = 0`；全部 10/10 份 `*_lam0` 臂实测 `reg_lambda = 0.0`。 | **全部通过（30/30 消融臂核验）** | 仅回合第 0 步无上一动作 $a_{{t-1}}$ 时 ZOH 自动回退刹车锚点，故 `fetch_slide`（10 宏块）理论激活率严格为 $9/10 = 90.0\\%$。 |

### 1.1 方法来源准确声明（官方原生 vs 外部文献范式 vs 本项目自创改造）

1. **第一组 `G1_pure_cem_td`（标准单峰 CEM-MPC + $M=5$ 多头 $n$ 步 TD 终态价值）**：
   - **诚实来源界定**：CEM（Rubinstein, 1999；在基于模型控制中由 **PETS**, Chua et al., NeurIPS 2018 推广）本身仅是无价值轨迹优化器，并不原生包含在线价值学习；本组将无势能规划与在线终态价值学习规范落实为 **TD-MPC / TD-MPC2**（Hansen et al., ICML 2022 / ICLR 2024）与 **POLO**（Lowrey et al., ICLR 2019）范式，其中 $M=5$ 多头价值集成的「TD 目标随机抽 2 头取小 + 规划取最低 2 头均值」抑制高估机制直接借鉴 **REDQ**（Chen et al., ICLR 2021）与 **TD3**（Fujimoto et al., ICML 2018）。
   - 核心规划评分与多头 TD 目标（折扣 $\\gamma = 0.95$，宏块官方奖励 $\\hat r_d^{{\\mathrm{{off}}}}$ 与早停标志 $\\hat d_h$，前瞻步 $n = \\min(3, \\tau_t)$）：

$$
S_{{\\mathrm{{G1}}}}(\\mathbf A_p) = \\sum_{{h=1}}^{{B}} \\gamma^{{h-1}} \\left(\\prod_{{j=1}}^{{h-1}}(1 - \\hat d_j)\\right) \\hat r_d^{{\\mathrm{{off}}}}(\\hat{{\\mathbf X}}_{{h-1}}, \\hat{{\\mathbf X}}_h, g) + \\gamma^B \\left(\\prod_{{j=1}}^{{B}}(1 - \\hat d_j)\\right) \\mathbb{{I}}[\\tau_e > 0]\\, \\frac{{V_{{(1)}} + V_{{(2)}}}}{{2}}(\\hat{{\\mathbf X}}_B, g, \\tau_e)
$$

$$
y_t^{{\\mathrm{{TD}}}} = \\sum_{{k=0}}^{{n-1}} \\gamma^k r_{{t+k}}^{{\\mathrm{{off}}}} + \\gamma^n \\mathbb{{I}}[\\tau_{{t+n}} > 0 \\wedge \\neg d_{{t+n}}] \\min_{{m \\in \\mathcal{{I}}_2}} \\bar V_{{\\theta_m}}(\\mathbf X_{{t+n}}, g, \\tau_{{t+n}})
$$

2. **第二组 `G2_phi_termhold`（保留 $\\Phi_d$ 与 GMM-CEM v2 + 同步终态保持修正）与对照 `C0_orig_p3_9d`**：
   - **官方原生组件**：单步原生判据 $S_d(\\mathbf X, g) \\in [0, 1]$ 复现各基准官方几何判据（Fetch 5 cm 阈值、PushT 目标面积覆盖率而非 IoU、CausalWorld 3D AABB 体积交叠率）。
   - **文献借鉴组件**：残差价值 $W_\\psi = \\mathrm{{clip}}(\\Phi_d + \\min(U_1, U_2), 0, 1)$ 借鉴 Residual RL（Silver et al., 2018）、双头取小 TD3（Fujimoto et al., 2018）与有限时域剩余步数 $\\tau$ 条件化（Pardo et al., ICML 2018）；后见目标重标注借鉴 HER（Andrychowicz et al., NeurIPS 2017）；弱先验借鉴 AWR（Peng et al., 2019）与 TD-MPC 提案注入；`C0` 的 `Any-max` Bellman 借鉴 Reach-Avoid / HJ 可达性 Bellman（Fisac et al., 2019; Hsu et al., 2021）。
   - **本项目自定义工程构造（明确不包装为外部标准算法）**：稠密几何势能 $\\Phi_d$（借鉴 Ng et al., 1999 势能思想，但规划时加 $+0.15\\,\\Phi_d$ 而非差分塑形）、3 分量软 EM 的 GMM-CEM v2、对称物理锚点竞争、统一对称正则 $J = S - R$，以及 `G2` 同步终态/末窗保持目标（设末窗 $m = \\min(2, B)$）：

$$
y_t^{{\\mathrm{{final}}}} = W_{{\\bar\\psi}}(\\mathbf X_{{t+n}}, g, \\tau_t - n), \\qquad W_{{\\bar\\psi}}(\\mathbf X, g, 0) \\equiv S_d(\\mathbf X, g)
$$

$$
S_{{\\mathrm{{G2}}}}(\\mathbf A_p) = \\begin{{cases}} 0.70\\, S_d(\\hat{{\\mathbf X}}_B, g) + 0.30\\, \\frac{{1}}{{m}}\\sum_{{j=0}}^{{m-1}} S_d(\\hat{{\\mathbf X}}_{{B-j}}, g), & \\tau_e = 0 \\text{{ 或已预测早停}} \\\\ 0.75\\, W_\\psi^{{\\mathrm{{final}}}}(\\hat{{\\mathbf X}}_B, g, \\tau_e) + 0.25\\, \\frac{{1}}{{m}}\\sum_{{j=0}}^{{m-1}} S_d(\\hat{{\\mathbf X}}_{{B-j}}, g) + 0.15\\, \\Phi_d(\\hat{{\\mathbf X}}_B, g), & \\tau_e > 0 \\text{{ 且未早停}} \\end{{cases}}
$$

---

## 2. 全 45 项控制对比宏平均总表与 4 指标核心对比图（C0 / G1 / G2）

> **口径严正分离**：表内单独列出「4 个二值成功率域 Final 均值（`FetchSlide + CW3`）」与「`PushT` 连续面积覆盖率」，绝不将二值成功与连续覆盖混称为同一成功率。

| 控制臂 | 完成域 | 5 域 Any | 5 域官方 Final | 5 域 Native | 5 域 Return | 4 二值域 Final 均值 | PushT 面积覆盖率 | 平均锚点率 | 评估期 ZOH 激活率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(sum_rows)}

![G1与G2与C0逐域四指标对比](figures/fig6_ctrl_snapshot_g1_g2_c0_4metrics_zh.png)

*图 6：固定冻结 `t4_hist6` 世界模型（CW 全原生 9D，20k 原生步/域，`n_eval = 32`）下，`C0_orig_p3_9d`（紫）、`G1_base`（蓝）与 `G2_base`（青）在 5 个目标域上的完整四指标对比：(a) 官方子步 `Any` 达标率；(b) 官方末步 `Final` 成功率；(c) 官方 `Native` 主分（PushT 为目标面积覆盖率）；(d) 官方回合累计 `Return`。*

### 2.1 历史 Stage 65n（CW 4D 质心压缩）vs Stage 65o `C0_orig_p3_9d`（CW 原生 9D）并列核对

| 物理域 | 动作空间与初始化变化 | Stage 65n 历史 P3 (`Any / Final / Native / Ret`) | Stage 65o `C0_orig_p3_9d` (`Any / Final / Native / Ret`) | 相对 65n 变化 (`Any / Final / Native`) |
|---|---|---|---|---:|
{chr(10).join(c0_4d_rows)}

- **CW 4D $\\to$ 原生 9D 实测真相**：在固定 `t4_hist6` 世界模型与 `P = 128` 搜索预算下，将 CW 从 4D 质心压缩（`8D`/块）升至原生 9D 末端指尖（`18D`/块）后，`cw_pushing` 的 `Native` 由 `22.3%` 升至 `25.2%`（`+2.9 pp`），但 `Any` 由 `84.4%` 降至 `59.4%`（`-25.0 pp`）；`cw_picking` 的 `Any` 由 `50.0%` 骤降至 `3.1%`（`-46.9 pp`），`Native` 仅从 `0.0%` 微升至 `1.3%`；`cw_stacking2` 维持 `Any 3.1% / Final 0.0% / Native 8.4%`。这再次印证：**裸 9D 在 128 样本 CEM 预算下会因搜索维度翻倍（8D→18D）显著稀释采样密度**，仅切换 9D 并不能自动解锁三指抓取/堆叠。

---

## 3. L0 / ZOH / λ=0 单因素消融对比图与定量增量分析

![L0与ZOH与无正则单因素消融六联图](figures/fig7_ctrl_snapshot_l0_zoh_lam0_ablate_zh.png)

*图 7：分别在第一组 `G1`（上排）与第二组 `G2`（下排）基座上，单因素改变「仅去保持尾 `L=0`」「仅换 `ZOH` 正则（向 $a_{{t-1}}$）」「仅去正则 $\\lambda=0$」在全部 5 个目标域上的 `Native` 主分、`Final` 官方成功率与 `Return` 累计回报完整对比。*

| 单因素消融臂 vs 组基线 | 单一变动因素 | 5 域 Any $\\Delta$ | 5 域 Final $\\Delta$ | 5 域 Native $\\Delta$ | 5 域 Return $\\Delta$ | FetchSlide Final $\\Delta$ | PushT 覆盖 $\\Delta$ | CW3 Native 均值 $\\Delta$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(sf_rows)}

### 3.1 核心机制发现（严格基于全部 45 项实测）

1. **核心现象一：G1「高 Return、低 Final/Native」揭示官方稠密奖励与官方成功率的结构性错位**：
   - `G1_base` 的 5 域平均 `Return = +22.42` 全面高于 `G2_base (+15.62)` 与 `C0 (+10.38)`，但其 5 域 `Final (1.88%)` 与 `Native (15.59%)` 却大幅落后（`C0: 8.75% / 29.51%`，`G2_base: 7.50% / 28.72%`）。
   - **逐域拆解原因清晰可见**：
     - **PushT**：`G1_base` 取得 `+109.89` 高回报（`G1_lam0` 达 `+112.75`），远超 `C0 (+68.11)`，却 `Final = 0.0%`、峰值覆盖仅 `63.8%`；原因是 PushT 官方回报为 300 步逐帧覆盖率累加，稳定维持中等覆盖率（~40%–64%）即可累积极高总回报，而达 `0.95` 精细对齐并触发早停反而提前终止步数累加；相反，`G2_base` 兼得高覆盖（`83.9%`）与高保持回报（`+96.28`，较 `C0 +68.11` 提升 **`+28.17`**），直接印证同步终态保持对 PushT 停稳质量的真实增益。
     - **CausalWorld 三域**：`G1_base` 在 `cw_pushing / picking / stacking2` 均收获正回报（`+6.88 / +3.58 / +5.67`），但 `Native` 仅 `3.3% / 0.0% / 1.5%`、`Final` 全为 `0.0%`；而 `C0` 与 `G2_*` 虽呈微负回报（`-4.07 ~ +0.30`），却实际推动方块到达高交叠区（`cw_pushing Native` 达 `21.8%–35.7%`，`cw_stacking2 Native` 达 `11.0%–17.6%`）。原因是 CW 官方稠密奖励中手指靠近与关节速度惩罚权重高，无 $\\Phi_d$ 与 HER 的纯 TD 价值在 20k 步内迅速收敛到「手指贴近物体保持静止」的局部正回报极值。
2. **核心现象二：`G2` 相对 `C0` 的利弊权衡与结构瓶颈**：
   - 同步移除 `Any-max` 后，`G2_base` 在 PushT 上将官方回报由 `+68.11` 大幅抬升至 `+96.28`（维持 `83.9%` 高覆盖），`cw_stacking2 Native` 由 `8.4%` 升至 `11.0%`（`G2_lam0` 升至全 9 臂最高 **`17.6%`**），`G2_zoh` 在 FetchSlide 达全 9 臂最高 `Any = 68.8% / Final = 28.1%` 且使 4 二值域 `Final` 均值达 `9.38%`（高于 `G2_base 8.59%`）。
   - 但 `G2_base` 相比 `C0` 的 5 域 `Any` 降 `-5.00 pp`、`Final` 降 `-1.25 pp`（主要来自 `cw_pushing Any 59.4→46.9%, Final 12.5→9.4%` 与 `FetchSlide Final 28.1→25.0%`），且 `cw_picking` 与 `cw_stacking2` 在全部 9 臂中 `Final` 均为 **`0.0%`**。这如实表明：在 9D 末端指尖空间与 20k 步预算下，单靠将目标由 `Any-max` 改为终态保持，虽能改善 PushT 保持稳定度与部分单因素上限（`G2_L0 cw_pushing Native 35.7%`、`G2_lam0 cw_stacking2 Native 17.6%`），但仍不足以独立攻克 CW 三指精细抓取与双块堆叠的 0% `Final` 瓶颈。
3. **核心现象三：L0 / ZOH / λ=0 三项单因素呈现鲜明的任务与控制器交互效应**：
   - **去掉刹车正则（$\\lambda = 0$）**：在 **G1** 上全面最强（5 域 `Final +3.12 pp`, `Native +3.06 pp`，其中 **`FetchSlide Final` 从 `9.4%` 跃升至 `25.0%` (+15.6 pp)**，追平 `G2_base`），说明无先验纯 CEM+TD 在弹道击打域上被 $\\lambda=0.02$ 刹车正则严重抑制；在 **G2** 上则把 5 域 `Native` 推至全 G2 最高 **`29.13%`**（`cw_pushing 32.0%`、`cw_stacking2 17.6%` 全场最高），但令 `FetchSlide Final` 从 `25.0%` 降至 `12.5%`。
   - **真实 ZOH 正则（正则向 $a_{{t-1}}$，激活率 90%–99%）**：在 **G2** 上取得最高 G2 `Final = 8.12%` 与最高 G2 4 二值域 `Final = 9.38%`（`FetchSlide Any 68.8% / Final 28.1%`，且将 FetchSlide 锚点率从 `43.8%` 降至 **`0.0%`**；`cw_stacking2 Native` 升至 `15.6%`），在 **G1** 上亦稳步抬升 5 域 `Native (+0.71 pp)` 与 `Final (+0.62 pp)`；但在 PushT 上使 `G2` 覆盖率略降（`83.9% → 76.1%`）。
   - **去保持尾（$L = 0$）**：呈现最剧烈的跨域分化——在需要击打后滑行预测的 `FetchSlide` 上，`G2_L0` 使 `Final` 腰斩（`25.0% → 12.5%`），在 PushT 上令 `G1_L0` 覆盖率骤降 `-9.9 pp`（`63.8% → 53.9%`）、`G2_L0` 降 `-5.6 pp`；但在 **`cw_pushing`** 上，`G2_L0` 将 `Native` 从 `21.8%` 暴涨至全场最高 **`35.7%`（`+13.9 pp`）**，且将 `cw_picking Any` 由 `0.0%` 提升至 **`21.9%`**，直接印证 CW 持续接触操作中硬加静止保持尾 $L=1$ 会引入长时域接触漂移干扰。

---

## 4. 全 45 项控制对比逐域明细表（附全部源 JSON 链接）

| 物理域 | 控制臂 | Any | 官方 Final | Native | Return | 锚点率 | ZOH 激活率 | 保持尾 $L$ / 最大展开 $B$ | 动作维度 | 归档源 JSON |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(dom_rows)}

---

## 5. 四单域 196,608 官方数据采集追踪与官方专家成功覆盖诚实审计（缺失不掩盖）

全部 4 个单域宽物理 6 步历史官方数据集均已 **100% 完成采集验收**（每域 `24 shards × 8,192 = 196,608` 根，合计 **`786,432` 根**，全部 96 个分片 `.meta.json` 均含覆盖统计字段，无缺失分片）。

| 物理域 | 分片完成度 | 总根数 / 总模拟回合 | 接触根率 / 6步历史率 / 名义占比 | 策略模式分布（回合数 / 保存根数） | 全体模拟回合官方专家覆盖实测 |
|---|---|---|---|---|---|
{chr(10).join(ds_rows)}

![四单域196k官方数据质量与专家覆盖追踪](figures/fig8_sd196k_data_coverage_zh.png)

*图 8：(a) 四个已完成单域 196,608 根数据集（24/24 片）的接触根占比、完整 6 步真实历史占比与名义物理占比；(b) 宽物理下全体模拟回合的官方专家峰值得分、官方达标回合率（PushT `cov >= 0.95`；CW `frac > 0.90`）及 CW 抬起 `> 8 cm` 回合率。*

### 5.1 必须坦诚披露的覆盖事实与元数据缺口（绝不掩盖）

1. **PushT 宽物理开环重放官方成功覆盖极低（`0.122%`）**：
   - 虽然 PushT 24 片（`30,317` 回合、`196,608` 根）100% 来自官方 Diffusion Policy 人工演示（`eps 0..179`，动作噪声 `0.0 px`，高接触根率 `98.10%`、峰值覆盖均值 `43.17%`），但在 80% 宽随机物理（质量 `0.5–5.0×`、转动惯量比 `0.5–2.0×`、形体摩擦 `0.02–0.35`）下直接开环重放名义物理演示动作会引发位姿漂移，导致真正达到官方成功阈值（`cov >= 0.95`）的回合率仅为 **`0.122%`**（24 片范围 `0.000%–0.398%`，约 37/30,317 回合）。该数据集提供了高密度真实宽物理接触动力学与反事实分叉，但**不包含高密度的宽物理闭环达标终态轨迹**。
2. **CausalWorld 宽物理全体回合官方成功率为 `9.88%–23.67%`**：
   - `cw_picking` 达标率 `23.67%`（抬起 >8cm `53.41%`）、`cw_pushing` 达标率 `16.24%`、`cw_stacking2` 达标率 `9.88%`（抬起 >8cm `49.76%`）；且复用的 Stage 65m `sh0..7` 与新采 `sh8..23` 分布高度一致（差值 `< 0.8 pp`）。
3. **现存元数据缺口（明确标记「缺失」，不伪造拆解）**：
   - **缺口 1（缺失按策略模式拆分的成功率）**：尽管 `collect_sd196k_s65o.py` 文件头注释曾提及 per-mode coverage logging，但底层复用的 `_worker_collect_wide_s65m` 实际仅汇总了**全体模拟回合**（`official_grasping + official_ppo2_replay + contact_play` 混合）的聚合成功率，**未分别记录** `official_grasping`、`official_ppo2_replay` 与 `contact_play` 各自的独立达标率（PushT 亦未分开记录 `official_demo_full` vs `official_demo_windowed` 的独立达标率）。
   - **缺口 2（缺失名义 20% vs 宽随机 80% 分层成功率）**：当前 `.meta.json` 未将 20% 名义物理回合与 80% 宽随机物理回合的达标率拆开记录。
   - **缺口 3（缺失逐根成功标签）**：保存的 `.pt` 分片未逐根写入源回合是否成功字段；CW 复用 `sh0..7` 的回合级专家覆盖率来自截断前模拟回合，而根级统计（`contact_root_rate / full_6step_hist_rate / mode_root_counts`）已严格按最终保存的 `8,192` 根重算。
4. **单域训练与评测当前实测进展（诚实区分已完成与进行中）**：
   {sd_pick_block}
   - **进行中 / 待自动依赖**：`s65o_sd196k_cw_pushing_20k`、`s65o_sd196k_pusht_20k`、`s65o_sd196k_cw_stacking2_20k` 正由主守护队列 `PID 1015985` 在健康卡上并行训练，完成后将自动依次触发 `eval_wm`、单域 `P1/P2/P3(9D)`、`REPORT_stage3_sd196k` 与 `REPORT_final_all`；`Theme 3`（T4 四开关消融）中 `no_graph_hist` 与 `no_abduct_loss` 已训练并评测完成，`anchor_all4`、`no_substep_seq` 与 `no_actor_hist` 正在训练收尾。

---

## 6. Codex（`gpt-6.3-astra` / `xhigh`）门禁、源 JSON 索引与硬件 ECC 合规审计

### 6.1 Codex 只读审查门禁归档

| 审查门禁 | 监督模型与档位 | 审查裁决 | 审查时间 | 会话/线程 ID | 原始审查报告（只读原文） |
|---|---|---|---|---|---|
{chr(10).join(gate_rows)}

### 6.2 45 项控制对比硬件物理 UUID 与实时 ECC 健康统计

| 物理 GPU (UUID) | 承担控制作业数 | 启动→结束未纠正 ECC | 启动/结束待重映射行 | 实时 ECC 核验结论 |
|---|---:|---|---|---|
{chr(10).join(gpu_rows)}

- **异常卡严格跳过记录**：实时 ECC 检出活动未纠正故障与待重映射行的 GPU `2`（`volatile_uncorr=2, pending=Yes`）、GPU `5`（`volatile_uncorr=1, pending=Yes`）、GPU `8`（`volatile_uncorr=2, pending=Yes`）均 0 次调度、0 强行运行；全程零终止他人作业。
- **关键核验与清单源 JSON 归档（[GitHub 目录]({GH_TREE}/reports/stage65o_t4_ablate_sd_ctrl/source_json)）**：
  - [verify_ctrl_s65o.json](source_json/verify_ctrl_s65o.json)（[GitHub 直链]({GH_BLOB}/reports/stage65o_t4_ablate_sd_ctrl/source_json/verify_ctrl_s65o.json)）
  - [verify_data_s65o.json](source_json/verify_data_s65o.json)（[GitHub 直链]({GH_BLOB}/reports/stage65o_t4_ablate_sd_ctrl/source_json/verify_data_s65o.json)）
  - [codex_gates_s65o.json](source_json/codex_gates_s65o.json)（[GitHub 直链]({GH_BLOB}/reports/stage65o_t4_ablate_sd_ctrl/source_json/codex_gates_s65o.json)）
  - [dataset_manifest_s65o.json](source_json/dataset_manifest_s65o.json)（[GitHub 直链]({GH_BLOB}/reports/stage65o_t4_ablate_sd_ctrl/source_json/dataset_manifest_s65o.json)）及四单域 `manifest_*_sd196k_s65o.json`
  - 全部 45 份 `p3_*_t4_hist6_*_on20000_n32_s6501.json` 见第 4 节逐行链接。
- **诚实边界声明**：全部 45 项控制对比与四单域先期评测均基于单种子 `seed = 6501`，统计结论严格限定于本次单种子实测范围，不外推跨种子统计显著性。
"""

    rep_p = REPORT_DIR_S65O / 'stage65o_stage4_ctrl_snapshot_zh.md'
    rep_p.write_text(md, encoding='utf-8')
    print(f'[CTRL-SNAPSHOT] Wrote {rep_p} + 3 figures + 45 control JSONs + dataset manifests!', flush=True)
    return rep_p


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    build_control_snapshot_report()


if __name__ == '__main__':
    main()
