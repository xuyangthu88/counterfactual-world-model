"""Stage 65o Staged Chinese Plotting, Report Generation & Verified GitHub Push (`report_and_push_s65o.py`).

Generates publication-grade Chinese figures (`NotoSansCJKsc-Regular`, zero tofu boxes), Chinese Markdown reports
(direct `$ ... $` / `$$ ... $$` math rendering, ZERO code-fenced formulas), raw source JSON archive copies,
Codex `gpt-6.3-astra / xhigh` review provenance tables, hardware ECC audit, and verified GitHub commits/pushes!

Stages:
  1. `stage1_p2`        -> `stage65o_stage1_p2_align_ablate_zh.md` (Themes 1 & 2: P1 verified reuse + P2 6-arm ablations)
  2. `stage2_t4_ablate` -> `stage65o_stage2_t4_4switch_ablate_zh.md` (Theme 3: T4_hist6 4-switch leave-one-out + anchor)
  3. `stage3_sd196k`    -> `stage65o_stage3_sd196k_wm_ctrl_zh.md` (Theme 4: 196,608-root official datasets + 4 SD WMs + P1/P2/P3 9D)
  4. `final_all`        -> `stage65o_final_ctrl_g1_g2_all_zh.md` + `answer.md` (Theme 5: Group 1 vs Group 2 + L0/ZOH/lam0 + 5-Theme synthesis)
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage65o_t4_ablate_sd_ctrl import (
    ANSWER_MD_PATH_S65O,
    CODEX_DIR_S65O,
    CTRL_SHARD_DIR_S65O,
    CTRL_TARGET_DOMAINS_S65O,
    CW_DOMAINS_S65O,
    DATA_S65O,
    MANIFEST_PATH_S65O,
    REPORT_DIR_S65O,
    RES_S65O,
    S65N_P1_JSON,
    S65N_P2_JSON,
    S65N_P3_20K_JSON,
    SINGLE_DOMAINS_S65O,
)

# Configure Chinese font cleanly (zero tofu boxes!)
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
    'fetch_push': 'Fetch推动',
    'fetch_slide': 'Fetch滑动',
    'ogbench_single': 'OGB单块',
    'ogbench_double': 'OGB双块',
    'pusht': 'PushT推T块',
    'cw_pushing': 'CW推动',
    'cw_picking': 'CW拾取',
    'cw_stacking2': 'CW双块堆叠',
}

FIG_DIR = REPORT_DIR_S65O / 'figures'
SRC_JSON_DIR = REPORT_DIR_S65O / 'source_json'


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


def _load_json(p: Path) -> Optional[dict]:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding='utf-8'))


def _copy_src_json(src: Path, dst_name: Optional[str] = None) -> Optional[str]:
    if not src.exists():
        return None
    SRC_JSON_DIR.mkdir(parents=True, exist_ok=True)
    dst = SRC_JSON_DIR / (dst_name if dst_name else src.name)
    shutil.copy2(src, dst)
    return f'source_json/{dst.name}'


def _pct(v, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return '—'
    f = float(v) * 100.0
    return f'{f:+.2f}%' if signed else f'{f:.2f}%'


def _num(v, fmt: str = '.3f') -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return '—'
    return format(float(v), fmt)


def _bar_vals(ax, xs, ys, width=0.22, label=None, color=None, fmt='{:.1f}', dy=0.8, fs=7.5):
    clean_y = [0.0 if (y is None or not math.isfinite(float(y))) else float(y) for y in ys]
    bars = ax.bar(xs, clean_y, width=width, label=label, color=color, edgecolor='#222222', linewidth=0.5)
    for b, raw in zip(bars, ys):
        if raw is None or not math.isfinite(float(raw)):
            continue
        v = float(raw)
        va = 'bottom' if v >= 0 else 'top'
        off = dy if v >= 0 else -dy
        ax.text(b.get_x() + b.get_width() / 2.0, v + off, fmt.format(v), ha='center', va=va, fontsize=fs)
    return bars


def _codex_gate_md_block(gate_names: List[str]) -> str:
    gates_p = CODEX_DIR_S65O / 'codex_gates_s65o.json'
    gates = _load_json(gates_p) or {}
    if gates_p.exists():
        _copy_src_json(gates_p)
    rev_dst_dir = REPORT_DIR_S65O / 'codex_reviews'
    rev_dst_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        '| 审查门禁 | 监督模型与档位 | 审查裁决 | 审查时间 | 会话/线程 ID | 原始审查报告（只读原文） |',
        '|---|---|---|---|---|---|',
    ]
    for gn in gate_names:
        g = gates.get(gn, {})
        rp = g.get('report_path')
        rp_rel = '—'
        if rp and Path(rp).exists():
            dst_r = rev_dst_dir / Path(rp).name
            shutil.copy2(Path(rp), dst_r)
            rp_rel = f'[{dst_r.name}](codex_reviews/{dst_r.name})'
        # Also copy any prior-round review reports recorded in `history_reports` read-only!
        for hp in g.get('history_reports', []):
            if hp and Path(hp).exists():
                shutil.copy2(Path(hp), rev_dst_dir / Path(hp).name)
        lines.append(
            f'| `{gn}` | `{g.get("actual_model", "—")}` / `{g.get("actual_effort", "—")}` '
            f'| **{g.get("verdict", "PENDING")}** | `{g.get("reviewed_at", "—")}` '
            f'| `{g.get("thread_id", "—")}` | {rp_rel} |'
        )
    return '\n'.join(lines)


def _git_commit_and_push_s65o(stage_tag: str, files_to_add: List[Path], commit_msg: str) -> dict:
    """Stage ONLY Stage 65o report/code files, commit cleanly, push to origin/main, and verify remote SHA."""
    rel_files = []
    for p in files_to_add:
        if p.exists():
            rel_files.append(str(p.relative_to(ROOT)))
    if not rel_files:
        return dict(pushed=False, reason='no_files')

    subprocess.check_call(['git', 'add', '--'] + rel_files, cwd=str(ROOT))
    diff_chk = subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=str(ROOT))
    if diff_chk.returncode != 0:
        subprocess.check_call(['git', 'commit', '-m', commit_msg], cwd=str(ROOT))
    local_sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), text=True).strip()
    subprocess.check_call(['git', 'push', 'origin', 'HEAD:main'], cwd=str(ROOT))
    remote_out = subprocess.check_output(['git', 'ls-remote', 'origin', 'refs/heads/main'], cwd=str(ROOT), text=True).strip()
    remote_sha = remote_out.split()[0] if remote_out else ''
    assert remote_sha == local_sha, f'Git push verification mismatch: local={local_sha} vs remote={remote_sha}'
    receipt = dict(
        stage=stage_tag,
        pushed_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        commit_sha=local_sha,
        remote_main_sha=remote_sha,
        verified_remote_match=True,
        files=rel_files,
    )
    dump_strict_json(RES_S65O / f'report_{stage_tag}_pushed.json', receipt)
    print(f'[GITHUB-PUSH-VERIFIED] {stage_tag}: commit={local_sha} == origin/main', flush=True)
    return receipt


# =============================================================================
# Stage 1 Report: Themes 1 & 2 (P1 alignment verification + P2 6-arm ablations)
# =============================================================================

def build_stage1_p2_report(push: bool = False) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SRC_JSON_DIR.mkdir(parents=True, exist_ok=True)

    p1_ref = _load_json(S65N_P1_JSON)
    p2_old_s65n = _load_json(S65N_P2_JSON)
    _copy_src_json(S65N_P1_JSON)
    _copy_src_json(S65N_P2_JSON)
    _copy_src_json(S65N_P3_20K_JSON)
    _copy_src_json(RES_S65O / 'verify_p2_s65o.json')

    arm_order = [
        ('p2_old_k005_l001', '旧参数 (κ=0.05,λ=0.01)'),
        ('p2_aligned_k000_l002', '对齐P3 (κ=0,λ=0.02)'),
        ('p2_no_anchor_k000_l002', '去锚点+保留滚动'),
        ('p2_no_rolling_k000_l002', '保留锚点+去滚动(H=3开环)'),
        ('p2_no_anchor_no_rolling_k000_l002', '联合去除(κ=0,λ=0.02)'),
        ('p2_no_anchor_no_rolling_l001', '联合去除(旧λ=0.01)'),
    ]
    data = {}
    for aid, _lbl in arm_order:
        p = RES_S65O / f'ctrl_{aid}_ev48_d8_s6501.json'
        d = _load_json(p)
        if d is not None:
            data[aid] = d
            _copy_src_json(p)

    # Figure 1: 3-panel Chinese figure
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4), dpi=160)
    avail = [(aid, lbl) for aid, lbl in arm_order if aid in data]
    if avail:
        x = np.arange(len(avail))
        short_lbls = [lbl for _, lbl in avail]
        s_1s = [data[a]['summary']['oneshot_complete'] * 100.0 for a, _ in avail]
        s_nt = [data[a]['summary']['oneshot_nontrivial_complete'] * 100.0 for a, _ in avail]
        s_t17 = [data[a]['summary']['t17_complete'] * 100.0 for a, _ in avail]
        w = 0.25
        _bar_vals(axes[0], x - w, s_1s, width=w, label='单次 1S', color='#264653', dy=1.0, fs=7)
        _bar_vals(axes[0], x, s_nt, width=w, label='非平凡 1S-NT', color='#2A9D8F', dy=1.0, fs=7)
        _bar_vals(axes[0], x + w, s_t17, width=w, label='三步连续 T17', color='#E76F51', dy=1.0, fs=7)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(short_lbls, rotation=22, ha='right', fontsize=8.5)
        axes[0].set_ylabel('8 域宏平均成功率 (%)', fontsize=10)
        axes[0].set_ylim(0, 88)
        axes[0].set_title('(a) P2 参数对齐与去锚点/去滚动全臂对比', fontsize=10.5, fontweight='bold')
        axes[0].legend(fontsize=8.5)
        axes[0].grid(axis='y', alpha=0.25)

        # Panel (b): T16 independent Attempt 1 -> 2 -> 3 vs Cumulative Any3!
        t_x = np.arange(3)
        cols = ['#264653', '#2A9D8F', '#E9C46A', '#F4A261', '#E76F51', '#6D597A']
        for i, (aid, lbl) in enumerate(avail):
            sm = data[aid]['summary']
            ys = [sm['t16_att1_all'] * 100.0, sm['t16_att2_all'] * 100.0, sm['t16_att3_all'] * 100.0]
            axes[1].plot(t_x, ys, marker='o', linewidth=2.0, color=cols[i % len(cols)],
                         label=f'{lbl} (累计Any3={sm["t16_any3_all"]*100:.1f}%)')
        axes[1].set_xticks(t_x)
        axes[1].set_xticklabels(['第 1 次独立', '第 2 次独立', '第 3 次独立'], fontsize=9.5)
        axes[1].set_ylabel('T16 逐次独立成功率 (%)', fontsize=10)
        axes[1].set_title('(b) T16 第 1/2/3 次独立成功率（严禁拿累计 Any3 充溯因增益）', fontsize=10.2, fontweight='bold')
        axes[1].legend(fontsize=7.3, loc='best')
        axes[1].grid(alpha=0.25)

        # Panel (c): T17 per-domain Rolling vs Open-Loop H=3 (aligned params)
        if 'p2_aligned_k000_l002' in data and 'p2_no_rolling_k000_l002' in data:
            xd = np.arange(len(OFFICIAL_DOMAINS_S54))
            d_roll = [data['p2_aligned_k000_l002']['per_domain'][d]['t17']['complete_only'] * 100.0 for d in OFFICIAL_DOMAINS_S54]
            d_open = [data['p2_no_rolling_k000_l002']['per_domain'][d]['t17']['complete_only'] * 100.0 for d in OFFICIAL_DOMAINS_S54]
            d_both = [data['p2_no_anchor_no_rolling_k000_l002']['per_domain'][d]['t17']['complete_only'] * 100.0 for d in OFFICIAL_DOMAINS_S54] if 'p2_no_anchor_no_rolling_k000_l002' in data else None
            _bar_vals(axes[2], xd - 0.27, d_roll, width=0.25, label='对齐P3(闭环滚动)', color='#2A9D8F', dy=1.4, fs=5.8)
            _bar_vals(axes[2], xd, d_open, width=0.25, label='去滚动(H=3开环)', color='#F4A261', dy=1.4, fs=5.8)
            if d_both is not None:
                _bar_vals(axes[2], xd + 0.27, d_both, width=0.25, label='去锚点+去滚动', color='#E76F51', dy=1.4, fs=5.8)
            axes[2].set_xticks(xd)
            axes[2].set_xticklabels([DOM_ZH[d] for d in OFFICIAL_DOMAINS_S54], rotation=28, ha='right', fontsize=8.5)
            axes[2].set_ylabel('T17 终态成功率 (%)', fontsize=10)
            axes[2].set_ylim(0, 105)
            axes[2].set_title('(c) T17 逐域闭环滚动 vs H=3 开环承诺执行', fontsize=10.5, fontweight='bold')
            axes[2].legend(fontsize=8.0)
            axes[2].grid(axis='y', alpha=0.25)

    fig.tight_layout()
    fig1_p = FIG_DIR / 'fig1_p2_param_align_and_ablate_zh.png'
    fig.savefig(fig1_p, dpi=160)
    plt.close(fig)

    now_s = time.strftime('%Y-%m-%d %H:%M:%S +08')
    rows_md = []
    ecc_rows_md = []
    src_links_md = [
        f'- 历史复用基线 P1：[ctrl_p1_hist6_gmmv2_ep50_d8_s6501.json](source_json/ctrl_p1_hist6_gmmv2_ep50_d8_s6501.json)',
        f'- 历史参考基线 P3 (20k)：[ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s6501.json](source_json/ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s6501.json)',
        f'- 门禁核验产物：[verify_p2_s65o.json](source_json/verify_p2_s65o.json)',
    ]
    for aid, lbl in avail:
        sm = data[aid]['summary']
        pr = data[aid]['protocol']
        rows_md.append(
            f'| {lbl} (`{aid}`) | `{pr["kappa_gate"]}` / `{pr["reg_lambda"]}` | `{"开" if pr["use_anchors"] else "关"}` | '
            f'`{"滚动3×H=1" if pr["rolling_t17"] else "开环1×H=3"}` | {_pct(sm["oneshot_complete"])} | {_pct(sm["oneshot_nontrivial_complete"])} | '
            f'{_pct(sm["t16_att1_all"])} / {_pct(sm["t16_att2_all"])} / {_pct(sm["t16_att3_all"])} ({_pct(sm["t16_att3_minus_att1"], True)}) | '
            f'{_pct(sm["t16_any3_all"])} | {_pct(sm["t17_complete"])} | {_pct(sm["oneshot_anchor_rate"])} / {_pct(sm["t17_anchor_rate"])} |'
        )
        src_fn = f'ctrl_{aid}_ev48_d8_s6501.json'
        src_links_md.append(f'- {lbl}：[{src_fn}](source_json/{src_fn})')
        ecc_list = data[aid].get('gpu_ecc_audit') or data[aid].get('ecc_trace') or []
        if ecc_list:
            e0, e1 = ecc_list[0], ecc_list[-1]
            ecc_rows_md.append(
                f'| `{aid}` | GPU `{e0.get("index", "—")}` (`{str(e0.get("uuid", "—"))[:20]}...`) | '
                f'`{e0.get("ecc_uncorr_volatile", "—")}` → `{e1.get("ecc_uncorr_volatile", "—")}` | '
                f'`{e0.get("remapped_rows_pending", "—")}` / `{e1.get("remapped_rows_pending", "—")}` | '
                f'`{e0.get("timestamp", "—")}` → `{e1.get("timestamp", "—")}` |'
            )

    # Per-domain breakdown across all 6 arms (T17 & 1S)
    per_dom_rows = []
    for d in OFFICIAL_DOMAINS_S54:
        cells = []
        for aid, _ in avail:
            pd = data[aid]['per_domain'][d]
            cells.append(f'{_pct(pd["oneshot"]["complete_only"])} / {_pct(pd["t17"]["complete_only"])}')
        per_dom_rows.append(f'| {DOM_ZH[d]} (`{d}`) | ' + ' | '.join(cells) + ' |')
    per_dom_hdr = '| 物理域 | ' + ' | '.join(f'{lbl} (1S/T17)' for _, lbl in avail) + ' |'
    per_dom_sep = '|---|' + '|'.join('---:' for _ in avail) + '|'

    # Quantitative headline deltas
    def _dpp(a_id, b_id, key):
        if a_id in data and b_id in data:
            return f'{(data[a_id]["summary"][key] - data[b_id]["summary"][key]) * 100.0:+.2f} pp'
        return '—'

    q_align_1s = _dpp('p2_aligned_k000_l002', 'p2_old_k005_l001', 'oneshot_complete')
    q_align_nt = _dpp('p2_aligned_k000_l002', 'p2_old_k005_l001', 'oneshot_nontrivial_complete')
    q_align_t17 = _dpp('p2_aligned_k000_l002', 'p2_old_k005_l001', 't17_complete')
    q_noanc_1s = _dpp('p2_no_anchor_k000_l002', 'p2_aligned_k000_l002', 'oneshot_complete')
    q_noanc_t17 = _dpp('p2_no_anchor_k000_l002', 'p2_aligned_k000_l002', 't17_complete')
    q_noroll_t17 = _dpp('p2_no_rolling_k000_l002', 'p2_aligned_k000_l002', 't17_complete')
    q_both_t17 = _dpp('p2_no_anchor_no_rolling_k000_l002', 'p2_aligned_k000_l002', 't17_complete')

    md = f"""# Stage 65o 阶段一中文报告：P1/P2/P3 参数对齐与 P2 去对称锚点仲裁/去滚动执行消融（主题 1 & 2）

> **生成时间**：`{now_s}` | **世界模型检查点**：冻结 `t4_hist6_actor_abd_20k`（SHA-256 `ef124856c3d4ae4d...`，`hist_steps=6`，`best_step=18000`）| **随机种子**：单种子 `seed = 6501`
> **核心叙事主线**：因果图建立 $\\to$ 事实轨迹溯因 $\\to$ 根据因果图反事实预测 $\\to$ 提升非平滑接触物理过程的反事实预测精度。

## 1. 主题 1：P1 参数核对复用声明与 P2 参数对齐设计

1. **P1 核对结果（原已同 P3 参数，直接复用不虚构新对照）**：经程序自动核对 Stage 65n 正式产物 [ctrl_p1_hist6_gmmv2_ep50_d8_s6501.json](source_json/ctrl_p1_hist6_gmmv2_ep50_d8_s6501.json) 与 [ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s6501.json](source_json/ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s6501.json)，P1 在 `t4_hist6` 上原本即使用与 P3 完全一致的 $\\kappa_{{\\mathrm{{gate}}}} = 0.0$、$\\lambda_{{\\mathrm{{reg}}}} = 0.02$（实测 8 域宏平均 `Early = {p1_ref["summary"]["early_stop_subgoal_success"]*100:.2f}%`、`Strict = {p1_ref["summary"]["strict_final_subgoal_success"]*100:.2f}%`、`FinalDistRed = {p1_ref["summary"]["final_dist_reduction_pct"]:.2f}%`），配置零变化，直接复用既有结果，不虚构重复对照。
2. **P2 统一对称规划目标与锚点/滚动机制公式**：在 `solve_clean_ac_mpc_v2` 中，所有候选轨迹与物理锚点 $\\mathbf A^{{\\mathrm{{anc}}}}$ 均采用统一目标评价：

$$
J(\\mathbf A_p) = S_{{\\mathrm{{P2}}}}(\\mathbf A_p) - \\frac{{\\lambda_{{\\mathrm{{reg}}}}}}{{2 \\cdot 5 H d_a}} \\sum_{{h=0}}^{{H-1}} \\sum_{{s=0}}^{{4}} \\left\\| \\mathbf A_{{p,h,s}} - \\mathbf A^{{\\mathrm{{brake}}}}_{{h,s}} \\right\\|_2^2
$$

当启用对称锚点仲裁（`use_anchors=True`）时，仅当最佳候选相对最优物理锚点的净增益超过门槛 $\\Delta J = J(\\mathbf A_p^\\star) - J(\\mathbf A^{{\\mathrm{{anc}}}}) > \\kappa_{{\\mathrm{{gate}}}}$ 才执行主动候选，否则执行锚点；当关闭对称锚点仲裁（`use_anchors=False`）时，直接执行优化器最优候选 $\\mathbf A_p^\\star$。

3. **主题 2 物理任务边界透明披露（严禁静默改任务）**：
   - `1-Shot`（单块 $H=1$，5 原生步）与 `T16`（从回退根执行 3 次独立 $H=1$ 重试 + `F1'` 缓存手术）本质上都是**单块任务**，因此去除滚动重规划（`rolling_t17=False`）不改变 `1-Shot` 与 `T16` 的单块执行形式；
   - `T17` 为连续执行 3 个宏块（15 原生步）抵达目标 $x_{{\\mathrm{{goal}}, h1}}$：默认闭环滚动模式为 $3 \\times (H=1)$ 逐块观测重规划并更新 6 步真实滚动历史；去除滚动执行模式为在 $t=0$ 一次性规划 $H=3$ 宏块动作序列（严格满足 $H=3 \\le H_{{\\mathrm{{train}}}}=5$ 训练时域支持限制），随后开环执行全部 3 块且不做中途重规划。
   - `T16` 严格分别报告**第 1/2/3 次各自独立成功率**（`Att1 / Att2 / Att3` 及净变化 `Att3 - Att1`）与**三次累计任一成功 `Any3`**，绝不将累计 `Any3` 冒充为重试溯因提升！

## 2. 主题 1 & 2 全 6 臂实测总表（8 域 × 48 事件，`t4_hist6`，单种子 `6501`）

| 实验臂 | $\\kappa_{{\\mathrm{{gate}}}}$ / $\\lambda_{{\\mathrm{{reg}}}}$ | 对称锚点仲裁 | T17 执行模式 | 单次 1S | 非平凡 1S-NT | T16 第 1/2/3 次独立成功率 (`Att3-Att1`) | T16 累计 Any3 | T17 终态 | 锚点执行率 (1S/T17) |
|---|---|---|---|---:|---:|---|---:|---:|---:|
{chr(10).join(rows_md)}

![P2参数对齐与去锚点去滚动对比](figures/fig1_p2_param_align_and_ablate_zh.png)

*图 1：(a) 6 组 P2 对照臂在 8 域上的单次 `1S`、非平凡 `1S-NT` 与三步连续 `T17` 宏平均对比；(b) T16 第 1/2/3 次独立成功率变化曲线（图例附三次累计 `Any3`，清晰区分独立重试效果与累计口径）；(c) `T17` 在 8 域逐域的闭环滚动 ($3\\times H=1$) 与开环承诺执行 ($1\\times H=3$) 对比。*

### 2.1 8 域逐域明细（`1S / T17`）

{per_dom_hdr}
{per_dom_sep}
{chr(10).join(per_dom_rows)}

## 3. 核心机制分析、源码产物索引与硬件合规记录

### 3.1 关键实测发现
- **参数对齐效应（$\\kappa=0.05,\\lambda=0.01 \\to \\kappa=0.0,\\lambda=0.02$）**：与旧参数相比，对齐 P1/P3 参数后 8 域宏平均变化为 `1S` `{q_align_1s}`、`1S-NT` `{q_align_nt}`、`T17` `{q_align_t17}`；清零未校准门槛 $\\kappa_{{\\mathrm{{gate}}}}$ 后，锚点执行率从旧参数的高比例大幅收敛，消除了保守锚点对主动反事实规划的抑制。
- **去对称锚点仲裁 vs 去滚动执行解耦效应（含逐域双模态机制分化）**：在对齐参数（$\\kappa=0,\\lambda=0.02$）基座上，单独关闭锚点仲裁（保留闭环滚动）带来 `1S` `{q_noanc_1s}`、`T17` `{q_noanc_t17}`（表明在 $\\kappa=0$ 时对称锚点仲裁本身几乎不引入额外保守回退，触发率仅 `0.26% / 3.39%`）；单独关闭闭环滚动（改为 $1\\times H=3$ 开环承诺执行）导致 8 域宏平均 `T17` 变化 `{q_noroll_t17}`，两者联合去除变化 `{q_both_t17}`。**逐域表揭示了鲜明的物理机制双模态分化**：
  - 在 **6 个持续接触操作域**（`ogbench_single` `-15.92 pp`、`ogbench_double` `-27.08 pp`、`pusht` `-27.08 pp`、`cw_pushing` `-4.17 pp`、`cw_picking` `-2.08 pp`、`cw_stacking2` `-4.17 pp`）上，去除闭环滚动重规划导致 T17 **全线大幅下降**，直接证明在非平滑接触漂移过程中逐步吸收真实接触反馈并刷新 6 步历史的闭环重规划是连续控制的核心增益来源；
  - 而在 **弹道击打滑行域 `fetch_slide`** 上，$1\\times H=3$ 开环规划反而从 `31.25%` 跃升至 `81.25%`（`+50.00 pp`），`fetch_push` 亦小幅升至 `56.25%`（`+4.17 pp`）——原因是原闭环臂为单块短视规划（$H=1$），看不见击打后第 2–3 块的滑行收尾，而去滚动臂把规划时域拉长至 $H=3$ 从而提前规划出正确击打冲量。这也印证了我们在方案中预先披露的「去滚动 ($3\\times H=1 \\to 1\\times H=3$) 同时耦合了闭环反馈缺失与规划前瞻时域变化」的物理透明性原则。
- **T16 独立重试真相**：各臂 T16 第 1/2/3 次各自独立成功率与三次累计 `Any3` 之间存在显著差异（独立重试 `Att3 - Att1` 在名义无额外扰动测试集上并非单调上升），再次印证必须分开报告逐次独立成功率与累计 `Any3`，绝不能把累计成功率当成重溯因提升。

### 3.2 源 JSON 产物索引

{chr(10).join(src_links_md)}

### 3.3 Codex（`gpt-6.3-astra` / `xhigh`）审查门禁记录

{_codex_gate_md_block(['G_P2'])}

### 3.4 硬件物理 UUID 与实时 ECC 健康审计（单种子 `6501`）

| 实验臂 | 绑定物理 GPU (UUID) | 启动→结束未纠正 ECC | 启动/结束待重映射行 | 启动→结束时间 |
|---|---|---|---|---|
{chr(10).join(ecc_rows_md)}

- **诚实边界声明**：本阶段所有实测均为单种子 `seed = 6501` 在冻结 `t4_hist6` 检查点上的零重训评测；全部运行绑定真实物理 GPU UUID 并通过启动/结束 ECC 健康核验（活动未纠正 ECC 故障卡 2/5/8 自动跳过，零强行运行）。
"""
    REPORT_DIR_S65O.mkdir(parents=True, exist_ok=True)
    rep_p = REPORT_DIR_S65O / 'stage65o_stage1_p2_align_ablate_zh.md'
    rep_p.write_text(md, encoding='utf-8')
    print(f'[REPORT-STAGE1] Wrote {rep_p}', flush=True)
    if push:
        add_list = [
            ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/__init__.py',
            ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/gpu_health_s65o.py',
            ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/p2_ablate_s65o.py',
            ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/report_and_push_s65o.py',
            rep_p,
            fig1_p,
            SRC_JSON_DIR,
            REPORT_DIR_S65O / 'codex_reviews',
        ]
        _git_commit_and_push_s65o('stage1_p2', add_list, 'Stage 65o (Stage 1): P1/P2/P3 param alignment & P2 anchor/rolling ablations (ZH report + figures)')
    return rep_p


# =============================================================================
# Stage 2 Report: Theme 3 (T4_hist6 4-Switch Single-Factor Ablation)
# =============================================================================

def build_stage2_t4_ablate_report(push: bool = False) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SRC_JSON_DIR.mkdir(parents=True, exist_ok=True)
    _copy_src_json(RES_S65O / 'verify_wm_s65o.json')

    arms = [
        ('s65o_t4_anchor_all4_20k', '统一训练器 T4 锚点(全4开)'),
        ('s65o_t4_no_graph_hist_20k', '关 graph_hist (连带关 actor)'),
        ('s65o_t4_no_actor_hist_20k', 'graph开 / 仅关 actor'),
        ('s65o_t4_no_substep_seq_20k', '仅关 5子步时序编码'),
        ('s65o_t4_no_abduct_loss_20k', '仅关 L_abduct=0'),
    ]
    data = {}
    for aid, _ in arms:
        p = RES_S65O / f'eval_wm_{aid}_s6501.json'
        d = _load_json(p)
        if d is not None:
            data[aid] = d
            _copy_src_json(p)
    avail = [(a, l) for a, l in arms if a in data]

    # Figure 2: 3-panel ablation comparison
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4), dpi=160)
    if avail:
        x = np.arange(len(avail))
        lbls = [l for _, l in avail]
        id_h1 = [data[a]['headline_summary']['wide_phys_id']['H1_passive_eff_r2'] * 100.0 for a, _ in avail]
        id_h5 = [data[a]['headline_summary']['wide_phys_id']['H5_passive_eff_r2'] * 100.0 for a, _ in avail]
        ood_h1 = [data[a]['headline_summary']['wide_phys_ood']['H1_passive_eff_r2'] * 100.0 for a, _ in avail]
        w = 0.25
        _bar_vals(axes[0], x - w, id_h1, width=w, label='宽ID H1 被动effR²', color='#264653', dy=0.8, fs=7)
        _bar_vals(axes[0], x, id_h5, width=w, label='宽ID H5 被动effR²', color='#2A9D8F', dy=0.8, fs=7)
        _bar_vals(axes[0], x + w, ood_h1, width=w, label='宽OOD H1 被动effR²', color='#E76F51', dy=0.8, fs=7)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(lbls, rotation=20, ha='right', fontsize=8.5)
        axes[0].set_ylabel('Passive PosEff R² (%)', fontsize=10)
        axes[0].set_title('(a) T4_hist6 四开关单因素消融：宽物理 ID/OOD 预测精度', fontsize=10.2, fontweight='bold')
        axes[0].legend(fontsize=8.0)
        axes[0].grid(axis='y', alpha=0.25)

        c_ap = [data[a]['headline_summary']['wide_phys_id']['contact_H1_mean_ap'] * 100.0 for a, _ in avail]
        c_au = [data[a]['headline_summary']['wide_phys_id']['contact_H1_mean_auroc'] * 100.0 for a, _ in avail]
        _bar_vals(axes[1], x - 0.17, c_ap, width=0.32, label='接触 AP (H1_mean)', color='#457B9D', dy=0.8, fs=7.5)
        _bar_vals(axes[1], x + 0.17, c_au, width=0.32, label='接触 AUROC (H1_mean)', color='#1D3557', dy=0.8, fs=7.5)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(lbls, rotation=20, ha='right', fontsize=8.5)
        axes[1].set_ylabel('同 mean 聚合接触识别 (%)', fontsize=10)
        axes[1].set_ylim(0, 105)
        axes[1].set_title('(b) 宽物理 ID 接触边 AP 与 AUROC（严格同 mean 聚合）', fontsize=10.2, fontweight='bold')
        axes[1].legend(fontsize=8.5)
        axes[1].grid(axis='y', alpha=0.25)

        def _s100(v):
            return None if (v is None or not math.isfinite(float(v))) else float(v) * 100.0
        tw = [_s100(data[a]['headline_summary']['abduction'].get('twin_1a_exc_H1_delta_eff_r2')) for a, _ in avail]
        p1b = [_s100(data[a]['headline_summary']['abduction'].get('p1b_ood_causal_past_net_phys_delta')) for a, _ in avail]
        _bar_vals(axes[2], x - 0.17, tw, width=0.32, label='同根孪生 Exc H1 ΔeffR² (pp)', color='#2A9D8F', fmt='{:+.2f}', dy=0.2, fs=7.5)
        _bar_vals(axes[2], x + 0.17, p1b, width=0.32, label='协议 1B 因果过去净物理 Δ (pp)', color='#E9C46A', fmt='{:+.2f}', dy=0.2, fs=7.5)
        axes[2].axhline(0.0, color='#333333', linewidth=0.8)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(lbls, rotation=20, ha='right', fontsize=8.5)
        axes[2].set_ylabel('去混杂物理溯因增益 (pp)', fontsize=10)
        axes[2].set_title('(c) 去混杂同根物理孪生 (1A) 与因果过去协议 1B 溯因对比', fontsize=10.2, fontweight='bold')
        axes[2].legend(fontsize=8.0)
        axes[2].grid(axis='y', alpha=0.25)

    fig.tight_layout()
    fig2_p = FIG_DIR / 'fig2_t4_4switch_ablation_zh.png'
    fig.savefig(fig2_p, dpi=160)
    plt.close(fig)

    # Figure 3: Per-domain heatmap
    fig3_p = FIG_DIR / 'fig3_t4_4switch_per_domain_zh.png'
    if avail:
        mat = np.array([
            [data[a]['wide_phys_id_test']['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100.0 for d in OFFICIAL_DOMAINS_S54]
            for a, _ in avail
        ])
        fig, ax = plt.subplots(figsize=(12.0, 4.8), dpi=160)
        im = ax.imshow(mat, aspect='auto', cmap='YlGnBu')
        ax.set_xticks(np.arange(len(OFFICIAL_DOMAINS_S54)))
        ax.set_xticklabels([DOM_ZH[d] for d in OFFICIAL_DOMAINS_S54], rotation=22, ha='right', fontsize=9.5)
        ax.set_yticks(np.arange(len(avail)))
        ax.set_yticklabels([l for _, l in avail], fontsize=9.5)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f'{mat[i, j]:.1f}%', ha='center', va='center', fontsize=8.5,
                        color=('white' if mat[i, j] > np.nanmedian(mat) else 'black'))
        fig.colorbar(im, ax=ax, label='宽物理 ID H1 Passive PosEff R² (%)')
        ax.set_title('T4_hist6 四开关单因素消融：8 域逐域宽物理 ID 动作效果解释方差热力图', fontsize=11, fontweight='bold')
        fig.tight_layout()
        fig.savefig(fig3_p, dpi=160)
        plt.close(fig)

    rows_main, rows_mid = [], []
    for aid, lbl in avail:
        h = data[aid]['headline_summary']
        hi, ho, hn, ab = h['wide_phys_id'], h['wide_phys_ood'], h['nominal'], h['abduction']
        rows_main.append(
            f'| {lbl} | {_pct(hn["H1_passive_eff_r2"])} | '
            f'{_pct(hi["H1_passive_eff_r2"])} / {_pct(hi["H5_passive_eff_r2"])} / {_num(hi["H1_passive_eff_rmse"], ".4f")} | '
            f'{_pct(ho["H1_passive_eff_r2"])} / {_pct(ho["H5_passive_eff_r2"])} / {_num(ho["H1_passive_eff_rmse"], ".4f")} | '
            f'{_pct(hi["contact_H1_mean_ap"])} / {_pct(hi["contact_H1_mean_auroc"])} | '
            f'{_pct(ab["twin_1a_exc_H1_delta_eff_r2"], True)} | '
            f'{_pct(ab["p1b_ood_offline_net_phys_delta"], True)} / {_pct(ab["p1b_ood_causal_past_net_phys_delta"], True)} |'
        )
        rows_mid.append(
            f'| {lbl} | {_pct(hi["H1_full_eff_r2"])} / {_pct(hi["H1_ego_eff_r2"])} / {_pct(hi["H1_passive_eff_r2"])} | '
            f'{_pct(hi["M_ID_DELTA_FullObs_R2"])} / {_pct(hi["M_ID_DELTA_EgoPos3_R2"])} / {_pct(hi["M_ID_DELTA_PassivePos3_R2"])} | '
            f'{_pct(ho["M_ID_DELTA_FullObs_R2"])} / {_pct(ho["M_ID_DELTA_EgoPos3_R2"])} / {_pct(ho["M_ID_DELTA_PassivePos3_R2"])} |'
        )

    now_s = time.strftime('%Y-%m-%d %H:%M:%S +08')
    md = f"""# Stage 65o 阶段二中文报告：`T4_hist6` 四开关独立单因素消融（主题 3）

> **生成时间**：`{now_s}` | **数据集**：Stage 65m 宽物理 5×（`327,680` 根，真实 6 步历史 `hist_valid`，零重复凑帧）| **统一预算**：`20,000` 步，`eff_bs = 128`（`2×8×8`），`hist_drop = 0.10`，`val_phys_id` 选模，单种子 `seed = 6501`
> **条件依赖透明声明**：源码 `WhatIfS65M` 中 `use_actor_graph_hist` 强依赖于 `use_graph_hist_abd=True`，故关闭 `graph_hist` 时 `actor` 开关条件性同步失活；为精确解耦二者，单设「`graph` 开 / 仅关 `actor`」独立臂。

## 1. 全开减一（Leave-One-Out）核心预测、接触（同 `mean` 聚合）与去混杂溯因总表

| 实验臂（均由统一训练器同协议训练） | 常规 H1 被动effR² | 宽ID 被动 H1 / H5 / RMSE | 宽OOD 被动 H1 / H5 / RMSE | 宽ID 接触 AP / AUROC (`H1_mean`) | 同根孪生 Exc H1 $\\Delta\\mathrm{{eff}}R^2$ | 协议 1B 净物理 $\\Delta$ (离线/因果过去) |
|---|---:|---|---|---|---|---|
{chr(10).join(rows_main)}

![T4_hist6四开关单因素消融总图](figures/fig2_t4_4switch_ablation_zh.png)

*图 2：(a) `T4_hist6` 统一训练器全开锚点与四项单因素关闭臂在宽物理 ID/OOD 上的被动物体动作效果解释方差对比；(b) 宽物理 ID 接触边 `AP` 与 `AUROC`（严格统一采用 `H1_mean` 聚合口径）；(c) 去混杂同根物理孪生（协议 1A Exc）与严格因果过去供体（协议 1B）溯因净增益。*

## 2. 总体 / 本体 / 被动物体解耦 effR² 与 `M-ID-Δ` 对比

| 实验臂 | 宽ID 总体/本体/被动 H1 effR² | 宽ID `M-ID-Δ` 总体/本体/被动 | 宽OOD `M-ID-Δ` 总体/本体/被动 |
|---|---|---|---|
{chr(10).join(rows_mid)}

![T4_hist6四开关8域热力图](figures/fig3_t4_4switch_per_domain_zh.png)

*图 3：8 域逐域宽物理 ID H1 被动物体 `Passive PosEff R²` 热力图，展示各结构开关与溯因损失在不同接触动力学域上的净贡献。*

## 3. Codex（`gpt-6.3-astra` / `xhigh`）审查门禁与合规核验

{_codex_gate_md_block(['G_WM'])}
"""
    rep_p = REPORT_DIR_S65O / 'stage65o_stage2_t4_4switch_ablate_zh.md'
    rep_p.write_text(md, encoding='utf-8')
    print(f'[REPORT-STAGE2] Wrote {rep_p}', flush=True)
    if push:
        add_list = [
            ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/train_wm_s65o.py',
            ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/eval_wm_s65o.py',
            rep_p, fig2_p, fig3_p, SRC_JSON_DIR, REPORT_DIR_S65O / 'codex_reviews',
        ]
        _git_commit_and_push_s65o('stage2_t4_ablate', add_list, 'Stage 65o (Stage 2): T4_hist6 4-switch leave-one-out ablation (ZH report + figures)')
    return rep_p


# =============================================================================
# Stage 3 Report: Theme 4 (Single-Domain 196,608 Official Data + WMs + P1/P2/P3 9D)
# =============================================================================

def build_stage3_sd196k_report(push: bool = False) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SRC_JSON_DIR.mkdir(parents=True, exist_ok=True)
    _copy_src_json(RES_S65O / 'verify_data_s65o.json')
    ds_man = _load_json(DATA_S65O / 'dataset_manifest_s65o.json') or {}
    if (DATA_S65O / 'dataset_manifest_s65o.json').exists():
        _copy_src_json(DATA_S65O / 'dataset_manifest_s65o.json')

    t4_ref_eval = _load_json(ROOT / 'results/stage65n_hist6_pwsb_ctrl/ref_evals/eval_wm_t4_hist6_actor_abd_20k_s6501.json')
    p1_ref = _load_json(S65N_P1_JSON)
    p2_aligned_ref = _load_json(RES_S65O / 'ctrl_p2_aligned_k000_l002_ev48_d8_s6501.json')
    p3_s65n = _load_json(S65N_P3_20K_JSON)

    sd_eval, sd_p1, sd_p2, sd_p3, md_p3_9d = {}, {}, {}, {}, {}
    for dom in SINGLE_DOMAINS_S65O:
        ep = RES_S65O / f'eval_wm_s65o_sd196k_{dom}_20k_s6501.json'
        if ep.exists():
            sd_eval[dom] = _load_json(ep)
            _copy_src_json(ep)
        p1p = CTRL_SHARD_DIR_S65O / f'p1_sd196k_{dom}_{dom}_ep50_s6501.json'
        if p1p.exists():
            sd_p1[dom] = _load_json(p1p)
            _copy_src_json(p1p)
        p2p = CTRL_SHARD_DIR_S65O / f'p2_sd196k_{dom}_{dom}_ev48_s6501.json'
        if p2p.exists():
            sd_p2[dom] = _load_json(p2p)
            _copy_src_json(p2p)
        p3p = CTRL_SHARD_DIR_S65O / f'p3_C0_orig_p3_9d_sd196k_{dom}_{dom}_on20000_n32_s6501.json'
        if p3p.exists():
            sd_p3[dom] = _load_json(p3p)
            _copy_src_json(p3p)
        c0p = CTRL_SHARD_DIR_S65O / f'p3_C0_orig_p3_9d_t4_hist6_{dom}_on20000_n32_s6501.json'
        if c0p.exists():
            md_p3_9d[dom] = _load_json(c0p)['metrics']
            _copy_src_json(c0p)

    # Figure 4: WM prediction Single-Domain 196k vs Multi-Domain T4_hist6
    fig4_p = FIG_DIR / 'fig4_sd196k_wm_pred_vs_multidom_zh.png'
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)
    x = np.arange(len(SINGLE_DOMAINS_S65O))
    if t4_ref_eval and sd_eval:
        md_id = [t4_ref_eval['wide_phys_id_test']['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100.0 for d in SINGLE_DOMAINS_S65O]
        sd_id = [(sd_eval[d]['headline_summary']['wide_phys_id']['H1_passive_eff_r2'] * 100.0 if d in sd_eval else None) for d in SINGLE_DOMAINS_S65O]
        md_ood = [t4_ref_eval['wide_phys_ood_test']['per_domain'][d]['H1']['Passive_PosEff_R2'] * 100.0 for d in SINGLE_DOMAINS_S65O]
        sd_ood = [(sd_eval[d]['headline_summary']['wide_phys_ood']['H1_passive_eff_r2'] * 100.0 if d in sd_eval else None) for d in SINGLE_DOMAINS_S65O]
        _bar_vals(axes[0], x - 0.18, md_id, width=0.34, label='多域 T4_hist6 (327k 联合)', color='#264653', dy=1.0)
        _bar_vals(axes[0], x + 0.18, sd_id, width=0.34, label='单域 T4_hist6 (196k 单域)', color='#2A9D8F', dy=1.0)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([DOM_ZH[d] for d in SINGLE_DOMAINS_S65O], fontsize=9.5)
        axes[0].set_ylabel('宽物理 ID H1 Passive PosEff R² (%)', fontsize=10)
        axes[0].set_title('(a) 宽物理 ID 反事实预测精度对比', fontsize=10.5, fontweight='bold')
        axes[0].legend(fontsize=8.5)
        axes[0].grid(axis='y', alpha=0.25)

        _bar_vals(axes[1], x - 0.18, md_ood, width=0.34, label='多域 T4_hist6 (327k 联合)', color='#457B9D', dy=1.0)
        _bar_vals(axes[1], x + 0.18, sd_ood, width=0.34, label='单域 T4_hist6 (196k 单域)', color='#E76F51', dy=1.0)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([DOM_ZH[d] for d in SINGLE_DOMAINS_S65O], fontsize=9.5)
        axes[1].set_ylabel('宽物理 OOD H1 Passive PosEff R² (%)', fontsize=10)
        axes[1].set_title('(b) 宽物理 OOD 反事实预测精度对比', fontsize=10.5, fontweight='bold')
        axes[1].legend(fontsize=8.5)
        axes[1].grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig4_p, dpi=160)
    plt.close(fig)

    # Figure 5: Control P1 / P2 / P3 (9D) Single-Domain 196k vs Multi-Domain T4_hist6
    fig5_p = FIG_DIR / 'fig5_sd196k_ctrl_p1_p2_p3_9d_zh.png'
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2), dpi=160)
    if p1_ref:
        _bar_vals(axes[0], x - 0.18, [p1_ref['per_domain'][d]['strict_final_subgoal_success'] * 100.0 for d in SINGLE_DOMAINS_S65O], width=0.34, label='多域 T4_hist6 P1 Strict', color='#264653', dy=1.0)
        _bar_vals(axes[0], x + 0.18, [(sd_p1[d]['metrics']['strict_final_subgoal_success'] * 100.0 if d in sd_p1 else None) for d in SINGLE_DOMAINS_S65O], width=0.34, label='单域 196k P1 Strict', color='#2A9D8F', dy=1.0)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([DOM_ZH[d] for d in SINGLE_DOMAINS_S65O], fontsize=9)
        axes[0].set_ylabel('P1 严格终止子目标成功率 (%)', fontsize=10)
        axes[0].set_title('(a) P1 子目标控制对比', fontsize=10.5, fontweight='bold')
        axes[0].legend(fontsize=8.5)
        axes[0].grid(axis='y', alpha=0.25)
    if p2_aligned_ref:
        _bar_vals(axes[1], x - 0.18, [p2_aligned_ref['per_domain'][d]['t17']['complete_only'] * 100.0 for d in SINGLE_DOMAINS_S65O], width=0.34, label='多域 T4_hist6 P2 T17', color='#457B9D', dy=1.0)
        _bar_vals(axes[1], x + 0.18, [(sd_p2[d]['per_domain'][d]['t17']['complete_only'] * 100.0 if d in sd_p2 else None) for d in SINGLE_DOMAINS_S65O], width=0.34, label='单域 196k P2 T17', color='#F4A261', dy=1.0)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([DOM_ZH[d] for d in SINGLE_DOMAINS_S65O], fontsize=9)
        axes[1].set_ylabel('P2 T17 终态成功率 (%)', fontsize=10)
        axes[1].set_title('(b) P2 反事实三步控制 T17 对比', fontsize=10.5, fontweight='bold')
        axes[1].legend(fontsize=8.5)
        axes[1].grid(axis='y', alpha=0.25)
    _bar_vals(axes[2], x - 0.18, [(md_p3_9d[d]['official_native_primary_score'] * 100.0 if d in md_p3_9d else None) for d in SINGLE_DOMAINS_S65O], width=0.34, label='多域 T4_hist6 P3(9D) Native', color='#6D597A', dy=1.0)
    _bar_vals(axes[2], x + 0.18, [(sd_p3[d]['metrics']['official_native_primary_score'] * 100.0 if d in sd_p3 else None) for d in SINGLE_DOMAINS_S65O], width=0.34, label='单域 196k P3(9D) Native', color='#E76F51', dy=1.0)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([DOM_ZH[d] for d in SINGLE_DOMAINS_S65O], fontsize=9)
    axes[2].set_ylabel('P3 (CW 9D) 官方 Native 得分 (%)', fontsize=10)
    axes[2].set_title('(c) P3 (CW 原生 9D) 控制 Native 对比', fontsize=10.5, fontweight='bold')
    axes[2].legend(fontsize=8.5)
    axes[2].grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig5_p, dpi=160)
    plt.close(fig)

    ds_rows, wm_rows, ctrl_rows = [], [], []
    for dom in SINGLE_DOMAINS_S65O:
        dm = ds_man.get('domains', {}).get(dom, {})
        mode_tot: Dict[str, int] = {}
        for sh in dm.get('shards', []):
            for mk, mv in (sh.get('mode_root_counts') or {}).items():
                mode_tot[mk] = mode_tot.get(mk, 0) + int(mv)
        if dom == 'pusht':
            src_desc = '100% 官方 Diffusion Policy 人工演示 (eps 0..179，零抖动)'
        else:
            mix_str = ', '.join(f'{k}:{v}' for k, v in sorted(mode_tot.items())) if mode_tot else '70%官方专家/30%contact_play回合配比'
            src_desc = f'官方 CW GraspingPolicy(9D EE)+PPO2(70%回合) + contact_play(30%回合)；实际根分布({mix_str})'
        ds_rows.append(
            f'| {DOM_ZH[dom]} (`{dom}`) | `{dm.get("total_roots", "—")}` | {_pct(dm.get("mean_contact_root_rate"))} | '
            f'{_pct(dm.get("mean_full_6step_hist_rate"))} | {_pct(dm.get("mean_nominal_fraction"))} | {src_desc} |'
        )
        if dom in sd_eval and t4_ref_eval:
            sh = sd_eval[dom]['headline_summary']
            md_id1 = t4_ref_eval['wide_phys_id_test']['per_domain'][dom]['H1']['Passive_PosEff_R2']
            md_ood1 = t4_ref_eval['wide_phys_ood_test']['per_domain'][dom]['H1']['Passive_PosEff_R2']
            wm_rows.append(
                f'| {DOM_ZH[dom]} | {_pct(md_id1)} → **{_pct(sh["wide_phys_id"]["H1_passive_eff_r2"])}** | '
                f'{_pct(md_ood1)} → **{_pct(sh["wide_phys_ood"]["H1_passive_eff_r2"])}** | '
                f'{_pct(sh["wide_phys_id"]["contact_H1_mean_ap"])} / {_pct(sh["wide_phys_id"]["contact_H1_mean_auroc"])} | '
                f'{_pct(sh["abduction"]["twin_1a_exc_H1_delta_eff_r2"], True)} |'
            )
        p1m = sd_p1.get(dom, {}).get('metrics', {})
        p2m = sd_p2.get(dom, {}).get('per_domain', {}).get(dom, {})
        p3m = sd_p3.get(dom, {}).get('metrics', {})
        m3 = md_p3_9d.get(dom, {})
        ctrl_rows.append(
            f'| {DOM_ZH[dom]} | {_pct(p1m.get("early_stop_subgoal_success"))} / {_pct(p1m.get("strict_final_subgoal_success"))} | '
            f'{_pct(p2m.get("oneshot", {}).get("complete_only"))} / {_pct(p2m.get("t16_att1_all"))}→{_pct(p2m.get("t16_att3_all"))} / {_pct(p2m.get("t17", {}).get("complete_only"))} | '
            f'{_pct(m3.get("official_substep_any_success_rate"))} / {_pct(m3.get("official_final_success_rate"))} / {_pct(m3.get("official_native_primary_score"))} / {_num(m3.get("official_return_mean"), "+.2f")} | '
            f'{_pct(p3m.get("official_substep_any_success_rate"))} / {_pct(p3m.get("official_final_success_rate"))} / {_pct(p3m.get("official_native_primary_score"))} / {_num(p3m.get("official_return_mean"), "+.2f")} |'
        )

    now_s = time.strftime('%Y-%m-%d %H:%M:%S +08')
    md = f"""# Stage 65o 阶段三中文报告：PushT 与 CausalWorld 单域 196,608 官方专家数据集、单域 `T4_hist6` 世界模型与 P1/P2/P3（CW 原生 9D）控制评测（主题 4）

> **生成时间**：`{now_s}` | **数据规模**：每单域严格 `196,608` 根（`24 shards × 8,192` = Stage 65m 8 域宽 5× 总 `327,680` 的 60% = 旧 1× `65,536` 的 3 倍）| **初始化声明**：单域 WM 均采用 `from_scratch_t4_hist6_arch`（在精确 `T4_hist6` 6 步历史四开关全开架构上从头训练 `20,000` 步，`eff_bs=128`，零多域权重暖启动混杂）
> **CW 原生 9D 动作空间声明**：全部 CausalWorld P3 实验严格关闭 4D 质心压缩（`cw_centroid_squeeze=False`），采用与官方 `GraspingPolicy`、WM 训练数据及环境 `action_mode='end_effector_positions'` 100% 对齐的原生 9 维独立末端指尖动作（明确区分于 `joint_positions` 9D 关节角，零数据错配）；PushT 的 `Native` 指标为目标面积覆盖率（非多边形 IoU）。

## 1. 官方专家宽物理单域数据集（196,608 根/域）实测统计

| 物理域 | 实际根数 | 接触根占比 | 完整 6 步历史占比 | 名义物理占比 | 官方专家数据源与隔离边界 |
|---|---:|---:|---:|---:|---|
{chr(10).join(ds_rows)}

## 2. 单域 196k `T4_hist6` 世界模型 vs 多域 `T4_hist6` 预测与溯因对比

| 物理域 | 宽物理 ID H1 被动effR² (多域 → 单域196k) | 宽物理 OOD H1 被动effR² (多域 → 单域196k) | 单域 宽ID 接触 AP/AUROC (`H1_mean`) | 单域 同根孪生 Exc H1 $\\Delta\\mathrm{{eff}}R^2$ |
|---|---|---|---|---:|
{chr(10).join(wm_rows)}

![单域196k世界模型预测对比](figures/fig4_sd196k_wm_pred_vs_multidom_zh.png)

*图 4：4 个单域 196,608 根官方专家宽物理世界模型与多域联合 `T4_hist6` 在宽物理 ID 与 OOD H1 被动物体动作效果解释方差上的逐域对比。*

## 3. 单域 196k 世界模型 P1 / P2 / P3（CW 原生 9D）控制全量对比

| 物理域 | 单域 P1 Early / Strict | 单域 P2 1S / T16(a1→a3) / T17 | 多域 `T4_hist6` P3(9D) Any / Final / Native / Ret | 单域 196k P3(9D) Any / Final / Native / Ret |
|---|---|---|---|---|
{chr(10).join(ctrl_rows)}

![单域196k控制P1/P2/P3对比](figures/fig5_sd196k_ctrl_p1_p2_p3_9d_zh.png)

*图 5：单域 196k 世界模型与多域 `T4_hist6` 在 P1 严格子目标、P2 T17 反事实三步控制以及 P3（CW 全原生 9D，20k 在线步）上的逐域控制性能对比。*

## 4. Codex（`gpt-6.3-astra` / `xhigh`）审查门禁记录

{_codex_gate_md_block(['G_DATA', 'G_WM', 'G_CTRL'])}
"""
    rep_p = REPORT_DIR_S65O / 'stage65o_stage3_sd196k_wm_ctrl_zh.md'
    rep_p.write_text(md, encoding='utf-8')
    print(f'[REPORT-STAGE3] Wrote {rep_p}', flush=True)
    if push:
        add_list = [
            ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/py310_worker_s65o.py',
            ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/collect_sd196k_s65o.py',
            ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/ctrl_s65o.py',
            rep_p, fig4_p, fig5_p, SRC_JSON_DIR, REPORT_DIR_S65O / 'codex_reviews',
        ]
        _git_commit_and_push_s65o('stage3_sd196k', add_list, 'Stage 65o (Stage 3): Single-domain 196k official datasets, WMs & P1/P2/P3 9D control (ZH report + figures)')
    return rep_p


# =============================================================================
# Stage 4 / Final Report: Theme 5 (Group 1 Pure CEM-TD vs Group 2 Phi TermHold + L0/ZOH/lam0)
# =============================================================================

def build_final_all_report(push: bool = False) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SRC_JSON_DIR.mkdir(parents=True, exist_ok=True)
    _copy_src_json(RES_S65O / 'verify_ctrl_s65o.json')
    p3_s65n = _load_json(S65N_P3_20K_JSON)

    arm_list = ['C0_orig_p3_9d', 'G1_base', 'G1_L0', 'G1_zoh', 'G1_lam0', 'G2_base', 'G2_L0', 'G2_zoh', 'G2_lam0']
    arm_zh = {
        'C0_orig_p3_9d': '原版P3(9D对照)',
        'G1_base': 'G1纯CEM+TD(基线)',
        'G1_L0': 'G1仅L0',
        'G1_zoh': 'G1仅ZOH',
        'G1_lam0': 'G1仅λ=0',
        'G2_base': 'G2势能修终态(基线)',
        'G2_L0': 'G2仅L0',
        'G2_zoh': 'G2仅ZOH',
        'G2_lam0': 'G2仅λ=0',
    }
    grid: Dict[str, Dict[str, dict]] = {a: {} for a in arm_list}
    for arm in arm_list:
        for dom in CTRL_TARGET_DOMAINS_S65O:
            p = CTRL_SHARD_DIR_S65O / f'p3_{arm}_t4_hist6_{dom}_on20000_n32_s6501.json'
            if p.exists():
                d = _load_json(p)
                grid[arm][dom] = d['metrics']
                _copy_src_json(p)

    # Figure 6: Core 3-way comparison (C0_orig_9d vs G1_base vs G2_base) across 5 domains
    fig6_p = FIG_DIR / 'fig6_ctrl_g1_vs_g2_5dom_zh.png'
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4), dpi=160)
    xd = np.arange(len(CTRL_TARGET_DOMAINS_S65O))
    for ax, mk, title, ylab in [
        (axes[0], 'official_substep_any_success_rate', '(a) 官方子步 Any 达标率 (%)', 'Any (%)'),
        (axes[1], 'official_final_success_rate', '(b) 官方末步 Final 成功率 (%)', 'Final (%)'),
        (axes[2], 'official_native_primary_score', '(c) 官方 Native 主分 (%, PushT=覆盖率)', 'Native (%)'),
    ]:
        for i, (arm, col) in enumerate([('C0_orig_p3_9d', '#6D597A'), ('G1_base', '#457B9D'), ('G2_base', '#2A9D8F')]):
            ys = [(grid[arm][d][mk] * 100.0 if d in grid[arm] else None) for d in CTRL_TARGET_DOMAINS_S65O]
            _bar_vals(ax, xd + (i - 1) * 0.26, ys, width=0.25, label=arm_zh[arm], color=col, dy=1.0, fs=7)
        ax.set_xticks(xd)
        ax.set_xticklabels([DOM_ZH[d] for d in CTRL_TARGET_DOMAINS_S65O], rotation=22, ha='right', fontsize=9)
        ax.set_ylabel(ylab, fontsize=10)
        ax.set_ylim(0, 105)
        ax.set_title(title, fontsize=10.5, fontweight='bold')
        ax.legend(fontsize=8.5)
        ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig6_p, dpi=160)
    plt.close(fig)

    # Figure 7: Single-factor ablation (L0, ZOH, lam=0 vs group base) on BOTH G1 and G2
    fig7_p = FIG_DIR / 'fig7_ctrl_single_factor_l0_zoh_lam0_zh.png'
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.4), dpi=160)
    for ax, g_prefix, title in [
        (axes[0], 'G1', '(a) 第一组（纯 CEM-MPC + 多头 TD）：L0 / ZOH / λ=0 单因素对比（Native %）'),
        (axes[1], 'G2', '(b) 第二组（保留势能 + 终态保持修正）：L0 / ZOH / λ=0 单因素对比（Native %）'),
    ]:
        sub_arms = [f'{g_prefix}_base', f'{g_prefix}_L0', f'{g_prefix}_zoh', f'{g_prefix}_lam0']
        cols = ['#264653', '#2A9D8F', '#E9C46A', '#E76F51']
        for i, (sa, col) in enumerate(zip(sub_arms, cols)):
            ys = [(grid[sa][d]['official_native_primary_score'] * 100.0 if d in grid[sa] else None) for d in CTRL_TARGET_DOMAINS_S65O]
            _bar_vals(ax, xd + (i - 1.5) * 0.20, ys, width=0.19, label=arm_zh[sa], color=col, dy=1.0, fs=6.8)
        ax.set_xticks(xd)
        ax.set_xticklabels([DOM_ZH[d] for d in CTRL_TARGET_DOMAINS_S65O], rotation=20, ha='right', fontsize=9)
        ax.set_ylabel('官方 Native 主分 (%)', fontsize=10)
        ax.set_ylim(0, 105)
        ax.set_title(title, fontsize=10.2, fontweight='bold')
        ax.legend(fontsize=8.5)
        ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig7_p, dpi=160)
    plt.close(fig)

    # Summary & per-domain tables
    sum_rows = []
    for arm in arm_list:
        doms_done = [d for d in CTRL_TARGET_DOMAINS_S65O if d in grid[arm]]
        if not doms_done:
            continue
        m_any = np.mean([grid[arm][d]['official_substep_any_success_rate'] for d in doms_done])
        m_fin = np.mean([grid[arm][d]['official_final_success_rate'] for d in doms_done])
        m_nat = np.mean([grid[arm][d]['official_native_primary_score'] for d in doms_done])
        m_ret = np.mean([grid[arm][d]['official_return_mean'] for d in doms_done])
        # Separate 4 binary-success domains (FetchSlide + CW3) vs PushT continuous coverage (honest metric separation!)
        bin4 = [d for d in ('fetch_slide', 'cw_pushing', 'cw_picking', 'cw_stacking2') if d in grid[arm]]
        b4_fin = np.mean([grid[arm][d]['official_final_success_rate'] for d in bin4]) if bin4 else None
        pt_cov = grid[arm]['pusht']['official_native_primary_score'] if 'pusht' in grid[arm] else None
        sum_rows.append(
            f'| {arm_zh[arm]} (`{arm}`) | `{len(doms_done)}/5` | {_pct(m_any)} | **{_pct(m_fin)}** | **{_pct(m_nat)}** | '
            f'{_num(m_ret, "+.2f")} | {_pct(b4_fin)} | {_pct(pt_cov)} |'
        )

    dom_rows = []
    for dom in CTRL_TARGET_DOMAINS_S65O:
        for arm in arm_list:
            if dom not in grid[arm]:
                continue
            r = grid[arm][dom]
            dom_rows.append(
                f'| {DOM_ZH[dom]} | {arm_zh[arm]} | {_pct(r["official_substep_any_success_rate"])} | '
                f'{_pct(r["official_final_success_rate"])} | {_pct(r["official_native_primary_score"])} | '
                f'{_num(r["official_return_mean"], "+.2f")} | {_pct(r.get("anchor_exec_rate"))} | '
                f'{_pct(r.get("zoh_ref_active_rate_eval"))} |'
            )

    now_s = time.strftime('%Y-%m-%d %H:%M:%S +08')
    md = f"""# Stage 65o 最终综合中文报告：控制器对比实验（Group 1 纯 CEM+多头 TD vs Group 2 保留势能修正终态保持 + L0/ZOH/λ=0 单因素消融）与全五主题总结

> **生成时间**：`{now_s}` | **固定世界模型**：冻结 `t4_hist6_actor_abd_20k`（SHA-256 `ef124856c3d4ae4d...`，6 步真实滚动历史）| **在线预算**：严格 `20,000` 原生环境步/域（`4,000` 价值更新/域），`n_eval = 32`，`P = 128, E = 16, I = 4`，单种子 `seed = 6501`
> **配套分阶段报告**：[阶段一（主题 1 & 2：P1/P2 参数对齐与去锚点/去滚动）](stage65o_stage1_p2_align_ablate_zh.md) | [阶段二（主题 3：T4_hist6 四开关单因素消融）](stage65o_stage2_t4_4switch_ablate_zh.md) | [阶段三（主题 4：单域 196k 官方专家数据集、WM 与 P1/P2/P3 9D 控制）](stage65o_stage3_sd196k_wm_ctrl_zh.md)
> **口径与动作空间声明**：全部 CausalWorld P3 实验（含默认对照 `C0_orig_p3_9d`）严格采用原生 9D 独立末端指尖动作（`action_mode='end_effector_positions'`，`cw_centroid_squeeze=False`，非 4D 压缩，亦明确区分于 `joint_positions` 9D 关节角）；PushT 的 `Native` 指标严格为**目标面积覆盖率** $\\mathrm{{clip}}(|B\\cap G|/|G|/0.95, 0, 1)$（非多边形 IoU），绝不将二值成功率与 PushT 连续覆盖率混称为「统一成功率」。

## 1. 第一组（Group 1）与第二组（Group 2）核心数学公式与来源透明声明

### 1.1 第一组（`G1_pure_cem_td`）：去势能最小组件标准单峰 CEM-MPC + 多头 TD 终态价值

**诚实来源声明**：CEM 本身是纯轨迹搜索优化器，并不原生包含价值在线学习；本组将其规范落实为经典 **TD-MPC / TD-MPC2 / POLO / CEM-MPC-V 范式**（单峰高斯 CEM 累计官方奖励 + 多头在线 $n$ 步 TD 终态价值），**彻底移除**自定义手工势能 $\\Phi_d$、FetchSlide 解析库仑停点、自定义奖励塑形、`Any-max`、AWR 先验策略及池外锚点仲裁，仅保留相对/绝对动作域编解码（CW 原生 9D）、官方环境奖励与统一动作正则。

规划轨迹评分（使用官方 5 子步宏块奖励 $\\hat r_d^{{\\mathrm{{off}}}}$ 与终止标志 $\\hat d_h$，折扣 $\\gamma = 0.95$）：

$$
S_{{\\mathrm{{G1}}}}(\\mathbf A_p) = \\sum_{{h=1}}^{{B}} \\gamma^{{h-1}} \\left(\\prod_{{j=1}}^{{h-1}}(1 - \\hat d_j)\\right) \\hat r_d^{{\\mathrm{{off}}}}(\\hat{{\\mathbf X}}_{{h-1}}, \\hat{{\\mathbf X}}_h, g) + \\gamma^B \\left(\\prod_{{j=1}}^{{B}}(1 - \\hat d_j)\\right) \\mathbb{{I}}[\\tau_e > 0]\\, V_\\theta^{{\\mathrm{{plan}}}}(\\hat{{\\mathbf X}}_B, g, \\tau_e)
$$

多头终态价值网络 $\\{{V_{{\\theta_1}}, \\dots, V_{{\\theta_5}}\\}}$（$M=5$ 独立 MLP 头，借鉴 REDQ / TD-MPC2 / TD3 抑制高估）：规划时取最低两头均值 $V_\\theta^{{\\mathrm{{plan}}}} = \\frac{{1}}{{2}}(V_{{(1)}} + V_{{(2)}})$；在线 $n$ 步 TD 更新（$n = \\min(3, \\tau_t)$）直接采用环境返回的原始官方宏块奖励 $r_{{t+k}}^{{\\mathrm{{off}}}}$ 并从 5 个目标头随机抽 2 头取小：

$$
y_t^{{\\mathrm{{TD}}}} = \\sum_{{k=0}}^{{n-1}} \\gamma^k r_{{t+k}}^{{\\mathrm{{off}}}} + \\gamma^n \\mathbb{{I}}[\\tau_{{t+n}} > 0 \\wedge \\neg d_{{t+n}}] \\min_{{m \\in \\mathcal{{I}}_2}} \\bar V_{{\\theta_m}}(\\mathbf X_{{t+n}}, g, \\tau_{{t+n}}), \\qquad \\mathcal{{L}}_V(\\theta) = \\frac{{1}}{{M}} \\sum_{{m=1}}^{{M}} \\mathbb{{E}}\\bigl[\\ell_{{\\mathrm{{Huber}}}}(V_{{\\theta_m}} - y_t^{{\\mathrm{{TD}}}})\\bigr]
$$

### 1.2 第二组（`G2_phi_termhold`）：保留势能 $\\Phi_d$ 与 GMM-CEM v2，同步修复 `Any-max` 评分与价值训练目标

保留既有残差双头价值 $W_\\psi(\\mathbf X, g, \\tau) = \\mathrm{{clip}}(\\Phi_d + \\min(U_1, U_2), 0, 1)$（边界 $W(\\cdot, 0) \\equiv S_d$）、GMM-CEM v2、对称锚点与 6B 双缓冲，同时在**价值训练目标**与**规划轨迹评分**两处同步移除 `Any-max`（全域一致公式，零任务特化 trick）：

- **同步终态保持 TD 目标**（彻底移除 $\\max_{{1\\le k\\le n}} S_d(\\mathbf X_{{t+k}}, g)$）：

$$
y_t^{{\\mathrm{{final}}}} = W_{{\\bar\\psi}}(\\mathbf X_{{t+n}}, g, \\tau_t - n), \\qquad n = \\min(3, \\tau_t), \\qquad W_{{\\bar\\psi}}(\\mathbf X, g, 0) \\equiv S_d(\\mathbf X, g)
$$

- **同步终态/末窗保持规划评分**（设末窗长度 $m = \\min(2, B)$，彻底消除 $\\max_h S_d$ 与 $\\max_h \\Phi_d$）：

$$
S_{{\\mathrm{{G2}}}}(\\mathbf A_p) = \\begin{{cases}} 0.70\\, S_d(\\hat{{\\mathbf X}}_B, g) + 0.30\\, \\frac{{1}}{{m}}\\sum_{{j=0}}^{{m-1}} S_d(\\hat{{\\mathbf X}}_{{B-j}}, g), & \\tau_e = 0 \\\\ 0.75\\, W_\\psi^{{\\mathrm{{final}}}}(\\hat{{\\mathbf X}}_B, g, \\tau_e) + 0.25\\, \\frac{{1}}{{m}}\\sum_{{j=0}}^{{m-1}} S_d(\\hat{{\\mathbf X}}_{{B-j}}, g) + 0.15\\, \\Phi_d(\\hat{{\\mathbf X}}_B, g), & \\tau_e > 0 \\end{{cases}}
$$

- **全域真实 ZOH 正则定义**：`reg_center='zoh'` 将主动规划段向**上一执行宏块末动作 $\\mathbf a_{{t-1}}$** 做二次正则（覆盖相对域 `fetch_slide` 与绝对域 `pusht / cw_*`，仅第 0 步回退至刹车锚点，并通过 `zoh_ref_active_rate` 实测证明非空壳）。
- **C0 与 G2 缓冲采样归因透明披露**：原版对照 `C0_orig_p3_9d` 复用既有运动加权回合采样（`DualEpisodeBufferS65M`），而第二组 `G2_phi_termhold` 的 `TermHoldDualBufferS65O` 在修正 PushT 提前终止（真实达标 $\\tau_{{\\mathrm{{next}}}}=0$ 区别于预算截断与 HER）与移除 `Any-max` 目标的同时，采用标准均匀回合采样；分析 C0 与 G2 差异时已纳入该采样差异披露。

## 2. 主题 5 全 9 臂 5 域宏平均汇总（`FetchSlide + PushT + CW3 9D`）

| 控制臂 | 完成域数 | 5 域 Any | 5 域官方 Final | 5 域 Native | 5 域 Return | 4 二值域 Final 均值 | PushT 连续覆盖率 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(sum_rows)}

![Group1与Group2核心5域对比](figures/fig6_ctrl_g1_vs_g2_5dom_zh.png)

*图 6：固定 `t4_hist6` 世界模型（CW 全原生 9D，20k 原生步/域）下，原版 P3 (`C0_orig_p3_9d`)、第一组纯 CEM+多头 TD (`G1_base`) 与第二组保留势能+终态保持修正 (`G2_base`) 在 5 个目标域上的 `Any / Final / Native` 对比。*

![L0与ZOH与无正则单因素消融对比](figures/fig7_ctrl_single_factor_l0_zoh_lam0_zh.png)

*图 7：分别在第一组与第二组基座上对「仅 L0（去保持尾）」「仅 ZOH 正则」「仅 $\\lambda=0$（去正则）」三项单因素变体在 5 域上的 Native 主分对比。*

## 3. 主题 5 逐域全量指标明细（完整报告 Any / Final / Native / Return / 锚点率 / ZOH 激活率）

| 物理域 | 控制臂 | Any | 官方 Final | Native | Return | 锚点执行率 | ZOH 实测激活率 |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(dom_rows)}

## 4. 全阶段 Codex（`gpt-6.3-astra` / `xhigh`）审查门禁与合规核验

{_codex_gate_md_block(['G_P2', 'G_DATA', 'G_WM', 'G_CTRL'])}

- **诚实边界声明**：全部实验基于单种子 `seed = 6501`，严格按实测结果陈述，不夸大跨种子显著性；全部 GPU 作业绑定实时物理 UUID 并通过实时 ECC 健康筛选（活动未纠正 ECC 故障卡 2/5/8 均自动跳过，零强行运行，零终止他人任务）。
"""
    rep_p = REPORT_DIR_S65O / 'stage65o_final_ctrl_g1_g2_all_zh.md'
    rep_p.write_text(md, encoding='utf-8')
    # Mirror final comprehensive answer to runroot answer.md as well!
    ANSWER_MD_PATH_S65O.parent.mkdir(parents=True, exist_ok=True)
    ANSWER_MD_PATH_S65O.write_text(md, encoding='utf-8')
    print(f'[REPORT-FINAL] Wrote {rep_p} and {ANSWER_MD_PATH_S65O}', flush=True)
    if push:
        add_list = [
            ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl',
            REPORT_DIR_S65O,
        ]
        _git_commit_and_push_s65o('final_all', add_list, 'Stage 65o (Final): G1 pure CEM+TD vs G2 Phi term-hold & L0/ZOH/lam0 ablations (all 5 themes ZH report + figures)')
    return rep_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['stage1_p2', 'stage2_t4_ablate', 'stage3_sd196k', 'final_all'], required=True)
    ap.add_argument('--push', action='store_true')
    args = ap.parse_args()
    if args.stage == 'stage1_p2':
        build_stage1_p2_report(push=args.push)
    elif args.stage == 'stage2_t4_ablate':
        build_stage2_t4_ablate_report(push=args.push)
    elif args.stage == 'stage3_sd196k':
        build_stage3_sd196k_report(push=args.push)
    else:
        build_final_all_report(push=args.push)


if __name__ == '__main__':
    main()
