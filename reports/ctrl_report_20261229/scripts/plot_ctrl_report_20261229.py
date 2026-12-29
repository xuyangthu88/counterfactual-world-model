#!/usr/bin/env python3
"""Generate Chinese high-resolution control result figures directly from verified disk JSONs.

Strictly read-only on all experiment results; outputs ONLY to `reports/ctrl_report_20261229/`.
Never touches `reports/stage65m_seven/` or any active training/eval files.
"""
import hashlib
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path("/NFS/T5/kailais/others/WM/whatif-pushing")
OUT_DIR = ROOT / "reports/ctrl_report_20261229"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Configure clean Chinese font (Noto Sans CJK SC verified installed at ~/.local/share/fonts/)
_zh_fp = Path("/home/kailais/.local/share/fonts/NotoSansCJKsc-Regular.otf")
if _zh_fp.exists():
    font_manager.fontManager.addfont(str(_zh_fp))
    _zh_name = font_manager.FontProperties(fname=str(_zh_fp)).get_name()
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [_zh_name, "DejaVu Sans"]
else:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 220

DOMS_8 = [
    "fetch_push", "fetch_slide", "ogbench_single", "ogbench_double",
    "pusht", "cw_pushing", "cw_picking", "cw_stacking2",
]
DOM_ZH = {
    "fetch_push": "Fetch推箱",
    "fetch_slide": "Fetch滑推",
    "ogbench_single": "OGB单块",
    "ogbench_double": "OGB双块",
    "pusht": "PushT",
    "cw_pushing": "CW推动",
    "cw_picking": "CW拾取",
    "cw_stacking2": "CW双堆叠",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(rel_path: str) -> dict:
    p = ROOT / rel_path
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_ldef_log_progress(log_rel: str) -> dict:
    """Parse completed per-domain lines from live `t6_p3_all8_gmmv2_any_Ldef.log` (read-only)."""
    p = ROOT / log_rel
    if not p.exists():
        return {}
    pat = re.compile(
        r"\[TASK6-GMMv2\s+t6_all8_gmmv2_any_Ldef\s*\]\s+(\w+)\s*:\s*"
        r"Any=\s*([0-9.]+)%\s+Fin=\s*([0-9.]+)%\s+Nat=\s*([0-9.]+)%\s+"
        r"Ret=\s*([+-]?[0-9.]+)\s+Anc=\s*([0-9.]+)%"
    )
    out = {}
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = pat.search(line)
        if m:
            dom = m.group(1)
            out[dom] = dict(
                any=float(m.group(2)),
                fin=float(m.group(3)),
                nat=float(m.group(4)),
                ret=float(m.group(5)),
                anc=float(m.group(6)),
            )
    return out


def fig1_cross_family_p1_p2_p3():
    """Fig 1: Complete P1 / P2 / P3 across world-model families + causal contact ablation (z0con)."""
    p1_files = [
        ("WhatIf\nGMM-CEM(65i)", "results/stage65i_audit_ctrl/p1_clean_b1_canon_full_gmm_cem_ep50_d8_s6501.json"),
        ("WhatIf\nFull(65f)", "results/stage65f/p1_acmpc_b1_canon_full_ep50_s6501.json"),
        ("CF-JEPA\n(20k)", "results/stage65f/p1_acmpc_cf_jepa_canon_20k_full_ep50_s6501.json"),
        ("LeWM\n(5k)", "results/stage65f/p1_acmpc_lewm_canon_full_ep50_s6501.json"),
        ("WhatIf\nz0con(去接触)", "results/stage65f/p1_acmpc_b1_canon_full__z0con_ep50_s6501.json"),
        ("Fork-JEPA\n(5k)", "results/stage65f/p1_acmpc_fork_jepa_canon_full_ep50_s6501.json"),
        ("静止锚点\n(hold_a0)", "results/stage65f/p1_acmpc_semantic_hold_a0_full_ep50_s6501.json"),
    ]
    p2_files = [
        ("WhatIf\nGMM-CEM(65i)", "results/stage65i_audit_ctrl/p2_clean_b1_canon_full_gmm_cem_ev48_d8_s6501.json"),
        ("WhatIf\nFull(65f)", "results/stage65f/p2_acmpc_b1_canon_full_ev48_s6501.json"),
        ("CF-JEPA\n(20k)", "results/stage65f/p2_acmpc_cf_jepa_canon_20k_full_ev48_s6501.json"),
        ("LeWM\n(5k)", "results/stage65f/p2_acmpc_lewm_canon_full_ev48_s6501.json"),
        ("Fork-JEPA\n(5k)", "results/stage65f/p2_acmpc_fork_jepa_canon_full_ev48_s6501.json"),
        ("WhatIf\nz0con(去接触)", "results/stage65f/p2_acmpc_b1_canon_full__z0con_ev48_s6501.json"),
        ("静止锚点\n(hold_a0)", "results/stage65f/p2_acmpc_semantic_hold_a0_full_ev48_s6501.json"),
    ]
    p3_files = [
        ("WhatIf 在线\nGMMv2 L=0(65m)", "results/stage65m_seven/task6_p3_t6_all8_gmmv2_any_L0_b1_canon_n32_d8_s6501.json"),
        ("WhatIf 冻结\nGMM-CEM(65i)", "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json"),
        ("WhatIf 在线\n单缓冲(65f)", "results/stage65f/p3_acmpc_online_closed_loop_b1_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json"),
        ("WhatIf 冻结\nFull(65f)", "results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json"),
        ("CF-JEPA\n冻结(20k)", "results/stage65f/p3_acmpc_frozen_wm_swap_cf_jepa_canon_20k_full__phitb_0p15_n32_off6000_on0_s6501.json"),
        ("LeWM\n冻结(5k)", "results/stage65f/p3_acmpc_frozen_wm_swap_lewm_canon_full__phitb_0p15_n32_off6000_on0_s6501.json"),
        ("Fork-JEPA\n冻结(5k)", "results/stage65f/p3_acmpc_frozen_wm_swap_fork_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json"),
        ("纯先验\n(prior_only)", "results/stage65f/p3_acmpc_frozen_wm_swap_prior_only_full_n32_off6000_on0_s6501.json"),
        ("WhatIf\nz0con(去接触)", "results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15__z0con_n32_off6000_on0_s6501.json"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.8))
    fig.suptitle(
        "图 1：全 8 域 P1 / P2 / P3 跨世界模型家族与因果接触图反事实对照（Seed 6501）",
        fontsize=14, fontweight="bold", y=0.99,
    )

    # Panel A: P1
    ax = axes[0]
    labels = [x[0] for x in p1_files]
    early = [load_json(x[1])["summary"]["early_stop_subgoal_success"] * 100 for x in p1_files]
    strict = [load_json(x[1])["summary"]["strict_final_subgoal_success"] * 100 for x in p1_files]
    x = np.arange(len(labels))
    w = 0.37
    b1 = ax.bar(x - w / 2, early, w, label="预算内曾达 (Early %)", color="#1f77b4")
    b2 = ax.bar(x + w / 2, strict, w, label="严格终态 (Strict %)", color="#2ca02c")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=22, ha="right")
    ax.set_ylim(0, 86)
    ax.set_ylabel("成功率 (%)")
    ax.set_title("(a) P1 子目标控制（8 域 × 50 回合）", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel B: P2
    ax = axes[1]
    labels = [x[0] for x in p2_files]
    nt = [load_json(x[1])["summary"]["oneshot_nontrivial_complete"] * 100 for x in p2_files]
    t16 = [load_json(x[1])["summary"]["t16_any3_all"] * 100 for x in p2_files]
    t17 = [load_json(x[1])["summary"]["t17_complete"] * 100 for x in p2_files]
    x = np.arange(len(labels))
    w = 0.26
    b1 = ax.bar(x - w, nt, w, label="去平凡一次成功 (1S-NT %)", color="#ff7f0e")
    b2 = ax.bar(x, t16, w, label="3次重试曾达 (T16 Any-3 %)", color="#1f77b4")
    b3 = ax.bar(x + w, t17, w, label="3步重规划 (T17 %)", color="#9467bd")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=22, ha="right")
    ax.set_ylim(0, 84)
    ax.set_ylabel("完成率 (%)")
    ax.set_title("(b) P2 反事实重试/重规划（8 域 × 48 事件）", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper right")

    # Panel C: P3
    ax = axes[2]
    labels = [x[0] for x in p3_files]
    any_r = [load_json(x[1])["summary"]["official_substep_any_success_rate"] * 100 for x in p3_files]
    fin_r = [load_json(x[1])["summary"]["official_final_success_rate"] * 100 for x in p3_files]
    nat_r = [load_json(x[1])["summary"]["official_native_primary_score"] * 100 for x in p3_files]
    x = np.arange(len(labels))
    w = 0.26
    b1 = ax.bar(x - w, any_r, w, label="官方子步曾达 (Any %)", color="#17becf")
    b2 = ax.bar(x, fin_r, w, label="官方终态成功 (Final %)", color="#1f77b4")
    b3 = ax.bar(x + w, nat_r, w, label="官方原生主分 (Native %)", color="#9467bd")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5, rotation=26, ha="right")
    ax.set_ylim(0, 66)
    ax.set_ylabel("官方得分 / 成功率 (%)")
    ax.set_title("(c) P3 官方全任务控制（8 域 × 32 回合）", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_p = FIG_DIR / "fig1_p1_p2_p3_cross_family_zh.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def fig2_acmpc_ablations_and_cw_schemes():
    """Fig 2: Stage 65i P3/P1 AC-MPC component ablations + Stage 65l WS2 CW3 action-space schemes."""
    p3_arms = [
        ("GMM-CEM\n(K=3, 零中心)", "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json"),
        ("E2: 去锚点\n(noanc)", "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E2_noanc_n32_d8_s6501.json"),
        ("Full 基线\n(65f MPPI)", "results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json"),
        ("Prior-Center\n(MPPI)", "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_n32_d8_s6501.json"),
        ("E6: 去停驻尾\n(L=0)", "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E6_notail_n32_d8_s6501.json"),
        ("E3: 无KL\n(λ=0)", "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E3_kl0_n32_d8_s6501.json"),
        ("Prior+GMM\n(未解耦)", "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_gmm_cem_n32_d8_s6501.json"),
        ("E4: κ=0.05\n(过保守)", "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E4_kap005_n32_d8_s6501.json"),
    ]
    ws2_arms = [
        ("修复4-DoF\n(基线)", "results/stage65l_abduct_ctrl/ws2_p3_cw_4dof_fixed_b1_nodom_5xphys_20k_full_n32_s6501.json"),
        ("原生9-DoF\n(方案1)", "results/stage65l_abduct_ctrl/ws2_p3_cw_9dof_native_b1_nodom_5xphys_20k_full_n32_s6501.json"),
        ("4+9残差\n(方案2)", "results/stage65l_abduct_ctrl/ws2_p3_cw_4dof_plus_9dof_res_b1_nodom_5xphys_20k_full_n32_s6501.json"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 5.8), gridspec_kw={"width_ratios": [1.65, 1.0]})
    fig.suptitle(
        "图 2：AC-MPC 规划组件全 8 域消融（Stage 65i）与 CausalWorld GMM-CEM v2 动作空间对比（Stage 65l WS2）",
        fontsize=13.5, fontweight="bold", y=0.99,
    )

    # Panel A: Stage 65i P3 ablations
    ax = axes[0]
    labels = [x[0] for x in p3_arms]
    any_v = [load_json(x[1])["summary"]["official_substep_any_success_rate"] * 100 for x in p3_arms]
    fin_v = [load_json(x[1])["summary"]["official_final_success_rate"] * 100 for x in p3_arms]
    nat_v = [load_json(x[1])["summary"]["official_native_primary_score"] * 100 for x in p3_arms]
    anc_v = [load_json(x[1])["summary"].get("anchor_exec_rate", np.nan) * 100 for x in p3_arms]
    x = np.arange(len(labels))
    w = 0.26
    b1 = ax.bar(x - w, any_v, w, label="Any (%)", color="#17becf")
    b2 = ax.bar(x, fin_v, w, label="Final (%)", color="#1f77b4")
    b3 = ax.bar(x + w, nat_v, w, label="Native (%)", color="#9467bd")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.axhline(fin_v[2], color="#d62728", linestyle="--", linewidth=1.1, alpha=0.8, label=f"Full Final 基准 ({fin_v[2]:.2f}%)")
    ax2 = ax.twinx()
    valid_x = [i for i, v in enumerate(anc_v) if not np.isnan(v)]
    valid_a = [anc_v[i] for i in valid_x]
    ax2.plot(valid_x, valid_a, color="#d62728", marker="o", linewidth=1.8, linestyle="-.", label="锚点执行率 Anc (%)")
    for xi, ai in zip(valid_x, valid_a):
        ax2.text(xi, ai + 2.2, f"{ai:.1f}%", color="#b2182b", fontsize=7.5, ha="center", fontweight="bold")
    ax2.set_ylim(0, 92)
    ax2.set_ylabel("锚点执行率 Anc (%)", color="#b2182b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2, rotation=18, ha="right")
    ax.set_ylim(0, 66)
    ax.set_ylabel("官方得分 / 成功率 (%)")
    ax.set_title("(a) P3 冻结 WM 全 8 域组件消融（b1_canon, n=32/域）", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right", ncol=2)

    # Panel B: Stage 65l WS2 CW3 GMM-CEM v2 schemes (focus on cw_pushing + CW3 mean)
    ax = axes[1]
    ws_labels = [x[0] for x in ws2_arms]
    cwp_any = [load_json(x[1])["per_domain"]["cw_pushing"]["official_substep_any_success_rate"] * 100 for x in ws2_arms]
    cwp_fin = [load_json(x[1])["per_domain"]["cw_pushing"]["official_final_success_rate"] * 100 for x in ws2_arms]
    cwp_nat = [load_json(x[1])["per_domain"]["cw_pushing"]["official_native_primary_score"] * 100 for x in ws2_arms]
    cw3_any = [load_json(x[1])["summary"]["official_substep_any_success_rate"] * 100 for x in ws2_arms]
    cw3_ret = [load_json(x[1])["summary"]["official_return_mean"] for x in ws2_arms]
    x = np.arange(len(ws_labels))
    w = 0.20
    b1 = ax.bar(x - 1.5 * w, cwp_any, w, label="CW推动 Any (%)", color="#17becf")
    b2 = ax.bar(x - 0.5 * w, cwp_fin, w, label="CW推动 Final (%)", color="#1f77b4")
    b3 = ax.bar(x + 0.5 * w, cwp_nat, w, label="CW推动 Native (%)", color="#9467bd")
    b4 = ax.bar(x + 1.5 * w, cw3_any, w, label="CW三域均值 Any (%)", color="#2ca02c")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    for xi, r in enumerate(cw3_ret):
        ax.text(xi, 54.5, f"CW3 Return={r:+.2f}", ha="center", fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff8dc", ec="#d4a017", alpha=0.92))
    ax.set_xticks(x)
    ax.set_xticklabels(ws_labels, fontsize=9)
    ax.set_ylim(0, 72)
    ax.set_ylabel("官方指标 (%)")
    ax.set_title("(b) Stage 65l WS2 CW3 GMM-CEM v2 动作编解码（20k 模型）", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper center", ncol=2, framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_p = FIG_DIR / "fig2_p1_p2_p3_acmpc_ablations_zh.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def fig3_task6_6b_6d_cwp():
    """Fig 3: Stage 65m Task 6 (cw_pushing) 6B dual-buffer de-dilution & 6D online WM joint update diagnostics."""
    arms = [
        ("6B 稀释单缓冲\n(3072片段, 在线9.2%)", "results/stage65m_seven/task6_p3_t6_cwp_gmmv2_diluted3072_L0_b1_canon_n32_d1_s6501.json"),
        ("6B 双缓冲去稀释\n(85/15, 在线85.2%)", "results/stage65m_seven/task6_p3_t6_cwp_gmmv2_frozen_wm_L0_b1_canon_n32_d1_s6501.json"),
        ("6B/6D 纯在线\n(100%在线, 冻结WM)", "results/stage65m_seven/task6_p3_t6_cwp_gmmv2_pure_online_L0_b1_canon_n32_d1_s6501.json"),
        ("6D 纯在线联合\n(100%在线+640步WM)", "results/stage65m_seven/task6_p3_t6_cwp_gmmv2_online_wm_L0_b1_canon_n32_d1_s6501.json"),
    ]
    data = [load_json(p) for _, p in arms]

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.6), gridspec_kw={"width_ratios": [1.35, 0.95, 1.05]})
    fig.suptitle(
        "图 3：Stage 65m 任务 6（CW推动，修复版 GMM-CEM v2 K=3，L=0，20k 原生步）：6B 双缓冲去稀释与 6D 在线 WM 更新对照",
        fontsize=13, fontweight="bold", y=0.99,
    )

    # Panel A: Any / Final / Native
    ax = axes[0]
    labels = [a[0] for a in arms]
    any_v = [d["summary"]["official_substep_any_success_rate"] * 100 for d in data]
    fin_v = [d["summary"]["official_final_success_rate"] * 100 for d in data]
    nat_v = [d["summary"]["official_native_primary_score"] * 100 for d in data]
    x = np.arange(len(labels))
    w = 0.25
    b1 = ax.bar(x - w, any_v, w, label="官方 Any (%)", color="#17becf")
    b2 = ax.bar(x, fin_v, w, label="官方 Final (%)", color="#1f77b4")
    b3 = ax.bar(x + w, nat_v, w, label="官方 Native (%)", color="#9467bd")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.annotate("+9.37 pp Any", xy=(1 - w, any_v[1] + 3.8), xytext=(0.15, 64.5),
                arrowprops=dict(arrowstyle="->", color="#006d2c", lw=1.6),
                fontsize=9, fontweight="bold", color="#006d2c",
                bbox=dict(boxstyle="round,pad=0.2", fc="#edf8e9", ec="#006d2c", alpha=0.92))
    ax.annotate("-15.63 pp Any", xy=(3 - w, any_v[3] + 3.8), xytext=(2.05, 53.5),
                arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.6),
                fontsize=9, fontweight="bold", color="#b2182b",
                bbox=dict(boxstyle="round,pad=0.2", fc="#fee5d9", ec="#b2182b", alpha=0.92))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 72)
    ax.set_ylabel("官方指标 (%)")
    ax.set_title("(a) 4 组严格单因素同预算控制表现（n=32）", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel B: Official Return + Online Sample Fraction
    ax = axes[1]
    rets = [d["summary"]["official_return_mean"] for d in data]
    onfrac = [d["summary"]["observed_online_sample_fraction"] * 100 for d in data]
    colors_r = ["#7f7f7f", "#2ca02c", "#1f77b4", "#d62728"]
    bars = ax.bar(x, rets, 0.48, color=colors_r, alpha=0.88, label="官方平均回报 Return")
    ax.axhline(0.0, color="black", linewidth=0.9)
    for bar, r in zip(bars, rets):
        if r >= 1.2:
            ax.text(bar.get_x() + bar.get_width() / 2, r * 0.5, f"{r:+.2f}", ha="center", va="center",
                    fontsize=8.8, fontweight="bold", color="white")
        elif r >= 0:
            ax.text(bar.get_x() + bar.get_width() / 2, r + 0.16, f"{r:+.2f}", ha="center", va="bottom",
                    fontsize=8.8, fontweight="bold", color="#333333")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, r - 0.18, f"{r:+.2f}", ha="center", va="top",
                    fontsize=8.8, fontweight="bold", color="#8c1515")
    ax2 = ax.twinx()
    ax2.plot(x, onfrac, color="#ff7f0e", marker="s", linewidth=2.0, label="实测在线采样占比 (%)")
    for xi, of in zip(x, onfrac):
        dy_of = 5.0 if xi > 0 else 4.5
        ax2.text(xi, of + dy_of, f"{of:.1f}%", ha="center", color="#cc5500", fontsize=8.4, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(["单缓冲\n稀释", "双缓冲\n85/15", "纯在线\n冻结WM", "纯在线\n+WM更新"], fontsize=8.5)
    ax.set_ylim(-4.6, 4.9)
    ax2.set_ylim(0, 126)
    ax.set_ylabel("官方平均回报 (Return)")
    ax2.set_ylabel("策略更新实测在线样本占比 (%)", color="#cc5500")
    ax.set_title("(b) 官方 Return 与在线样本占比", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left", framealpha=0.92)

    # Panel C: 6D Online WM pre vs post held-out counterfactual test diagnostics
    ax = axes[2]
    v6d = data[3]["per_domain"]["cw_pushing"]
    pre = v6d["wm_pre_online_test"]
    post = v6d["wm_post_online_test"]
    m_names = ["H1 被动反事实\nPosEff R²", "H5 被动反事实\nPosEff R²", "H1 接触图\nGT Edge AP", "H5 接触图\nGT Edge AP"]
    pre_v = [
        pre["H1"]["Passive_PosEff_R2"] * 100,
        pre["H5"]["Passive_PosEff_R2"] * 100,
        pre["H1"]["graph_proxy"]["gt_sim_edge_ap"] * 100,
        pre["H5"]["graph_proxy"]["gt_sim_edge_ap"] * 100,
    ]
    post_v = [
        post["H1"]["Passive_PosEff_R2"] * 100,
        post["H5"]["Passive_PosEff_R2"] * 100,
        post["H1"]["graph_proxy"]["gt_sim_edge_ap"] * 100,
        post["H5"]["graph_proxy"]["gt_sim_edge_ap"] * 100,
    ]
    xm = np.arange(len(m_names))
    w = 0.34
    b1 = ax.bar(xm - w / 2, pre_v, w, label="在线更新前 (冻结预训练 WM)", color="#2b8cbe")
    b2 = ax.bar(xm + w / 2, post_v, w, label="640 步单分支在线微调后", color="#de2d26")
    ax.axhline(0.0, color="black", linewidth=0.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 1.0 if h >= 0 else -1.4
            ax.text(bar.get_x() + bar.get_width() / 2, h + dy, f"{h:.1f}%", ha="center", va=va, fontsize=7.8)
    ax.annotate("长视野接触边塌陷\n-33.2 pp", xy=(3 + w / 2, post_v[3] + 4.5), xytext=(0.75, 44),
                arrowprops=dict(arrowstyle="->", color="#a50f15", lw=1.6, connectionstyle="arc3,rad=-0.18"),
                fontsize=8.5, fontweight="bold", color="#a50f15",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fee5d9", ec="#a50f15", alpha=0.92))
    ax.set_xticks(xm)
    ax.set_xticklabels(m_names, fontsize=8.3)
    ax.set_ylim(-8, 76)
    ax.set_ylabel("留出反事实测试集得分 (%)")
    ax.set_title("(c) 6D 纯在线单分支微调致 WM 因果图退化", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_p = FIG_DIR / "fig3_t6_6b_6d_cwp_dualbuf_onlinewm_zh.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def fig4_all8_p3_and_L0_vs_Ldef():
    """Fig 4: Complete 8-domain P3 evolution + honest L=0 (8/8 JSON) vs L_def (7/8 live log, cw_stacking2 running)."""
    d_65f_fr = load_json("results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json")
    d_65f_on = load_json("results/stage65f/p3_acmpc_online_closed_loop_b1_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json")
    d_65i_gmm = load_json("results/stage65i_audit_ctrl/p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json")
    d_65i_e6 = load_json("results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E6_notail_n32_d8_s6501.json")
    d_65m_l0 = load_json("results/stage65m_seven/task6_p3_t6_all8_gmmv2_any_L0_b1_canon_n32_d8_s6501.json")
    ldef_json_p = ROOT / "results/stage65m_seven/task6_p3_t6_all8_gmmv2_any_Ldef_b1_canon_n32_d8_s6501.json"
    ldef_done = ldef_json_p.exists()
    ldef_log = parse_ldef_log_progress("results/stage65m_seven/logs/t6_p3_all8_gmmv2_any_Ldef.log")

    fig, axes = plt.subplots(1, 2, figsize=(19.2, 6.0), gridspec_kw={"width_ratios": [1.0, 1.45]})
    fig.suptitle(
        "图 4：P3 全 8 域控制演进对比与去尾（L=0 vs L_def）逐域实测（Seed 6501，b1_canon，n=32/域）",
        fontsize=13.5, fontweight="bold", y=0.99,
    )

    # Panel A: Complete 8-domain JSON macro averages (ONLY finished 8-domain JSONs!)
    ax = axes[0]
    m_arms = [
        ("65f 冻结\nFull MPPI", d_65f_fr),
        ("65f 在线\n单缓冲 MPPI", d_65f_on),
        ("65i 冻结\nE6 L=0", d_65i_e6),
        ("65i 冻结\nGMM-CEM", d_65i_gmm),
        ("65m 在线双缓冲\nGMMv2 L=0(新)", d_65m_l0),
    ]
    if ldef_done:
        d_65m_ld = json.loads(ldef_json_p.read_text(encoding="utf-8"))
        m_arms.append(("65m 在线双缓冲\nGMMv2 L_def", d_65m_ld))

    labels = [x[0] for x in m_arms]
    any_v = [x[1]["summary"]["official_substep_any_success_rate"] * 100 for x in m_arms]
    fin_v = [x[1]["summary"]["official_final_success_rate"] * 100 for x in m_arms]
    nat_v = [x[1]["summary"]["official_native_primary_score"] * 100 for x in m_arms]
    x = np.arange(len(labels))
    w = 0.25
    b1 = ax.bar(x - w, any_v, w, label="官方 Any (%)", color="#17becf")
    b2 = ax.bar(x, fin_v, w, label="官方 Final (%)", color="#1f77b4")
    b3 = ax.bar(x + w, nat_v, w, label="官方 Native (%)", color="#9467bd")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 64)
    ax.set_ylabel("8 域宏平均得分 (%)")
    sub_note = "（仅纳入已完整落盘的 8 域 JSON）" if not ldef_done else "（含 8 域完整落盘 L_def）"
    ax.set_title(f"(a) P3 全 8 域宏平均演进 {sub_note}", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel B: Per-domain comparison (65i Frozen GMM vs 65m Online Dual-85 L=0 vs 65m Online Dual-85 L_def [7/8 logged])
    ax = axes[1]
    dom_labels = [DOM_ZH[d] for d in DOMS_8]
    x = np.arange(len(DOMS_8))
    w = 0.24
    l0_any = [d_65m_l0["per_domain"][d]["official_substep_any_success_rate"] * 100 for d in DOMS_8]
    l0_fin = [d_65m_l0["per_domain"][d]["official_final_success_rate"] * 100 for d in DOMS_8]
    if ldef_done:
        d_65m_ld = json.loads(ldef_json_p.read_text(encoding="utf-8"))
        ld_any = [d_65m_ld["per_domain"][d]["official_substep_any_success_rate"] * 100 for d in DOMS_8]
        ld_fin = [d_65m_ld["per_domain"][d]["official_final_success_rate"] * 100 for d in DOMS_8]
        ld_lbl_a = "65m GMMv2 L_def Any (已落盘)"
        ld_lbl_f = "65m GMMv2 L_def Final (已落盘)"
    else:
        ld_any = [ldef_log[d]["any"] if d in ldef_log else np.nan for d in DOMS_8]
        ld_fin = [ldef_log[d]["fin"] if d in ldef_log else np.nan for d in DOMS_8]
        ld_lbl_a = "65m GMMv2 L_def Any (7/8日志)"
        ld_lbl_f = "65m GMMv2 L_def Final (7/8日志)"

    b1 = ax.bar(x - 1.5 * w, l0_any, w, label="65m GMMv2 L=0 Any (已落盘)", color="#17becf")
    b2 = ax.bar(x - 0.5 * w, l0_fin, w, label="65m GMMv2 L=0 Final (已落盘)", color="#1f77b4")
    b3 = ax.bar(x + 0.5 * w, np.nan_to_num(ld_any, nan=0.0), w, label=ld_lbl_a, color="#ff9896", edgecolor="#d62728", hatch="//" if not ldef_done else None)
    b4 = ax.bar(x + 1.5 * w, np.nan_to_num(ld_fin, nan=0.0), w, label=ld_lbl_f, color="#d62728", alpha=0.82)

    for i in range(len(DOMS_8)):
        ax.text(x[i] - 1.5 * w, l0_any[i] + 1.2, f"{l0_any[i]:.0f}", ha="center", fontsize=7.0, color="#006677")
        ax.text(x[i] - 0.5 * w, l0_fin[i] + 1.2, f"{l0_fin[i]:.0f}", ha="center", fontsize=7.0, color="#084594")
        if not np.isnan(ld_any[i]):
            ax.text(x[i] + 0.5 * w, ld_any[i] + 1.2, f"{ld_any[i]:.0f}", ha="center", fontsize=7.0, color="#a50f15")
            ax.text(x[i] + 1.5 * w, ld_fin[i] + 1.2, f"{ld_fin[i]:.0f}", ha="center", fontsize=7.0, color="#67000d")
        else:
            ax.text(x[i] + 1.0 * w, 12.0, "运行中\n未落盘", ha="center", va="bottom", fontsize=7.8,
                    color="#b2182b", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#fee0d2", ec="#de2d26"))

    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels, fontsize=8.8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("官方成功率 (%)")
    ax.set_title("(b) Stage 65m GMM-CEM v2 逐域去尾对比（L=0 vs 受限 L_def，H+L≤5）", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, loc="upper right", ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_p = FIG_DIR / "fig4_t6_all8_p3_L0_vs_Ldef_zh.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def fig5_task5_single_domain_ctrl():
    """Fig 5: Stage 65m Task 5 four single-domain controllers (P1 prior / P2 MPC / P3 online L=0) vs multi-domain b1_canon."""
    doms4 = ["cw_pushing", "cw_picking", "cw_stacking2", "fetch_slide"]
    t5 = {d: load_json(f"results/stage65m_seven/task5_ctrl_{d}_n32_s6501.json") for d in doms4}
    m8 = load_json("results/stage65m_seven/task6_p3_t6_all8_gmmv2_any_L0_b1_canon_n32_d8_s6501.json")

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.6))
    fig.suptitle(
        "图 5：Stage 65m 任务 5 四单域（65,536 根/域）控制器 P1/P2/P3 实测与多域 b1_canon 同口径对照（Seed 6501，n=32）",
        fontsize=13, fontweight="bold", y=0.99,
    )

    x = np.arange(len(doms4))
    dom_labels = [f"{DOM_ZH[d]}\n({t5[d]['codec_mode']})" for d in doms4]
    w = 0.20

    # Panel A: Any success rate
    ax = axes[0]
    p1_a = [t5[d]["P1_offline_prior"]["official_substep_any_success_rate"] * 100 for d in doms4]
    p2_a = [t5[d]["P2_prospective_mpc"]["official_substep_any_success_rate"] * 100 for d in doms4]
    p3_a = [t5[d]["P3_online_any_L0"]["official_substep_any_success_rate"] * 100 for d in doms4]
    m8_a = [m8["per_domain"][d]["official_substep_any_success_rate"] * 100 for d in doms4]
    b1 = ax.bar(x - 1.5 * w, p1_a, w, label="单域 P1 (离线先验)", color="#bdbdbd")
    b2 = ax.bar(x - 0.5 * w, p2_a, w, label="单域 P2 (前瞻 GMM-CEM)", color="#6baed6")
    b3 = ax.bar(x + 0.5 * w, p3_a, w, label="单域 P3 (在线双缓冲 L=0)", color="#2ca02c")
    b4 = ax.bar(x + 1.5 * w, m8_a, w, label="多域 b1_canon P3 (L=0)", color="#ff7f0e")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels, fontsize=8.3)
    ax.set_ylim(0, 94)
    ax.set_ylabel("官方子步曾达率 Any (%)")
    ax.set_title("(a) 官方 Any 成功率（单域 P1→P2→P3 vs 多域 P3）", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper left")

    # Panel B: Final & Native
    ax = axes[1]
    p3_fin = [t5[d]["P3_online_any_L0"]["official_final_success_rate"] * 100 for d in doms4]
    m8_fin = [m8["per_domain"][d]["official_final_success_rate"] * 100 for d in doms4]
    p3_nat = [t5[d]["P3_online_any_L0"]["official_native_primary_score"] * 100 for d in doms4]
    m8_nat = [m8["per_domain"][d]["official_native_primary_score"] * 100 for d in doms4]
    b1 = ax.bar(x - 1.5 * w, p3_fin, w, label="单域 P3 Final (%)", color="#1f77b4")
    b2 = ax.bar(x - 0.5 * w, m8_fin, w, label="多域 P3 Final (%)", color="#9ecae1")
    b3 = ax.bar(x + 0.5 * w, p3_nat, w, label="单域 P3 Native (%)", color="#756bb1")
    b4 = ax.bar(x + 1.5 * w, m8_nat, w, label="多域 P3 Native (%)", color="#bcbddc")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(x)
    ax.set_xticklabels([DOM_ZH[d] for d in doms4], fontsize=9)
    ax.set_ylim(0, 50)
    ax.set_ylabel("官方 Final / Native (%)")
    ax.set_title("(b) 单域 P3 vs 多域 P3（官方 Final 与 Native）", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper left", ncol=2)

    # Panel C: Official Return across P1 / P2 / P3 / Multi-domain P3
    ax = axes[2]
    p1_r = [t5[d]["P1_offline_prior"]["official_return_mean"] for d in doms4]
    p2_r = [t5[d]["P2_prospective_mpc"]["official_return_mean"] for d in doms4]
    p3_r = [t5[d]["P3_online_any_L0"]["official_return_mean"] for d in doms4]
    m8_r = [m8["per_domain"][d]["official_return_mean"] for d in doms4]
    b1 = ax.bar(x - 1.5 * w, p1_r, w, label="单域 P1 Return", color="#bdbdbd")
    b2 = ax.bar(x - 0.5 * w, p2_r, w, label="单域 P2 Return", color="#6baed6")
    b3 = ax.bar(x + 0.5 * w, p3_r, w, label="单域 P3 Return", color="#2ca02c")
    b4 = ax.bar(x + 1.5 * w, m8_r, w, label="多域 P3 Return", color="#ff7f0e")
    ax.axhline(0.0, color="black", linewidth=0.9)
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.45 if h >= 0 else -0.55
            ax.text(bar.get_x() + bar.get_width() / 2, h + dy, f"{h:+.1f}", ha="center", va=va, fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels([DOM_ZH[d] for d in doms4], fontsize=9)
    ax.set_ylim(-28, 10)
    ax.set_ylabel("官方平均回报 (Return)")
    ax.set_title("(c) 官方平均回报（Fetch滑推由 -23.6 → -9.7）", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, loc="lower left", ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_p = FIG_DIR / "fig5_t5_single_domain_p1p2p3_zh.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def write_source_manifest():
    rel_paths = [
        # Stage 65f P1 / P2 / P3
        "results/stage65f/p1_acmpc_b1_canon_full_ep50_s6501.json",
        "results/stage65f/p1_acmpc_b1_canon_full__noanc_ep50_s6501.json",
        "results/stage65f/p1_acmpc_b1_canon_full__z0con_ep50_s6501.json",
        "results/stage65f/p1_acmpc_cf_jepa_canon_20k_full_ep50_s6501.json",
        "results/stage65f/p1_acmpc_lewm_canon_full_ep50_s6501.json",
        "results/stage65f/p1_acmpc_fork_jepa_canon_full_ep50_s6501.json",
        "results/stage65f/p1_acmpc_semantic_hold_a0_full_ep50_s6501.json",
        "results/stage65f/p2_acmpc_b1_canon_full_ev48_s6501.json",
        "results/stage65f/p2_acmpc_b1_canon_full__noanc_ev48_s6501.json",
        "results/stage65f/p2_acmpc_b1_canon_full__kap_0p0_ev48_s6501.json",
        "results/stage65f/p2_acmpc_b1_canon_full__z0con_ev48_s6501.json",
        "results/stage65f/p2_acmpc_cf_jepa_canon_20k_full_ev48_s6501.json",
        "results/stage65f/p2_acmpc_lewm_canon_full_ev48_s6501.json",
        "results/stage65f/p2_acmpc_fork_jepa_canon_full_ev48_s6501.json",
        "results/stage65f/p2_acmpc_semantic_hold_a0_full_ev48_s6501.json",
        "results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json",
        "results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15__z0con_n32_off6000_on0_s6501.json",
        "results/stage65f/p3_acmpc_frozen_wm_swap_cf_jepa_canon_20k_full__phitb_0p15_n32_off6000_on0_s6501.json",
        "results/stage65f/p3_acmpc_frozen_wm_swap_lewm_canon_full__phitb_0p15_n32_off6000_on0_s6501.json",
        "results/stage65f/p3_acmpc_frozen_wm_swap_fork_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json",
        "results/stage65f/p3_acmpc_frozen_wm_swap_prior_only_full_n32_off6000_on0_s6501.json",
        "results/stage65f/p3_acmpc_frozen_wm_swap_semantic_hold_a0_full_n32_off6000_on0_s6501.json",
        "results/stage65f/p3_acmpc_online_closed_loop_b1_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json",
        "results/stage65f/p3_acmpc_online_closed_loop_cf_jepa_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json",
        "results/stage65f/p3_acmpc_online_closed_loop_prior_only_full_n32_off6000_on20000_s6501.json",
        # Stage 65i P1 / P2 / P3
        "results/stage65i_audit_ctrl/p1_clean_b1_canon_full_gmm_cem_ep50_d8_s6501.json",
        "results/stage65i_audit_ctrl/p1_clean_b1_canon_full_E3_kl0_ep50_d8_s6501.json",
        "results/stage65i_audit_ctrl/p1_clean_b1_canon_full_E4_kap005_ep50_d8_s6501.json",
        "results/stage65i_audit_ctrl/p1_clean_b1_canon_full_E6_notail_tail4_ep50_d4_s6501.json",
        "results/stage65i_audit_ctrl/p2_clean_b1_canon_full_gmm_cem_ev48_d8_s6501.json",
        "results/stage65i_audit_ctrl/p2_clean_b1_canon_full_E3_kl0_ev48_d8_s6501.json",
        "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json",
        "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E2_noanc_n32_d8_s6501.json",
        "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E3_kl0_n32_d8_s6501.json",
        "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E4_kap005_n32_d8_s6501.json",
        "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E6_notail_n32_d8_s6501.json",
        "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_n32_d8_s6501.json",
        "results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_gmm_cem_n32_d8_s6501.json",
        # Stage 65l WS2
        "results/stage65l_abduct_ctrl/ws2_p3_cw_4dof_fixed_b1_nodom_5xphys_20k_full_n32_s6501.json",
        "results/stage65l_abduct_ctrl/ws2_p3_cw_9dof_native_b1_nodom_5xphys_20k_full_n32_s6501.json",
        "results/stage65l_abduct_ctrl/ws2_p3_cw_4dof_plus_9dof_res_b1_nodom_5xphys_20k_full_n32_s6501.json",
        # Stage 65m Task 5 & Task 6
        "results/stage65m_seven/task5_ctrl_cw_pushing_n32_s6501.json",
        "results/stage65m_seven/task5_ctrl_cw_picking_n32_s6501.json",
        "results/stage65m_seven/task5_ctrl_cw_stacking2_n32_s6501.json",
        "results/stage65m_seven/task5_ctrl_fetch_slide_n32_s6501.json",
        "results/stage65m_seven/task6_p3_t6_cwp_gmmv2_diluted3072_L0_b1_canon_n32_d1_s6501.json",
        "results/stage65m_seven/task6_p3_t6_cwp_gmmv2_frozen_wm_L0_b1_canon_n32_d1_s6501.json",
        "results/stage65m_seven/task6_p3_t6_cwp_gmmv2_pure_online_L0_b1_canon_n32_d1_s6501.json",
        "results/stage65m_seven/task6_p3_t6_cwp_gmmv2_online_wm_L0_b1_canon_n32_d1_s6501.json",
        "results/stage65m_seven/task6_p3_t6_all8_gmmv2_any_L0_b1_canon_n32_d8_s6501.json",
    ]
    manifest = {"generated_at": "2026-12-29 +08", "files": {}}
    for rel in rel_paths:
        p = ROOT / rel
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            manifest["files"][rel] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "summary": d.get("summary", {k: d[k] for k in ("P1_offline_prior", "P2_prospective_mpc", "P3_online_any_L0") if k in d}),
            }
    ldef_p = ROOT / "results/stage65m_seven/task6_p3_t6_all8_gmmv2_any_Ldef_b1_canon_n32_d8_s6501.json"
    manifest["live_pending_arm"] = {
        "task6_all8_Ldef_json_exists": ldef_p.exists(),
        "log_file": "results/stage65m_seven/logs/t6_p3_all8_gmmv2_any_Ldef.log",
        "logged_domains": parse_ldef_log_progress("results/stage65m_seven/logs/t6_p3_all8_gmmv2_any_Ldef.log"),
    }
    m_p = OUT_DIR / "source_json_manifest.json"
    m_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return m_p


def main():
    outs = [
        fig1_cross_family_p1_p2_p3(),
        fig2_acmpc_ablations_and_cw_schemes(),
        fig3_task6_6b_6d_cwp(),
        fig4_all8_p3_and_L0_vs_Ldef(),
        fig5_task5_single_domain_ctrl(),
        write_source_manifest(),
    ]
    for p in outs:
        print(f"WROTE {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
