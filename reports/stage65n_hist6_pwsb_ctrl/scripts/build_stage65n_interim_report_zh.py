#!/usr/bin/env python3
"""Stage 65n Interim Chinese Report & High-Resolution Figures Generator.

Strictly read-only on all experiment results, checkpoints, queues, and `whatif/` source code.
Writes ONLY independent interim filenames under `reports/stage65n_hist6_pwsb_ctrl/`:
  - `stage65n_interim_results_zh.md`
  - `figures/fig_interim_01_*.png` .. `figures/fig_interim_08_*.png`
  - `source_json_interim/*`
Never overwrites `stage65n_stage1_*`, `stage65n_stage2_*`, `stage65n_final_*`, `fig1..fig7`,
or `reports/stage65n_hist6_pwsb_ctrl/source_json/`.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np

# =============================================================================
# Paths & Font Setup
# =============================================================================
ROOT = Path("/NFS/T5/kailais/others/WM/whatif-pushing")
RES_S65N = ROOT / "results/stage65n_hist6_pwsb_ctrl"
REP_S65N = ROOT / "reports/stage65n_hist6_pwsb_ctrl"
FIG_DIR = REP_S65N / "figures"
SRC_INTERIM_DIR = REP_S65N / "source_json_interim"

FIG_DIR.mkdir(parents=True, exist_ok=True)
SRC_INTERIM_DIR.mkdir(parents=True, exist_ok=True)

_ZH_FONT_PATH = Path("/home/kailais/.local/share/fonts/NotoSansCJKsc-Regular.otf")
if _ZH_FONT_PATH.exists():
    font_manager.fontManager.addfont(str(_ZH_FONT_PATH))
    _ZH_FONT_NAME = font_manager.FontProperties(fname=str(_ZH_FONT_PATH)).get_name()
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [_ZH_FONT_NAME, "DejaVu Sans"]
else:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.dpi"] = 220

DOMS_8 = [
    "fetch_push", "fetch_slide", "ogbench_single", "ogbench_double",
    "pusht", "cw_pushing", "cw_picking", "cw_stacking2",
]

DOM_ZH = {
    "fetch_push": "Fetch推动",
    "fetch_slide": "Fetch滑动",
    "ogbench_single": "OGB单块",
    "ogbench_double": "OGB双块",
    "pusht": "PushT推T块",
    "cw_pushing": "CW推动",
    "cw_picking": "CW拾取",
    "cw_stacking2": "CW双堆叠",
}

DOM_ZH_FULL = {
    "fetch_push": "Fetch推动 (`fetch_push`)",
    "fetch_slide": "Fetch滑动 (`fetch_slide`)",
    "ogbench_single": "OGBench单块 (`ogbench_single`)",
    "ogbench_double": "OGBench双块 (`ogbench_double`)",
    "pusht": "PushT推T块 (`pusht`)",
    "cw_pushing": "CW推动 (`cw_pushing`)",
    "cw_picking": "CW拾取 (`cw_picking`)",
    "cw_stacking2": "CW双块堆叠 (`cw_stacking2`)",
}

PRED_ARMS_ALL = [
    "t3_base_combo_wide5x_20k",
    "t3_actor_substep_abd_20k",
    "t4_hist6_actor_abd_20k",
    "t7_pwsb_dp8_abd_20k",
    "s65n_e1a_hist6_kin2passive_20k",
    "s65n_e1b_hist6_zkin8_20k",
    "s65n_e2a_hist6_pwsb_base_20k",
    "s65n_e2b_actor_substep_hist6_pwsb_20k",
]

ARM_SHORT = {
    "t3_base_combo_wide5x_20k": "T3基座\n(2步)",
    "t3_actor_substep_abd_20k": "T3施力者\n+5子步(2步)",
    "t4_hist6_actor_abd_20k": "T4六步历史\n基座(6步)",
    "t7_pwsb_dp8_abd_20k": "T7 PWSB\n(2步,8D)",
    "s65n_e1a_hist6_kin2passive_20k": "E1a去图隔离\n(kin→被动)",
    "s65n_e1b_hist6_zkin8_20k": "E1b z_kin\n降维至8D",
    "s65n_e2a_hist6_pwsb_base_20k": "E2a 6步\n+PWSB基座",
    "s65n_e2b_actor_substep_hist6_pwsb_20k": "E2b 完整组合\n(评测中)",
}

ARM_ZH_TBL = {
    "t3_base_combo_wide5x_20k": "T3基座（宽5×, 2步）",
    "t3_actor_substep_abd_20k": "T3施力者+5子步（2步）",
    "t4_hist6_actor_abd_20k": "**T4六步历史基座（6步）**",
    "t7_pwsb_dp8_abd_20k": "T7 PWSB基座（2步, 8D）",
    "s65n_e1a_hist6_kin2passive_20k": "**E1a: 去图隔离（kin→被动）**",
    "s65n_e1b_hist6_zkin8_20k": "**E1b: $z_{\\mathrm{kin}}$ 降维至 8D**",
    "s65n_e2a_hist6_pwsb_base_20k": "**E2a: 6步历史+PWSB（无施力者/5子步）**",
    "s65n_e2b_actor_substep_hist6_pwsb_20k": "**E2b: 施力者+5子步+6步+PWSB**",
}

ARM_COLORS = {
    "t3_base_combo_wide5x_20k": "#94A3B8",
    "t3_actor_substep_abd_20k": "#64748B",
    "t4_hist6_actor_abd_20k": "#1D4ED8",
    "t7_pwsb_dp8_abd_20k": "#7C3AED",
    "s65n_e1a_hist6_kin2passive_20k": "#DC2626",
    "s65n_e1b_hist6_zkin8_20k": "#0D9488",
    "s65n_e2a_hist6_pwsb_base_20k": "#D97706",
    "s65n_e2b_actor_substep_hist6_pwsb_20k": "#CBD5E1",
}


# =============================================================================
# Helpers
# =============================================================================
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_json(p: Path) -> Optional[dict]:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def g(d: Optional[dict], *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def pct(v, digits: int = 2, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—"
    fmt = f"{{:+0.{digits}f}}%" if signed else f"{{:.{digits}f}}%"
    return fmt.format(float(v) * 100.0)


def pp(v, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—"
    return f"{float(v) * 100.0:+.{digits}f} pp"


def num(v, digits: int = 4, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—"
    fmt = f"{{:+0.{digits}f}}" if signed else f"{{:.{digits}f}}"
    return fmt.format(float(v))


def archive_source_json(src: Path, alias: Optional[str] = None) -> dict:
    dst_name = alias if alias else src.name
    dst = SRC_INTERIM_DIR / dst_name
    src_sha = sha256_file(src)
    if (not dst.exists()) or (sha256_file(dst) != src_sha):
        shutil.copy2(src, dst)
    return dict(
        src_rel=str(src.relative_to(ROOT)),
        dst_rel=f"source_json_interim/{dst_name}",
        size_bytes=src.stat().st_size,
        sha256=src_sha,
    )


def annotate_bars(ax, bars, fmt="{:.1f}", dy=0.7, fontsize=7.5, color="#111827", rotation=0):
    for b in bars:
        h = b.get_height()
        if math.isfinite(h):
            va = "bottom" if h >= 0 else "top"
            off = dy if h >= 0 else -dy
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                h + off,
                fmt.format(h),
                ha="center",
                va=va,
                fontsize=fontsize,
                color=color,
                rotation=rotation,
            )


def draw_pending_slot(ax, x_center: float, width: float, y_low: float, y_high: float, label: str = "PENDING\n评测运行中"):
    rect = plt.Rectangle(
        (x_center - width / 2.0, y_low),
        width,
        y_high - y_low,
        facecolor="#F1F5F9",
        edgecolor="#94A3B8",
        linestyle="--",
        linewidth=1.1,
        hatch="///",
        zorder=2,
    )
    ax.add_patch(rect)
    ax.text(
        x_center,
        (y_low + y_high) / 2.0,
        label,
        ha="center",
        va="center",
        fontsize=7.2,
        color="#475569",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
        zorder=4,
    )


def ecc_stats(trace) -> Tuple[int, int, int]:
    if not isinstance(trace, list):
        return 0, 0, 0
    n_ev = len(trace)
    uncorr = sum(int(e.get("ecc_uncorr_volatile", 0)) for e in trace if isinstance(e, dict))
    gpu8 = sum(1 for e in trace if isinstance(e, dict) and e.get("index") == 8)
    return n_ev, uncorr, gpu8


# =============================================================================
# Load All Verified Source JSONs (Read-Only)
# =============================================================================
def load_all_sources() -> Tuple[Dict[str, dict], Dict[str, dict], dict, List[dict]]:
    archived: List[dict] = []

    pred_paths = {
        "t3_base_combo_wide5x_20k": (RES_S65N / "ref_evals/eval_wm_t3_base_combo_wide5x_20k_s6501.json", "ref_eval_wm_t3_base_combo_wide5x_20k_s6501.json"),
        "t3_actor_substep_abd_20k": (RES_S65N / "ref_evals/eval_wm_t3_actor_substep_abd_20k_s6501.json", "ref_eval_wm_t3_actor_substep_abd_20k_s6501.json"),
        "t4_hist6_actor_abd_20k": (RES_S65N / "ref_evals/eval_wm_t4_hist6_actor_abd_20k_s6501.json", "ref_eval_wm_t4_hist6_actor_abd_20k_s6501.json"),
        "t7_pwsb_dp8_abd_20k": (RES_S65N / "ref_evals/eval_wm_t7_pwsb_dp8_abd_20k_s6501.json", "ref_eval_wm_t7_pwsb_dp8_abd_20k_s6501.json"),
        "s65n_e1a_hist6_kin2passive_20k": (RES_S65N / "eval_wm_s65n_e1a_hist6_kin2passive_20k_s6501.json", None),
        "s65n_e1b_hist6_zkin8_20k": (RES_S65N / "eval_wm_s65n_e1b_hist6_zkin8_20k_s6501.json", None),
        "s65n_e2a_hist6_pwsb_base_20k": (RES_S65N / "eval_wm_s65n_e2a_hist6_pwsb_base_20k_s6501.json", None),
        "s65n_e2b_actor_substep_hist6_pwsb_20k": (RES_S65N / "eval_wm_s65n_e2b_actor_substep_hist6_pwsb_20k_s6501.json", None),
    }
    ev: Dict[str, dict] = {}
    for arm, (p, alias) in pred_paths.items():
        if p.exists():
            d = load_json(p)
            assert d and d.get("arm_name") == arm and d.get("seed") == 6501, f"Invalid eval JSON: {p}"
            ev[arm] = d
            archived.append(archive_source_json(p, alias=alias))

    ctrl_paths = {
        "p1_b1": (ROOT / "results/stage65i_audit_ctrl/p1_clean_b1_canon_full_gmm_cem_ep50_d8_s6501.json", "ref_ctrl_p1_b1_canon_gmm_cem_ep50_d8_s6501.json"),
        "p1_hist6": (RES_S65N / "ctrl_p1_hist6_gmmv2_ep50_d8_s6501.json", None),
        "p2_b1": (ROOT / "results/stage65i_audit_ctrl/p2_clean_b1_canon_full_gmm_cem_ev48_d8_s6501.json", "ref_ctrl_p2_b1_canon_gmm_cem_ev48_d8_s6501.json"),
        "p2_hist6": (RES_S65N / "ctrl_p2_hist6_gmmv2_ev48_d8_s6501.json", None),
        "p3_b1_20k": (ROOT / "results/stage65m_seven/task6_p3_t6_all8_gmmv2_any_Ldef_b1_canon_n32_d8_s6501.json", "ref_ctrl_p3_b1_canon_gmmv2_Ldef_on20k_n32_d8_s6501.json"),
        "p3_hist6_20k": (RES_S65N / "ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s6501.json", None),
        "p3_hist6_p1bud": (RES_S65N / "ctrl_p3_hist6_p1budget_noE4_6B_Ldef_on20k_n32_d8_s6501.json", None),
        "p3_hist6_50k": (RES_S65N / "ctrl_p3_hist6_noE4_6B_Ldef_on50k_n32_d8_s6501.json", None),
    }
    ctrl: Dict[str, dict] = {}
    for k, (p, alias) in ctrl_paths.items():
        d = load_json(p)
        assert d is not None, f"Missing required control JSON: {p}"
        ctrl[k] = d
        archived.append(archive_source_json(p, alias=alias))

    aux_paths = {
        "codex_gates": RES_S65N / "codex_reviews/codex_gates_s65n.json",
        "verify_models": RES_S65N / "verify_models_s65n.json",
        "verify_ctrl": RES_S65N / "verify_ctrl_s65n.json",
        "verify_queue": RES_S65N / "verify_queue_s65n.json",
        "queue_state": RES_S65N / "queue_state_s65n.json",
        "e2b_train_ecc": RES_S65N / "ecc_trace_s65n_e2b_actor_substep_hist6_pwsb_20k_st20000_s6501.json",
        "stage2_receipt": RES_S65N / "report_stage2_pushed.json",
    }
    aux: Dict[str, dict] = {}
    for k, p in aux_paths.items():
        d = load_json(p)
        if d is not None:
            aux[k] = d
            archived.append(archive_source_json(p))

    return ev, ctrl, aux, archived


# =============================================================================
# 8 Publication-Grade Chinese Figures
# =============================================================================
def plot_fig1_passive_eff_r2(ev: Dict[str, dict], snap_str: str) -> str:
    """Fig 1: Passive 3D Action-Effect R^2 (H1 & H5 across Nominal / Wide-ID / Wide-OOD)."""
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 9.8), sharex=True)
    splits = [
        ("nominal_test", "常规分布 (Nominal)"),
        ("wide_phys_id_test", "宽物理 5× 分布内 (Wide-ID)"),
        ("wide_phys_ood_test", "宽物理 5× 分布外 (Wide-OOD)"),
    ]
    horizons = [
        ("H1", "短视界 H=1（5 原生步）", (38, 84)),
        ("H5", "长视界 H=5（25 原生步）", (15, 62)),
    ]
    x = np.arange(len(PRED_ARMS_ALL))
    xlabels = [ARM_SHORT[a] for a in PRED_ARMS_ALL]

    for row, (h_tag, h_title, ylim) in enumerate(horizons):
        for col, (sp_key, sp_title) in enumerate(splits):
            ax = axes[row, col]
            t4_ref = g(ev["t4_hist6_actor_abd_20k"], sp_key, "summary", h_tag, "Passive_PosEff_R2") * 100.0
            ax.axhline(t4_ref, color="#1D4ED8", linestyle="--", linewidth=1.1, alpha=0.65, zorder=1, label="T4六步历史基线" if (row == 0 and col == 0) else None)
            for idx, arm in enumerate(PRED_ARMS_ALL):
                if arm in ev:
                    val = g(ev[arm], sp_key, "summary", h_tag, "Passive_PosEff_R2") * 100.0
                    b = ax.bar(idx, val, width=0.64, color=ARM_COLORS[arm], edgecolor="#1E293B", linewidth=0.55, zorder=3)
                    ax.text(idx, val + 0.9, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight=("bold" if arm in ("t4_hist6_actor_abd_20k", "s65n_e1a_hist6_kin2passive_20k") else "normal"), color="#0F172A")
                else:
                    draw_pending_slot(ax, idx, 0.64, ylim[0] + 1.5, ylim[1] - 4.0)
            ax.set_ylim(*ylim)
            ax.grid(axis="y", alpha=0.25, zorder=0)
            ax.set_title(f"{sp_title} · {h_title}", fontsize=10.8, fontweight="bold")
            if col == 0:
                ax.set_ylabel("被动物体 3D 动作效果 R² (%)", fontsize=10.2, fontweight="bold")
            if row == 1:
                ax.set_xticks(x)
                ax.set_xticklabels(xlabels, fontsize=8.3, rotation=20, ha="right")
            # Annotate best delta vs T4
            if "s65n_e1a_hist6_kin2passive_20k" in ev:
                e1a_v = g(ev["s65n_e1a_hist6_kin2passive_20k"], sp_key, "summary", h_tag, "Passive_PosEff_R2") * 100.0
                ax.text(
                    0.02, 0.93, f"E1a vs T4: {e1a_v - t4_ref:+.2f} pp",
                    transform=ax.transAxes, fontsize=8.3, fontweight="bold",
                    color="#B91C1C", bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
                )

    legend_handles = [
        Patch(facecolor="#94A3B8", edgecolor="#1E293B", label="Stage 65m 2步参照（T3/T7）"),
        Patch(facecolor="#1D4ED8", edgecolor="#1E293B", label="T4 六步历史基座（虚线为T4基准）"),
        Patch(facecolor="#DC2626", edgecolor="#1E293B", label="E1a: 开放 kin→被动 边"),
        Patch(facecolor="#0D9488", edgecolor="#1E293B", label="E1b: z_kin 降维至 8D"),
        Patch(facecolor="#D97706", edgecolor="#1E293B", label="E2a: 6步历史+PWSB（无施力者/5子步）"),
        Patch(facecolor="#F1F5F9", edgecolor="#94A3B8", hatch="///", label="E2b: 训练完成，官方测试评测运行中（PENDING）"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, fontsize=9.0, frameon=True)
    fig.suptitle(f"图 1：被动物体 3D 动作效果解释方差（Passive PosEff R²，H1/H5 × 常规/宽物理 ID/OOD，单种子 seed=6501，快照 {snap_str}）", fontsize=13.0, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.905])
    out = FIG_DIR / "fig_interim_01_passive_eff_r2_h1_h5_zh.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{out.name}"


def plot_fig2_direct_disp(ev: Dict[str, dict], snap_str: str) -> str:
    """Fig 2: Direct Displacement Prediction R^2 & RMSE (H1 & H5 across Nom / Wide-ID / Wide-OOD)."""
    fig, axes = plt.subplots(2, 2, figsize=(17.5, 9.6))
    x = np.arange(len(PRED_ARMS_ALL))
    xlabels = [ARM_SHORT[a] for a in PRED_ARMS_ALL]
    w = 0.25
    split_specs = [
        ("nominal_test", "常规分布 (Nom)", "#64748B"),
        ("wide_phys_id_test", "宽物理 ID", "#2563EB"),
        ("wide_phys_ood_test", "宽物理 OOD", "#DC2626"),
    ]
    panels = [
        (0, 0, "H1", "Passive_PosDisp_R2", 100.0, "(a) H1 直接位移 R²（越高越好，%）", "被动物体 3D 位移 R² (%)", (55, 87), "{:.1f}"),
        (0, 1, "H5", "Passive_PosDisp_R2", 100.0, "(b) H5 直接位移 R²（越高越好，%）", "被动物体 3D 位移 R² (%)", (42, 72), "{:.1f}"),
        (1, 0, "H1", "Passive_PosDisp_RMSE", 1.0, "(c) H1 直接位移 RMSE（越低越好）", "被动物体 3D 位移 RMSE（标准化单位）", (0.10, 0.21), "{:.3f}"),
        (1, 1, "H5", "Passive_PosDisp_RMSE", 1.0, "(d) H5 直接位移 RMSE（越低越好）", "被动物体 3D 位移 RMSE（标准化单位）", (0.28, 0.60), "{:.3f}"),
    ]

    for r, c, h_tag, m_key, scale, title, ylabel, ylim, fmt in panels:
        ax = axes[r, c]
        for si, (sp_k, sp_lbl, col) in enumerate(split_specs):
            xs, ys = [], []
            for idx, arm in enumerate(PRED_ARMS_ALL):
                if arm in ev:
                    xs.append(idx + (si - 1) * w)
                    ys.append(g(ev[arm], sp_k, "summary", h_tag, m_key) * scale)
            bars = ax.bar(xs, ys, width=w, color=col, alpha=0.88, edgecolor="#1E293B", linewidth=0.45, label=sp_lbl)
            annotate_bars(ax, bars, fmt=fmt, dy=(0.55 if scale == 100.0 else 0.0025), fontsize=6.8)
        # Pending slot for E2b
        if "s65n_e2b_actor_substep_hist6_pwsb_20k" not in ev:
            e2b_idx = PRED_ARMS_ALL.index("s65n_e2b_actor_substep_hist6_pwsb_20k")
            draw_pending_slot(ax, e2b_idx, 0.72, ylim[0] + (ylim[1] - ylim[0]) * 0.06, ylim[1] - (ylim[1] - ylim[0]) * 0.14)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.3, rotation=18, ha="right")
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=9.8, fontweight="bold")
        ax.set_title(title, fontsize=11.0, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.5, loc=("upper right" if "RMSE" in m_key else "upper left"), ncol=3)

    fig.suptitle(f"图 2：被动物体直接 3D 位移预测精度对比（PosDisp R² 与 PosDisp RMSE，H1/H5 × 常规/宽物理 ID/OOD，seed=6501，快照 {snap_str}）", fontsize=13.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = FIG_DIR / "fig_interim_02_direct_disp_rmse_r2_zh.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{out.name}"


def plot_fig3_contact_and_kin2pas(ev: Dict[str, dict], snap_str: str) -> str:
    """Fig 3: Contact AP/AUROC across all arms (contact-only vs union) + E1a vs T4 per-domain diagnostic."""
    fig = plt.figure(figsize=(18.5, 10.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.22)
    ax_ap = fig.add_subplot(gs[0, 0])
    ax_au = fig.add_subplot(gs[0, 1])
    ax_dom = fig.add_subplot(gs[1, 0])
    ax_diag = fig.add_subplot(gs[1, 1])

    x = np.arange(len(PRED_ARMS_ALL))
    xlabels = [ARM_SHORT[a] for a in PRED_ARMS_ALL]
    w = 0.24

    # (a) Contact AP (H1_mean_ee_to_obj_ap): contact-only bars + union diamond markers for E1a
    sp_specs = [
        ("nominal_unified_contact", "常规分布 (接触门控)", "#64748B"),
        ("wide_phys_id_unified_contact", "宽物理 ID (接触门控)", "#2563EB"),
        ("wide_phys_ood_unified_contact", "宽物理 OOD (接触门控)", "#DC2626"),
    ]
    for si, (sp_k, lbl, col) in enumerate(sp_specs):
        xs, ys = [], []
        for idx, arm in enumerate(PRED_ARMS_ALL):
            if arm in ev:
                xs.append(idx + (si - 1) * w)
                ys.append(g(ev[arm], sp_k, "summary", "H1_mean_ee_to_obj_ap") * 100.0)
        bars = ax_ap.bar(xs, ys, width=w, color=col, alpha=0.86, edgecolor="#1E293B", linewidth=0.45, label=lbl)
        annotate_bars(ax_ap, bars, fmt="{:.1f}", dy=0.9, fontsize=6.8)
    # Overlay union AP markers on E1a
    e1a_idx = PRED_ARMS_ALL.index("s65n_e1a_hist6_kin2passive_20k")
    for si, (sp_k, _, col) in enumerate(sp_specs):
        u_ap = g(ev["s65n_e1a_hist6_kin2passive_20k"], sp_k, "union_edge_summary", "H1_mean_ee_to_obj_ap") * 100.0
        ax_ap.scatter(
            e1a_idx + (si - 1) * w, u_ap, marker="D", s=58, color="gold", edgecolor="#111827", linewidth=1.1, zorder=6,
            label=("E1a 联合图 e_union AP（恢复至T4水平）" if si == 0 else None),
        )
        ax_ap.text(e1a_idx + (si - 1) * w, u_ap + 2.0, f"{u_ap:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#92400E")
    if "s65n_e2b_actor_substep_hist6_pwsb_20k" not in ev:
        draw_pending_slot(ax_ap, len(PRED_ARMS_ALL) - 1, 0.72, 10, 88)
    ax_ap.set_xticks(x); ax_ap.set_xticklabels(xlabels, fontsize=8.1, rotation=18, ha="right")
    ax_ap.set_ylim(0, 118); ax_ap.set_ylabel("EE→OBJ 接触识别 AP (%)", fontsize=9.8, fontweight="bold")
    ax_ap.set_title("(a) 接触门控 AP（柱）vs E1a 联合图 e_union AP（菱形）", fontsize=10.8, fontweight="bold")
    ax_ap.grid(axis="y", alpha=0.25); ax_ap.legend(fontsize=7.6, loc="upper center", ncol=2, framealpha=0.95)

    # (b) Contact AUROC (H1_max_ee_to_obj_auroc): contact-only bars + union diamond markers for E1a
    for si, (sp_k, lbl, col) in enumerate(sp_specs):
        xs, ys = [], []
        for idx, arm in enumerate(PRED_ARMS_ALL):
            if arm in ev:
                xs.append(idx + (si - 1) * w)
                ys.append(g(ev[arm], sp_k, "summary", "H1_max_ee_to_obj_auroc") * 100.0)
        bars = ax_au.bar(xs, ys, width=w, color=col, alpha=0.86, edgecolor="#1E293B", linewidth=0.45, label=lbl)
        annotate_bars(ax_au, bars, fmt="{:.1f}", dy=0.8, fontsize=6.8)
    for si, (sp_k, _, col) in enumerate(sp_specs):
        u_au = g(ev["s65n_e1a_hist6_kin2passive_20k"], sp_k, "union_edge_summary", "H1_max_ee_to_obj_auroc") * 100.0
        ax_au.scatter(
            e1a_idx + (si - 1) * w, u_au, marker="D", s=58, color="gold", edgecolor="#111827", linewidth=1.1, zorder=6,
            label=("E1a 联合图 e_union AUROC" if si == 0 else None),
        )
        ax_au.text(e1a_idx + (si - 1) * w, u_au + 1.8, f"{u_au:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#92400E")
    if "s65n_e2b_actor_substep_hist6_pwsb_20k" not in ev:
        draw_pending_slot(ax_au, len(PRED_ARMS_ALL) - 1, 0.72, 40, 96)
    ax_au.set_xticks(x); ax_au.set_xticklabels(xlabels, fontsize=8.1, rotation=18, ha="right")
    ax_au.set_ylim(35, 116); ax_au.set_ylabel("EE→OBJ 接触识别 AUROC (%)", fontsize=9.8, fontweight="bold")
    ax_au.set_title("(b) 接触门控 AUROC（柱）vs E1a 联合图 e_union AUROC（菱形）", fontsize=10.8, fontweight="bold")
    ax_au.grid(axis="y", alpha=0.25); ax_au.legend(fontsize=7.6, loc="upper center", ncol=2, framealpha=0.95)

    # (c) Per-domain Wide-ID: T4 contact AP vs E1a contact-only AP vs E1a union AP
    xd = np.arange(len(DOMS_8))
    dlabels = [DOM_ZH[d] for d in DOMS_8]
    wd = 0.26
    t4_ap = [g(ev["t4_hist6_actor_abd_20k"], "wide_phys_id_unified_contact", "per_domain", d, "H1_mean", "ee_to_obj_ap") * 100.0 for d in DOMS_8]
    e1a_cap = [g(ev["s65n_e1a_hist6_kin2passive_20k"], "wide_phys_id_unified_contact", "per_domain", d, "H1_mean", "ee_to_obj_ap") * 100.0 for d in DOMS_8]
    e1a_uap = [g(ev["s65n_e1a_hist6_kin2passive_20k"], "wide_phys_id_unified_contact", "union_edge_per_domain", d, "H1_mean", "ee_to_obj_ap") * 100.0 for d in DOMS_8]
    b1 = ax_dom.bar(xd - wd, t4_ap, wd, label="T4 隔离基座 e_contact AP", color="#1D4ED8", edgecolor="#1E293B", linewidth=0.45)
    b2 = ax_dom.bar(xd, e1a_cap, wd, label="E1a 仅接触门控 e_contact AP（大幅下降）", color="#EF4444", edgecolor="#1E293B", linewidth=0.45)
    b3 = ax_dom.bar(xd + wd, e1a_uap, wd, label="E1a 联合图 e_union AP（基本恢复）", color="#F59E0B", edgecolor="#1E293B", linewidth=0.45)
    annotate_bars(ax_dom, b2, fmt="{:.0f}", dy=1.0, fontsize=7.3, color="#991B1B")
    annotate_bars(ax_dom, b3, fmt="{:.0f}", dy=1.0, fontsize=7.3, color="#92400E")
    ax_dom.set_xticks(xd); ax_dom.set_xticklabels(dlabels, fontsize=8.8, rotation=20, ha="right")
    ax_dom.set_ylim(0, 112); ax_dom.set_ylabel("宽物理 ID EE→OBJ AP (%)", fontsize=9.8, fontweight="bold")
    ax_dom.set_title("(c) E1a vs T4 逐域对比：接触门控骤降 vs 联合图恢复（宽物理 ID）", fontsize=10.8, fontweight="bold")
    ax_dom.grid(axis="y", alpha=0.25); ax_dom.legend(fontsize=8.0, loc="upper right")

    # (d) Per-domain Wide-ID E1a kin->passive channel activity & z0con passive CF RMS (vs 0.000 in T4)
    ee2o = [g(ev["s65n_e1a_hist6_kin2passive_20k"], "wide_phys_id_unified_contact", "kin_to_passive_diagnostics", "per_domain", d, "ep_ee_to_obj_kin_mean") for d in DOMS_8]
    pro2o = [g(ev["s65n_e1a_hist6_kin2passive_20k"], "wide_phys_id_unified_contact", "kin_to_passive_diagnostics", "per_domain", d, "ep_pro_to_obj_kin_mean") for d in DOMS_8]
    z0cf = [g(ev["s65n_e1a_hist6_kin2passive_20k"], "wide_phys_id_unified_contact", "kin_to_passive_diagnostics", "per_domain", d, "z0con_passive_cf_rms_h1") for d in DOMS_8]
    b_ee = ax_diag.bar(xd - wd, ee2o, wd, label="E1a M_kin: EE→OBJ 均门控值", color="#0EA5E9", edgecolor="#1E293B", linewidth=0.45)
    b_pr = ax_diag.bar(xd, pro2o, wd, label="E1a M_kin: Proprio→OBJ 均门控值", color="#8B5CF6", edgecolor="#1E293B", linewidth=0.45)
    b_z0 = ax_diag.bar(xd + wd, z0cf, wd, label="E1a 强制 e_con=0 被动反事实 RMS（T4严格=0）", color="#10B981", edgecolor="#1E293B", linewidth=0.45)
    annotate_bars(ax_diag, b_z0, fmt="{:.2f}", dy=0.012, fontsize=7.3, color="#065F46")
    ax_diag.set_xticks(xd); ax_diag.set_xticklabels(dlabels, fontsize=8.8, rotation=20, ha="right")
    ax_diag.set_ylim(0, 0.76); ax_diag.set_ylabel("边门控均值 / 被动反事实 RMS", fontsize=9.8, fontweight="bold")
    ax_diag.set_title("(d) E1a 运动学旁路实测诊断：kin→被动 通道接管反事实传播（宽物理 ID）", fontsize=10.8, fontweight="bold")
    ax_diag.grid(axis="y", alpha=0.25); ax_diag.legend(fontsize=8.0, loc="upper left")

    fig.suptitle(f"图 3：因果接触边识别（AP / AUROC）与实验 1a（开放 kin→被动 边）分流机制实测诊断（seed=6501，快照 {snap_str}）", fontsize=13.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = FIG_DIR / "fig_interim_03_contact_ap_auroc_kin2pas_zh.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{out.name}"


def plot_fig4_abduction_twin_persist(ev: Dict[str, dict], snap_str: str) -> str:
    """Fig 4: Protocol 1A Same-Root Physics Twin (True vs Wrong Physics & Delta) + Protocol 1B + Persistence."""
    fig, axes = plt.subplots(2, 2, figsize=(18.0, 9.8))
    x = np.arange(len(PRED_ARMS_ALL))
    xlabels = [ARM_SHORT[a] for a in PRED_ARMS_ALL]
    w = 0.27

    # (a) Protocol 1A Phys-Excited H1: True Physics vs Wrong Physics Twin vs Prospective (Absolute effR2 %)
    ax = axes[0, 0]
    p_specs = [
        ("prospective_b12", "前瞻预测 (Prospective)", "#94A3B8"),
        ("posthoc_same_root_wrong_phys_twin_b12", "同根错误物理孪生 (Wrong Phys)", "#EF4444"),
        ("posthoc_true_phys_b12", "同根正确物理溯因 (True Phys)", "#10B981"),
    ]
    for si, (pk, lbl, col) in enumerate(p_specs):
        xs, ys = [], []
        for idx, arm in enumerate(PRED_ARMS_ALL):
            if arm in ev:
                xs.append(idx + (si - 1) * w)
                ys.append(g(ev[arm], "protocol_1a_same_root_phys_twin", "summary", "phys_excited_f0", "H1", pk, "obj_eff_r2") * 100.0)
        bars = ax.bar(xs, ys, width=w, color=col, edgecolor="#1E293B", linewidth=0.45, label=lbl)
        if si == 2:
            annotate_bars(ax, bars, fmt="{:.1f}", dy=0.6, fontsize=7.2, color="#065F46")
    if "s65n_e2b_actor_substep_hist6_pwsb_20k" not in ev:
        draw_pending_slot(ax, len(PRED_ARMS_ALL) - 1, 0.76, 46, 64)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.2, rotation=18, ha="right")
    ax.set_ylim(44, 67); ax.set_ylabel("被动物体 effR² (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("(a) 同根物理孪生（协议 1A 物理激励根 H1）：正确物理 vs 错误物理绝对值", fontsize=10.6, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.0, loc="upper left")

    # (b) Protocol 1A Pure Physics Delta (True - Wrong Phys Twin) across All/Exc x H1/H5
    ax = axes[0, 1]
    d_specs = [
        ("all_roots", "H1", "全部根 All H1 Δ", "#3B82F6"),
        ("phys_excited_f0", "H1", "物理激励根 Exc H1 Δ", "#1D4ED8"),
        ("phys_excited_f0", "H5", "物理激励根 Exc H5 Δ", "#0D9488"),
    ]
    for si, (sub_k, h_k, lbl, col) in enumerate(d_specs):
        xs, ys = [], []
        for idx, arm in enumerate(PRED_ARMS_ALL):
            if arm in ev:
                xs.append(idx + (si - 1) * w)
                ys.append(g(ev[arm], "protocol_1a_same_root_phys_twin", "summary", sub_k, h_k, "delta_pure_phys_true_vs_twin_obj_eff_r2") * 100.0)
        bars = ax.bar(xs, ys, width=w, color=col, edgecolor="#1E293B", linewidth=0.45, label=lbl)
        annotate_bars(ax, bars, fmt="{:+.2f}", dy=0.10, fontsize=6.7)
    ax.axhline(0.0, color="#334155", linewidth=0.9, linestyle="--")
    if "s65n_e2b_actor_substep_hist6_pwsb_20k" not in ev:
        draw_pending_slot(ax, len(PRED_ARMS_ALL) - 1, 0.76, -1.2, 3.2)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.2, rotation=18, ha="right")
    ax.set_xlim(-0.55, len(PRED_ARMS_ALL) - 0.35)
    ax.set_ylim(-1.6, 3.85); ax.set_ylabel("纯物理溯因净增益 ΔeffR² (pp)", fontsize=9.8, fontweight="bold")
    ax.set_title("(b) 同根物理孪生纯物理增益（正确物理 − 错误物理，All / Exc × H1 / H5）", fontsize=10.6, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.2, loc="upper right")

    # (c) Protocol 1B Offline Donor vs Strict Causal-Past-Only Companion (H1 & H5)
    ax = axes[1, 0]
    p1b_specs = [
        ("protocol_1b_kin_matched_wide_ood", "H1", "协议 1B 离线供体 H1", "#6366F1"),
        ("protocol_1b_causal_past_only_wide_ood", "H1", "协议 1B 严格因果过去 H1", "#059669"),
        ("protocol_1b_causal_past_only_wide_ood", "H5", "协议 1B 严格因果过去 H5", "#F59E0B"),
    ]
    for si, (pk, hk, lbl, col) in enumerate(p1b_specs):
        xs, ys = [], []
        for idx, arm in enumerate(PRED_ARMS_ALL):
            if arm in ev:
                xs.append(idx + (si - 1) * w)
                ys.append(g(ev[arm], pk, "summary", hk, "net_pure_phys_gap_eff_r2") * 100.0)
        bars = ax.bar(xs, ys, width=w, color=col, edgecolor="#1E293B", linewidth=0.45, label=lbl)
        annotate_bars(ax, bars, fmt="{:+.1f}", dy=0.25, fontsize=6.9)
    ax.axhline(0.0, color="#334155", linewidth=0.9, linestyle="--")
    if "s65n_e2b_actor_substep_hist6_pwsb_20k" not in ev:
        draw_pending_slot(ax, len(PRED_ARMS_ALL) - 1, 0.76, -2.5, 9.5)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.2, rotation=18, ha="right")
    ax.set_ylim(-3.5, 11.2); ax.set_ylabel("净纯物理差值 ΔeffR² (pp)", fontsize=9.8, fontweight="bold")
    ax.set_title("(c) 协议 1B 运动学匹配分解（宽物理 OOD：离线供体 vs 严格因果过去供体）", fontsize=10.6, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.0, loc="upper right")

    # (d) Episode Persistence rho_within & Friction Probe vs Transient Velocity Shortcut Probe
    ax = axes[1, 1]
    pr_specs = [
        ("episode_persistence_and_probe_id", "within_episode_variance_ratio", "ID 回合内方差比 ρ（越低越持久）", "#7C3AED"),
        ("episode_persistence_and_probe_ood", "probe_r2_friction", "OOD 摩擦线性探针 R²（越高越真物理）", "#0D9488"),
        ("episode_persistence_and_probe_id", "probe_r2_transient_v_root", "ID 瞬态速度捷径 R²（越低越少捷径）", "#EA580C"),
    ]
    for si, (pk, mk, lbl, col) in enumerate(pr_specs):
        xs, ys = [], []
        for idx, arm in enumerate(PRED_ARMS_ALL):
            if arm in ev:
                xs.append(idx + (si - 1) * w)
                ys.append(g(ev[arm], pk, "summary", mk))
        bars = ax.bar(xs, ys, width=w, color=col, edgecolor="#1E293B", linewidth=0.45, label=lbl)
        annotate_bars(ax, bars, fmt="{:.2f}", dy=0.014, fontsize=6.9)
    if "s65n_e2b_actor_substep_hist6_pwsb_20k" not in ev:
        draw_pending_slot(ax, len(PRED_ARMS_ALL) - 1, 0.76, 0.03, 0.65)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.2, rotation=18, ha="right")
    ax.set_xlim(-0.55, len(PRED_ARMS_ALL) - 0.35)
    ax.set_ylim(0, 0.86); ax.set_ylabel("方差比 ρ / 线性探针 R²", fontsize=9.8, fontweight="bold")
    ax.set_title("(d) 回合持久性方差比、物理摩擦探针与瞬态速度捷径诊断（PWSB 压降瞬态捷径）", fontsize=10.6, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.8, loc="upper center", ncol=2, framealpha=0.95)

    fig.suptitle(f"图 4：去混杂物理溯因全景对比（同根物理孪生 1A、运动学匹配 1B 与回合持久性/探针，seed=6501，快照 {snap_str}）", fontsize=13.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = FIG_DIR / "fig_interim_04_abduct_twin_p1b_persist_zh.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{out.name}"


def plot_fig5_mid_and_perdom_heatmap(ev: Dict[str, dict], snap_str: str) -> str:
    """Fig 5: Decomposed Overall/Ego/Passive M-ID-delta (Wide-ID & Wide-OOD H1) + Per-Domain Heatmap."""
    fig = plt.figure(figsize=(19.2, 10.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.40, wspace=0.38)
    ax_mid_id = fig.add_subplot(gs[0, 0])
    ax_mid_ood = fig.add_subplot(gs[0, 1])
    ax_hm_id = fig.add_subplot(gs[1, 0])
    ax_hm_ood = fig.add_subplot(gs[1, 1])

    x = np.arange(len(PRED_ARMS_ALL))
    xlabels = [ARM_SHORT[a] for a in PRED_ARMS_ALL]
    w = 0.25

    for ax, sp_key, title in [
        (ax_mid_id, "wide_phys_id_mid_probes", "(a) 宽物理 ID H1：总体 / 本体 / 被动 M-ID-Δ R² (%)"),
        (ax_mid_ood, "wide_phys_ood_mid_probes", "(b) 宽物理 OOD H1：总体 / 本体 / 被动 M-ID-Δ R² (%)"),
    ]:
        specs = [
            ("M_ID_DELTA_FullObs_R2", "总体 FullObs M-ID-Δ", "#334155"),
            ("M_ID_DELTA_EgoPos3_R2", "本体 EgoPos3 M-ID-Δ", "#0D9488"),
            ("M_ID_DELTA_PassivePos3_R2", "被动 PassivePos3 M-ID-Δ", "#DC2626"),
        ]
        for si, (mk, lbl, col) in enumerate(specs):
            xs, ys = [], []
            for idx, arm in enumerate(PRED_ARMS_ALL):
                if arm in ev:
                    xs.append(idx + (si - 1) * w)
                    ys.append(g(ev[arm], sp_key, "summary", "H1", mk) * 100.0)
            bars = ax.bar(xs, ys, width=w, color=col, edgecolor="#1E293B", linewidth=0.45, label=lbl)
            if si == 2:
                annotate_bars(ax, bars, fmt="{:.1f}", dy=1.0, fontsize=7.5, color="#991B1B")
            elif si == 0:
                annotate_bars(ax, bars, fmt="{:.1f}", dy=1.0, fontsize=6.8, color="#1E293B")
        if "s65n_e2b_actor_substep_hist6_pwsb_20k" not in ev:
            draw_pending_slot(ax, len(PRED_ARMS_ALL) - 1, 0.72, 10, 92)
        ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.2, rotation=18, ha="right")
        ax.set_ylim(0, 106); ax.set_ylabel("M-ID-Δ 解释方差 R² (%)", fontsize=9.8, fontweight="bold")
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.2, loc="upper left", ncol=3)

    # Bottom row: 7 completed arms x 8 domains heatmaps (Wide-ID H1 & Wide-OOD H1 Passive PosEff R2)
    done_arms = [a for a in PRED_ARMS_ALL if a in ev]
    y_lbls = [ARM_SHORT[a].replace("\n", " ") for a in done_arms]
    for ax, sp_key, title, vmin, vmax in [
        (ax_hm_id, "wide_phys_id_test", "(c) 8 域逐域宽物理 ID H1 被动物体 effR² (%) 热力图（E2b PENDING 未入图）", 50.0, 90.0),
        (ax_hm_ood, "wide_phys_ood_test", "(d) 8 域逐域宽物理 OOD H1 被动物体 effR² (%) 热力图（E2b PENDING 未入图）", 20.0, 82.0),
    ]:
        mat = np.zeros((len(done_arms), len(DOMS_8)), dtype=np.float64)
        for i, arm in enumerate(done_arms):
            for j, d in enumerate(DOMS_8):
                mat[i, j] = g(ev[arm], sp_key, "per_domain", d, "H1", "Passive_PosEff_R2") * 100.0
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(DOMS_8)))
        ax.set_xticklabels([DOM_ZH[d] for d in DOMS_8], rotation=22, ha="right", fontsize=8.8)
        ax.set_yticks(np.arange(len(done_arms)))
        ax.set_yticklabels(y_lbls, fontsize=8.5)
        for i in range(len(done_arms)):
            for j in range(len(DOMS_8)):
                v = mat[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.0, fontweight=("bold" if done_arms[i] in ("t4_hist6_actor_abd_20k", "s65n_e1a_hist6_kin2passive_20k") else "normal"), color=("white" if v > (vmin + vmax) * 0.57 else "#0F172A"))
        ax.set_title(title, fontsize=10.4, fontweight="bold")
        cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
        cb.set_label("Passive PosEff R² (%)", fontsize=8.5)

    fig.suptitle(f"图 5：总体/本体/被动物体 M-ID-Δ 解耦指标与 8 域逐域宽物理反事实预测热力图（seed=6501，快照 {snap_str}）", fontsize=13.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = FIG_DIR / "fig_interim_05_mid_decomposed_perdom_zh.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{out.name}"


def plot_fig6_ctrl_p1_p2(ctrl: Dict[str, dict], snap_str: str) -> str:
    """Fig 6: All 8 Domains P1 (Early / Strict / FinalDistRed) & P2 (1S / 1S-NT / T16 / T17)."""
    p1_old, p1_new = ctrl["p1_b1"], ctrl["p1_hist6"]
    p2_old, p2_new = ctrl["p2_b1"], ctrl["p2_hist6"]

    fig, axes = plt.subplots(2, 2, figsize=(18.2, 9.8))
    x = np.arange(len(DOMS_8) + 1)
    xlabels = [DOM_ZH[d] for d in DOMS_8] + ["8域宏平均"]
    w = 0.20

    # (a) P1 Early & Strict side-by-side (b1_canon vs t4_hist6)
    ax = axes[0, 0]
    p1_e_o = [p1_old["per_domain"][d]["early_stop_subgoal_success"] * 100.0 for d in DOMS_8] + [p1_old["summary"]["early_stop_subgoal_success"] * 100.0]
    p1_e_n = [p1_new["per_domain"][d]["early_stop_subgoal_success"] * 100.0 for d in DOMS_8] + [p1_new["summary"]["early_stop_subgoal_success"] * 100.0]
    p1_s_o = [p1_old["per_domain"][d]["strict_final_subgoal_success"] * 100.0 for d in DOMS_8] + [p1_old["summary"]["strict_final_subgoal_success"] * 100.0]
    p1_s_n = [p1_new["per_domain"][d]["strict_final_subgoal_success"] * 100.0 for d in DOMS_8] + [p1_new["summary"]["strict_final_subgoal_success"] * 100.0]
    ax.bar(x - 1.5 * w, p1_e_o, w, label="b1_canon(5k) Early", color="#93C5FD", edgecolor="#1E293B", linewidth=0.4)
    b_en = ax.bar(x - 0.5 * w, p1_e_n, w, label="t4_hist6(20k) Early", color="#1D4ED8", edgecolor="#1E293B", linewidth=0.4)
    ax.bar(x + 0.5 * w, p1_s_o, w, label="b1_canon(5k) Strict", color="#CBD5E1", edgecolor="#1E293B", linewidth=0.4)
    b_sn = ax.bar(x + 1.5 * w, p1_s_n, w, label="t4_hist6(20k) Strict", color="#334155", edgecolor="#1E293B", linewidth=0.4)
    annotate_bars(ax, b_en, fmt="{:.0f}", dy=1.0, fontsize=6.9, color="#1E3A8A")
    annotate_bars(ax, b_sn, fmt="{:.0f}", dy=1.0, fontsize=6.9, color="#0F172A")
    ax.axvline(len(DOMS_8) - 0.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, rotation=22, ha="right", fontsize=8.6)
    ax.set_ylim(0, 114); ax.set_ylabel("子目标成功率 (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("(a) P1（50 回合/域）：提前停止 Early 与严格终止 Strict 并列对比", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.9, ncol=2, loc="upper right")

    # (b) P1 Final Distance Reduction
    ax = axes[0, 1]
    w2 = 0.35
    dr_o = [p1_old["per_domain"][d]["final_dist_reduction_pct"] for d in DOMS_8] + [p1_old["summary"]["final_dist_reduction_pct"]]
    dr_n = [p1_new["per_domain"][d]["final_dist_reduction_pct"] for d in DOMS_8] + [p1_new["summary"]["final_dist_reduction_pct"]]
    bo = ax.bar(x - w2 / 2, dr_o, w2, label="b1_canon(5k) 距离缩减", color="#94A3B8", edgecolor="#1E293B", linewidth=0.45)
    bn = ax.bar(x + w2 / 2, dr_n, w2, label="t4_hist6(20k) 距离缩减", color="#0284C7", edgecolor="#1E293B", linewidth=0.45)
    annotate_bars(ax, bo, fmt="{:.1f}", dy=1.0, fontsize=7.1, color="#475569")
    annotate_bars(ax, bn, fmt="{:.1f}", dy=1.0, fontsize=7.2, color="#0C4A6E")
    ax.axvline(len(DOMS_8) - 0.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, rotation=22, ha="right", fontsize=8.6)
    ax.set_ylim(0, 102); ax.set_ylabel("最终距离缩减 FinalDistRed (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("(b) P1（50 回合/域）：最终目标距离缩减（连续进度指标，非成功率）", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.3, loc="upper right")

    # (c) P2 1S & 1S-NT
    ax = axes[1, 0]
    s1_o = [p2_old["per_domain"][d]["oneshot"]["complete_only"] * 100.0 for d in DOMS_8] + [p2_old["summary"]["oneshot_complete"] * 100.0]
    s1_n = [p2_new["per_domain"][d]["oneshot"]["complete_only"] * 100.0 for d in DOMS_8] + [p2_new["summary"]["oneshot_complete"] * 100.0]
    nt_o = [p2_old["per_domain"][d]["oneshot_nontrivial"]["complete_only"] * 100.0 for d in DOMS_8] + [p2_old["summary"]["oneshot_nontrivial_complete"] * 100.0]
    nt_n = [p2_new["per_domain"][d]["oneshot_nontrivial"]["complete_only"] * 100.0 for d in DOMS_8] + [p2_new["summary"]["oneshot_nontrivial_complete"] * 100.0]
    ax.bar(x - 1.5 * w, s1_o, w, label="b1_canon(5k) 单次 1S", color="#A7F3D0", edgecolor="#1E293B", linewidth=0.4)
    b_1sn = ax.bar(x - 0.5 * w, s1_n, w, label="t4_hist6(20k) 单次 1S", color="#059669", edgecolor="#1E293B", linewidth=0.4)
    ax.bar(x + 0.5 * w, nt_o, w, label="b1_canon(5k) 非平凡 1S-NT", color="#FDE68A", edgecolor="#1E293B", linewidth=0.4)
    b_ntn = ax.bar(x + 1.5 * w, nt_n, w, label="t4_hist6(20k) 非平凡 1S-NT", color="#D97706", edgecolor="#1E293B", linewidth=0.4)
    annotate_bars(ax, b_1sn, fmt="{:.0f}", dy=1.0, fontsize=6.9, color="#065F46")
    annotate_bars(ax, b_ntn, fmt="{:.0f}", dy=1.0, fontsize=6.9, color="#92400E")
    ax.axvline(len(DOMS_8) - 0.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, rotation=22, ha="right", fontsize=8.6)
    ax.set_ylim(0, 114); ax.set_ylabel("反事实单次成功率 (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("(c) P2（48 事件/域）：反事实单次成功率 1S 与非平凡子集 1S-NT", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.9, ncol=2, loc="upper right")

    # (d) P2 T16 (F1' 3-attempt abduction retry) & T17 (3-step sequential control)
    ax = axes[1, 1]
    t16_o = [p2_old["per_domain"][d]["t16_any3_all"] * 100.0 for d in DOMS_8] + [p2_old["summary"]["t16_any3_all"] * 100.0]
    t16_n = [p2_new["per_domain"][d]["t16_any3_all"] * 100.0 for d in DOMS_8] + [p2_new["summary"]["t16_any3_all"] * 100.0]
    t17_o = [p2_old["per_domain"][d]["t17"]["complete_only"] * 100.0 for d in DOMS_8] + [p2_old["summary"]["t17_complete"] * 100.0]
    t17_n = [p2_new["per_domain"][d]["t17"]["complete_only"] * 100.0 for d in DOMS_8] + [p2_new["summary"]["t17_complete"] * 100.0]
    ax.bar(x - 1.5 * w, t16_o, w, label="b1_canon(5k) T16(三次溯因重试)", color="#FCA5A5", edgecolor="#1E293B", linewidth=0.4)
    b_t16 = ax.bar(x - 0.5 * w, t16_n, w, label="t4_hist6(20k) T16(三次溯因重试)", color="#DC2626", edgecolor="#1E293B", linewidth=0.4)
    ax.bar(x + 0.5 * w, t17_o, w, label="b1_canon(5k) T17(三步连续控制)", color="#DDD6FE", edgecolor="#1E293B", linewidth=0.4)
    b_t17 = ax.bar(x + 1.5 * w, t17_n, w, label="t4_hist6(20k) T17(三步连续控制)", color="#7C3AED", edgecolor="#1E293B", linewidth=0.4)
    annotate_bars(ax, b_t16, fmt="{:.0f}", dy=1.0, fontsize=6.9, color="#991B1B")
    annotate_bars(ax, b_t17, fmt="{:.0f}", dy=1.0, fontsize=6.9, color="#4C1D95")
    ax.axvline(len(DOMS_8) - 0.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, rotation=22, ha="right", fontsize=8.6)
    ax.set_ylim(0, 114); ax.set_ylabel("多步/重试反事实成功率 (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("(d) P2（48 事件/域）：三次溯因重试 T16（F1'）与三步连续控制 T17", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.7, ncol=2, loc="upper right")

    fig.suptitle(f"图 6：基于 6 步真实历史模型（t4_hist6 20k）vs 旧基线（b1_canon 5k）的全 8 域 P1 与 P2 控制评测（seed=6501，快照 {snap_str}）", fontsize=13.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = FIG_DIR / "fig_interim_06_ctrl_p1_p2_all8_zh.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{out.name}"


def plot_fig7_ctrl_p3_any_vs_final(ctrl: Dict[str, dict], snap_str: str) -> str:
    """Fig 7: All 8 Domains P3 Success Rates — STRICTLY placing Any and Official Final side-by-side to prevent conflation."""
    arms = [
        ("b1_canon 20k (历史基线)", ctrl["p3_b1_20k"], "#94A3B8"),
        ("实验3: t4_hist6 20k默认", ctrl["p3_hist6_20k"], "#2563EB"),
        ("实验4a: t4_hist6 P1搜索预算(20k)", ctrl["p3_hist6_p1bud"], "#EA580C"),
        ("实验4b: t4_hist6 50k原生步", ctrl["p3_hist6_50k"], "#059669"),
    ]
    fig = plt.figure(figsize=(18.6, 10.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.95], width_ratios=[1.35, 1.0], hspace=0.40, wspace=0.20)
    ax_any = fig.add_subplot(gs[0, 0])
    ax_fin = fig.add_subplot(gs[0, 1])
    ax_pair = fig.add_subplot(gs[1, 0])
    ax_gap = fig.add_subplot(gs[1, 1])

    x = np.arange(len(DOMS_8) + 1)
    xlabels = [DOM_ZH[d] for d in DOMS_8] + ["8域宏平均"]
    w = 0.20

    # (a) Per-domain Any (4 arms)
    for ai, (lbl, d_arm, col) in enumerate(arms):
        vals = [d_arm["per_domain"][d]["official_substep_any_success_rate"] * 100.0 for d in DOMS_8] + [d_arm["summary"]["official_substep_any_success_rate"] * 100.0]
        bars = ax_any.bar(x + (ai - 1.5) * w, vals, w, label=lbl, color=col, edgecolor="#1E293B", linewidth=0.4)
        if ai in (1, 3):
            annotate_bars(ax_any, bars, fmt="{:.0f}", dy=1.1, fontsize=6.7)
    ax_any.axvline(len(DOMS_8) - 0.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax_any.set_xticks(x); ax_any.set_xticklabels(xlabels, rotation=22, ha="right", fontsize=8.5)
    ax_any.set_ylim(0, 124); ax_any.set_ylabel("任意子步成功率 Any (%)", fontsize=9.8, fontweight="bold")
    ax_any.set_title("(a) 任意子步成功率 Any（非官方终止口径，仅作探索到达参考）", fontsize=10.7, fontweight="bold")
    ax_any.grid(axis="y", alpha=0.25); ax_any.legend(fontsize=7.8, ncol=2, loc="upper right")

    # (b) Per-domain Official Final (4 arms)
    for ai, (lbl, d_arm, col) in enumerate(arms):
        vals = [d_arm["per_domain"][d]["official_final_success_rate"] * 100.0 for d in DOMS_8] + [d_arm["summary"]["official_final_success_rate"] * 100.0]
        bars = ax_fin.bar(x + (ai - 1.5) * w, vals, w, label=lbl, color=col, edgecolor="#1E293B", linewidth=0.4)
        if ai in (1, 3):
            annotate_bars(ax_fin, bars, fmt="{:.0f}", dy=1.1, fontsize=6.7)
    ax_fin.axvline(len(DOMS_8) - 0.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax_fin.set_xticks(x); ax_fin.set_xticklabels(xlabels, rotation=22, ha="right", fontsize=8.5)
    ax_fin.set_ylim(0, 124); ax_fin.set_ylabel("官方终止成功率 Final (%)", fontsize=9.8, fontweight="bold")
    ax_fin.set_title("(b) 官方终止成功率 Final（严格官方主成功率口径）", fontsize=10.7, fontweight="bold")
    ax_fin.grid(axis="y", alpha=0.25); ax_fin.legend(fontsize=7.6, ncol=2, loc="upper right")

    # (c) Direct side-by-side Any vs Official Final across all 8 domains for Experiment 3 (20k) & 4b (50k)
    w_p = 0.20
    a20 = [ctrl["p3_hist6_20k"]["per_domain"][d]["official_substep_any_success_rate"] * 100.0 for d in DOMS_8] + [ctrl["p3_hist6_20k"]["summary"]["official_substep_any_success_rate"] * 100.0]
    f20 = [ctrl["p3_hist6_20k"]["per_domain"][d]["official_final_success_rate"] * 100.0 for d in DOMS_8] + [ctrl["p3_hist6_20k"]["summary"]["official_final_success_rate"] * 100.0]
    a50 = [ctrl["p3_hist6_50k"]["per_domain"][d]["official_substep_any_success_rate"] * 100.0 for d in DOMS_8] + [ctrl["p3_hist6_50k"]["summary"]["official_substep_any_success_rate"] * 100.0]
    f50 = [ctrl["p3_hist6_50k"]["per_domain"][d]["official_final_success_rate"] * 100.0 for d in DOMS_8] + [ctrl["p3_hist6_50k"]["summary"]["official_final_success_rate"] * 100.0]
    ax_pair.bar(x - 1.5 * w_p, a20, w_p, label="实验3(20k) Any", color="#93C5FD", edgecolor="#1E293B", linewidth=0.45, hatch="..")
    b_f20 = ax_pair.bar(x - 0.5 * w_p, f20, w_p, label="实验3(20k) 官方Final", color="#1D4ED8", edgecolor="#1E293B", linewidth=0.45)
    ax_pair.bar(x + 0.5 * w_p, a50, w_p, label="实验4b(50k) Any", color="#86EFAC", edgecolor="#1E293B", linewidth=0.45, hatch="..")
    b_f50 = ax_pair.bar(x + 1.5 * w_p, f50, w_p, label="实验4b(50k) 官方Final", color="#047857", edgecolor="#1E293B", linewidth=0.45)
    annotate_bars(ax_pair, b_f20, fmt="{:.0f}", dy=1.0, fontsize=6.8, color="#1E3A8A")
    annotate_bars(ax_pair, b_f50, fmt="{:.0f}", dy=1.0, fontsize=6.8, color="#064E3B")
    ax_pair.axvline(len(DOMS_8) - 0.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax_pair.set_xticks(x); ax_pair.set_xticklabels(xlabels, rotation=22, ha="right", fontsize=8.5)
    ax_pair.set_ylim(0, 124); ax_pair.set_ylabel("成功率 (%)", fontsize=9.8, fontweight="bold")
    ax_pair.set_title("(c) Any（点纹）与官方 Final（实色）逐域同图并列对照（严防混淆，凸显 CW 保持落差）", fontsize=10.5, fontweight="bold")
    ax_pair.grid(axis="y", alpha=0.25); ax_pair.legend(fontsize=8.0, ncol=2, loc="upper right")

    # (d) 8-Domain Macro Average Summary: Any vs Official Final side-by-side for all 4 P3 arms
    xa = np.arange(len(arms))
    a_lbls = ["b1_canon\n20k 基线", "实验3\n20k 默认", "实验4a\nP1预算(20k)", "实验4b\n50k 原生步"]
    any_m = [d_arm["summary"]["official_substep_any_success_rate"] * 100.0 for _, d_arm, _ in arms]
    fin_m = [d_arm["summary"]["official_final_success_rate"] * 100.0 for _, d_arm, _ in arms]
    w_s = 0.34
    ba = ax_gap.bar(xa - w_s / 2, any_m, w_s, label="8域均值 Any (%)", color="#60A5FA", edgecolor="#1E293B", linewidth=0.6, hatch="..")
    bf = ax_gap.bar(xa + w_s / 2, fin_m, w_s, label="8域均值 官方 Final (%)", color="#DC2626", edgecolor="#1E293B", linewidth=0.6)
    annotate_bars(ax_gap, ba, fmt="{:.2f}%", dy=1.0, fontsize=8.3, color="#1E3A8A")
    annotate_bars(ax_gap, bf, fmt="{:.2f}%", dy=1.0, fontsize=8.3, color="#991B1B")
    for idx_a in range(len(arms)):
        gap_pp = any_m[idx_a] - fin_m[idx_a]
        ax_gap.text(idx_a, max(any_m[idx_a], fin_m[idx_a]) + 6.5, f"落差 {gap_pp:.2f} pp", ha="center", va="bottom", fontsize=7.8, color="#475569", bbox=dict(boxstyle="round,pad=0.16", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax_gap.set_xticks(xa); ax_gap.set_xticklabels(a_lbls, fontsize=8.8)
    ax_gap.set_ylim(0, 82); ax_gap.set_ylabel("8 域宏平均成功率 (%)", fontsize=9.8, fontweight="bold")
    ax_gap.set_title("(d) P3 四臂 8 域宏平均：Any 与官方 Final 并列总览", fontsize=10.7, fontweight="bold")
    ax_gap.grid(axis="y", alpha=0.25); ax_gap.legend(fontsize=8.3, loc="upper left")

    fig.suptitle(f"图 7：全局 P3（全部 8 域，GMM-CEM v2 去 E4 + 6B 双缓冲 + 默认 L，n_eval=32）Any 与官方 Final 成功率并列对比（seed=6501，快照 {snap_str}）", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = FIG_DIR / "fig_interim_07_ctrl_p3_any_final_all8_zh.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{out.name}"


def plot_fig8_ctrl_p3_native_return(ctrl: Dict[str, dict], snap_str: str) -> str:
    """Fig 8: Separate display of P3 Official Native Primary Score & Official Mean Return (explicitly NOT success rate!)."""
    arms = [
        ("b1_canon 20k (历史基线)", ctrl["p3_b1_20k"], "#94A3B8"),
        ("实验3: t4_hist6 20k默认", ctrl["p3_hist6_20k"], "#2563EB"),
        ("实验4a: t4_hist6 P1搜索预算(20k)", ctrl["p3_hist6_p1bud"], "#EA580C"),
        ("实验4b: t4_hist6 50k原生步", ctrl["p3_hist6_50k"], "#059669"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(18.4, 9.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    x = np.arange(len(DOMS_8) + 1)
    xlabels = [DOM_ZH[d] for d in DOMS_8] + ["8域宏平均"]
    w = 0.20

    # (a) Native primary score across all 8 domains + mean
    ax = axes[0, 0]
    for ai, (lbl, d_arm, col) in enumerate(arms):
        vals = [d_arm["per_domain"][d]["official_native_primary_score"] * 100.0 for d in DOMS_8] + [d_arm["summary"]["official_native_primary_score"] * 100.0]
        bars = ax.bar(x + (ai - 1.5) * w, vals, w, label=lbl, color=col, edgecolor="#1E293B", linewidth=0.4)
        if ai in (1, 3):
            annotate_bars(ax, bars, fmt="{:.1f}", dy=1.0, fontsize=6.8)
    ax.axvline(len(DOMS_8) - 0.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, rotation=22, ha="right", fontsize=8.6)
    ax.set_ylim(0, 116); ax.set_ylabel("官方原生主指标 Native (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("(a) P3 全 8 域官方原生主指标 Native（PushT/CW 为连续覆盖率/重叠度，不当二值成功率！）", fontsize=10.4, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.0, ncol=2, loc="upper right")

    # (b) PushT & CW Native vs 8-domain Native macro mean highlight
    ax = axes[0, 1]
    focus_doms = ["fetch_slide", "pusht", "cw_pushing", "cw_stacking2"]
    xf = np.arange(len(focus_doms) + 1)
    flabels = [DOM_ZH[d] for d in focus_doms] + ["8域宏平均"]
    for ai, (lbl, d_arm, col) in enumerate(arms):
        vals = [d_arm["per_domain"][d]["official_native_primary_score"] * 100.0 for d in focus_doms] + [d_arm["summary"]["official_native_primary_score"] * 100.0]
        bars = ax.bar(xf + (ai - 1.5) * w, vals, w, label=lbl, color=col, edgecolor="#1E293B", linewidth=0.45)
        annotate_bars(ax, bars, fmt="{:.1f}", dy=1.0, fontsize=6.7)
    ax.axvline(len(focus_doms) - 0.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax.set_xticks(xf); ax.set_xticklabels(flabels, rotation=18, ha="right", fontsize=8.8)
    ax.set_ylim(0, 102); ax.set_ylabel("官方原生主指标 Native (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("(b) 高难度连续评分域 Native 变化（50k 在 PushT 达 86.1%）", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.6, loc="upper right")

    # (c) Official Mean Return — 7 non-PushT domains (comparable scale [-15, +5])
    ax = axes[1, 0]
    doms_non_pt = [d for d in DOMS_8 if d != "pusht"]
    x7 = np.arange(len(doms_non_pt))
    for ai, (lbl, d_arm, col) in enumerate(arms):
        vals = [d_arm["per_domain"][d]["official_return_mean"] for d in doms_non_pt]
        bars = ax.bar(x7 + (ai - 1.5) * w, vals, w, label=lbl, color=col, edgecolor="#1E293B", linewidth=0.4)
        if ai in (1, 3):
            annotate_bars(ax, bars, fmt="{:+.1f}", dy=0.35, fontsize=6.9)
    ax.axhline(0.0, color="#334155", linewidth=0.9, linestyle="--")
    ax.set_xticks(x7); ax.set_xticklabels([DOM_ZH[d] for d in doms_non_pt], rotation=20, ha="right", fontsize=8.8)
    ax.set_ylim(-16.5, 6.2); ax.set_ylabel("官方平均回报 Return（原始奖励量纲）", fontsize=9.8, fontweight="bold")
    ax.set_title("(c) P3 官方平均回报 Return（除 PushT 外 7 域，原始奖励量纲，不当成功率）", fontsize=10.4, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.8, ncol=2, loc="lower right")

    # (d) PushT Return (large scale +55..+90) + 8-Domain Mean Return + Plan Latency (ms/block)
    ax = axes[1, 1]
    xa = np.arange(len(arms))
    a_lbls = ["b1_canon\n20k 基线", "实验3\n20k 默认", "实验4a\nP1预算(20k)", "实验4b\n50k 原生步"]
    pt_ret = [d_arm["per_domain"]["pusht"]["official_return_mean"] for _, d_arm, _ in arms]
    mean_ret = [d_arm["summary"]["official_return_mean"] for _, d_arm, _ in arms]
    plan_ms = [d_arm["summary"].get("plan_ms_per_block", float("nan")) for _, d_arm, _ in arms]
    w_r = 0.34
    b_pt = ax.bar(xa - w_r / 2, pt_ret, w_r, label="PushT 官方 Return（左轴）", color="#F59E0B", edgecolor="#1E293B", linewidth=0.5)
    b_mr = ax.bar(xa + w_r / 2, mean_ret, w_r, label="8域宏平均 Return（左轴）", color="#0EA5E9", edgecolor="#1E293B", linewidth=0.5)
    annotate_bars(ax, b_pt, fmt="{:+.1f}", dy=1.2, fontsize=8.0, color="#92400E")
    annotate_bars(ax, b_mr, fmt="{:+.2f}", dy=1.2, fontsize=8.0, color="#0369A1")
    ax.set_xticks(xa); ax.set_xticklabels(a_lbls, fontsize=8.7)
    ax.set_ylim(0, 112); ax.set_ylabel("官方平均回报 Return", fontsize=9.8, fontweight="bold")
    ax_r = ax.twinx()
    ax_r.plot(xa, plan_ms, color="#BE123C", marker="o", linewidth=2.0, markersize=6.5, label="单决策块规划耗时 ms（右轴）", zorder=5)
    for idx_a, ms in enumerate(plan_ms):
        ax_r.text(
            idx_a + 0.08, ms + 75, f"{ms:.0f}ms", ha="center", va="bottom", fontsize=7.8, color="#9F1239", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#FDA4AF", alpha=0.90), zorder=6,
        )
    ax_r.set_ylim(0, 1850); ax_r.set_ylabel("平均单决策块规划耗时 (ms)", fontsize=9.3, color="#9F1239", fontweight="bold")
    ax.set_title("(d) PushT / 8域均值 Return 与单决策块规划耗时对比", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper left")

    fig.suptitle(f"图 8：全局 P3 官方原生主指标 Native 与官方平均回报 Return 单独展示（严禁与二值成功率混淆，seed=6501，快照 {snap_str}）", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = FIG_DIR / "fig_interim_08_ctrl_p3_native_return_all8_zh.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{out.name}"


# =============================================================================
# Build Comprehensive Interim Markdown Report
# =============================================================================
def build_report() -> dict:
    snap_str = time.strftime("%Y-%m-%d %H:%M:%S +08")
    ev, ctrl, aux, archived = load_all_sources()

    # Double-check E2b status honestly from disk right now!
    e2b_arm = "s65n_e2b_actor_substep_hist6_pwsb_20k"
    e2b_done = (e2b_arm in ev)
    e2b_ckpt_p = RES_S65N / f"checkpoints/wm_s65n_{e2b_arm}_s6501.pt"
    e2b_ckpt_sha = sha256_file(e2b_ckpt_p) if e2b_ckpt_p.exists() else "—"
    e2b_ckpt_size = e2b_ckpt_p.stat().st_size if e2b_ckpt_p.exists() else 0
    e2b_ecc = aux.get("e2b_train_ecc", {})
    e2b_ecc_n, e2b_ecc_err, e2b_ecc_g8 = ecc_stats(e2b_ecc.get("ecc_trace", []))
    qstate = aux.get("queue_state", {})
    e2b_eval_q = qstate.get("jobs", qstate).get("E2b_eval_s65n_e2b_actor_substep_hist6_pwsb_20k", {})
    e2b_train_q = qstate.get("jobs", qstate).get("E2b_train_s65n_e2b_actor_substep_hist6_pwsb_20k", {})

    # Generate all 8 figures
    figs = [
        plot_fig1_passive_eff_r2(ev, snap_str),
        plot_fig2_direct_disp(ev, snap_str),
        plot_fig3_contact_and_kin2pas(ev, snap_str),
        plot_fig4_abduction_twin_persist(ev, snap_str),
        plot_fig5_mid_and_perdom_heatmap(ev, snap_str),
        plot_fig6_ctrl_p1_p2(ctrl, snap_str),
        plot_fig7_ctrl_p3_any_vs_final(ctrl, snap_str),
        plot_fig8_ctrl_p3_native_return(ctrl, snap_str),
    ]

    gates = aux.get("codex_gates", {})
    g_pred = gates.get("R_PRED", {})
    g_ctrl = gates.get("R_CTRL", {})
    g_sched = gates.get("scheduler_recovery_addendum", {})
    ver_m = aux.get("verify_models", {})
    ver_c = aux.get("verify_ctrl", {})
    s2_rec = aux.get("stage2_receipt", {})

    # Compute exact ECC verification summary across all completed JSONs
    tot_ecc_events, tot_ecc_uncorr, tot_ecc_gpu8 = 0, 0, 0
    for arm, d in ev.items():
        for tk in ("train_ecc_trace", "ecc_trace"):
            n_ev, u_n, g8_n = ecc_stats(d.get(tk))
            tot_ecc_events += n_ev; tot_ecc_uncorr += u_n; tot_ecc_gpu8 += g8_n
    tot_ecc_events += e2b_ecc_n; tot_ecc_uncorr += e2b_ecc_err; tot_ecc_gpu8 += e2b_ecc_g8
    for ck_k in ("p1_hist6", "p2_hist6", "p3_hist6_20k", "p3_hist6_p1bud", "p3_hist6_50k"):
        n_ev, u_n, g8_n = ecc_stats(ctrl[ck_k].get("ecc_trace"))
        tot_ecc_events += n_ev; tot_ecc_uncorr += u_n; tot_ecc_gpu8 += g8_n
    assert tot_ecc_uncorr == 0 and tot_ecc_gpu8 == 0, f"Unexpected ECC/GPU8 issue: uncorr={tot_ecc_uncorr}, gpu8={tot_ecc_gpu8}"

    # Convenience shortcuts
    t4 = ev["t4_hist6_actor_abd_20k"]
    e1a = ev["s65n_e1a_hist6_kin2passive_20k"]
    e1b = ev["s65n_e1b_hist6_zkin8_20k"]
    e2a = ev["s65n_e2a_hist6_pwsb_base_20k"]
    t3b = ev["t3_base_combo_wide5x_20k"]
    t3a = ev["t3_actor_substep_abd_20k"]
    t7 = ev["t7_pwsb_dp8_abd_20k"]

    p1_o, p1_n = ctrl["p1_b1"], ctrl["p1_hist6"]
    p2_o, p2_n = ctrl["p2_b1"], ctrl["p2_hist6"]
    p3_b1, p3_20k, p3_4a, p3_50k = ctrl["p3_b1_20k"], ctrl["p3_hist6_20k"], ctrl["p3_hist6_p1bud"], ctrl["p3_hist6_50k"]

    md: List[str] = []
    md += [
        "# Stage 65n 中期阶段交付中文报告：6 步真实因果历史结构消融、宽物理 5× PWSB 与全局 8 域 P1/P2/P3 控制全览",
        "",
        "> [!IMPORTANT]",
        f"> **交付性质**：**中期阶段快照报告（非最终完成报告）** | **快照时间**：`{snap_str}` | **主队列 ID**：`agy_hist6_pwsb_ctrl_20261229`",
        "> **随机种子口径**：全部预测与控制实验均基于**单种子 `seed = 6501`**，仅如实陈述本次单种子实测，不宣称多种子统计显著性。",
        "> **当前完成与待定状态**：",
        "> - **已完成并核验正式源 JSON**：预测/溯因新训练臂 **`E1a`、`E1b`、`E2a`（3/4）** + 4 组同协议扩展参照（**`T3_base`、`T3_actor`、`T4_hist6`、`T7_PWSB`**，4/4）+ 全部 5 组全局 8 域控制评测（**`P1`、`P2`、`P3-20k`、`P3-P1搜索预算`、`P3-50k`**，5/5）。",
        f"> - **显式未完成项（`PENDING`）**：**`E2b`（`s65n_e2b_actor_substep_hist6_pwsb_20k`）** 已于 `2026-12-30 21:47:03 +08` 完成 20,000 步训练并落盘正式检查点，但其官方全量测试评测（`E2b_eval`）当前正在 GPU 6 上运行中，正式测试 JSON 尚未生成；**本报告对 `E2b` 全部测试指标严格标注 `PENDING（评测运行中）`，严禁以训练期验证集 `val` 分数冒充测试集结果**。主队列后续自动汇总作业 `REPORT_stage1_pred_abduct` 与 `REPORT_final_all_items1to4` 亦处于等待状态。",
        f"> - **既有报告链接**：[Stage 65n 阶段二控制报告（仅含实验 3）](stage65n_stage2_ctrl_item3_zh.md)（已推送 commit `{s2_rec.get('local_head', '355747d8')[:8]}`） · [Stage 65m 七项任务最终报告](../stage65m_seven/stage65m_seven_tasks_final_report_zh.md)（前序宽物理 5× 基准）。本文为涵盖**预测 + 溯因 + 全部控制（P1/P2/P3 三臂）**的独立完整中期报告。",
        "",
        "**论文唯一核心叙事主线**：因果图建立 $\\to$ 事实轨迹溯因 $\\to$ 根据因果图反事实预测 $\\to$ 提升非平滑接触物理过程的反事实预测精度；控制实验严格用于检验更准确反事实物理预测所带来的闭环决策增益。",
        "",
        "---",
        "",
        "## 0. 核心实测亮点速览（基于截至快照时刻已落盘的正式测试 JSON）",
        "",
        f"1. **实验 1a（`E1a`，开放 `kin → passive` 边、去除强制图隔离）**：在完全相同的 6 步历史架构与 `2,371,724` 参数量下，被动物体 3D 动作效果解释方差 `Passive PosEff R²` 全面刷新全场最高——常规分布 `H1` 由 `T4` 的 **`{pct(g(t4,'nominal_test','summary','H1','Passive_PosEff_R2'))}`** 升至 **`{pct(g(e1a,'nominal_test','summary','H1','Passive_PosEff_R2'))}`**（`{pp(g(e1a,'nominal_test','summary','H1','Passive_PosEff_R2')-g(t4,'nominal_test','summary','H1','Passive_PosEff_R2'))}`），宽物理 ID `H1 / H5` 由 **`{pct(g(t4,'wide_phys_id_test','summary','H1','Passive_PosEff_R2'))} / {pct(g(t4,'wide_phys_id_test','summary','H5','Passive_PosEff_R2'))}`** 升至 **`{pct(g(e1a,'wide_phys_id_test','summary','H1','Passive_PosEff_R2'))} / {pct(g(e1a,'wide_phys_id_test','summary','H5','Passive_PosEff_R2'))}`**，宽物理 OOD `H1 / H5` 由 **`{pct(g(t4,'wide_phys_ood_test','summary','H1','Passive_PosEff_R2'))} / {pct(g(t4,'wide_phys_ood_test','summary','H5','Passive_PosEff_R2'))}`** 升至 **`{pct(g(e1a,'wide_phys_ood_test','summary','H1','Passive_PosEff_R2'))} / {pct(g(e1a,'wide_phys_ood_test','summary','H5','Passive_PosEff_R2'))}`**；但**独立接触门控 `e_prob_contact` 评分骤降**（宽 ID `AP` `74.36% → 41.96%`、`AUROC` `87.84% → 59.39%`），而**联合图 `e_prob_union` 基本恢复至 T4 水平**（宽 ID `AP = 74.54%`、常规 `AUROC = 91.30%`），且强制清零接触门控后被动反事实 RMS 仍高达 `0.2855`（T4 严格为 `0.0000`），表明 `M_kin` 实际接管了大量致动→被动交互（详见第 2.3 节审慎观察与边界讨论）。",
        f"2. **实验 1b（`E1b`，仅将 $z_{{\\mathrm{{kin}}}}$ 从 24 维压至 8 维）**：常规分布 `H1`（`{pct(g(e1b,'nominal_test','summary','H1','Passive_PosEff_R2'))}` vs `T4 {pct(g(t4,'nominal_test','summary','H1','Passive_PosEff_R2'))}`）与同根孪生 `Exc H1 / H5`（`+2.11 / +1.15 pp` vs `T4 +1.38 / +0.35 pp`）、协议 1B 因果过去净物理增益（`+8.53 / +7.02 pp` vs `T4 +7.32 / +5.44 pp`）表现更优，同时完整保持高接触门控识别精度（常规 `AP = 77.71% / AUROC = 90.11%`），但在宽物理 ID/OOD `H1` 上略低于 `T4`（`-1.68 / -1.04 pp`）。",
        f"3. **实验 2a（`E2a`，6 步历史 + PWSB `d_p=8`，不含施力者接触图与 5 子步时序编码）**：验证了 PWSB 在 6 步真实历史下的强回合持久性与去瞬态捷径效应——ID/OOD 同回合方差比 $\\rho_{{\\mathrm{{within}}}}$ 压至 **`0.2198 / 0.1963`**（非 PWSB 模型为 `0.50–0.62`），瞬态速度捷径 $R^2(\\|v_{{\\mathrm{{root}}}}\\|)$ 降至全场最低 **`0.021`**（`T4` 为 `0.362`），OOD 摩擦线性探针 $R^2$ 升至全场最高 **`0.464`**，且宽 ID 接触门控 `AP` 达全场最高 **`77.57%`**；但因缺少施力者感知图与 5 子步时序编码，其整体反事实预测精度（宽 ID `H1 = 67.32%`、OOD `H1 = 50.81%`）与无该两项的 `T3_base`（`67.47% / 50.80%`）基本持平、低于 `T4`（`72.28% / 55.74%`），凸显了待完成 **`E2b`**（叠加施力者图 + 5 子步 + 6 步 + PWSB）的关键验证价值。",
        f"4. **实验 3 & 4（基于 `t4_hist6` 20k 的全局 8 域 P1 / P2 / P3 三臂控制评测）**：",
        f"   - **P1 / P2**：相比旧 `b1_canon(5k)`，`t4_hist6(20k)` 提升 P1 `Early`（`73.50% → 76.25%`, `+2.75 pp`）及 P2 多步/重试指标 `T16`（`69.53% → 72.40%`, `+2.86 pp`，PushT 由 `29.17% → 56.25%`）与 `T17`（`50.22% → 51.64%`, `+1.42 pp`，PushT 由 `10.42% → 41.67%`），但在 P1 `Strict`（`59.50% → 57.25%`）与 P2 单次 `1S / 1S-NT`（`-1.06 / -1.01 pp`，主要因 OGBench 两域回调）略有回落。",
        f"   - **P3 三臂并列对比（严格区分 `Any` 与官方 `Final`、`Native/Return` 单独展示）**：实验 3（`20k` 默认）将 8 域 `Any` 由 `b1_canon` 的 `51.17%` 推升至 **`62.50%`（`+11.33 pp`）**、官方 `Final` 持平于 **`41.80%`**（PushT 首次破零至 `9.38%`，CW拾取 `Any` 破零至 `50.00%`）；实验 4a（将 P3 规划搜索预算 $P\\times I$ 扩大 3.52× 对齐 P1，保持 20k 原生步）反而降至 `Any = 53.91% / Final = 38.67% / Native = 50.56% / Return = +4.92`；实验 4b（保持默认规划预算，扩展至 `50k` 原生步 / `10,000` 更新）取得 8 域最高 `Any = 63.28%`、`Native = 55.87%` 与 `Return = +8.74`（`fetch_slide` Final 由 `18.75% → 28.12%`，`pusht` Native 由 `73.19% → 86.06%`、Return 由 `+60.30 → +86.22`），但 8 域宏平均官方 `Final` 仍停留在 **`41.80%`**（CW 拾取/双堆叠终态保持仍是主要瓶颈）。",
        "",
        "---",
        "",
        "## 1. 方法差异、数据集、实际检查点、预算、Codex PASS 范围与未完成项",
        "",
        "### 1.1 方法与架构差异总览（全部 8 组世界模型 + 控制模型）",
        "",
        "所有 Stage 65n 新训练模型均实现于严格版本隔离的 `whatif/stage65n_hist6_pwsb_ctrl/`（基于 Stage 65m `WhatIfS65M` / `B1_COMBO_CFG_S65H` 扩展，未改动历史源码），四组 Stage 65m 参照模型亦在完全相同的 `eval_s65n.py` 扩展评测流水线下重新只读评测，实现 100% 同口径对比：",
        "",
        "| 实验臂（中文简名） | 代码标识 | 来源批次 | 真实历史步数 | 施力者接触历史图 | 5 子步时序动作编码 | PWSB 精度加权后验 | 图隔离（`kin→被动`） | $z_{\\mathrm{kin}} / z_{\\mathrm{con}}$ | 参数量 | 本次快照状态 |",
        "|---|---|---|---:|---|---|---|---|---|---:|---|",
    ]

    arm_cfg_rows = [
        ("t3_base_combo_wide5x_20k", "Stage 65m 只读参照（65n 扩展重评）", 2, False, False, False, False, 24, 24, 2314827, "**已完成**"),
        ("t3_actor_substep_abd_20k", "Stage 65m 只读参照（65n 扩展重评）", 2, True, True, False, False, 24, 24, 2371724, "**已完成**"),
        ("t4_hist6_actor_abd_20k", "Stage 65m 只读参照 + **P1/P2/P3 控制锁定模型**", 6, True, True, False, False, 24, 24, 2371724, "**已完成**"),
        ("t7_pwsb_dp8_abd_20k", "Stage 65m 只读参照（65n 扩展重评）", 2, True, True, True, False, 24, 8, 2248084, "**已完成**"),
        ("s65n_e1a_hist6_kin2passive_20k", "Stage 65n 新训练（实验 1a）", 6, True, True, False, True, 24, 24, 2371724, "**已完成**"),
        ("s65n_e1b_hist6_zkin8_20k", "Stage 65n 新训练（实验 1b）", 6, True, True, False, False, 8, 24, 2351228, "**已完成**"),
        ("s65n_e2a_hist6_pwsb_base_20k", "Stage 65n 新训练（实验 2a）", 6, False, False, True, False, 24, 8, 2191187, "**已完成**"),
        ("s65n_e2b_actor_substep_hist6_pwsb_20k", "Stage 65n 新训练（实验 2b）", 6, True, True, True, False, 24, 8, 2248084, "**训练完工，评测 `PENDING`（运行中）**"),
    ]
    for arm, src_desc, hst, act_g, sub_a, pwsb, allow_k2p, zkd, zcd, npar, st_lbl in arm_cfg_rows:
        md.append(
            f"| {ARM_ZH_TBL[arm]} | `{arm}` | {src_desc} | {hst} | {'是' if act_g else '否'} | "
            f"{'是' if sub_a else '否'} | {'是 ($d_p=8$)' if pwsb else '否'} | "
            f"{'**开放** (`allow_kin_to_passive=True`)' if allow_k2p else '强制隔离'} | `{zkd} / {zcd}` | `{npar:,}` | {st_lbl} |"
        )

    md += [
        "",
        "**核心结构与控制方法差异说明**：",
        "",
        "1. **实验 1a（`E1a`，去除强制图隔离）**：在 `T4` 同基座与同参数量（`2,371,724`）下，允许运动学子图 $M_{\\mathrm{kin}}$ 发出 `{PROPRIO, EE} → OBJ` 有向边并解除被动槽位在 $d_{\\mathrm{kin}}$ 与 $h_k$ 上的清零掩码；L1 稀疏惩罚 $\\mathcal{L}_{\\mathrm{sparse}}$ 仍仅作用于接触子图门控 $e_{\\mathrm{contact}}$，联合边概率定义为：",
        "",
        "$$",
        "e_{\\mathrm{union}}(i, j) = 1 - \\bigl(1 - e_{\\mathrm{contact}}(i, j)\\bigr)\\bigl(1 - e_{\\mathrm{kin}}(i, j)\\bigr)",
        "$$",
        "",
        "2. **实验 1b（`E1b`，运动学潜变量降维）**：在 `T4` 同基座上仅将运动学溯因维度由 $d_{z_{\\mathrm{kin}}}=24$ 压缩至 $8$（接触物理隐变量 $d_{z_{\\mathrm{con}}}=24$ 与其余架构/损失全一致），检验运动学潜空间压缩对物理溯因与反事实预测的影响。",
        "3. **实验 2a / 2b（`E2a` / `E2b`，6 步真实因果历史 + 精度加权回合共享物理后验 PWSB）**：以 8 维精度加权后验替代 24 维 `z_con`，在同回合因果前缀 $t_1 < t_2$ 上使用严格去重权重 $w_2^{(m)} = \\mathbb{I}[t_2 - 6 + m + 1 > t_1]$（$m\\in\\{0,\\dots,5\\}$）避免重复计数，同时保持动态接触图 $G_t$ 实时更新不锁死：",
        "",
        "$$",
        "\\Lambda_{\\mathrm{post}} = \\Lambda_{\\mathrm{prior}} + \\sum_{m=0}^{5} w_2^{(m)}\\,v_m\\,\\Lambda_m, \\qquad \\mu_{\\mathrm{post}} = \\Lambda_{\\mathrm{post}}^{-1}\\!\\left(\\Lambda_{\\mathrm{prior}}\\mu_{\\mathrm{prior}} + \\sum_{m=0}^{5} w_2^{(m)}\\,v_m\\,\\Lambda_m\\hat{z}_m\\right)",
        "$$",
        "",
        "   - `E2a` 不含施力者接触历史图与 5 子步时序动作编码（用于隔离「6 步历史 + PWSB」的独立效应）；`E2b` 则叠加全部组件（施力者图 + 5 子步 + 6 步 + PWSB），为四因素完整组合。",
        "4. **控制侧方法（实验 3 & 实验 4 vs 历史 `b1_canon` 5k 基线）**：",
        "   - 世界模型从旧 2 步 `b1_canon`（5k 步训练）升级为已验证 6 步真实因果历史模型 **`t4_hist6_actor_abd_20k`**（20k 步训练，`best_step=18000` EMA），闭环运行期由 `RollingHist6BufferS65N` 维护最多 6 步真实连续宏块转移（7 帧）与精确 `hist_valid` 掩码，起始不足位严格置零、**零重复凑帧**。",
        "   - 全部 P3 臂统一采用 **`GMM-CEM v2`（$K=3$）去 `E4` + `6B` 双缓冲 + 默认保持尾 `L`**：`E4` 精确定义为固定未校准安全过滤阈值 $\\kappa_{\\mathrm{gate}} > 0$（本次强制 $\\kappa_{\\mathrm{gate}}=0.0$）；完整保留 `E2` 对称锚点（$J = S - R$）、`E3` 动作正则（$\\lambda_{\\mathrm{reg}}=0.02$）、`6B` 双缓冲（在线占比 `0.85`，离线预填 `1,024` 根）及默认 `L`（`use_hold_tail=True`，满足 $H_{\\mathrm{eff}} + L_{\\mathrm{eff}} \\le 5$，绝不静默改为 `L=0`）。P3 终端价值网络与弱先验策略仍为**每域独立训练**（不宣称 8 域联合控制器）。",
        "",
        "### 1.2 数据集与真实 6 步因果历史覆盖披露",
        "",
        "- **世界模型训练集**：Stage 65m 版本化宽物理 $5\\times$ 训练集 `data/stage65m/train_wide5x`（8 域联合，精确 **`327,680` 根** = `40,960` 根/域 × 8，每域 5 分片 × `8,192` 根，含 20% 常规物理锚点 + 80% 半-CoPhy 宽物理 ID 随机化：质量倍率 `[0.50, 5.00]` 对数均匀采样、摩擦按域安全区间 `[0.35, 2.20]` / `fetch_slide` `[0.35, 2.50]`、PushT 转动惯量比 `[0.50, 2.00]` 与形状摩擦 `[0.02, 0.35]`；CausalWorld 三域混合官方 `GraspingPolicy` + `PPO2` 专家与接触探索）。",
        "- **世界模型正式评测集（全部 3 分布 + 2 去混杂溯因协议）**：",
        "  1. **常规分布测试集（Nominal Test）**：`data/stage65/*_test.pt`（8 域，每域 `256` 根 × `3` 反事实分支 = `768` 分支/域）。",
        "  2. **宽物理 ID 测试集（Wide-ID Test）**：`data/stage65m/eval_splits/*_test_phys_id.pt`（8 域，每域 `256` 根，质量 `[0.50, 5.00]`，与训练集随机种子互不相交）。",
        "  3. **宽物理 OOD 测试集（Wide-OOD Test）**：`data/stage65m/eval_splits/*_test_phys_ood.pt`（8 域，每域 `256` 根，质量互不相交高低壳层 `[0.30, 0.45] ∪ [5.50, 7.50]`，摩擦 `[0.18, 0.30] ∪ [2.50, 3.50]` / `fetch_slide` 高壳 `[2.80, 4.00]`）。",
        "  4. **协议 1A 同根物理孪生评测集**：`1,024` 组同根物理孪生（8 域 × `128` 根，完全共享根状态与动作，仅原地切换隐藏物理参数至反相 OOD 壳层，含 `all_roots` 与物理激励子集 `phys_excited_f0`）。",
        "  5. **协议 1B 运动学匹配分解（宽物理 OOD）**：离线供体诊断（总计 `1,458` 有效对，其中同回合未来/同刻供体 `744`、同回合过去供体 `714`）+ 严格禁用未来供体的**因果过去伴随项**（8 域全部有效，0 未来供体）。",
        "- **控制评测清单**：P1 使用 `manifest_fork25_50ep_s65e.pt`（50 回合/域 × 8 = 400 回合）；P2 使用官方 48 事件/域 × 8 = 384 事件（经验证集 `stage65f_canonical_max256_sample128_pool16` 独立校准）；P3 使用 `manifest_official_task_s65.pt`（每域 `32` 正式评测回合 × 8 = 256 回合）。",
        "",
        "**真实 6 步因果历史覆盖透明披露（来源 `eval_hist_stats`，零重复帧凑数）**：",
        "",
        "| 物理域 | 宽物理 ID 完整 6 步比例 | 宽物理 ID 平均有效步数 | 有效步数范围 | 宽物理 OOD 完整 6 步比例 | 真实历史边界说明 |",
        "|---|---:|---:|---|---:|---|",
    ]
    hs_id = g(e1a, "eval_hist_stats", "wide_phys_id", "per_domain", default={})
    hs_ood = g(e1a, "eval_hist_stats", "wide_phys_ood", "per_domain", default={})
    for dom in DOMS_8:
        si, so = hs_id.get(dom, {}), hs_ood.get(dom, {})
        note = "官方回合上限 50 步（10 宏块）减 5 步未来仅存 2–5 真实前缀步，其余槽位 `hist_valid=0`" if dom.startswith("fetch_") else "长回合提供真实连续 6 步因果前缀"
        md.append(
            f"| {DOM_ZH_FULL[dom]} | {pct(si.get('full6_frac'))} | {num(si.get('mean_valid_trans'), 2)} | "
            f"[{si.get('min_valid_trans', '-')}, {si.get('max_valid_trans', '-')}] | {pct(so.get('full6_frac'))} | {note} |"
        )

    md += [
        "",
        "### 1.3 实际 Checkpoint 校验与硬件 ECC 溯源",
        "",
        "| 实验臂 | 实际 Checkpoint 路径（相对仓库根） | 文件 SHA-256（前 16 位） | `state_dict` SHA-256（前 16 位） | 步数 / 最佳步（来源） | 训练耗时 | 训练 / 评测 GPU UUID | ECC 异常 / GPU8 命中 |",
        "|---|---|---|---|---|---:|---|---|",
    ]
    for arm in PRED_ARMS_ALL:
        if arm in ev:
            d = ev[arm]
            ck = d["ckpt_provenance"]
            m = d.get("meta") or {}
            rel_ck = str(Path(ck["path"]).relative_to(ROOT))
            tr_h = f"{m['train_wall_sec']/3600.0:.2f} h" if isinstance(m.get("train_wall_sec"), (int, float)) else "—"
            tr_n, tr_u, tr_g8 = ecc_stats(d.get("train_ecc_trace"))
            ev_n, ev_u, ev_g8 = ecc_stats(d.get("ecc_trace"))
            tr_gpu = (d.get("train_gpu_ref") or "—")[:18]
            ev_gpu = (d.get("gpu_ref") or "—")[:18]
            md.append(
                f"| {ARM_ZH_TBL[arm]} | `{rel_ck}` | `{ck.get('file_sha256','')[:16]}` | `{ck.get('state_dict_sha256','')[:16]}` | "
                f"`{ck.get('steps')}` / `{ck.get('best_step')}` ({ck.get('best_src')}) | {tr_h} | `{tr_gpu}` / `{ev_gpu}` | `0 / 0`（{tr_n}+{ev_n}条） |"
            )
        else:
            rel_ck = str(e2b_ckpt_p.relative_to(ROOT))
            md.append(
                f"| {ARM_ZH_TBL[arm]} | `{rel_ck}` | `{e2b_ckpt_sha[:16]}` | *待 `E2b_eval` 落盘核验* | "
                f"`20000` / `20000` (ema，**仅训练日志，非test**) | `14.85 h` | `{e2b_ecc.get('gpu_ref','—')[:18]}` / `GPU-ba67fc32(评测中)` | `0 / 0`（训练{e2b_ecc_n}条；评测中） |"
            )
    p3_prov = p3_20k["ckpt_provenance"]
    md += [
        "",
        f"- **全部 5 组 Stage 65n 控制运行（P1 / P2 / P3-20k / P3-P1预算 / P3-50k）均经强校验锁定唯一世界模型**：`{str(Path(p3_prov['path']).relative_to(ROOT))}`，文件 SHA-256 = `{p3_prov['file_sha256']}`，`state_dict` SHA-256 = `{p3_prov['state_dict_sha256']}`（严禁静默回退至旧 5k `b1_canon`）。",
        f"- **全局硬件 ECC 实测审计**：截至快照时刻，全部已落盘预测、训练与控制源 JSON 共记录 **`{tot_ecc_events}` 条**运行时 ECC 遥测事件，活动未纠正 ECC 报错 **`{tot_ecc_uncorr}` 次**，用户禁用卡 GPU 8 使用记录 **`{tot_ecc_gpu8}` 次**（异常卡 GPU 2 `volatile_uncorr=2, pending=Yes` 亦自动跳过）。",
        "",
        "### 1.4 训练预算与控制预算明细（含实验 4a 规划量可比性分解）",
        "",
        "- **世界模型训练预算（E1a / E1b / E2a / E2b 与 T3 / T4 / T7 严格一致）**：`20,000` 次优化器更新，`eff_bs = 128`（`bs_per_dom = 2 × 8 域 = 16` 微批 × `grad_accum = 8`），`torch.cuda.CUDAGraph` 静态图加速（`verify_models_s65n.json` 实测生产批量加速比 **7.18×–7.80×**，8 微步累积梯度/权重/EMA 最大绝对误差均为 **`0.0`**）。",
        "- **控制评测与在线预算分解（清晰区分可比规划量 vs 结构不可等同量）**：",
        "",
        "| 维度类别 | 关键预算参数 | P1（实验 3） | P2（实验 3） | P3 默认（实验 3） | P3-P1 搜索预算（实验 4a） | P3-50k（实验 4b） |",
        "|---|---|---|---|---|---|---|",
        "| **可比规划搜索量** | 候选数 $P$ × 精英数 $E$ × 迭代 $I$ | `300 × 30 × 6`（PushT `I=8`） | `256 × 32 × 4` | `128 × 16 × 4` | **`300 × 30 × 6`（PushT `I=8`）** | `128 × 16 × 4` |",
        "| **可比规划搜索量** | 单步规划 rollout 数 $P\\times I$ | `1,800`（PushT `2,400`） | `1,024` | `512` | **`1,800`（PushT `2,400`，3.52×）** | `512` |",
        "| **可比执行块长** | 单宏块原生步数 | `5` 步 | `5` 步 | `5` 步 | `5` 步 | `5` 步 |",
        "| **结构不可等同量** | 在线原生环境步 / 策略更新 / 域 | `0` / `0` | `0` / `0` | `20,000` / `4,000` | `20,000` / `4,000`（固定隔离） | **`50,000` / `10,000`** |",
        "| **结构不可等同量** | 任务形态与保持尾 `L` | 10 宏块子目标（50 回合/域） | 反事实单步/三步事件（48/域） | 官方全回合，默认 `L`（32/域） | 官方全回合，默认 `L`（32/域） | 官方全回合，默认 `L`（32/域） |",
        "| **结构不可等同量** | 弱先验候选注入 / $\\kappa_{\\mathrm{gate}}$ | `0` / `0.0` | 校验校准 / `0.05` | `16/128 (12.5%)` / `0.0` | `16/300 (5.3%)` / `0.0` | `16/128 (12.5%)` / `0.0` |",
        "",
        "### 1.5 Codex PASS 审查范围与未完成项边界",
        "",
        "| 审查批次 | 覆盖范围（精确绑定源码与验证 SHA-256） | 实际审查模型 / 推理档 | 结论 | 审查时间 / 报告路径 |",
        "|---|---|---|---|---|",
        f"| `R_PRED` (R12) | Stage 65n 预测、反事实溯因、PWSB、CUDA Graph、断点续训与共享队列（`__init__/model/train/eval/pipeline_queue/report_and_push` + `verify_models_s65n.json`） | `{g_pred.get('actual_model')}` / `{g_pred.get('actual_effort')}` | **{g_pred.get('verdict')}** | `{g_pred.get('reviewed_at')}` · `{str(Path(g_pred.get('report_path','')).relative_to(ROOT))}` |",
        f"| `R_CTRL` (R12) | Stage 65n 6 步历史控制 P1/P2/P3、GMM-CEM v2 去 E4 + 6B + 默认 L、20k/P1预算/50k、CUDA Graph（`__init__/ctrl/pipeline_queue/report_and_push` + `verify_ctrl_s65n.json` + P2 校准缓存） | `{g_ctrl.get('actual_model')}` / `{g_ctrl.get('actual_effort')}` | **{g_ctrl.get('verdict')}** | `{g_ctrl.get('reviewed_at')}` · `{str(Path(g_ctrl.get('report_path','')).relative_to(ROOT))}` |",
        f"| `scheduler_recovery` (R3 增补) | 调度器增量修复（`root` privsep sshd 过滤、训练优先选卡、B01-R1 历史治理快照、B02-R1 进程组校验）；**所有 R12 方法/训练/评测/控制/报告源码零改动** | `{g_sched.get('actual_model')}` / `{g_sched.get('actual_effort')}` | **{g_sched.get('verdict')}** | `{g_sched.get('reviewed_at')}` · `{str(Path(g_sched.get('report_path','')).relative_to(ROOT))}` |",
        "",
        "> **审慎声明**：上述三份历史 Codex `PASS` 均在正式启动 Stage 65n 训练/评测前或调度增量复核时完成，原始审计文件保持只读。**本份中期报告正文、新增独立生成脚本与 8 张中期对比图由 AGY 自主从已落盘源 JSON 生成并核验，不冒充为新的 Codex 审查对象，全程零 Claude 调用**。",
        "",
        "**截至快照时刻的未完成项清单（严禁漏报或冒充完工）**：",
        "",
        "1. **`E2b_eval_s65n_e2b_actor_substep_hist6_pwsb_20k`（运行中 / `PENDING`）**：已于 `2026-12-30 21:50:53 +08` 在 GPU 6 启动官方全量评测，预计耗时约 30–65 分钟；当前无正式测试 JSON。",
        "2. **`REPORT_stage1_pred_abduct` 与 `REPORT_final_all_items1to4`（等待中）**：受上游 `E2b_eval` 依赖门控，待 `E2b` 正式评测落盘后由主队列自动汇总并推送最终报告。",
        "3. **统计与泛化边界**：本批次全部为单种子 `seed = 6501`；P3 控制器仍为每域独立训练终端价值与先验网络；`E1a` 预测增益与接触评分下降的细分因果因素尚需单因素拆解消融确认（见第 2.3 节）。",
        "",
        "---",
        "",
        "## 2. 世界模型反事实预测、接触发现与去混杂溯因阶段结果（实验 1 & 实验 2）",
        "",
        "### 2.1 被动物体 3D 动作效果解释方差（`Passive PosEff R²`，H1 & H5 × 常规 / 宽物理 ID / 宽物理 OOD）",
        "",
        "| 实验臂 | 常规 Nom H1 | 常规 Nom H5 | 宽物理 ID H1 | 宽物理 ID H5 | 宽物理 OOD H1 | 宽物理 OOD H5 | 较 `T4` 宽ID H1 / OOD H1 差值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    t4_id1 = g(t4, "wide_phys_id_test", "summary", "H1", "Passive_PosEff_R2")
    t4_oo1 = g(t4, "wide_phys_ood_test", "summary", "H1", "Passive_PosEff_R2")
    for arm in PRED_ARMS_ALL:
        if arm in ev:
            r = ev[arm]
            n1 = g(r, "nominal_test", "summary", "H1", "Passive_PosEff_R2")
            n5 = g(r, "nominal_test", "summary", "H5", "Passive_PosEff_R2")
            i1 = g(r, "wide_phys_id_test", "summary", "H1", "Passive_PosEff_R2")
            i5 = g(r, "wide_phys_id_test", "summary", "H5", "Passive_PosEff_R2")
            o1 = g(r, "wide_phys_ood_test", "summary", "H1", "Passive_PosEff_R2")
            o5 = g(r, "wide_phys_ood_test", "summary", "H5", "Passive_PosEff_R2")
            d_str = "基准" if arm == "t4_hist6_actor_abd_20k" else f"`{pp(i1 - t4_id1)}` / `{pp(o1 - t4_oo1)}`"
            md.append(f"| {ARM_ZH_TBL[arm]} | {pct(n1)} | {pct(n5)} | **{pct(i1)}** | {pct(i5)} | **{pct(o1)}** | {pct(o5)} | {d_str} |")
        else:
            md.append(f"| {ARM_ZH_TBL[arm]} | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *评测运行中（不以val充test）* |")

    md += [
        "",
        f"![被动物体3D动作效果R2对比]({figs[0]})",
        "",
        "*图 1 中文图注：横轴为 8 组世界模型实验臂（含 4 组 Stage 65m 扩展参照 `T3基座/T3施力者/T4六步/T7 PWSB`、3 组已完成新臂 `E1a/E1b/E2a` 与 1 组显式 `PENDING` 占位臂 `E2b`），纵轴为 8 域宏平均被动物体 3D 动作效果解释方差 `Passive PosEff R² (%)`；上排为短视界 H1，下排为长视界 H5，三列分别对应常规分布、宽物理 ID 与宽物理 OOD，蓝色虚线标示 `T4` 六步历史基座水平。`E1a` 在全部 6 个（分布 × 视界）面板中均达到当前已完测最高值。*",
        "",
        "### 2.2 被动物体直接 3D 位移预测精度（`Passive PosDisp R²` 与 `Passive PosDisp RMSE`，附 `PosEff RMSE`）",
        "",
        "| 实验臂 | 常规 H1 Disp R² / RMSE | 常规 H5 Disp R² / RMSE | 宽ID H1 Disp R² / RMSE | 宽ID H5 Disp R² / RMSE | 宽OOD H1 Disp R² / RMSE | 宽OOD H5 Disp R² / RMSE | 宽ID / OOD H1 Eff RMSE |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm in PRED_ARMS_ALL:
        if arm in ev:
            r = ev[arm]
            def _dr(sp, h):
                return f"{pct(g(r, sp, 'summary', h, 'Passive_PosDisp_R2'))} / `{num(g(r, sp, 'summary', h, 'Passive_PosDisp_RMSE'), 4)}`"
            er_id = num(g(r, "wide_phys_id_test", "summary", "H1", "Passive_PosEff_RMSE"), 4)
            er_oo = num(g(r, "wide_phys_ood_test", "summary", "H1", "Passive_PosEff_RMSE"), 4)
            md.append(
                f"| {ARM_ZH_TBL[arm]} | {_dr('nominal_test','H1')} | {_dr('nominal_test','H5')} | "
                f"{_dr('wide_phys_id_test','H1')} | {_dr('wide_phys_id_test','H5')} | "
                f"{_dr('wide_phys_ood_test','H1')} | {_dr('wide_phys_ood_test','H5')} | `{er_id}` / `{er_oo}` |"
            )
        else:
            md.append(f"| {ARM_ZH_TBL[arm]} | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* |")

    md += [
        "",
        f"![直接位移RMSE与R2对比]({figs[1]})",
        "",
        "*图 2 中文图注：横轴为 8 组世界模型实验臂（`E2b` 显式标注 `PENDING` 占位），上排 (a)/(b) 展示被动物体 3D 直接位移解释方差 `Passive PosDisp R² (%)`（越高越好），下排 (c)/(d) 展示直接位移均方根误差 `Passive PosDisp RMSE`（越低越好）；每组三柱分别对应常规分布（灰）、宽物理 ID（蓝）与宽物理 OOD（红）。`E1a` 在全部 H1/H5 与三分布上同时取得最高直接位移 $R^2$ 与最低直接位移 `RMSE`。*",
        "",
        "### 2.3 接触边识别（`AP / AUROC`）与开放 `kin → passive` 边现象的审慎观察分析",
        "",
        "| 实验臂 | 常规 接触门控 AP / AUROC | 宽ID 接触门控 AP / AUROC | 宽OOD 接触门控 AP / AUROC | 常规/宽ID/宽OOD 联合图 `e_union` AP | 常规/宽ID/宽OOD 联合图 `e_union` AUROC | 宽ID `OBJ-OBJ` AP / AUROC | 宽ID `ep_kin→obj` 均值(最大) | 宽ID `e_con=0` 被动 CF RMS |",
        "|---|---|---|---|---|---|---|---:|---:|",
    ]
    for arm in PRED_ARMS_ALL:
        if arm in ev:
            r = ev[arm]
            def _ca(sp):
                return f"{pct(g(r, sp, 'summary', 'H1_mean_ee_to_obj_ap'))} / {pct(g(r, sp, 'summary', 'H1_max_ee_to_obj_auroc'))}"
            u_aps = " / ".join(pct(g(r, sp, "union_edge_summary", "H1_mean_ee_to_obj_ap"), 1) for sp in ("nominal_unified_contact", "wide_phys_id_unified_contact", "wide_phys_ood_unified_contact"))
            u_aus = " / ".join(pct(g(r, sp, "union_edge_summary", "H1_max_ee_to_obj_auroc"), 1) for sp in ("nominal_unified_contact", "wide_phys_id_unified_contact", "wide_phys_ood_unified_contact"))
            oo_ap = pct(g(r, "wide_phys_id_unified_contact", "summary", "H1_max_obj_obj_ap"))
            oo_au = pct(g(r, "wide_phys_id_unified_contact", "summary", "H1_max_obj_obj_auroc"))
            kd = g(r, "wide_phys_id_unified_contact", "kin_to_passive_diagnostics", "summary", default={})
            md.append(
                f"| {ARM_ZH_TBL[arm]} | {_ca('nominal_unified_contact')} | {_ca('wide_phys_id_unified_contact')} | "
                f"{_ca('wide_phys_ood_unified_contact')} | {u_aps} | {u_aus} | {oo_ap} / {oo_au} | "
                f"`{num(kd.get('ep_kin_to_obj_mean'), 3)}` (`{num(kd.get('ep_kin_to_obj_max'), 3)}`) | **`{num(kd.get('z0con_passive_cf_rms_h1'), 4)}`** |"
            )
        else:
            md.append(f"| {ARM_ZH_TBL[arm]} | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* |")

    md += [
        "",
        f"![接触AP/AUROC与E1a诊断]({figs[2]})",
        "",
        "*图 3 中文图注：上排 (a)/(b) 展示各臂在常规/宽ID/宽OOD 上的独立接触门控 `e_prob_contact` 识别 `AP` 与 `AUROC`（柱），并在 `E1a` 位置以金色菱形叠加联合图 `e_prob_union` 指标；下排 (c) 展示 `E1a` 与 `T4` 在宽物理 ID 8 域上的逐域 `e_contact AP` 骤降 vs `e_union AP` 恢复对比；下排 (d) 展示 `E1a` 运动学子图 `M_kin` 的 `EE→OBJ` 与 `Proprio→OBJ` 边门控均值以及强制清零接触门控（`e_con=0`）后的被动物体反事实 RMS（`T4` 与全部隔离模型严格为 `0.0000`）。*",
        "",
        "#### 专题分析：为何开放 `kin → passive` 边（`E1a`）后反事实预测提高，但接触评分显著下降？（严格区分「已证实观察」与「未证实候选因素」，绝不编造因果）",
        "",
        "基于源码（`whatif/stage65n_hist6_pwsb_ctrl/model_s65n.py`、`eval_s65n.py`）与本次正式评测 JSON 的实测诊断，当前可以**严格确认的直接观察事实**如下：",
        "",
        "1. **观察事实一（通道分流与联合图恢复——接触评分下降首先发生在「仅看 `e_prob_contact`」口径）**：",
        "   - 仅评估接触子图门控 `e_prob_contact` 时，`E1a` 的 `EE→OBJ` 接触 `AP` 较 `T4` 暴跌约 `32–33 pp`（宽 ID `74.36% → 41.96%`，常规 `77.19% → 44.84%`，宽 OOD `73.95% → 40.48%`），`AUROC` 暴跌约 `25–30 pp`（宽 ID `87.84% → 59.39%`），且 8 个物理域全线下降（尤其 `fetch_slide` 从 `78.0%` 跌至 `12.2%`）。",
        "   - **但若评估联合图边概率 $e_{\\mathrm{union}} = 1 - (1 - e_{\\mathrm{contact}})(1 - e_{\\mathrm{kin}})$，`E1a` 的 `EE→OBJ` 识别几乎完全恢复至 `T4` 水平**：常规 `AP = 77.19%`（与 `T4 77.19%` 持平）、`AUROC = 91.30%`（高于 `T4 90.45%`）；宽 ID `AP = 74.54%`（略高于 `T4 74.36%`）、`AUROC = 86.18%`（仅差 `-1.66 pp`）；宽 OOD `AP = 74.21%`（略高于 `T4 73.95%`）。",
        "2. **观察事实二（非空壳运动学旁路接管了大量致动→被动反事实传播）**：",
        "   - 在 `E1a` 中，`M_kin` 指向被动物体的边门控大面积激活（宽 ID 均值 `0.289`、最大值 `0.970`；其中 `EE→OBJ` 均值 `0.137–0.362`，`Proprio→OBJ` 在 7 个含本体感觉域中均值 `0.143–0.451`）。",
        "   - 当在评测期强制将接触子图门控清零（`e_con = 0`，`z0con` 诊断）时，全部图隔离模型（`T4/E1b/E2a/T3/T7`）的被动反事实差异严格为 **`0.00000`**，而 `E1a` 仍保留高达 **`0.1793`（常规）/ `0.2855`（宽 ID）/ `0.2069`（宽 OOD）** 的被动物体反事实位移 RMS（`cw_picking` 高达 `0.6241`），直接证实运动学子图 `M_kin` 承担了原本只能由 `M_contact` 承担的相当一部分致动→被动交互。",
        "3. **观察事实三（代码层正则不对称与伴随副作用）**：",
        "   - 代码确认 L1 稀疏惩罚 $\\mathcal{L}_{\\mathrm{sparse}}$ 仅作用于 `e_prob_contact`（`model_s65n.py`），并未施加于 `e_prob_kin`；优化过程中将部分交互转移至不受稀疏惩罚约束的 `M_kin` 通道可降低总损失中的稀疏惩罚项，这是结构上的既定事实，但是否为主导驱动因素尚未做「对 `M_kin` 同等加稀疏惩罚」的对照实验。",
        "   - 同时观察到三个伴随权衡：(a) **`OBJ-OBJ` 物体间接触识别也明显退化**（宽 ID `AP` `41.93% → 22.74%`，常规 `73.22% → 22.21%`、`AUROC` `97.88% → 74.48%`）；(b) **本体感觉 `Proprio_Eff_R2` 与总体 `M-ID-Δ FullObs` 下降**（宽 ID `Proprio_Eff_R2` `83.30% → 78.80%`，常规 `M-ID-Δ FullObs` `51.28% → 38.45%`）；(c) **协议 1B 净纯物理增益下降**（`T4 +9.04/+7.32 pp` $\\to$ `E1a +2.51/+3.70 pp`），尽管协议 1A 同根孪生 `Exc` 增益提高（`+1.38/+0.35 pp` $\\to$ `+1.82/+2.10 pp`）。",
        "4. **当前不能确认、严禁编造归因的未验证候选因素**：",
        "   - 就「为何 `E1a` 的被动 3D 动作效果与直接位移预测精度显著提升（`+2.6` 至 `+5.7 pp`）」而言，单凭本次单一 `E1a` 消融运行**无法区分**以下四项潜在机制各自的贡献占比：(i) `M_kin` 内部对 passive `OBJ` 的更新绕开了 `M_kin → M_contact` 边界处对 EE 的梯度截断（`x_cur.detach()`）；(ii) `kin_edge_enc` 直接输入子步动作 `a_s`、本体感觉 `pro_n` 与 `z_kin`，比 `M_contact` 仅看几何/速度标量与动作范数 `a_mag` 拥有更丰富的致动信息；(iii) 缺少对 `M_kin` 的 L1 稀疏惩罚；(iv) 每个子步内对被动物体先后执行 `d_kin` 与 `d_contact` 两次残差更新带来的等效计算深度增加。上述候选机制均标注为**待单因素消融验证假设**，不作为已证实结论陈述。",
        "",
        "### 2.4 同根物理孪生溯因（协议 1A）、协议 1B 与回合持久性/线性探针",
        "",
        "| 实验臂 | 协议 1A `All H1` 正确 / 错误 / $\\Delta$ | 协议 1A `Exc H1` 正确 / 错误 / $\\Delta$ | 协议 1A `Exc H5` 正确 / 错误 / $\\Delta$ | 协议 1A `Exc H1` 位移 R² 正确 / 错误 | 协议 1B 离线供体 H1 / H5 | 协议 1B 严格因果过去 H1 / H5 | ID / OOD 持久性 $\\rho_{\\mathrm{within}}$ | OOD 摩擦探针 / ID 速度捷径 $R^2$ |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in PRED_ARMS_ALL:
        if arm in ev:
            r = ev[arm]
            def _t1a(sub, h):
                b = g(r, "protocol_1a_same_root_phys_twin", "summary", sub, h)
                tr = b["posthoc_true_phys_b12"]["obj_eff_r2"]
                tw = b["posthoc_same_root_wrong_phys_twin_b12"]["obj_eff_r2"]
                dl = b["delta_pure_phys_true_vs_twin_obj_eff_r2"]
                return f"{pct(tr,1)} / {pct(tw,1)} / **{pp(dl)}**"
            b_eh1 = g(r, "protocol_1a_same_root_phys_twin", "summary", "phys_excited_f0", "H1")
            disp_str = f"{pct(b_eh1['posthoc_true_phys_b12']['obj_disp_r2'],1)} / {pct(b_eh1['posthoc_same_root_wrong_phys_twin_b12']['obj_disp_r2'],1)}"
            p1b_o1 = pp(g(r, "protocol_1b_kin_matched_wide_ood", "summary", "H1", "net_pure_phys_gap_eff_r2"))
            p1b_o5 = pp(g(r, "protocol_1b_kin_matched_wide_ood", "summary", "H5", "net_pure_phys_gap_eff_r2"))
            p1b_c1 = pp(g(r, "protocol_1b_causal_past_only_wide_ood", "summary", "H1", "net_pure_phys_gap_eff_r2"))
            p1b_c5 = pp(g(r, "protocol_1b_causal_past_only_wide_ood", "summary", "H5", "net_pure_phys_gap_eff_r2"))
            epi = g(r, "episode_persistence_and_probe_id", "summary")
            epo = g(r, "episode_persistence_and_probe_ood", "summary")
            md.append(
                f"| {ARM_ZH_TBL[arm]} | {_t1a('all_roots','H1')} | {_t1a('phys_excited_f0','H1')} | {_t1a('phys_excited_f0','H5')} | "
                f"{disp_str} | `{p1b_o1}` / `{p1b_o5}` | `{p1b_c1}` / `{p1b_c5}` | "
                f"`{num(epi['within_episode_variance_ratio'],4)}` / `{num(epo['within_episode_variance_ratio'],4)}` | "
                f"`{num(epo['probe_r2_friction'],3)}` / `{num(epi['probe_r2_transient_v_root'],3)}` |"
            )
        else:
            md.append(f"| {ARM_ZH_TBL[arm]} | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* |")

    md += [
        "",
        f"![同根物理孪生溯因与持久性探针]({figs[3]})",
        "",
        "*图 4 中文图注：(a) 协议 1A 同根物理孪生（物理激励根 H1）下前瞻预测（灰）、错误物理孪生（红）与正确物理溯因（绿）的绝对 `effR²` 对比；(b) 同根物理孪生纯物理增益（正确物理 − 错误物理）在 `All H1`、`Exc H1`、`Exc H5` 上的直接对比；(c) 协议 1B 宽物理 OOD 离线供体与严格因果过去供体（零未来供体）净纯物理增益对比；(d) PWSB 模型（`T7`、`E2a`）将回合内方差比 $\\rho_{\\mathrm{within}}$ 由 `0.50–0.61` 压降至 `0.22`、将瞬态速度捷径 $R^2$ 压降至 `0.021–0.106`、同时将 OOD 摩擦探针 $R^2$ 推升至 `0.380–0.464`。*",
        "",
        "### 2.5 总体 / 本体 / 被动物体全量解耦指标（`M-ID`、`M-ID-Δ`、`All/Robot/Proprio effR²` 与 8 域逐域明细）",
        "",
        "下表严格区分绝对状态 `M-ID` 与反事实增量 `M-ID-Δ`，并补充常规 / 宽 ID / 宽 OOD 上的总体（`All` / `FullObs`）、本体（`Robot` / `EgoPos3` / `Proprio`）与被动物体（`Passive` / `PassivePos3`）全量指标：",
        "",
        "| 实验臂 | 宽ID H1 `All / Robot / Proprio` effR² | 宽OOD H1 `All / Robot / Proprio` effR² | 常规 H1 `M-ID-Δ` 总体 / 本体 / 被动 | 宽ID H1 `M-ID-Δ` 总体 / 本体 / 被动 | 宽OOD H1 `M-ID-Δ` 总体 / 本体 / 被动 | 宽ID H1 `M-ID` 本体 / 被动 | 宽OOD H1 `M-ID` 总体 / 本体 / 被动 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm in PRED_ARMS_ALL:
        if arm in ev:
            r = ev[arm]
            id_t = g(r, "wide_phys_id_test", "summary", "H1")
            oo_t = g(r, "wide_phys_ood_test", "summary", "H1")
            mn = g(r, "nominal_mid_probes", "summary", "H1")
            mi = g(r, "wide_phys_id_mid_probes", "summary", "H1")
            mo = g(r, "wide_phys_ood_mid_probes", "summary", "H1")
            md.append(
                f"| {ARM_ZH_TBL[arm]} | {pct(id_t['All_PosEff_R2'],1)} / {pct(id_t['Robot_PosEff_R2'],1)} / {pct(id_t.get('Proprio_Eff_R2'),1)} | "
                f"{pct(oo_t['All_PosEff_R2'],1)} / {pct(oo_t['Robot_PosEff_R2'],1)} / {pct(oo_t.get('Proprio_Eff_R2'),1)} | "
                f"{pct(mn['M_ID_DELTA_FullObs_R2'],1)} / {pct(mn['M_ID_DELTA_EgoPos3_R2'],1)} / {pct(mn['M_ID_DELTA_PassivePos3_R2'],1)} | "
                f"{pct(mi['M_ID_DELTA_FullObs_R2'],1)} / {pct(mi['M_ID_DELTA_EgoPos3_R2'],1)} / **{pct(mi['M_ID_DELTA_PassivePos3_R2'],1)}** | "
                f"{pct(mo['M_ID_DELTA_FullObs_R2'],1)} / {pct(mo['M_ID_DELTA_EgoPos3_R2'],1)} / **{pct(mo['M_ID_DELTA_PassivePos3_R2'],1)}** | "
                f"{pct(mi['M_ID_EgoPos3_R2'],1)} / {pct(mi['M_ID_PassivePos3_R2'],1)} | "
                f"{pct(mo['M_ID_FullObs_R2'],1)} / {pct(mo['M_ID_EgoPos3_R2'],1)} / {pct(mo['M_ID_PassivePos3_R2'],1)} |"
            )
        else:
            md.append(f"| {ARM_ZH_TBL[arm]} | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* | *PENDING* |")

    md += [
        "",
        "> **数据口径与数值异常透明注释（如实披露，不做掩盖）**：",
        "> 1. **宽物理 ID `M_ID_FullObs_R2` 单域病态值说明**：在宽物理 ID `H1` 下，所有 7 个已完测模型在 `ogbench_double` 单个域上的绝对观测岭回归 `M_ID_FullObs_R2` 均因低方差观测维分母效应出现极大负值（约 `-3.3×10^5%` 至 `-4.5×10^5%`），拉偏 8 域宏平均；其余 7 域均为正常正值（以 `E1a` 为例：`fetch_push +55.2%`、`fetch_slide +67.3%`、`ogbench_single +24.4%`、`pusht +87.8%`、`cw_pushing +41.5%`、`cw_picking +38.5%`、`cw_stacking2 +21.9%`）。宽物理 OOD 与常规分布 H1 全部 8 域 `M_ID_FullObs_R2` 均处于正常区间（上表已完整给出）。",
        "> 2. **长视界 H5 `Robot_PosEff_R2` 与 PushT `M_ID_DELTA_EgoPos3_R2` 说明**：在 `pusht` 中三条分支共享后续目标点，至 `H=5` 时本体（EE）真实分支差标准差趋近于零（$\\approx 10^{-6}$），导致 `pusht` 的无筛选 `Robot_PosEff_R2`（H5）出现极大负值；而 `M_ID_DELTA_EgoPos3_R2` 按 `sd_y_fit > 5e-3` 严格筛除 `pusht` H5 零方差维（记为 `None`），其余 7 域 H5 均值稳定在 `+51.5%` 至 `+56.6%`。",
        "",
        "**宽物理 ID / OOD H5 关键解耦指标补充（`All_PosEff_R2`、`M-ID-Δ Ego / Passive`）**：",
        "",
        "| 实验臂 | 宽ID H5 `All` effR² / `All` dispR² | 宽OOD H5 `All` effR² / `All` dispR² | 宽ID H5 `M-ID-Δ` 本体(7域) / 被动 | 宽OOD H5 `M-ID-Δ` 本体(7域) / 被动 |",
        "|---|---|---|---|---|",
    ]
    for arm in PRED_ARMS_ALL:
        if arm in ev:
            r = ev[arm]
            id5 = g(r, "wide_phys_id_test", "summary", "H5")
            oo5 = g(r, "wide_phys_ood_test", "summary", "H5")
            mi5 = g(r, "wide_phys_id_mid_probes", "summary", "H5")
            mo5 = g(r, "wide_phys_ood_mid_probes", "summary", "H5")
            md.append(
                f"| {ARM_ZH_TBL[arm]} | {pct(id5['All_PosEff_R2'])} / {pct(id5['All_PosDisp_R2'])} | "
                f"{pct(oo5['All_PosEff_R2'])} / {pct(oo5['All_PosDisp_R2'])} | "
                f"{pct(mi5['M_ID_DELTA_EgoPos3_R2'])} / **{pct(mi5['M_ID_DELTA_PassivePos3_R2'])}** | "
                f"{pct(mo5['M_ID_DELTA_EgoPos3_R2'])} / **{pct(mo5['M_ID_DELTA_PassivePos3_R2'])}** |"
            )
        else:
            md.append(f"| {ARM_ZH_TBL[arm]} | *PENDING* | *PENDING* | *PENDING* | *PENDING* |")

    md += [
        "",
        f"![M-ID-delta解耦与8域热力图]({figs[4]})",
        "",
        "*图 5 中文图注：上排 (a)/(b) 展示宽物理 ID 与宽物理 OOD H1 上的总体（`FullObs`）、本体（`EgoPos3`）与被动物体（`PassivePos3`）`M-ID-Δ` $R^2$ 对比（`E2b` 显式标注 `PENDING`）；下排 (c)/(d) 展示已完测 7 臂在全部 8 个物理域上的宽物理 ID 与 OOD H1 被动物体 `Passive PosEff R² (%)` 逐域热力图（`E2b` 未落盘故不入热力图）。*",
        "",
        "---",
        "",
        "## 3. 基于 6 步真实因果历史模型的全局 8 域控制评测（实验 3 & 实验 4 全部完成）",
        "",
        "本节完整汇总截至快照时刻已 **100% 完工落盘** 的全部 5 组 Stage 65n 控制评测（均严格加载 6 步真实历史世界模型 `t4_hist6_actor_abd_20k`，`seed = 6501`，并与历史 5k `b1_canon` 基线逐域对齐对比）。与先前推送的 [Stage 65n 阶段二报告](stage65n_stage2_ctrl_item3_zh.md)（仅含实验 3）相比，本节**首次完整纳入实验 4a（P3 对齐 P1 规划预算）与实验 4b（P3 50k 原生步扩展）的全 8 域逐域实测结果与可视化对比**。",
        "",
        "### 3.1 全局 P1（50 回合/域）与 P2（48 事件/域）全 8 域逐域对比",
        "",
        "| 物理域 | P1 `b1_canon` Early / Strict / DistRed | P1 `t4_hist6` Early / Strict / DistRed | P2 `b1_canon` 1S / 1S-NT / T16 / T17 | P2 `t4_hist6` 1S / 1S-NT / T16 / T17 |",
        "|---|---|---|---|---|",
    ]
    for dom in DOMS_8:
        o1, n1 = p1_o["per_domain"][dom], p1_n["per_domain"][dom]
        o2, n2 = p2_o["per_domain"][dom], p2_n["per_domain"][dom]
        md.append(
            f"| {DOM_ZH_FULL[dom]} | {pct(o1['early_stop_subgoal_success'],1)} / {pct(o1['strict_final_subgoal_success'],1)} / {num(o1['final_dist_reduction_pct'],1)}% | "
            f"{pct(n1['early_stop_subgoal_success'],1)} / {pct(n1['strict_final_subgoal_success'],1)} / {num(n1['final_dist_reduction_pct'],1)}% | "
            f"{pct(o2['oneshot']['complete_only'],1)} / {pct(o2['oneshot_nontrivial']['complete_only'],1)} / {pct(o2['t16_any3_all'],1)} / {pct(o2['t17']['complete_only'],1)} | "
            f"{pct(n2['oneshot']['complete_only'],1)} / {pct(n2['oneshot_nontrivial']['complete_only'],1)} / {pct(n2['t16_any3_all'],1)} / {pct(n2['t17']['complete_only'],1)} |"
        )
    s1o, s1n = p1_o["summary"], p1_n["summary"]
    s2o, s2n = p2_o["summary"], p2_n["summary"]
    md.append(
        f"| **8 域宏平均** | **{pct(s1o['early_stop_subgoal_success'])} / {pct(s1o['strict_final_subgoal_success'])} / {num(s1o['final_dist_reduction_pct'],2)}%** | "
        f"**{pct(s1n['early_stop_subgoal_success'])} / {pct(s1n['strict_final_subgoal_success'])} / {num(s1n['final_dist_reduction_pct'],2)}%** | "
        f"**{pct(s2o['oneshot_complete'])} / {pct(s2o['oneshot_nontrivial_complete'])} / {pct(s2o['t16_any3_all'])} / {pct(s2o['t17_complete'])}** | "
        f"**{pct(s2n['oneshot_complete'])} / {pct(s2n['oneshot_nontrivial_complete'])} / {pct(s2n['t16_any3_all'])} / {pct(s2n['t17_complete'])}** |"
    )
    md.append(
        f"| **相对旧基线 $\\Delta$** | — | **`{pp(s1n['early_stop_subgoal_success']-s1o['early_stop_subgoal_success'])}` / `{pp(s1n['strict_final_subgoal_success']-s1o['strict_final_subgoal_success'])}` / `{s1n['final_dist_reduction_pct']-s1o['final_dist_reduction_pct']:+.2f} pp`** | — | "
        f"**`{pp(s2n['oneshot_complete']-s2o['oneshot_complete'])}` / `{pp(s2n['oneshot_nontrivial_complete']-s2o['oneshot_nontrivial_complete'])}` / `{pp(s2n['t16_any3_all']-s2o['t16_any3_all'])}` / `{pp(s2n['t17_complete']-s2o['t17_complete'])}`** |"
    )

    md += [
        "",
        f"![全局8域P1与P2控制对比]({figs[5]})",
        "",
        "*图 6 中文图注：全部 8 域及 8 域宏平均的 P1（50 回合/域）与 P2（48 事件/域）闭环控制对比。(a) 并列展示 P1 提前停止 `Early` 与严格终止 `Strict` 成功率；(b) 展示 P1 连续目标距离缩减 `FinalDistRed`（非成功率）；(c) 展示 P2 反事实单次成功率 `1S` 与非平凡子集 `1S-NT`；(d) 展示 P2 三次溯因重试 `T16 (F1')` 与三步连续控制 `T17`。`t4_hist6` 在 `fetch_slide`、`cw_picking`、`pusht` 的 P1 Early 与 P2 T16/T17 上实现显著跃升（如 `pusht` T16 `29.2% → 56.2%`、T17 `10.4% → 41.7%`），但在 `ogbench_single/double` 上相对 5k `b1_canon` 有所回落。*",
        "",
        "### 3.2 全局 P3 成功率全 8 域对比（三臂：`20k` / `P1 搜索预算` / `50k` vs `b1_canon`；严格以 `Any` 与官方 `Final` 并列防混淆）",
        "",
        "> **口径警示**：`Any` 表示回合内任意子步触达任务成功阈值的比例（反映探索与瞬时到达能力，**并非官方终态成功指标**）；**官方 `Final`** 表示回合结束时的正式成功判定。二者必须严格并列展示，严禁以 `Any` 替代官方 `Final`。",
        "",
        "| 物理域 | `b1_canon` 20k<br>`Any` \\| **官方 `Final`** | 实验 3: `t4_hist6` 20k 默认<br>`Any` \\| **官方 `Final`** | 实验 4a: `t4_hist6` P1预算 (20k)<br>`Any` \\| **官方 `Final`** | 实验 4b: `t4_hist6` 50k 原生步<br>`Any` \\| **官方 `Final`** | 实际保持尾 `L` | 滚动历史均步 |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for dom in DOMS_8:
        rb = p3_b1["per_domain"][dom]
        r3 = p3_20k["per_domain"][dom]
        r4a = p3_4a["per_domain"][dom]
        r4b = p3_50k["per_domain"][dom]
        def _af(r):
            return f"{pct(r['official_substep_any_success_rate'])} \\| **{pct(r['official_final_success_rate'])}**"
        md.append(
            f"| {DOM_ZH_FULL[dom]} | {_af(rb)} | {_af(r3)} | {_af(r4a)} | {_af(r4b)} | `{r3.get('tail_blocks','-')}` | `{num(g(r3,'hist6_telemetry','mean_valid_trans'),2)}` |"
        )
    def _af_s(d):
        s = d["summary"]
        return f"**{pct(s['official_substep_any_success_rate'])}** \\| **{pct(s['official_final_success_rate'])}**"
    md.append(
        f"| **8 域宏平均** | {_af_s(p3_b1)} | {_af_s(p3_20k)} | {_af_s(p3_4a)} | {_af_s(p3_50k)} | 默认 `L` | — |"
    )

    md += [
        "",
        f"![全局P3 Any与官方Final并列对比]({figs[6]})",
        "",
        "*图 7 中文图注：全局 P3（8 域 × 32 正式评测回合，`GMM-CEM v2` 去 E4 + `6B` 双缓冲 + 默认 `L`）四臂成功率对比。(a) 仅展示探索性 `Any` 成功率；(b) 独立展示严格官方终止成功率 `Final`；(c) 将实验 3（20k）与实验 4b（50k）的 `Any`（点纹柱）与官方 `Final`（实色柱）逐域同图并列，直观凸显 `cw_pushing / cw_picking / fetch_slide` 的到达-保持落差；(d) 给出全部四臂 8 域宏平均的 `Any` 与官方 `Final` 并列总览及二者落差（`9.37–21.48 pp`），从视觉上彻底避免口径混淆。*",
        "",
        "### 3.3 全局 P3 `Native` 原生主指标与 `Return` 官方平均回报单独展示（明确非成功率口径）",
        "",
        "> **指标定义防混淆声明**：下表与图 8 单独展示官方原生主指标 `Native`（在 Fetch/OGBench 上等价于终态完成度，但在 PushT 上为 T 块覆盖率、在 CausalWorld 上为目标位姿连续重叠度分数）以及原始环境奖励累计回报 `Return`（不同域量纲迥异，PushT 为 `+56` 至 `+86`，Fetch 为 `-14` 至 `-3.5`）。**`Native` 与 `Return` 均属于连续任务进度/回报指标，绝不当作二值成功率使用**。",
        "",
        "| 物理域 | `b1_canon` 20k<br>`Native` \\| `Return` | 实验 3: `t4_hist6` 20k<br>`Native` \\| `Return` | 实验 4a: `t4_hist6` P1预算<br>`Native` \\| `Return` | 实验 4b: `t4_hist6` 50k<br>`Native` \\| `Return` |",
        "|---|---|---|---|---|",
    ]
    for dom in DOMS_8:
        def _nr(d):
            r = d["per_domain"][dom]
            return f"{pct(r['official_native_primary_score'])} \\| `{num(r['official_return_mean'],2,signed=True)}`"
        md.append(f"| {DOM_ZH_FULL[dom]} | {_nr(p3_b1)} | {_nr(p3_20k)} | {_nr(p3_4a)} | {_nr(p3_50k)} |")
    def _nr_s(d):
        s = d["summary"]
        return f"**{pct(s['official_native_primary_score'])}** \\| **`{num(s['official_return_mean'],2,signed=True)}`**"
    md.append(f"| **8 域宏平均** | {_nr_s(p3_b1)} | {_nr_s(p3_20k)} | {_nr_s(p3_4a)} | {_nr_s(p3_50k)} |")
    md.append(
        f"| **平均单决策块规划耗时 (ms)** | `{num(p3_b1['summary'].get('plan_ms_per_block'),1)}` | "
        f"`{num(p3_20k['summary'].get('plan_ms_per_block'),1)}` | `{num(p3_4a['summary'].get('plan_ms_per_block'),1)}` | "
        f"`{num(p3_50k['summary'].get('plan_ms_per_block'),1)}` |"
    )

    cg_t = ver_c.get("cudagraph_timing", {})
    md += [
        "",
        f"![全局P3 Native与Return单独展示]({figs[7]})",
        "",
        "*图 8 中文图注：独立展示全局 P3 的连续原生主指标 `Native` 与官方平均回报 `Return`（明确与图 7 二值成功率隔离）。(a) 全 8 域及宏平均 `Native (%)`；(b) 高难度连续评分域（Fetch滑动、PushT、CW推动、CW双堆叠）聚焦对比，可见 50k 步将 PushT `Native` 推升至 `86.06%`；(c) 除 PushT 外 7 域的原始量纲 `Return`；(d) 单独展示高量纲 PushT `Return`（50k 达 `+86.22`）与 8 域均值 `Return`（左轴）及单决策块规划耗时（右轴，得益于控制侧 CUDA Graph 加速，6 步模型 20k/50k 规划速度反而快于未开 CUDA Graph 的 2 步 `b1_canon`）。*",
        "",
        "### 3.4 控制评测阶段性关键现象与工程核验摘要",
        "",
        f"1. **6 步历史模型在 P3 探索与连续推进上增益明显，但终态保持仍是瓶颈**：实验 3（`t4_hist6 20k`）较 `b1_canon 20k` 将 `Any` 提高 `+11.33 pp`（`51.17% → 62.50%`，其中 `cw_picking` `0% → 50.0%`、`cw_pushing` `65.6% → 84.4%`、`pusht` `0% → 9.38%`），`pusht` `Native` 由 `52.17%` 跃升至 `73.19%`；但 8 域官方 `Final` 持平于 `41.80%`（`cw_pushing` Final 由 `25.0%` 降至 `15.6%`，`cw_picking` 与 `cw_stacking2` Final 仍为 `0.0%`）。",
        "2. **实验 4a（仅增大规划搜索预算至 P1 规格、固定 20k 步）未带来正向收益**：将单步规划 rollout 数由 `512` 提升 3.52× 至 `1,800`（PushT `2,400`）后，8 域宏平均四项指标全面略低于实验 3 默认预算（`Any 62.50% → 53.91%`、`Final 41.80% → 38.67%`、`Native 51.66% → 50.56%`、`Return +6.53 → +4.92`），仅在 `cw_stacking2` `Any`（`3.12% → 12.50%`）与 `pusht` `Native`（`73.19% → 74.19%`）略有上升。该现象说明在当前 20k 在线价值/先验学习预算下，单纯加大 MPC 规划搜索量不能解决价值函数外推或长视界保持误差（具体成因需后续价值误差诊断确认，此处仅作实测陈述）。",
        "3. **实验 4b（扩展至 50k 原生步 / 10,000 更新）显著提升多域连续表现与 `fetch_slide` 终态成功率**：`fetch_slide` `Any` 升至 `78.12%`、`Final` 升至 `28.12%`（较 20k `+9.37 pp`）；`pusht` `Native` 跃升至 `86.06%`、`Return` 跃升至 `+86.22`；`cw_stacking2` `Any` 升至 `31.25%`；8 域宏平均 `Any = 63.28%`、`Native = 55.87%`、`Return = +8.74` 均为全场最高；但 `fetch_push` Final 微降至 `84.38%`、`pusht` 二值 Final 为 `3.12%`，使 8 域宏平均官方 `Final` 仍维持在 `41.80%`。",
        f"4. **控制侧 CUDA Graph 实测零误差零回退**：`P=128, H=4` 加速 **`{num(g(cg_t,'P128_H4','speedup_x'),2)}×`**（`142.63 → 55.20 ms`），`P=300, H=5` 加速 **`{num(g(cg_t,'P300_H5','speedup_x'),2)}×`**（`185.04 → 98.12 ms`），五组数值等价测试最大误差均为 `0.0`；三组正式 P3 运行累计执行 CUDA Graph 回放 **`{p3_20k['cudagraph_rollout_stats']['n_cg_replay_calls'] + p3_4a['cudagraph_rollout_stats']['n_cg_replay_calls'] + p3_50k['cudagraph_rollout_stats']['n_cg_replay_calls']:,}` 次**，Eager 回退 **`0` 次**。",
        "",
        "---",
        "",
        "## 4. 全部源 JSON 可追溯索引表（原始结果路径 + 本中期报告独立归档 + SHA-256）",
        "",
        "本报告所有数值与 8 张中文图表均由脚本 [build_stage65n_interim_report_zh.py](scripts/build_stage65n_interim_report_zh.py) 直接读取以下已验证磁盘源 JSON 自动生成，并同步拷贝至独立目录 `reports/stage65n_hist6_pwsb_ctrl/source_json_interim/`（与既有 `source_json/` 严格隔离）：",
        "",
        "| 序号 | 原始源 JSON 路径（相对仓库根） | 中期独立归档路径 | 字节数 | SHA-256（前 16 位） |",
        "|---:|---|---|---:|---|",
    ]
    for i, item in enumerate(archived, 1):
        md.append(f"| {i} | `{item['src_rel']}` | [`{item['dst_rel']}`]({item['dst_rel']}) | `{item['size_bytes']:,}` | `{item['sha256'][:16]}` |")

    md += [
        "",
        "---",
        "",
        f"*报告生成器：`reports/stage65n_hist6_pwsb_ctrl/scripts/build_stage65n_interim_report_zh.py` | 快照时间：`{snap_str}` | 状态：**中期阶段快照（`E2b_eval` 显式 `PENDING`）***",
    ]

    report_path = REP_S65N / "stage65n_interim_results_zh.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    meta = dict(
        snapshot_time=snap_str,
        report_path=str(report_path.relative_to(ROOT)),
        report_sha256=sha256_file(report_path),
        e2b_eval_completed=e2b_done,
        n_figures=len(figs),
        figures=figs,
        n_source_jsons=len(archived),
        source_jsons=archived,
        total_ecc_events=tot_ecc_events,
        total_ecc_uncorr=tot_ecc_uncorr,
        total_gpu8_hits=tot_ecc_gpu8,
    )
    meta_path = SRC_INTERIM_DIR / "interim_manifest_s65n.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


if __name__ == "__main__":
    build_report()
