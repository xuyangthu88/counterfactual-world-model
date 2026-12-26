#!/usr/bin/env python3
"""
Build data_summary.json, SOURCE_INDEX.{json,md}, and all 9 Chinese PNG+PDF figures
for reports/latest_results_overview_zh/.

Strictly read-only on all experiment artifacts, checkpoints, and logs.
Zero GPU usage; does not launch or disturb any running job.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path("/NFS/T5/kailais/others/WM/whatif-pushing").resolve()
OUT_DIR = REPO_ROOT / "reports" / "latest_results_overview_zh"
ASSETS_DIR = OUT_DIR / "assets"
FONT_PATH = Path("/home/kailais/.local/share/fonts/NotoSansCJKsc-Regular.otf")

DOMAINS = [
    "fetch_push",
    "fetch_slide",
    "ogbench_single",
    "ogbench_double",
    "pusht",
    "cw_pushing",
    "cw_picking",
    "cw_stacking2",
]
DOM_ZH = {
    "fetch_push": "FetchPush\n平面推块",
    "fetch_slide": "FetchSlide\n低摩滑推",
    "ogbench_single": "OGB-Single\n单块搬运",
    "ogbench_double": "OGB-Double\n双块交互",
    "pusht": "PushT\n非凸T推转",
    "cw_pushing": "CW-Push\n三指平推",
    "cw_picking": "CW-Pick\n三指抓取",
    "cw_stacking2": "CW-Stack2\n三指堆叠",
}
DOM_SHORT = {
    "fetch_push": "FP",
    "fetch_slide": "FS",
    "ogbench_single": "OGB1",
    "ogbench_double": "OGB2",
    "pusht": "PushT",
    "cw_pushing": "CWP",
    "cw_picking": "CWK",
    "cw_stacking2": "CWS",
}


def setup_chinese_font() -> str:
    if FONT_PATH.exists():
        fm.fontManager.addfont(str(FONT_PATH))
        prop = fm.FontProperties(fname=str(FONT_PATH))
        font_name = prop.get_name()
    else:
        font_name = "Noto Sans CJK SC"
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font_name, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
    })
    return font_name


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SourceTracker:
    def __init__(self) -> None:
        self.entries: Dict[str, Dict[str, Any]] = {}

    def register(self, rel_path: str, role: str, category: str) -> Path:
        p = REPO_ROOT / rel_path
        if not p.exists():
            raise FileNotFoundError(f"Missing required source file: {p}")
        st = p.stat()
        mtime = dt.datetime.fromtimestamp(st.st_mtime).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
        self.entries[rel_path] = {
            "path": rel_path,
            "category": category,
            "role": role,
            "bytes": st.st_size,
            "mtime": mtime,
            "sha256": sha256_file(p),
        }
        return p

    def load_json(self, rel_path: str, role: str, category: str) -> Any:
        p = self.register(rel_path, role, category)
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)

    def load_text(self, rel_path: str, role: str, category: str) -> str:
        p = self.register(rel_path, role, category)
        return p.read_text(encoding="utf-8", errors="replace")


def parse_stage65g_log(text: str) -> Dict[str, Any]:
    steps: List[int] = []
    vals: List[Dict[str, Any]] = []
    last_step = 0
    total_steps = None
    last_sec_per_step = None
    for ln in text.splitlines():
        m_st = re.search(r"step=\s*(\d+)/(\d+).*?\(([0-9.]+)s/step\)", ln)
        if m_st:
            last_step = int(m_st.group(1))
            total_steps = int(m_st.group(2))
            last_sec_per_step = float(m_st.group(3))
            steps.append(last_step)
        m_val = re.search(
            r"\[VAL-S65G\s+\S+\s+@\s*(\d+)\]\s*\(EMA\)\s*Nom H1/H5=([+-]?[0-9.]+)%/([+-]?[0-9.]+)%\s*\|\s*PhysID H1/H5=([+-]?[0-9.]+)%/([+-]?[0-9.]+)%",
            ln,
        )
        if m_val:
            vals.append({
                "step": int(m_val.group(1)),
                "nom_h1": float(m_val.group(2)),
                "nom_h5": float(m_val.group(3)),
                "phys_id_h1": float(m_val.group(4)),
                "phys_id_h5": float(m_val.group(5)),
            })
    return {
        "latest_step": last_step,
        "total_steps": total_steps,
        "latest_sec_per_step": last_sec_per_step,
        "val_curve": vals,
        "best_val_phys_id_h1": max((v["phys_id_h1"] for v in vals), default=None),
        "latest_val": vals[-1] if vals else None,
    }


def extract_p1_block(d: Dict[str, Any]) -> Dict[str, Any]:
    s = d["summary"]
    per = {}
    for dom, dv in d["per_domain"].items():
        per[dom] = {
            "early": dv["early_stop_subgoal_success"],
            "strict": dv["strict_final_subgoal_success"],
            "fin_red": dv["final_dist_reduction_pct"],
            "best_red": dv["best_dist_reduction_pct"],
            "official": dv["official_final_success"],
            "anchor": dv["anchor_exec_rate"],
        }
    return {
        "n_domains": len(d["per_domain"]),
        "summary": {
            "early": s["early_stop_subgoal_success"],
            "strict": s["strict_final_subgoal_success"],
            "fin_red": s["final_dist_reduction_pct"],
            "best_red": s["best_dist_reduction_pct"],
            "official": s["official_final_success"],
            "anchor": s["anchor_exec_rate"],
        },
        "per_domain": per,
    }


def extract_p2_block(d: Dict[str, Any]) -> Dict[str, Any]:
    s = d["summary"]
    per = {}
    def _val(x: Any) -> Optional[float]:
        if x is None:
            return None
        if isinstance(x, dict):
            return x.get("complete_only", x.get("all_end_state"))
        return float(x)
    for dom, dv in d["per_domain"].items():
        per[dom] = {
            "oneshot": _val(dv.get("oneshot", dv.get("oneshot_complete"))),
            "oneshot_nt": _val(dv.get("oneshot_nontrivial", dv.get("oneshot_nontrivial_complete"))),
            "t16_any3": _val(dv.get("t16_any3_all")),
            "t17": _val(dv.get("t17", dv.get("t17_complete"))),
            "t17_nt": _val(dv.get("t17_nontrivial", dv.get("t17_nontrivial_complete"))),
            "anchor": dv.get("oneshot_anchor_rate"),
            "n_nontrivial": dv.get("n_nontrivial_init"),
        }
    return {
        "n_domains": len(d["per_domain"]),
        "summary": {
            "oneshot": s["oneshot_complete"],
            "oneshot_nt": s["oneshot_nontrivial_complete"],
            "t16_att1": s.get("t16_att1_complete"),
            "t16_att2": s.get("t16_att2_complete"),
            "t16_att3": s.get("t16_att3_complete"),
            "t16_any3": s["t16_any3_all"],
            "t17": s["t17_complete"],
            "t17_nt": s.get("t17_nontrivial_complete"),
            "anchor": s["oneshot_anchor_rate"],
        },
        "per_domain": per,
    }


def extract_p3_block(d: Dict[str, Any]) -> Dict[str, Any]:
    s = d["summary"]
    per = {}
    for dom, dv in d["per_domain"].items():
        per[dom] = {
            "final": dv["official_final_success_rate"],
            "any": dv["official_substep_any_success_rate"],
            "native": dv["official_native_primary_score"],
            "return_mean": dv["official_return_mean"],
            "plan_ms": dv.get("plan_ms_per_block"),
        }
    return {
        "n_domains": len(d["per_domain"]),
        "summary": {
            "final": s["official_final_success_rate"],
            "any": s["official_substep_any_success_rate"],
            "native": s["official_native_primary_score"],
            "return_mean": s["official_return_mean"],
            "plan_ms": s.get("plan_ms_per_block"),
            "anchor_exec_rate": s.get("anchor_exec_rate"),
            "gmm_entropy_mean": s.get("gmm_entropy_mean"),
        },
        "per_domain": per,
    }


def collect_all_data(st: SourceTracker) -> Dict[str, Any]:
    snapshot_iso = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")

    # 1. Stage 65j 6-arm combo ablations (reuses Stage 65h 4-arm)
    s65j = st.load_json(
        "results/stage65j_combo2/eval_6arm_combo2_s65j.json",
        "WhatIf 两组 2-2 组合消融统一 FP32 六臂全量评测（复用 Stage 65h 四臂）",
        "combo_ablations",
    )
    st.register("results/stage65h_combo/eval_4arm_combo_s65h.json", "Stage 65h 组合 1 四臂原始评测 JSON", "combo_ablations")
    s65j_prov = st.load_json("results/stage65j_combo2/train_provenance_s65j.json", "Stage 65j 组合 2 权重哈希与 GPU 5 ECC 溯源", "provenance")
    s65h_prov = st.load_json("results/stage65h_combo/train_provenance_s65h.json", "Stage 65h 组合 1 权重哈希与训练溯源", "provenance")
    s65j_ver = st.load_json("results/stage65j_combo2/verify_combo2_s65j.json", "Stage 65j 组合 2 三开关与零捷径自检", "verification")
    s65h_ver = st.load_json("results/stage65h_combo/verify_combo_s65h.json", "Stage 65h 组合 1 八开关与零捷径自检", "verification")

    combo6_order = [
        "b1_canon",
        "b1_no_dom_emb_hdrop",
        "b1_l4_true4loss",
        "b1_no_dom_emb_hdrop_l4_true4loss",
        "b1_numerics_min",
        "b1_numerics_min_no_dom_emb_hdrop",
    ]
    combo6_summary: Dict[str, Any] = {}
    for arm in combo6_order:
        m = s65j["models"][arm]
        nom_h1 = m["nominal"]["dynamics_summary"]["H1"]
        nom_h5 = m["nominal"]["dynamics_summary"]["H5"]
        ex_h1 = m["nominal"]["extra_robot_proprio"]["summary"]["H1"]
        ex_h5 = m["nominal"]["extra_robot_proprio"]["summary"]["H5"]
        c_max_h1 = m["unified_contact"]["contact_native_max"]["summary"]["H1"]
        c_mean_h1 = m["unified_contact"]["contact_native_mean"]["summary"]["H1"]
        cs_h1 = m["unified_contact"]["contact_switch_strata"]["summary"]["H1"]
        cs_h5 = m["unified_contact"]["contact_switch_strata"]["summary"]["H5"]
        twoh = m["two_object_and_twohop"]["summary"]
        pid_h1 = m["phys_id_test"]["dynamics_summary"]["H1"]
        pid_h5 = m["phys_id_test"]["dynamics_summary"]["H5"]
        pood_h1 = m["phys_ood_test"]["dynamics_summary"]["H1"]
        pood_h5 = m["phys_ood_test"]["dynamics_summary"]["H5"]
        expb_h1 = m["expB_v2"]["interaction_summary"]["H1"]
        expb_h5 = m["expB_v2"]["interaction_summary"]["H5"]
        h0_dyn = m["hard0_audit"]["dynamics_summary"]["H1"]
        h0_max = m["hard0_audit"]["contact_native_max_summary"]["H1"]
        combo6_summary[arm] = {
            "meta": m["meta"],
            "nominal": {
                "h1_pe_r2": nom_h1["Passive_PosEff_R2"],
                "h1_pe_rmse": nom_h1["Passive_PosEff_RMSE"],
                "h1_pd_r2": nom_h1["Passive_PosDisp_R2"],
                "h1_pd_rmse": nom_h1["Passive_PosDisp_RMSE"],
                "h5_pe_r2": nom_h5["Passive_PosEff_R2"],
                "h5_pe_rmse": nom_h5["Passive_PosEff_RMSE"],
                "h5_pd_r2": nom_h5["Passive_PosDisp_R2"],
                "h5_pd_rmse": nom_h5["Passive_PosDisp_RMSE"],
                "h1_all_pe_r2": nom_h1["All_PosEff_R2"],
                "h1_all_pe_rmse": nom_h1["All_PosEff_RMSE"],
                "h1_all_pd_r2": nom_h1["All_PosDisp_R2"],
                "h1_all_pd_rmse": nom_h1["All_PosDisp_RMSE"],
                "h5_all_pe_r2": nom_h5["All_PosEff_R2"],
                "h5_all_pe_rmse": nom_h5["All_PosEff_RMSE"],
                "h5_all_pd_r2": nom_h5["All_PosDisp_R2"],
                "h5_all_pd_rmse": nom_h5["All_PosDisp_RMSE"],
                "h1_rob_pe_r2": nom_h1["Robot_PosEff_R2"],
                "h1_rob_pe_rmse": ex_h1["Robot_PosEff_RMSE"],
                "h1_rob_pd_r2": nom_h1["Robot_PosDisp_R2"],
                "h1_rob_pd_rmse": ex_h1["Robot_PosDisp_RMSE"],
                "h1_pro_pe_r2": nom_h1["Proprio_Eff_R2"],
                "h1_pro_pe_rmse": ex_h1["Proprio_Eff_RMSE"],
                "h1_pro_pd_r2": nom_h1["Proprio_Disp_R2"],
                "h1_pro_pd_rmse": ex_h1["Proprio_Disp_RMSE"],
                "h5_rob7_pe_r2": ex_h5["Robot_PosEff_R2_nondeg"],
                "h5_rob_pe_rmse": ex_h5["Robot_PosEff_RMSE"],
                "h5_rob_pd_r2": nom_h5["Robot_PosDisp_R2"],
                "h5_rob_pd_rmse": ex_h5["Robot_PosDisp_RMSE"],
                "h5_pro_pe_r2": nom_h5["Proprio_Eff_R2"],
                "h5_pro_pe_rmse": ex_h5["Proprio_Eff_RMSE"],
                "h5_pro_pd_r2": nom_h5["Proprio_Disp_R2"],
                "h5_pro_pd_rmse": ex_h5["Proprio_Disp_RMSE"],
                "h1_rot_err_deg": nom_h1["Passive_RotErr_deg"],
                "h5_rot_err_deg": nom_h5["Passive_RotErr_deg"],
                "h1_vel_pe_r2": nom_h1["Passive_VelEff_R2"],
                "h1_vel_pe_rmse": nom_h1["Passive_VelEff_RMSE"],
                "h1_ct_rmse": nom_h1["Passive_PosCT_RMSE"],
                "h5_ct_rmse": nom_h5["Passive_PosCT_RMSE"],
                "mujoco_pusht5_h1": m["nominal"]["summary_mujoco_pusht5"]["H1"]["Passive_PosEff_R2"],
                "mujoco_pusht5_h5": m["nominal"]["summary_mujoco_pusht5"]["H5"]["Passive_PosEff_R2"],
                "cw3_h1": m["nominal"]["summary_cw3"]["H1"]["Passive_PosEff_R2"],
                "cw3_h5": m["nominal"]["summary_cw3"]["H5"]["Passive_PosEff_R2"],
            },
            "contact": {
                "eo_max_auroc": c_max_h1["ee_to_obj_auroc"],
                "eo_max_ap": c_max_h1["ee_to_obj_ap"],
                "eo_mean_auroc": c_mean_h1["ee_to_obj_auroc"],
                "eo_mean_ap": c_mean_h1["ee_to_obj_ap"],
                "eo_rewire_max": c_max_h1["branch_rewire_acc"],
                "eo_rewire_mean": c_mean_h1["branch_rewire_acc"],
                "oo_max_auroc": c_max_h1["obj_obj_sym_auroc"],
                "oo_max_ap": c_max_h1["obj_obj_sym_ap"],
                "oo_mean_auroc": c_mean_h1["obj_obj_sym_auroc"],
                "oo_mean_ap": c_mean_h1["obj_obj_sym_ap"],
                "oo_dyn_max_auroc": twoh["H1"]["native_max_oo_dyn_auroc"],
                "oo_dyn_max_ap": twoh["H1"]["native_max_oo_dyn_ap"],
                "oo_dyn_rewire_max": twoh["H1"]["native_max_oo_rewire_strict"],
                "oo_dyn_rewire_mean": twoh["H1"]["native_mean_oo_rewire_strict"],
                "all_legal_max_auroc": c_max_h1["all_legal_sym_auroc"],
                "all_legal_max_ap": c_max_h1["all_legal_sym_ap"],
                "all_legal_mean_auroc": c_mean_h1["all_legal_sym_auroc"],
                "all_legal_mean_ap": c_mean_h1["all_legal_sym_ap"],
                "hard0_exact_zero_frac": h0_max["exact_zero_ee_obj_frac"],
                "hard0_h1_pe_r2": h0_dyn["Passive_PosEff_R2"],
                "hard0_oo_max_ap": h0_max["obj_obj_sym_ap"],
            },
            "switch_and_twohop": {
                "h1_anysw_r2": cs_h1["any_contact_switch"]["pos_eff_r2"],
                "h1_anysw_rmse": cs_h1["any_contact_switch"]["pos_eff_rmse_scaled"],
                "h1_onset_r2": cs_h1["contact_onset"]["pos_eff_r2"],
                "h1_removal_r2": cs_h1["contact_removal"]["pos_eff_r2"],
                "h1_persist_r2": cs_h1["persistent_contact"]["pos_eff_r2"],
                "h1_rewire_r2": cs_h1["contact_rewiring"]["pos_eff_r2"],
                "h1_false_trig_rms": cs_h1["stable_non_contact"]["false_trigger_rms_scaled"],
                "h5_anysw_r2": cs_h5["any_contact_switch"]["pos_eff_r2"],
                "h5_twohop_both_r2": twoh["H5"]["pure_2hop_indirect_eff_r2"],
                "h5_twohop_obj1_r2": twoh["H5"]["pure_2hop_obj1_eff_r2"],
                "e5_val_h1_rmse": m["e5_paired"]["val"]["H1"]["mean_rmse_delta"],
                "e5_test_h1_rmse": m["e5_paired"]["test"]["H1"]["mean_rmse_delta"],
                "e5_test_h1_rho": m["e5_paired"]["test"]["H1"]["mean_rho"],
                "e5_test_h5_rmse": m["e5_paired"]["test"]["H5"]["mean_rmse_delta"],
            },
            "physics_and_expB": {
                "phys_id_h1_pe_r2": pid_h1["Passive_PosEff_R2"],
                "phys_id_h1_pe_rmse": pid_h1["Passive_PosEff_RMSE"],
                "phys_id_h5_pe_r2": pid_h5["Passive_PosEff_R2"],
                "phys_id_h5_pe_rmse": pid_h5["Passive_PosEff_RMSE"],
                "phys_ood_h1_pe_r2": pood_h1["Passive_PosEff_R2"],
                "phys_ood_h1_pe_rmse": pood_h1["Passive_PosEff_RMSE"],
                "phys_ood_h5_pe_r2": pood_h5["Passive_PosEff_R2"],
                "phys_ood_h5_pe_rmse": pood_h5["Passive_PosEff_RMSE"],
                "expB_id_h1_r2": expb_h1["id_full_obj_eff_r2"],
                "expB_id_h1_rmse": expb_h1["id_full_obj_eff_rmse"],
                "expB_ood_h1_r2": expb_h1["frozen_phys_mean_full_obj_eff_r2"],
                "expB_ood_h1_rmse": expb_h1["frozen_phys_mean_full_obj_eff_rmse"],
                "expB_id_h5_r2": expb_h5["id_full_obj_eff_r2"],
                "expB_id_h5_rmse": expb_h5["id_full_obj_eff_rmse"],
                "expB_ood_h5_r2": expb_h5["frozen_phys_mean_full_obj_eff_r2"],
                "expB_ood_h5_rmse": expb_h5["frozen_phys_mean_full_obj_eff_rmse"],
                "I_hist_phys_h1": expb_h1["I_hist_phys_obj_eff"],
                "I_hist_phys_h5": expb_h5["I_hist_phys_obj_eff"],
                "I_z_idtwin_phys_h1": expb_h1["I_z_idtwin_phys_obj_eff"],
                "I_z_idtwin_phys_h5": expb_h5["I_z_idtwin_phys_obj_eff"],
                "zswap_phys_disp_h1": expb_h1["zswap_phys_obj_disp"],
                "zswap_phys_disp_h5": expb_h5["zswap_phys_obj_disp"],
                "zswap_phys_eff_h5": expb_h5["zswap_phys_obj_eff"],
            },
        }

    # 2. Stage 65g 5x data & scale physics (completed 5 arms + live 20k/5k logs)
    s65g_part2 = st.load_json("results/stage65g/part2_scale_phys_eval_s6501.json", "Stage 65g 第二部分 1×/5× 物理随机化前 5 臂全量 4 套件评测", "scale_5x")
    s65g_audit = st.load_json("results/stage65g/dataset_5x_audit_s65g.json", "Stage 65g 精确 5× 数据集（327,680 根）全量审计", "scale_5x")
    s65g_manifest = st.load_json("results/stage65g/dataset_5x_manifest_s65g.json", "Stage 65g 精确 5× 数据集体量与唯一转移预算清账", "scale_5x")
    s65g_queue = st.load_json("results/stage65g/queue_state_s65g.json", "Stage 65g 后台训练队列实时状态 JSON", "live_status")
    s65g_ecc = st.load_json("results/stage65g/gpu5_ecc_trace_s65g.json", "Stage 65g GPU 5 运行时 ECC 溯源", "provenance")
    s65g_part1 = st.load_json("results/stage65g/part1_paired_summary_s6501.json", "Stage 65g 第一部分 9 臂潜空间 vs 物理终态 P1 配对汇总", "control_p1")

    log_5x_20k = parse_stage65g_log(st.load_text("results/stage65g/logs/P2_train_b1_nodom_5xphys_20k.log", "Stage 65g b1_nodom_5xphys_20k 实时训练日志", "live_status"))
    log_1x_20k = parse_stage65g_log(st.load_text("results/stage65g/logs/P2_train_b1_nodom_oldfixed_20k.log", "Stage 65g b1_nodom_oldfixed_20k 实时训练日志", "live_status"))
    log_oldphys_5k = parse_stage65g_log(st.load_text("results/stage65g/logs/P2_train_b1_oldphys_5k.log", "Stage 65g b1_oldphys_5k 实时训练日志", "live_status"))
    log_5x_5k = parse_stage65g_log(st.load_text("results/stage65g/logs/P2_train_b1_nodom_5xphys_5k.log", "Stage 65g b1_nodom_5xphys_5k 完训日志", "scale_5x"))

    scale_5x_arms: Dict[str, Any] = {}
    for arm, m in s65g_part2["models"].items():
        scale_5x_arms[arm] = {
            "meta": m["meta"],
            "nominal_h1_pe_r2": m["nominal_test"]["summary"]["H1"]["Passive_PosEff_R2"],
            "nominal_h1_pe_rmse": m["nominal_test"]["summary"]["H1"]["Passive_PosEff_RMSE"],
            "nominal_h5_pe_r2": m["nominal_test"]["summary"]["H5"]["Passive_PosEff_R2"],
            "nominal_h5_pe_rmse": m["nominal_test"]["summary"]["H5"]["Passive_PosEff_RMSE"],
            "contact": m["nominal_unified_contact"],
            "phys_id_h1_pe_r2": m["phys_id_test"]["summary"]["H1"]["Passive_PosEff_R2"],
            "phys_id_h1_pe_rmse": m["phys_id_test"]["summary"]["H1"]["Passive_PosEff_RMSE"],
            "phys_id_h5_pe_r2": m["phys_id_test"]["summary"]["H5"]["Passive_PosEff_R2"],
            "phys_id_h5_pe_rmse": m["phys_id_test"]["summary"]["H5"]["Passive_PosEff_RMSE"],
            "phys_ood_h1_pe_r2": m["phys_ood_test"]["summary"]["H1"]["Passive_PosEff_R2"],
            "phys_ood_h1_pe_rmse": m["phys_ood_test"]["summary"]["H1"]["Passive_PosEff_RMSE"],
            "phys_ood_h5_pe_r2": m["phys_ood_test"]["summary"]["H5"]["Passive_PosEff_R2"],
            "phys_ood_h5_pe_rmse": m["phys_ood_test"]["summary"]["H5"]["Passive_PosEff_RMSE"],
            "expB_h1": m["expB_v2"]["interaction_summary"]["H1"],
            "expB_h5": m["expB_v2"]["interaction_summary"]["H5"],
        }

    # 3. Graph edge baselines & proximity reference & Stage 65f legacy offline baselines
    ub65f = st.load_json("results/stage65f/unified_contact_eval_baselines_s65f.json", "Stage 65f 统一接触与动力学基线评测（含图边基线与几何邻近度参考）", "offline_contact")
    u_cf20k = st.load_json("results/stage65f/unified_contact_eval_cfjepa20k_s65f.json", "Stage 65f 历史旧版 CF-JEPA 20k 离线评测", "offline_contact")
    u_delta1 = st.load_json("results/stage65f/unified_contact_eval_delta1_s65f.json", "Stage 65f 历史旧版 Fork-JEPA 与 hard0 离线评测", "offline_contact")
    u_all7 = st.load_json("results/stage65f/unified_contact_eval_all7_b1_s65f.json", "Stage 65f 全部 7 项 B1 消融统一接触评测", "combo_ablations")

    prox_ref = ub65f["proximity_reference"]["summary"]
    graph_baselines: Dict[str, Any] = {}
    for gk in ["ncii_h5fix", "spartan_h5fix", "cjepa_h5fix"]:
        gm = ub65f["models"][gk]
        graph_baselines[gk] = {
            "h1_eo_auroc": gm["contact_native_mean"]["summary"]["H1"]["ee_to_obj_auroc"],
            "h1_eo_ap": gm["contact_native_mean"]["summary"]["H1"]["ee_to_obj_ap"],
            "h1_oo_auroc": gm["contact_native_mean"]["summary"]["H1"]["obj_obj_sym_auroc"],
            "h1_oo_ap": gm["contact_native_mean"]["summary"]["H1"]["obj_obj_sym_ap"],
            "h1_all_ap": gm["contact_native_mean"]["summary"]["H1"]["all_legal_sym_ap"],
            "h1_rewire": gm["contact_native_mean"]["summary"]["H1"]["branch_rewire_acc"],
            "h1_pe_r2": gm["dynamics_summary"]["H1"]["Passive_PosEff_R2"],
            "h5_pe_r2": gm["dynamics_summary"]["H5"]["Passive_PosEff_R2"],
        }

    # 4. Stage 65i repaired baselines offline + P0-4 audit
    s65i_off = st.load_json("results/stage65i_audit_ctrl/baseline_fixes/metrics/unified_offline_contact_eval_s65i_s6501.json", "Stage 65i 5 臂修复基线全量离线反事实/接触/P0-4/M-ID/E5 评测", "repaired_baselines")
    s65i_p04 = st.load_json("results/stage65i_audit_ctrl/baseline_fixes/metrics/cfjepa_p04_clean_reeval_s6501.json", "Stage 65i 旧版 CF-JEPA P0-4 零重训去泄漏重评", "repaired_baselines")
    s65i_ver_fix = st.load_json("results/stage65i_audit_ctrl/baseline_fixes/verify_aligned_baselines_fix_s65i.json", "Stage 65i 修复基线 7/7 结构自检", "verification")
    s65i_ver_eval = st.load_json("results/stage65i_audit_ctrl/baseline_fixes/verify_eval_aligned_baselines_s65i.json", "Stage 65i 修复基线评测套件全项自检", "verification")
    s65i_queue = st.load_json("results/stage65i_audit_ctrl/baseline_fixes/logs/ctrl_queue_state_s65i.json", "Stage 65i 49 分片控制队列与 244 条 GPU 5 ECC 日志", "provenance")
    st.register("results/stage65i_audit_ctrl/codex_q2_v4_final_clearance.md", "Stage 65i 服务器 Codex gpt-6.3-astra xhigh v4 PASS 原始只读审计", "supervision")
    st.register("results/stage65i_audit_ctrl/codex_q2_baseline_alignment_audit.md", "Stage 65i 历史 Q2 基线对齐审计原始只读文本", "supervision")

    def extract_offline_row(m: Dict[str, Any], is_native: bool = False) -> Dict[str, Any]:
        h1 = m["dynamics_summary"]["H1"]
        h5 = m["dynamics_summary"]["H5"]
        pp_h1 = m["contact_pred_prox"]["summary"]["H1"] if "summary" in m.get("contact_pred_prox", {}) else m["contact_pred_prox"]["H1"]
        cs = m["contact_switch_strata"]["summary"] if "summary" in m.get("contact_switch_strata", {}) else m["contact_switch_strata"]
        row: Dict[str, Any] = {
            "h1_pe_r2": h1["Passive_PosEff_R2"],
            "h1_pe_rmse": h1["Passive_PosEff_RMSE"],
            "h1_pd_r2": h1["Passive_PosDisp_R2"],
            "h1_pd_rmse": h1["Passive_PosDisp_RMSE"],
            "h1_ct_rmse": h1["Passive_PosCT_RMSE"],
            "h5_pe_r2": h5["Passive_PosEff_R2"],
            "h5_pe_rmse": h5["Passive_PosEff_RMSE"],
            "h5_pd_r2": h5["Passive_PosDisp_R2"],
            "h5_pd_rmse": h5["Passive_PosDisp_RMSE"],
            "h5_ct_rmse": h5["Passive_PosCT_RMSE"],
            "h1_all_pe_r2": h1.get("All_PosEff_R2"),
            "h1_all_pd_r2": h1.get("All_PosDisp_R2"),
            "h1_rob_pe_r2": h1.get("Robot_PosEff_R2"),
            "h1_anysw_r2": cs["H1"]["any_contact_switch"]["pos_eff_r2"],
            "h5_anysw_r2": cs["H5"]["any_contact_switch"]["pos_eff_r2"],
            "pred_prox_h1_eo_ap": pp_h1["ee_obj_ap"],
            "pred_prox_h1_eo_auroc": pp_h1["ee_obj_auroc"],
            "pred_prox_h1_oo_ap": pp_h1.get("obj_obj_ap"),
        }
        if is_native and "contact_native_mean" in m:
            cm = m["contact_native_mean"]["summary"]["H1"] if "summary" in m["contact_native_mean"] else m["contact_native_mean"]["H1"]
            cx = m["contact_native_max"]["summary"]["H1"] if "summary" in m["contact_native_max"] else m["contact_native_max"]["H1"]
            row["native_mean_eo_ap"] = cm["ee_to_obj_ap"]
            row["native_mean_eo_auroc"] = cm["ee_to_obj_auroc"]
            row["native_max_eo_ap"] = cx["ee_to_obj_ap"]
            row["native_max_eo_auroc"] = cx["ee_to_obj_auroc"]
            row["native_rewire_mean"] = cm["branch_rewire_acc"]
            row["native_rewire_max"] = cx["branch_rewire_acc"]
        if "mid_probes" in m and m["mid_probes"]:
            mp1 = m["mid_probes"]["summary"]["H1"]
            row["m_id_h1_passive"] = mp1["M_ID_PassivePos3_R2"]
            row["m_id_delta_h1_passive"] = mp1["M_ID_DELTA_PassivePos3_R2"]
            row["m_id_h1_full"] = mp1["M_ID_FullObs_R2"]
            row["m_id_delta_h1_full"] = mp1["M_ID_DELTA_FullObs_R2"]
        if "val_e5_calibration" in m and m["val_e5_calibration"]:
            row["val_e5_rho"] = m["val_e5_calibration"]["mean_rho_contrast_var_ratio"]
            row["val_e5_rmse_contrast"] = m["val_e5_calibration"]["mean_rmse_contrast_scaled"]
        if "hindsight_leakage_audit" in m and m["hindsight_leakage_audit"]:
            row["hindsight_leakage_audit"] = m["hindsight_leakage_audit"]
        if "unobserved_pair12" in m and m["unobserved_pair12"]:
            p12 = m["unobserved_pair12"]["summary"] if "summary" in m["unobserved_pair12"] else m["unobserved_pair12"]
            row["pair12_h1_pe_r2"] = p12["H1"]["pair12_Passive_PosEff_R2"]
            row["pair12_h5_pe_r2"] = p12["H5"]["pair12_Passive_PosEff_R2"]
        return row

    offline_table: Dict[str, Any] = {
        "whatif_b1_canon": extract_offline_row(ub65f["models"]["b1_canon"], is_native=True),
        "legacy_fork_jepa_canon": extract_offline_row(u_delta1["models"]["fork_jepa_canon"]),
        "legacy_lewm_canon": extract_offline_row(ub65f["models"]["lewm_canon"]),
        "legacy_cf_jepa_5k_prosp": extract_offline_row(ub65f["models"]["cf_jepa_canon_5k_prospective"]),
        "legacy_cf_jepa_5k_eq6_leaky": extract_offline_row(ub65f["models"]["cf_jepa_canon_5k_eq6"]),
        "legacy_cf_jepa_20k_prosp": extract_offline_row(u_cf20k["models"]["cf_jepa_canon_20k_prospective"]),
        "legacy_cf_jepa_20k_eq6_leaky": extract_offline_row(u_cf20k["models"]["cf_jepa_canon_20k_eq6"]),
    }
    for k, m in s65i_off["models"].items():
        offline_table[f"repaired_{k}"] = extract_offline_row(m)

    # 5. Controller P1 / P2 / P3 (WhatIf + Repaired 5 + Legacy + Controls)
    p1_files = {
        "whatif_b1_canon": ("results/stage65f/p1_acmpc_b1_canon_full_ep50_s6501.json", "P1 WhatIf b1_canon 8 域实测"),
        "whatif_b1_z0con": ("results/stage65f/p1_acmpc_b1_canon_full__z0con_ep50_s6501.json", "P1 WhatIf b1_canon 接触置零因果干预"),
        "whatif_b1_noanc": ("results/stage65f/p1_acmpc_b1_canon_full__noanc_ep50_s6501.json", "P1 WhatIf b1_canon E2 去锚点消融"),
        "whatif_b1_nohist": ("results/stage65f/p1_acmpc_b1_canon_full__nohist_ep50_s6501.json", "P1 WhatIf b1_canon 无历史消融"),
        "whatif_b1_nosh": ("results/stage65f/p1_acmpc_b1_canon_full__nosh_ep50_s6501.json", "P1 WhatIf b1_canon 去中间塑形消融"),
        "repaired_fork_s2": ("results/stage65i_audit_ctrl/baseline_fixes/control/p1_aligned_fork_s2_shared_fixed_merged_all8_ep50_s6501.json", "P1 修复基线 fork_s2_shared_fixed"),
        "repaired_fork_h1": ("results/stage65i_audit_ctrl/baseline_fixes/control/p1_aligned_fork_h1_pairmix_merged_all8_ep50_s6501.json", "P1 修复基线 fork_h1_pairmix"),
        "repaired_lewm": ("results/stage65i_audit_ctrl/baseline_fixes/control/p1_aligned_lewm_shared_fixed_merged_all8_ep50_s6501.json", "P1 修复基线 lewm_shared_fixed"),
        "repaired_cf_5k": ("results/stage65i_audit_ctrl/baseline_fixes/control/p1_aligned_cf_shared_balanced_5k_merged_all8_ep50_s6501.json", "P1 修复基线 cf_shared_balanced_5k"),
        "repaired_cf_20k": ("results/stage65i_audit_ctrl/baseline_fixes/control/p1_aligned_cf_official_k1_20k_merged_all8_ep50_s6501.json", "P1 修复基线 cf_official_k1_20k"),
        "legacy_fork": ("results/stage65f/p1_acmpc_fork_jepa_canon_full_ep50_s6501.json", "P1 历史旧版 fork_jepa_canon"),
        "legacy_lewm": ("results/stage65f/p1_acmpc_lewm_canon_full_ep50_s6501.json", "P1 历史旧版 lewm_canon"),
        "legacy_cf_5k": ("results/stage65f/p1_acmpc_cf_jepa_canon_full_ep50_s6501.json", "P1 历史旧版 cf_jepa_canon_5k"),
        "legacy_cf_20k": ("results/stage65f/p1_acmpc_cf_jepa_canon_20k_full_ep50_s6501.json", "P1 历史旧版 cf_jepa_canon_20k"),
        "hold_a0": ("results/stage65f/p1_acmpc_semantic_hold_a0_full_ep50_s6501.json", "P1 静止制动对照 semantic_hold_a0"),
    }
    p1_data = {k: extract_p1_block(st.load_json(p, role, "control_p1")) for k, (p, role) in p1_files.items()}

    p2_files = {
        "whatif_b1_canon": ("results/stage65f/p2_acmpc_b1_canon_full_ev48_s6501.json", "P2 WhatIf b1_canon 8 域无特权实测"),
        "whatif_b1_z0con": ("results/stage65f/p2_acmpc_b1_canon_full__z0con_ev48_s6501.json", "P2 WhatIf b1_canon 接触置零因果干预"),
        "whatif_b1_E2_noanc": ("results/stage65f/p2_acmpc_b1_canon_full__noanc_ev48_s6501.json", "P2 WhatIf b1_canon E2 去锚点 8 域"),
        "whatif_b1_E4_kap0": ("results/stage65f/p2_acmpc_b1_canon_full__kap_0p0_ev48_s6501.json", "P2 WhatIf b1_canon E4 门限归零 8 域"),
        "whatif_b1_E3_kl0": ("results/stage65i_audit_ctrl/p2_clean_b1_canon_full_E3_kl0_ev48_d8_s6501.json", "P2 Stage 65i E3 KL=0 8 域"),
        "whatif_b1_gmm_cem": ("results/stage65i_audit_ctrl/p2_clean_b1_canon_full_gmm_cem_ev48_d8_s6501.json", "P2 Stage 65i GMM-CEM 8 域"),
        "whatif_b1_neg_rms": ("results/stage65f/p2_acmpc_b1_canon_full__sc_neg_rms_ev48_s6501.json", "P2 WhatIf b1_canon 负 RMS 评分消融"),
        "repaired_fork_s2": ("results/stage65i_audit_ctrl/baseline_fixes/control/p2_aligned_fork_s2_shared_fixed_merged_all8_ev48_s6501.json", "P2 修复基线 fork_s2_shared_fixed"),
        "repaired_fork_h1": ("results/stage65i_audit_ctrl/baseline_fixes/control/p2_aligned_fork_h1_pairmix_merged_all8_ev48_s6501.json", "P2 修复基线 fork_h1_pairmix"),
        "repaired_lewm": ("results/stage65i_audit_ctrl/baseline_fixes/control/p2_aligned_lewm_shared_fixed_merged_all8_ev48_s6501.json", "P2 修复基线 lewm_shared_fixed"),
        "repaired_cf_5k_prosp": ("results/stage65i_audit_ctrl/baseline_fixes/control/p2_aligned_cf_shared_balanced_5k__prospective_merged_all8_ev48_s6501.json", "P2 修复基线 cf_5k 前瞻"),
        "repaired_cf_5k_eq6": ("results/stage65i_audit_ctrl/baseline_fixes/control/p2_aligned_cf_shared_balanced_5k__eq6_hindsight_merged_all8_ev48_s6501.json", "P2 修复基线 cf_5k 特权 eq6"),
        "repaired_cf_20k_prosp": ("results/stage65i_audit_ctrl/baseline_fixes/control/p2_aligned_cf_official_k1_20k__prospective_merged_all8_ev48_s6501.json", "P2 修复基线 cf_20k_k1 前瞻"),
        "repaired_cf_20k_eq6": ("results/stage65i_audit_ctrl/baseline_fixes/control/p2_aligned_cf_official_k1_20k__eq6_hindsight_merged_all8_ev48_s6501.json", "P2 修复基线 cf_20k_k1 特权 eq6"),
        "legacy_fork": ("results/stage65f/p2_acmpc_fork_jepa_canon_full_ev48_s6501.json", "P2 历史旧版 fork_jepa_canon"),
        "legacy_lewm": ("results/stage65f/p2_acmpc_lewm_canon_full_ev48_s6501.json", "P2 历史旧版 lewm_canon"),
        "legacy_cf_5k_prosp": ("results/stage65f/p2_acmpc_cf_jepa_canon_full__cf_prospective_ev48_s6501.json", "P2 历史旧版 cf_5k 前瞻"),
        "legacy_cf_5k_eq6": ("results/stage65f/p2_acmpc_cf_jepa_canon_full_ev48_s6501.json", "P2 历史旧版 cf_5k 特权 eq6"),
        "legacy_cf_20k_prosp": ("results/stage65f/p2_acmpc_cf_jepa_canon_20k_full__cf_prospective_ev48_s6501.json", "P2 历史旧版 cf_20k 前瞻"),
        "legacy_cf_20k_eq6": ("results/stage65f/p2_acmpc_cf_jepa_canon_20k_full_ev48_s6501.json", "P2 历史旧版 cf_20k 特权 eq6"),
        "hold_a0": ("results/stage65f/p2_acmpc_semantic_hold_a0_full_ev48_s6501.json", "P2 静止制动对照 semantic_hold_a0"),
    }
    p2_data = {k: extract_p2_block(st.load_json(p, role, "control_p2")) for k, (p, role) in p2_files.items()}

    p3_files = {
        "whatif_b1_canon": ("results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json", "P3 WhatIf b1_canon 洁净单 JSON 8 域 frozen_wm_swap"),
        "whatif_b1_z0con": ("results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15__z0con_n32_off6000_on0_s6501.json", "P3 WhatIf b1_canon 接触置零因果干预"),
        "repaired_fork_s2": ("results/stage65i_audit_ctrl/baseline_fixes/control/p3_aligned_fork_s2_shared_fixed_merged_all8_n32_s6501.json", "P3 修复基线 fork_s2_shared_fixed"),
        "repaired_fork_h1": ("results/stage65i_audit_ctrl/baseline_fixes/control/p3_aligned_fork_h1_pairmix_merged_all8_n32_s6501.json", "P3 修复基线 fork_h1_pairmix"),
        "repaired_lewm": ("results/stage65i_audit_ctrl/baseline_fixes/control/p3_aligned_lewm_shared_fixed_merged_all8_n32_s6501.json", "P3 修复基线 lewm_shared_fixed"),
        "repaired_cf_5k": ("results/stage65i_audit_ctrl/baseline_fixes/control/p3_aligned_cf_shared_balanced_5k_merged_all8_n32_s6501.json", "P3 修复基线 cf_shared_balanced_5k"),
        "repaired_cf_20k": ("results/stage65i_audit_ctrl/baseline_fixes/control/p3_aligned_cf_official_k1_20k_merged_all8_n32_s6501.json", "P3 修复基线 cf_official_k1_20k"),
        "legacy_fork": ("results/stage65f/p3_acmpc_frozen_wm_swap_fork_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json", "P3 历史旧版 fork_jepa_canon"),
        "legacy_lewm": ("results/stage65f/p3_acmpc_frozen_wm_swap_lewm_canon_full__phitb_0p15_n32_off6000_on0_s6501.json", "P3 历史旧版 lewm_canon"),
        "legacy_cf_5k": ("results/stage65f/p3_acmpc_frozen_wm_swap_cf_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json", "P3 历史旧版 cf_jepa_canon_5k"),
        "legacy_cf_20k": ("results/stage65f/p3_acmpc_frozen_wm_swap_cf_jepa_canon_20k_full__phitb_0p15_n32_off6000_on0_s6501.json", "P3 历史旧版 cf_jepa_canon_20k"),
        "prior_only": ("results/stage65f/p3_acmpc_frozen_wm_swap_prior_only_full_n32_off6000_on0_s6501.json", "P3 无世界模型共享先验对照 prior_only"),
        "hold_a0": ("results/stage65f/p3_acmpc_frozen_wm_swap_semantic_hold_a0_full_n32_off6000_on0_s6501.json", "P3 静止制动对照 semantic_hold_a0"),
        # Full 8-domain Stage 65i controller ablations (COMPLETED)
        "ctrl_full_gmm_cem": ("results/stage65i_audit_ctrl/p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json", "P3 全 8 域 GMM-CEM (K=3) 控制器消融"),
        "ctrl_full_prior_center": ("results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_n32_d8_s6501.json", "P3 全 8 域 prior_center 控制器消融"),
        "ctrl_full_prior_gmm": ("results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_gmm_cem_n32_d8_s6501.json", "P3 全 8 域 prior_center+GMM-CEM 联合消融"),
        # Online closed-loop (on20000, COMPLETED)
        "online_b1_canon": ("results/stage65f/p3_acmpc_online_closed_loop_b1_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json", "P3 在线闭环更新（20k步/域）WhatIf b1_canon"),
        "online_legacy_cf_5k": ("results/stage65f/p3_acmpc_online_closed_loop_cf_jepa_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json", "P3 在线闭环更新（20k步/域）历史旧版 cf_jepa_canon_5k"),
        "online_prior_only": ("results/stage65f/p3_acmpc_online_closed_loop_prior_only_full_n32_off6000_on20000_s6501.json", "P3 在线闭环更新（20k步/域）prior_only"),
    }
    p3_data = {k: extract_p3_block(st.load_json(p, role, "control_p3")) for k, (p, role) in p3_files.items()}

    # 2-domain diagnostic P3 controller ablations (NOT full 8-domain!)
    p3_diag_files = {
        "diag_full_ref": ("results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_full_ref_n8_d2_s6501.json", "P3 2 域诊断基线 full_ref (fetch_push+fetch_slide, n=8)"),
        "diag_E2_noanc": ("results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_E2_noanc_n8_d2_s6501.json", "P3 2 域诊断 E2 去锚点"),
        "diag_E3_kl0": ("results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_E3_kl0_n8_d2_s6501.json", "P3 2 域诊断 E3 KL=0"),
        "diag_E4_kap005": ("results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_E4_kap005_n8_d2_s6501.json", "P3 2 域诊断 E4 kappa=0.05"),
        "diag_E6_notail": ("results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_E6_notail_n8_d2_s6501.json", "P3 2 域诊断 E6 去保持尾"),
        "diag_prior_center": ("results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_prior_center_n8_d2_s6501.json", "P3 2 域诊断 prior_center"),
        "diag_gmm_cem": ("results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_gmm_cem_n8_d2_s6501.json", "P3 2 域诊断 GMM-CEM"),
        "diag_prior_gmm": ("results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_prior_center_gmm_cem_n8_d2_s6501.json", "P3 2 域诊断 prior_center+GMM 联合"),
    }
    p3_diag_data = {k: extract_p3_block(st.load_json(p, role, "control_p3_diag2")) for k, (p, role) in p3_diag_files.items()}
    e6_full_log = st.load_text("results/stage65i_audit_ctrl/logs/full_p3_E6_notail.log", "Stage 65i 全 8 域 P3 E6_notail 进行中实时日志", "live_status")
    e6_full_done_lines = [ln.strip() for ln in e6_full_log.splitlines() if "[P3-S65I" in ln]

    # Also register key read-only source code & existing reports we verified
    for src_p, src_r in [
        ("whatif/stage65f/b1_ablations_s65f.py", "B1 单项消融源码定义"),
        ("whatif/stage65h_combo/combo_b1_s65h.py", "Stage 65h 组合 1 源码定义"),
        ("whatif/stage65j_combo2/combo2_b1_s65j.py", "Stage 65j 组合 2 源码定义"),
        ("whatif/stage65f/ac_mpc_core_s65f.py", "Stage 65f 统一 AC-MPC 控制器源码"),
        ("whatif/stage65i_audit_ctrl/clean_ac_mpc.py", "Stage 65i 干净独立 AC-MPC 消融源码"),
        ("whatif/stage65i_audit_ctrl/aligned_baselines_fix_s65i.py", "Stage 65i 修复基线源码"),
        ("reports/stage65j_combo2/stage65j_b1_combo2_report_s6501.md", "已交付 Stage 65j 组合 2 报告"),
        ("reports/stage65i_baseline_alignment/stage65i_baseline_alignment_eval_report_s6501.md", "已交付 Stage 65i 基线对齐全量报告"),
        ("reports/stage65g/stage65g_report_s6501.md", "已交付 Stage 65g 阶段报告"),
        ("reports/stage65h_combo/stage65h_b1_combo_report_s6501.md", "已交付 Stage 65h 组合 1 报告"),
    ]:
        if (REPO_ROOT / src_p).exists():
            st.register(src_p, src_r, "code_and_reports")

    # GPU 5 ECC summary across s65j, s65i, s65g
    gpu5_s65i_samples = s65i_queue.get("gpu5_ecc_monitor_samples", [])
    gpu5_ecc_summary = {
        "gpu5_uuid": "GPU-7f3d7620-e87d-6784-603e-20fef856e737",
        "allowed_gpus": [0, 5, 6],
        "permanently_blocked_gpus": [2, 4, 8],
        "stage65j_combo2": {
            "start": s65j_prov.get("gpu5_ecc_start"),
            "end": s65j_prov.get("gpu5_ecc_end"),
        },
        "stage65i_ctrl_queue": {
            "n_samples": len(gpu5_s65i_samples),
            "all_volatile_zero": all(
                (s.get("volatile_corrected") == 0 and s.get("volatile_uncorrected") == 0)
                for s in gpu5_s65i_samples
            ) if gpu5_s65i_samples else True,
            "gpu5_paused": s65i_queue.get("gpu5_paused"),
            "first_sample": gpu5_s65i_samples[0] if gpu5_s65i_samples else None,
            "last_sample": gpu5_s65i_samples[-1] if gpu5_s65i_samples else None,
        },
        "stage65g_20k_trace": s65g_ecc,
    }

    summary = {
        "snapshot_time": snapshot_iso,
        "seed": 6501,
        "single_seed_no_fake_ci": True,
        "core_narrative": "因果图建立 -> 事实轨迹溯因 -> 因果图上反事实预测 -> 提升非平滑接触物理过程反事实预测精度；控制仅验证预测精度带来的决策收益",
        "combo6_ablations": combo6_summary,
        "combo_verifications": {
            "s65h_all_pass": s65h_ver.get("all_checks_pass"),
            "s65j_all_pass": s65j_ver.get("all_checks_pass"),
            "s65h_best_sha16": str(s65h_prov.get("best_state_sha256", ""))[:16],
            "s65j_best_sha16": str(s65j_prov.get("best_state_sha256", ""))[:16],
        },
        "scale_5x": {
            "dataset_audit": {
                "all_checks_pass": s65g_audit.get("all_checks_pass"),
                "pool_1x_roots": s65g_audit.get("pool_1x_verified_roots"),
                "pool_5x_roots": s65g_audit.get("pool_5x_verified_roots"),
                "phys_params_excluded": s65g_audit.get("phys_params_excluded_from_model_batch"),
            },
            "dataset_totals": s65g_manifest.get("totals"),
            "evaluated_5arms": scale_5x_arms,
            "live_training_logs": {
                "b1_nodom_5xphys_20k": log_5x_20k,
                "b1_nodom_oldfixed_20k": log_1x_20k,
                "b1_oldphys_5k": log_oldphys_5k,
                "b1_nodom_5xphys_5k_done": log_5x_5k,
            },
            "queue_jobs": [
                {
                    "id": j["id"],
                    "status": j.get("status"),
                    "gpu": j.get("gpu"),
                    "started_at": j.get("started_at"),
                    "finished_at": j.get("finished_at"),
                }
                for j in s65g_queue.get("jobs", [])
                if j["id"].startswith("P2_")
            ],
        },
        "proximity_reference": prox_ref,
        "graph_edge_baselines": graph_baselines,
        "offline_comparison": offline_table,
        "p04_legacy_reeval": s65i_p04,
        "stage65g_part1_latent_vs_phys": s65g_part1.get("arms", s65g_part1.get("summary", {})),
        "controller_p1": p1_data,
        "controller_p2": p2_data,
        "controller_p3": p3_data,
        "controller_p3_diag_2dom": p3_diag_data,
        "controller_live_status": {
            "full_p3_E6_notail_completed_domains": e6_full_done_lines,
            "full_p3_E6_notail_status": "in_progress_gpu0",
            "pending_full_p3": ["full_E3_kl0", "full_E4_kap005", "full_E2_noanc"],
            "pending_full_p1": ["full_E6_notail_tail4", "full_E3_kl0", "full_E4_kap005", "full_gmm_cem"],
        },
        "supervision_and_verifications": {
            "s65i_fix_all_pass": s65i_ver_fix.get("all_passed", s65i_ver_fix.get("all_checks_pass")),
            "s65i_eval_all_pass": s65i_ver_eval.get("all_passed", s65i_ver_eval.get("all_checks_pass")),
            "codex_v4_status": "PASS（仅代表代码修复、P0-4去泄漏、P0-10合并与GPU5失败关闭检查通过，非100%官方原生复现）",
        },
        "gpu5_ecc_summary": gpu5_ecc_summary,
    }
    return summary


def save_fig(fig: plt.Figure, stem: str) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    png_path = ASSETS_DIR / f"{stem}.png"
    pdf_path = ASSETS_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ============================================================================
# FIGURE 1: Core Method Pipeline & Model/Experiment Status Attribution Matrix
# ============================================================================
def plot_fig01(data: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(17.2, 6.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.28], wspace=0.56)

    # Panel (a): Method pipeline diagram
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(a) WhatIf 核心科学主线与结构不变式", pad=10, loc="left")

    boxes = [
        (0.5, 7.65, 9.0, 1.85, "#EFF6FF", "#1D4ED8",
         "① 稀疏因果图骨架建立（零接触真值监督）",
         "7 对象槽位 + 本体槽；硬互补掩码 M_kin ⊙ M_con = 0\n被动物体永不读取动作或本体感觉，彻底杜绝跨通道捷径"),
        (0.5, 5.25, 9.0, 1.85, "#F0FDF4", "#15803D",
         "② 事实轨迹双流溯因（同根分支严格共享）",
         "3 帧历史经双流 GRU 推断隐物理与运动残差 (z_kin, z_con)\n去域嵌入 + 10% 历史丢弃迫使从历史辨识质量/摩擦"),
        (0.5, 2.85, 9.0, 1.85, "#FFF7ED", "#C2410C",
         "③ 因果图上反事实预测（S=5 子步 × L=2 跳）",
         "自主惯性 → M_kin 运动学(stop-grad) → M_con 稀疏冲量传递\n零捷径不变式：强置 e_con := 0 时被动反事实差恒等于 0"),
        (0.5, 0.45, 9.0, 1.85, "#FAF5FF", "#7E22CE",
         "④ 统一 AC-MPC 决策验证（仅验证预测增益）",
         "P1 子目标 / P2 重试重规划 / P3 冻结换模 frozen_wm_swap\n相同先验与价值下，更准接触预测直接转化为 10× 控制收益"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.22",
            facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text(x + 0.25, y + h - 0.36, title, fontsize=10.0, fontweight="bold", color=ec, va="top")
        ax.text(x + 0.25, y + h - 0.85, body, fontsize=8.4, color="#1E293B", va="top", linespacing=1.35)

    for y_top in [7.62, 5.22, 2.82]:
        ax.annotate(
            "", xy=(5.0, y_top - 0.50), xytext=(5.0, y_top),
            arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.8, mutation_scale=14)
        )

    # Panel (b): Status & attribution matrix
    ax2 = fig.add_subplot(gs[0, 1])
    step_5x20k = data["scale_5x"]["live_training_logs"]["b1_nodom_5xphys_20k"]["latest_step"]
    step_1x20k = data["scale_5x"]["live_training_logs"]["b1_nodom_oldfixed_20k"]["latest_step"]
    e6_done = len(data["controller_live_status"]["full_p3_E6_notail_completed_domains"])

    rows = [
        "b1_canon（原 B1，1×固定 5k）",
        "nodom_hdrop（去域+丢弃 5k）",
        "numerics_min（数值精简 5k）",
        "l4_true4loss（纯四项损失 5k）",
        "组合1（s65h 精简+去域 5k）",
        "组合2（s65j 去域+四项 5k）",
        "5×随机物理 5k（s65g 327,680根）",
        "5×/1× 20k 扩展（s65g 队列）",
        "Stage 65i 5修复基线（已对齐）",
        "Stage 65i 控制器消融 / 在线P3",
    ]
    cols = ["名义预测\n与边接触", "物理ID/OOD\n与ExpB溯因", "P1/P2/P3\n8域控制", "控制器消融\n与在线更新"]
    # codes: 2=已完成, 1=进行中/部分, 0=未测(绝不冒用)
    grid = np.array([
        [2, 2, 2, 2],
        [2, 2, 0, 0],
        [2, 2, 0, 0],
        [2, 2, 0, 0],
        [2, 2, 0, 0],
        [2, 2, 0, 0],
        [2, 2, 0, 0],
        [1, 1, 0, 0],
        [2, 0, 2, 0],
        [0, 0, 2, 1],
    ])
    labels = [
        ["已完成\n(唯一控制锚)", "已完成", "已完成\n(全8域)", "GMM/Prior/在线\n8域已完"],
        ["已完成\n(OO最优)", "已完成\n(1×双正)", "未测\n(不冒用)", "未测"],
        ["已完成\n(1×动力最优)", "已完成", "未测\n(不冒用)", "未测"],
        ["已完成\n(EO最优)", "已完成", "未测\n(不冒用)", "未测"],
        ["已完成\n(AnySw最优)", "已完成", "未测\n(不冒用)", "未测"],
        ["已完成\n(OO大修)", "已完成\n(OOD拮抗)", "未测\n(不冒用)", "未测"],
        ["已完成\n(EO破80%)", "已完成\n(OOD全面第一)", "未测\n(不冒用)", "未测"],
        [f"5x20k已完训\n评测进行中", f"1x20k:{step_1x20k}/20k\n待完训评测", "未测", "未测"],
        ["已完成\n(含P0-4去泄)", "未测\n(名义+探针)", "已完成\n(49分片0错)", "仅旧CF完成\n在线20k"],
        ["—", "—", "P2/P3 GMM\n8域已完成", f"E6({e6_done}/8域)跑中\nE2/3/4仅2域"],
    ]
    cmap_colors = {2: "#DCFCE7", 1: "#FEF3C7", 0: "#F1F5F9"}
    txt_colors = {2: "#166534", 1: "#92400E", 0: "#64748B"}

    ax2.set_xlim(0, len(cols))
    ax2.set_ylim(0, len(rows))
    ax2.invert_yaxis()
    ax2.set_xticks(np.arange(len(cols)) + 0.5)
    ax2.set_xticklabels(cols, fontsize=9.0, fontweight="bold")
    ax2.xaxis.tick_top()
    ax2.set_yticks(np.arange(len(rows)) + 0.5)
    ax2.set_yticklabels(rows, fontsize=8.5)
    ax2.tick_params(length=0)
    for spine in ax2.spines.values():
        spine.set_visible(False)

    for r in range(len(rows)):
        for c in range(len(cols)):
            code = int(grid[r, c])
            rect = mpatches.Rectangle(
                (c + 0.04, r + 0.06), 0.92, 0.88,
                facecolor=cmap_colors[code], edgecolor="#CBD5E1", linewidth=0.9
            )
            ax2.add_patch(rect)
            ax2.text(
                c + 0.5, r + 0.5, labels[r][c],
                ha="center", va="center", fontsize=7.6,
                color=txt_colors[code], fontweight="bold" if code > 0 else "normal"
            )

    ax2.set_title(f"(b) 模型归属与实验完成状态总账（单种子 6501，快照 {data['snapshot_time'][:16]}）", pad=32, loc="left")
    leg_handles = [
        mpatches.Patch(facecolor="#DCFCE7", edgecolor="#166534", label="已完成冻结实测"),
        mpatches.Patch(facecolor="#FEF3C7", edgecolor="#92400E", label="进行中 / 部分完成（绝不拼作全量）"),
        mpatches.Patch(facecolor="#F1F5F9", edgecolor="#94A3B8", label="未测（绝不冒用 b1_canon 结果）"),
    ]
    ax2.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=8.2)
    save_fig(fig, "fig01_architecture_and_status_overview_zh")


# ============================================================================
# FIGURE 2: WhatIf 2x2 Combo Ablations (6-Arm Dynamics, Contact & ID/OOD)
# ============================================================================
def plot_fig02(data: Dict[str, Any]) -> None:
    c6 = data["combo6_ablations"]
    arms = [
        ("b1_canon", "原 B1\n(2.41M)"),
        ("b1_no_dom_emb_hdrop", "去域+丢弃\n(2.38M)"),
        ("b1_l4_true4loss", "纯四项损失\n(2.41M)"),
        ("b1_no_dom_emb_hdrop_l4_true4loss", "组合2(s65j)\n去域+四项"),
        ("b1_numerics_min", "数值精简\n(2.35M)"),
        ("b1_numerics_min_no_dom_emb_hdrop", "组合1(s65h)\n精简+去域"),
    ]
    keys = [a[0] for a in arms]
    lbls = [a[1] for a in arms]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.2), gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.22})

    # Panel (a): 4 core metrics grouped bar
    x = np.arange(len(keys))
    w = 0.19
    m_h1 = [c6[k]["nominal"]["h1_pe_r2"] * 100 for k in keys]
    m_h5 = [c6[k]["nominal"]["h5_pe_r2"] * 100 for k in keys]
    m_sw = [c6[k]["switch_and_twohop"]["h1_anysw_r2"] * 100 for k in keys]
    m_ood = [c6[k]["physics_and_expB"]["phys_ood_h1_pe_r2"] * 100 for k in keys]

    b1 = ax1.bar(x - 1.5 * w, m_h1, w, label="名义 H1 被动 PosEff R²", color="#1D4ED8")
    b2 = ax1.bar(x - 0.5 * w, m_h5, w, label="名义 H5 被动 PosEff R²", color="#60A5FA")
    b3 = ax1.bar(x + 0.5 * w, m_sw, w, label="H1 接触切换 Any-Switch R²", color="#0D9488")
    b4 = ax1.bar(x + 1.5 * w, m_ood, w, label="变物理 OOD H1 R²", color="#EA580C")

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=8.6)
    ax1.set_ylabel("反事实位置效应 R²（%）")
    ax1.set_ylim(0, 74)
    ax1.grid(axis="y", alpha=0.6)
    ax1.set_title("(a) WhatIf 六臂动力学、接触切换与变物理 OOD 对比", loc="left")
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=8.1)

    # Highlight best & regression cleanly
    ax1.annotate("接触切换全场最高\n65.0%（误触最低）", xy=(5 + 0.5 * w, m_sw[5]), xytext=(3.65, 69.0),
                 fontsize=7.8, color="#0F766E", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.1))
    ax1.annotate("组合2拮抗退步\nOOD 27.7%（末位）", xy=(3 + 1.5 * w, m_ood[3]), xytext=(2.15, 16.5),
                 fontsize=7.8, color="#B91C1C", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#DC2626", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1))

    # Panel (b): Pareto trade-off scatter: Nominal H1 vs OBJ<->OBJ Max AP
    colors = ["#475569", "#15803D", "#7C3AED", "#DC2626", "#2563EB", "#EA580C"]
    markers = ["s", "D", "^", "X", "o", "*"]
    sizes = [110, 120, 120, 150, 120, 230]
    short_names = ["原 B1", "去域+丢弃", "纯四项损失(l4)", "组合2 (s65j)", "数值精简", "组合1 (s65h)"]

    xs = [c6[k]["nominal"]["h1_pe_r2"] * 100 for k in keys]
    ys = [c6[k]["contact"]["oo_max_ap"] * 100 for k in keys]
    eo_aps = [c6[k]["contact"]["eo_mean_ap"] * 100 for k in keys]

    for i in range(len(keys)):
        ax2.scatter(xs[i], ys[i], s=sizes[i], c=colors[i], marker=markers[i], edgecolors="white", linewidth=1.0, zorder=5)

    # Arrows for Combo 1 and Combo 2 shifts
    ax2.annotate("", xy=(xs[5], ys[5]), xytext=(xs[4], ys[4]),
                 arrowprops=dict(arrowstyle="-|>", color="#EA580C", lw=1.8, ls="--", shrinkA=7, shrinkB=9))
    ax2.text(61.15, 53.5, "组合1修复\nOO +14.7 pp", fontsize=8.0, color="#C2410C", fontweight="bold", ha="center")

    ax2.annotate("", xy=(xs[3], ys[3]), xytext=(xs[2], ys[2]),
                 arrowprops=dict(arrowstyle="-|>", color="#DC2626", lw=1.8, ls="--", shrinkA=7, shrinkB=9))
    ax2.text(55.45, 47.0, "组合2拉回\nOO +24.8 pp\n但动力学退步", fontsize=7.9, color="#B91C1C", fontweight="bold", ha="center")

    # Pareto frontier line (nodom_hdrop -> combo1 -> numerics_min)
    ax2.plot([xs[1], xs[5], xs[4]], [ys[1], ys[5], ys[4]], color="#94A3B8", ls=":", lw=1.5, zorder=2, label="1× 帕累托前沿")

    offsets = [
        (0.20, 2.3),   # b1_canon
        (0.22, -2.6),  # nodom_hdrop
        (0.25, -2.0),  # l4
        (-1.75, 3.0),  # combo2
        (-1.55, -5.8), # numerics_min
        (-1.55, 4.0),  # combo1
    ]
    for i in range(len(keys)):
        dx, dy = offsets[i]
        ax2.text(
            xs[i] + dx, ys[i] + dy,
            f"{short_names[i]}\n(PE {xs[i]:.1f}%, OO {ys[i]:.1f}%, EO {eo_aps[i]:.1f}%)",
            fontsize=7.5, color=colors[i], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=colors[i], alpha=0.88, lw=0.7)
        )

    ax2.set_xlabel("名义测试 H1 被动位置效应 PosEff R²（%）")
    ax2.set_ylabel("双物体原生接触发现 OBJ↔OBJ Max AP（%）")
    ax2.set_xlim(54.0, 64.4)
    ax2.set_ylim(28, 88)
    ax2.grid(True, alpha=0.55)
    ax2.set_title("(b) 预测精度 vs 多体因果图发现的二维帕累托权衡", loc="left")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.2)
    save_fig(fig, "fig02_whatif_6arm_combo_ablations_zh")


# ============================================================================
# FIGURE 3: 5x Data (327,680 roots) & Unsupervised Edge Contact Discovery
# ============================================================================
def plot_fig03(data: Dict[str, Any]) -> None:
    s5 = data["scale_5x"]["evaluated_5arms"]
    gb = data["graph_edge_baselines"]
    pr = data["proximity_reference"]["H1"]
    off = data["offline_comparison"]
    c6 = data["combo6_ablations"]

    fig = plt.figure(figsize=(16.2, 6.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.05], height_ratios=[1.15, 1.0], wspace=0.22, hspace=0.38)

    # Left panel spanning both rows: Strictly stratified H1 EE->OBJ Contact AP & AUROC
    ax1 = fig.add_subplot(gs[:, 0])
    items = [
        # Group 1: WhatIf Native Contact Gate (Zero-label)
        ("WhatIf 5×随机物理 5k (Mean AP/Max AU)", s5["b1_nodom_5xphys_5k"]["contact"]["H1_mean_ee_to_obj_ap"] * 100, s5["b1_nodom_5xphys_5k"]["contact"]["H1_max_ee_to_obj_auroc"] * 100, "native", "首个破80%"),
        ("WhatIf 5×随机物理 5k (Max)", s5["b1_nodom_5xphys_5k"]["contact"]["H1_max_ee_to_obj_ap"] * 100, s5["b1_nodom_5xphys_5k"]["contact"]["H1_max_ee_to_obj_auroc"] * 100, "native", ""),
        ("WhatIf 原 B1 (Mean / 重连91.0%)", c6["b1_canon"]["contact"]["eo_mean_ap"] * 100, c6["b1_canon"]["contact"]["eo_mean_auroc"] * 100, "native", ""),
        ("WhatIf 原 B1 (Max / 重连87.9%)", c6["b1_canon"]["contact"]["eo_max_ap"] * 100, c6["b1_canon"]["contact"]["eo_max_auroc"] * 100, "native", ""),
        ("WhatIf 去域+丢弃 (Mean / 重连90.0%)", c6["b1_no_dom_emb_hdrop"]["contact"]["eo_mean_ap"] * 100, c6["b1_no_dom_emb_hdrop"]["contact"]["eo_mean_auroc"] * 100, "native", ""),
        # Group 2: Graph Edge Baselines (Native gate)
        ("SPARTAN (H5-Fix / 重连59.5%)", gb["spartan_h5fix"]["h1_eo_ap"] * 100, gb["spartan_h5fix"]["h1_eo_auroc"] * 100, "graph", ""),
        ("NCII (H5-Fix / 重连61.6%)", gb["ncii_h5fix"]["h1_eo_ap"] * 100, gb["ncii_h5fix"]["h1_eo_auroc"] * 100, "graph", ""),
        ("C-JEPA (H5-Fix / 重连62.9%)", gb["cjepa_h5fix"]["h1_eo_ap"] * 100, gb["cjepa_h5fix"]["h1_eo_auroc"] * 100, "graph", ""),
        # Group 3: Proximity Proxies (NOT Causal GT!)
        ("Oracle 未来真值位姿邻近度（非因果GT）", pr["gt_pose_ee_obj_ap"] * 100, pr["gt_pose_ee_obj_auroc"] * 100, "oracle", "几何上限参考"),
        ("静态根位姿邻近度（零动力学预测）", pr["root_pose_ee_obj_ap"] * 100, pr["root_pose_ee_obj_auroc"] * 100, "prox", ""),
        ("修复 CF-JEPA 5k (PredProx)", off["repaired_cf_shared_balanced_5k_prospective"]["pred_prox_h1_eo_ap"] * 100, off["repaired_cf_shared_balanced_5k_prospective"]["pred_prox_h1_eo_auroc"] * 100, "prox", ""),
        ("修复 CF-JEPA 20k k=1 (PredProx)", off["repaired_cf_official_k1_20k_eq6"]["pred_prox_h1_eo_ap"] * 100, off["repaired_cf_official_k1_20k_eq6"]["pred_prox_h1_eo_auroc"] * 100, "prox", ""),
        ("修复 LeWM 5k (PredProx)", off["repaired_lewm_shared_fixed"]["pred_prox_h1_eo_ap"] * 100, off["repaired_lewm_shared_fixed"]["pred_prox_h1_eo_auroc"] * 100, "prox", ""),
        ("修复 Fork-JEPA pairmix (PredProx)", off["repaired_fork_h1_pairmix"]["pred_prox_h1_eo_ap"] * 100, off["repaired_fork_h1_pairmix"]["pred_prox_h1_eo_auroc"] * 100, "prox", ""),
    ]

    y = np.arange(len(items))
    h = 0.37
    aps = [it[1] for it in items]
    aucs = [it[2] for it in items]

    # Shaded group bands
    ax1.axhspan(-0.5, 4.5, color="#EFF6FF", alpha=0.55, zorder=0)
    ax1.axhspan(4.5, 7.5, color="#F8FAFC", alpha=0.85, zorder=0)
    ax1.axhspan(7.5, 13.5, color="#FEF2F2", alpha=0.42, zorder=0)
    ax1.axhline(4.5, color="#94A3B8", ls="--", lw=1.0)
    ax1.axhline(7.5, color="#DC2626", ls="--", lw=1.0)

    b_ap = ax1.barh(y - h / 2, aps, h, color="#1D4ED8", label="EE→OBJ AP（%）")
    b_au = ax1.barh(y + h / 2, aucs, h, color="#38BDF8", label="EE→OBJ AUROC（%）")
    ax1.axvline(pr["gt_pose_ee_obj_ap"] * 100, color="#DC2626", ls=":", lw=1.3, label=f"Oracle 位姿邻近度 AP ({pr['gt_pose_ee_obj_ap']*100:.1f}%)")

    for i, (ap, au) in enumerate(zip(aps, aucs)):
        ax1.text(ap + 0.9, y[i] - h / 2, f"{ap:.1f}", va="center", fontsize=7.4, color="#1E3A8A", fontweight="bold" if i == 0 else "normal")
        ax1.text(au + 0.9, y[i] + h / 2, f"{au:.1f}", va="center", fontsize=7.3, color="#0369A1")

    ax1.set_yticks(y)
    ax1.set_yticklabels([it[0] for it in items], fontsize=8.1)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 128)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("H1 接触发现得分（%，越高越好）")
    ax1.grid(axis="x", alpha=0.5)
    ax1.set_title("(a) 边接触发现严格分层：原生接触门控 vs 图边基线 vs 邻近度代理", loc="left")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.46, -0.09), ncol=3, frameon=True, facecolor="white", fontsize=7.8)

    ax1.text(126.5, 0.0, "【原生有向门控】", ha="right", va="top", fontsize=7.7, color="#1D4ED8", fontweight="bold")
    ax1.text(126.5, 5.0, "【图边基线】", ha="right", va="top", fontsize=7.7, color="#475569", fontweight="bold")
    ax1.text(126.5, 8.0, "【邻近度代理\n  ≠ 因果 GT】", ha="right", va="top", fontsize=7.6, color="#B91C1C", fontweight="bold")

    # Right-top panel (b1): 1x Fixed -> 1x Rand -> 5x Rand (327,680 roots) Contact Jump
    ax2 = fig.add_subplot(gs[0, 1])
    g_arms = [
        ("b1_canon", "原B1\n1×固定"),
        ("b1_no_dom_emb", "去域\n1×固定"),
        ("b1_no_dom_emb_phys_abd", "物理溯因\n1×固定"),
        ("b1_nodom_oldphys_5k", "1×随机\n5k步"),
        ("b1_nodom_5xphys_5k", "5×随机\n327k根5k"),
    ]
    gx = np.arange(len(g_arms))
    gw = 0.25
    eo_m = [s5[k]["contact"]["H1_mean_ee_to_obj_ap"] * 100 for k, _ in g_arms]
    oo_x = [s5[k]["contact"]["H1_max_obj_obj_ap"] * 100 for k, _ in g_arms]
    al_x = [s5[k]["contact"]["H1_max_all_legal_ap"] * 100 for k, _ in g_arms]

    r1 = ax2.bar(gx - gw, eo_m, gw, label="EE→OBJ Mean AP", color="#1D4ED8")
    r2 = ax2.bar(gx, oo_x, gw, label="OBJ↔OBJ Max AP", color="#0D9488")
    r3 = ax2.bar(gx + gw, al_x, gw, label="All-Legal Max AP", color="#EA580C")
    for bars in [r1, r2, r3]:
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)

    ax2.set_xticks(gx)
    ax2.set_xticklabels([lbl for _, lbl in g_arms], fontsize=8.3)
    ax2.set_ylabel("原生接触 AP（%）")
    ax2.set_ylim(45, 89)
    ax2.grid(axis="y", alpha=0.55)
    ax2.set_title("(b) 1×固定 → 1×随机 → 精确 5×（327,680根）接触图跃升", loc="left")
    ax2.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", fontsize=7.6)

    # Right-bottom panel (b2): Live 20k EMA Validation Trajectory (NOT test!)
    ax3 = fig.add_subplot(gs[1, 1])
    v_5x20 = data["scale_5x"]["live_training_logs"]["b1_nodom_5xphys_20k"]["val_curve"]
    v_1x20 = data["scale_5x"]["live_training_logs"]["b1_nodom_oldfixed_20k"]["val_curve"]
    v_5x5 = data["scale_5x"]["live_training_logs"]["b1_nodom_5xphys_5k_done"]["val_curve"]

    ax3.plot([v["step"] / 1000 for v in v_5x20], [v["phys_id_h1"] for v in v_5x20], "-o", ms=3.5, lw=2.0, color="#DC2626",
             label=f"5×随机 20k PhysID H1（已完训@{data['scale_5x']['live_training_logs']['b1_nodom_5xphys_20k']['latest_step']}，评测中）")
    ax3.plot([v["step"] / 1000 for v in v_5x20], [v["nom_h1"] for v in v_5x20], "--s", ms=3.0, lw=1.6, color="#EA580C",
             label="5×随机 20k 名义 H1（EMA 验证）")
    ax3.plot([v["step"] / 1000 for v in v_1x20], [v["phys_id_h1"] for v in v_1x20], "-^", ms=3.5, lw=1.8, color="#2563EB",
             label=f"1×固定 20k PhysID H1（训练中 @{data['scale_5x']['live_training_logs']['b1_nodom_oldfixed_20k']['latest_step']}）")
    ax3.plot([v["step"] / 1000 for v in v_5x5], [v["phys_id_h1"] for v in v_5x5], ":d", ms=4.0, lw=1.6, color="#15803D",
             label="5×随机 5k PhysID H1（已完训评测）")

    ax3.set_xlabel("训练更新步数（千步 k）")
    ax3.set_ylabel("验证集 EMA H1 R²（%）")
    ax3.set_xlim(0.5, 20.5)
    ax3.set_ylim(28, 70)
    ax3.grid(True, alpha=0.55)
    ax3.set_title("(c) Stage 65g 20k 实时日志 EMA 验证曲线（未完训评测，非测试集）", loc="left")
    ax3.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.5)
    save_fig(fig, "fig03_5x_data_and_edge_contact_zh")


# ============================================================================
# FIGURE 4: Counterfactual PosEff / PosDisp (H1/H5) & M-ID / M-ID-Delta
# ============================================================================
def plot_fig04(data: Dict[str, Any]) -> None:
    off = data["offline_comparison"]
    c6 = data["combo6_ablations"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.5), gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.24})

    # Panel (a): Passive OBJ PosEff & PosDisp R2 (H1 & H5)
    rows = [
        ("WhatIf 组合1 (s65h)", c6["b1_numerics_min_no_dom_emb_hdrop"]["nominal"]["h1_pe_r2"] * 100, c6["b1_numerics_min_no_dom_emb_hdrop"]["nominal"]["h5_pe_r2"] * 100, c6["b1_numerics_min_no_dom_emb_hdrop"]["nominal"]["h1_pd_r2"] * 100, False),
        ("WhatIf 原 B1 (b1_canon)", off["whatif_b1_canon"]["h1_pe_r2"] * 100, off["whatif_b1_canon"]["h5_pe_r2"] * 100, off["whatif_b1_canon"]["h1_pd_r2"] * 100, False),
        ("修复 CF-JEPA 5k (干净eq6 1:3)", off["repaired_cf_shared_balanced_5k_eq6"]["h1_pe_r2"] * 100, off["repaired_cf_shared_balanced_5k_eq6"]["h5_pe_r2"] * 100, off["repaired_cf_shared_balanced_5k_eq6"]["h1_pd_r2"] * 100, False),
        ("修复 CF-JEPA 20k k=1 (干净eq6)", off["repaired_cf_official_k1_20k_eq6"]["h1_pe_r2"] * 100, off["repaired_cf_official_k1_20k_eq6"]["h5_pe_r2"] * 100, off["repaired_cf_official_k1_20k_eq6"]["h1_pd_r2"] * 100, False),
        ("修复 Fork-JEPA pairmix", off["repaired_fork_h1_pairmix"]["h1_pe_r2"] * 100, off["repaired_fork_h1_pairmix"]["h5_pe_r2"] * 100, off["repaired_fork_h1_pairmix"]["h1_pd_r2"] * 100, False),
        ("修复 Fork-JEPA s2_fixed", off["repaired_fork_s2_shared_fixed"]["h1_pe_r2"] * 100, off["repaired_fork_s2_shared_fixed"]["h5_pe_r2"] * 100, off["repaired_fork_s2_shared_fixed"]["h1_pd_r2"] * 100, False),
        ("修复 LeWM 5k (10维/5e-5)", off["repaired_lewm_shared_fixed"]["h1_pe_r2"] * 100, off["repaired_lewm_shared_fixed"]["h5_pe_r2"] * 100, off["repaired_lewm_shared_fixed"]["h1_pd_r2"] * 100, False),
        ("【历史旧版】CF-20k (前瞻)", off["legacy_cf_jepa_20k_prosp"]["h1_pe_r2"] * 100, off["legacy_cf_jepa_20k_prosp"]["h5_pe_r2"] * 100, off["legacy_cf_jepa_20k_prosp"]["h1_pd_r2"] * 100, True),
        ("【历史旧版】Fork (8×弱SIGReg)", off["legacy_fork_jepa_canon"]["h1_pe_r2"] * 100, off["legacy_fork_jepa_canon"]["h5_pe_r2"] * 100, off["legacy_fork_jepa_canon"]["h1_pd_r2"] * 100, True),
    ]

    y = np.arange(len(rows))
    h = 0.25
    CLIP_LO = -225.0

    for i, (lbl, h1_pe, h5_pe, h1_pd, is_leg) in enumerate(rows):
        alpha = 0.48 if is_leg else 0.95
        hatch = "///" if is_leg else None
        vals_plot = [max(h1_pe, CLIP_LO), max(h5_pe, CLIP_LO), max(h1_pd, CLIP_LO)]
        cols_bar = ["#1D4ED8", "#60A5FA", "#0D9488"]
        offs_y = [-h, 0.0, h]
        for j in range(3):
            ax1.barh(y[i] + offs_y[j], vals_plot[j], h, color=cols_bar[j], alpha=alpha, hatch=hatch, edgecolor="white" if not is_leg else "#475569", linewidth=0.5)
        # Clean labels for key bars (avoid overlap)
        if h1_pe > CLIP_LO:
            ax1.text(h1_pe + (3 if h1_pe >= 0 else -3), y[i] - h, f"{h1_pe:+.1f}%",
                     va="center", ha="left" if h1_pe >= 0 else "right", fontsize=7.3,
                     color="#1E3A8A", fontweight="bold" if i < 2 else "normal")
        else:
            ax1.text(CLIP_LO + 4, y[i] - h, f"*{h1_pe:.0f}%", va="center", ha="left", fontsize=7.2, color="#0F172A" if is_leg else "white", fontweight="bold")
        ax1.text(max(h5_pe, CLIP_LO) + (3 if h5_pe >= 0 else -3), y[i],
                 f"{h5_pe:+.1f}%", va="center", ha="left" if h5_pe >= 0 else "right", fontsize=7.0, color="#0369A1")
        if h1_pd > CLIP_LO:
            ax1.text(h1_pd + (3 if h1_pd >= 0 else -3), y[i] + h,
                     f"{h1_pd:+.1f}%", va="center", ha="left" if h1_pd >= 0 else "right", fontsize=7.0, color="#0F766E")
        else:
            ax1.text(CLIP_LO + 4, y[i] + h, f"*{h1_pd:.0f}%", va="center", ha="left", fontsize=7.0, color="#0F172A" if is_leg else "white", fontweight="bold")

    ax1.axvline(0, color="#1E293B", lw=1.1)
    ax1.axhline(6.5, color="#94A3B8", ls="--", lw=1.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(CLIP_LO - 36, 98)
    ax1.set_xlabel("被动物体反事实 R²（%，* 标为超出左界真实坍塌值）")
    ax1.grid(axis="x", alpha=0.5)
    ax1.set_title("(a) 被动物体主指标：H1/H5 PosEff 与 H1 PosDisp R²（8 域宏平均）", loc="left")
    ax1.legend(
        handles=[
            mpatches.Patch(facecolor="#1D4ED8", label="H1 PosEff R²（动作效应）"),
            mpatches.Patch(facecolor="#60A5FA", label="H5 PosEff R²（五步效应）"),
            mpatches.Patch(facecolor="#0D9488", label="H1 PosDisp R²（直接位移，CF已去泄漏1:3）"),
            mpatches.Patch(facecolor="#CBD5E1", hatch="///", edgecolor="#475569", label="历史旧版 65f（单独标注）"),
        ],
        loc="upper center", bbox_to_anchor=(0.48, -0.11), ncol=2, frameon=True, facecolor="white", fontsize=7.7
    )

    # Panel (b): M-ID vs M-ID-Delta & CT_RMSE on Repaired Baselines + WhatIf CT_RMSE ref
    b_keys = [
        ("repaired_fork_s2_shared_fixed", "Fork\ns2_fixed"),
        ("repaired_fork_h1_pairmix", "Fork\npairmix"),
        ("repaired_lewm_shared_fixed", "LeWM\n10维修复"),
        ("repaired_cf_shared_balanced_5k_prospective", "CF-5k\n域均衡"),
        ("repaired_cf_official_k1_20k_prospective", "CF-20k\n官方k=1"),
    ]
    bx = np.arange(len(b_keys))
    bw = 0.30
    mid_vals = [off[k]["m_id_h1_passive"] * 100 for k, _ in b_keys]
    midd_vals = [off[k]["m_id_delta_h1_passive"] * 100 for k, _ in b_keys]
    ct_vals = [off[k]["h1_ct_rmse"] for k, _ in b_keys]

    ax2.bar(bx - bw / 2, mid_vals, bw, color="#2563EB", label="M-ID 绝对状态探针 R²（%）")
    ax2.bar(bx + bw / 2, midd_vals, bw, color="#DC2626", label="M-ID-Δ 反事实差分探针 R²（%）")
    ax2.axhline(0, color="#1E293B", lw=1.0)
    for i, (m1, m2) in enumerate(zip(mid_vals, midd_vals)):
        ax2.text(bx[i] - bw / 2, m1 + 1.8, f"+{m1:.1f}", ha="center", va="bottom", fontsize=7.8, color="#1D4ED8", fontweight="bold")
        ax2.text(bx[i] + bw / 2, m2 - 2.2, f"{m2:.1f}", ha="center", va="top", fontsize=7.8, color="#B91C1C", fontweight="bold")

    ax2.set_xticks(bx)
    ax2.set_xticklabels([lbl for _, lbl in b_keys], fontsize=8.5)
    ax2.set_ylabel("独立探针 R²（%，左轴）")
    ax2.set_ylim(-48, 96)
    ax2.grid(axis="y", alpha=0.5)

    ax2_r = ax2.twinx()
    ax2_r.plot(bx, ct_vals, "-o", color="#D97706", lw=2.0, ms=6.5, label="近零误触发 CT_RMSE（右轴，越低越好）")
    whatif_ct = off["whatif_b1_canon"]["h1_ct_rmse"]
    ax2_r.axhline(whatif_ct, color="#15803D", ls="--", lw=1.5, label=f"WhatIf 原 B1 CT_RMSE ({whatif_ct:.4f})")
    for i, cv in enumerate(ct_vals):
        dy_ct = -0.024 if i in (0, 1) else (0.018 if i == 2 else 0.020)
        va_ct = "top" if dy_ct < 0 else "bottom"
        ax2_r.text(
            bx[i] + (0.08 if i in (3, 4) else 0.0), cv + dy_ct, f"{cv:.3f}",
            ha="center", va=va_ct, fontsize=7.4, color="#9A3412", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#D97706", alpha=0.92, lw=0.7)
        )
    ax2_r.set_ylabel("近零无接触误触发 CT_RMSE（右轴 ↓）", color="#B45309")
    ax2_r.set_ylim(0, 0.40)
    ax2_r.tick_params(axis="y", colors="#B45309")

    h1_l, l1_l = ax2.get_legend_handles_labels()
    h2_l, l2_l = ax2_r.get_legend_handles_labels()
    ax2.legend(h1_l + h2_l, l1_l + l2_l, loc="upper center", bbox_to_anchor=(0.48, -0.11), ncol=2, frameon=True, facecolor="white", fontsize=7.5)
    ax2.set_title("(b) 机制诊断：高绝对状态探针 M-ID ≠ 反事实差分 M-ID-Δ", loc="left")
    save_fig(fig, "fig04_counterfactual_poseff_posdisp_mid_zh")


# ============================================================================
# FIGURE 5: Physics ID/OOD (Absolute) & Exp B v2 Abduction Gain (Relative)
# ============================================================================
def plot_fig05(data: Dict[str, Any]) -> None:
    c6 = data["combo6_ablations"]
    s5 = data["scale_5x"]["evaluated_5arms"]

    models = [
        ("原 B1\n(1×固定)", c6["b1_canon"]["physics_and_expB"]),
        ("去域+丢弃\n(1×固定)", c6["b1_no_dom_emb_hdrop"]["physics_and_expB"]),
        ("组合1(s65h)\n(1×固定)", c6["b1_numerics_min_no_dom_emb_hdrop"]["physics_and_expB"]),
        ("组合2(s65j)\n(1×固定)", c6["b1_no_dom_emb_hdrop_l4_true4loss"]["physics_and_expB"]),
        ("1×随机物理\n(5k步)", {
            "phys_id_h1_pe_r2": s5["b1_nodom_oldphys_5k"]["phys_id_h1_pe_r2"],
            "phys_id_h5_pe_r2": s5["b1_nodom_oldphys_5k"]["phys_id_h5_pe_r2"],
            "phys_ood_h1_pe_r2": s5["b1_nodom_oldphys_5k"]["phys_ood_h1_pe_r2"],
            "phys_ood_h5_pe_r2": s5["b1_nodom_oldphys_5k"]["phys_ood_h5_pe_r2"],
            "expB_ood_h1_r2": s5["b1_nodom_oldphys_5k"]["expB_h1"]["frozen_phys_mean_full_obj_eff_r2"],
            "expB_ood_h5_r2": s5["b1_nodom_oldphys_5k"]["expB_h5"]["frozen_phys_mean_full_obj_eff_r2"],
            "I_hist_phys_h5": s5["b1_nodom_oldphys_5k"]["expB_h5"]["I_hist_phys_obj_eff"],
            "I_z_idtwin_phys_h1": s5["b1_nodom_oldphys_5k"]["expB_h1"]["I_z_idtwin_phys_obj_eff"],
            "I_z_idtwin_phys_h5": s5["b1_nodom_oldphys_5k"]["expB_h5"]["I_z_idtwin_phys_obj_eff"],
            "zswap_phys_disp_h5": s5["b1_nodom_oldphys_5k"]["expB_h5"]["zswap_phys_obj_disp"],
        }),
        ("5×随机物理\n(327k根5k)", {
            "phys_id_h1_pe_r2": s5["b1_nodom_5xphys_5k"]["phys_id_h1_pe_r2"],
            "phys_id_h5_pe_r2": s5["b1_nodom_5xphys_5k"]["phys_id_h5_pe_r2"],
            "phys_ood_h1_pe_r2": s5["b1_nodom_5xphys_5k"]["phys_ood_h1_pe_r2"],
            "phys_ood_h5_pe_r2": s5["b1_nodom_5xphys_5k"]["phys_ood_h5_pe_r2"],
            "expB_ood_h1_r2": s5["b1_nodom_5xphys_5k"]["expB_h1"]["frozen_phys_mean_full_obj_eff_r2"],
            "expB_ood_h5_r2": s5["b1_nodom_5xphys_5k"]["expB_h5"]["frozen_phys_mean_full_obj_eff_r2"],
            "I_hist_phys_h5": s5["b1_nodom_5xphys_5k"]["expB_h5"]["I_hist_phys_obj_eff"],
            "I_z_idtwin_phys_h1": s5["b1_nodom_5xphys_5k"]["expB_h1"]["I_z_idtwin_phys_obj_eff"],
            "I_z_idtwin_phys_h5": s5["b1_nodom_5xphys_5k"]["expB_h5"]["I_z_idtwin_phys_obj_eff"],
            "zswap_phys_disp_h5": s5["b1_nodom_5xphys_5k"]["expB_h5"]["zswap_phys_obj_disp"],
        }),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.4), gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.22})

    # Panel (a): STRICTLY ABSOLUTE Physics ID / OOD & ExpB OOD R2
    x = np.arange(len(models))
    w = 0.15
    pid1 = [m[1]["phys_id_h1_pe_r2"] * 100 for m in models]
    pid5 = [m[1]["phys_id_h5_pe_r2"] * 100 for m in models]
    pood1 = [m[1]["phys_ood_h1_pe_r2"] * 100 for m in models]
    pood5 = [m[1]["phys_ood_h5_pe_r2"] * 100 for m in models]
    eb1 = [m[1]["expB_ood_h1_r2"] * 100 for m in models]

    bars_list = [
        ax1.bar(x - 2 * w, pid1, w, label="8域 Phys-ID H1 R²", color="#1D4ED8"),
        ax1.bar(x - 1 * w, pid5, w, label="8域 Phys-ID H5 R²", color="#60A5FA"),
        ax1.bar(x + 0 * w, pood1, w, label="8域 Phys-OOD H1 R²", color="#EA580C"),
        ax1.bar(x + 1 * w, pood5, w, label="8域 Phys-OOD H5 R²", color="#FDBA74"),
        ax1.bar(x + 2 * w, eb1, w, label="ExpB v2 OOD H1 R²（3域）", color="#15803D"),
    ]
    for bars in bars_list:
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.9)

    ax1.axvline(3.5, color="#64748B", ls="--", lw=1.1)
    ax1.text(1.5, 59.5, "1× 固定物理训练（65,536根）", ha="center", fontsize=8.4, color="#475569", fontweight="bold")
    ax1.text(4.5, 59.5, "Stage 65g 随机物理", ha="center", fontsize=8.4, color="#15803D", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models], fontsize=8.5)
    ax1.set_ylabel("绝对反事实预测精度 R²（%）")
    ax1.set_ylim(0, 64)
    ax1.grid(axis="y", alpha=0.55)
    ax1.set_title("(a) 绝对精度面板：8 域物理 ID/OOD 与 Exp B v2 绝对 R²（不混入相对变化）", loc="left")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=True, facecolor="white", fontsize=7.9)

    # Panel (b): STRICTLY RELATIVE Abduction Gains (Exp B v2, x1e-3)
    y = np.arange(len(models))
    h = 0.25
    iz1 = [m[1]["I_z_idtwin_phys_h1"] * 1e3 for m in models]
    iz5 = [m[1]["I_z_idtwin_phys_h5"] * 1e3 for m in models]
    zs5 = [m[1]["zswap_phys_disp_h5"] * 1e3 for m in models]

    ax2.barh(y - h, iz1, h, color="#2563EB", label=r"H1 去混淆潜变量增益 $I_z^{\mathrm{ID-twin}}$ ($\times 10^{-3}$)")
    ax2.barh(y, iz5, h, color="#0D9488", label=r"H5 去混淆潜变量增益 $I_z^{\mathrm{ID-twin}}$ ($\times 10^{-3}$)")
    ax2.barh(y + h, zs5, h, color="#7C3AED", label=r"H5 物理潜变量交换增益 $\mathrm{zSwap}$ ($\times 10^{-3}$)")
    ax2.axvline(0, color="#1E293B", lw=1.2)
    ax2.axhline(3.5, color="#64748B", ls="--", lw=1.0)

    for i in range(len(models)):
        for val, dy, col in [(iz1[i], -h, "#1D4ED8"), (iz5[i], 0.0, "#0F766E"), (zs5[i], h, "#6D28D9")]:
            ax2.text(
                val + (0.14 if val >= 0 else -0.14), y[i] + dy, f"{val:+.2f}",
                va="center", ha="left" if val >= 0 else "right", fontsize=7.5, color=col,
                fontweight="bold" if val > 1.0 else "normal"
            )

    ax2.set_yticks(y)
    ax2.set_yticklabels([m[0].replace("\n", " ") for m in models], fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(-6.8, 4.8)
    ax2.set_xlabel(r"相对溯因因果增益（RMSE 改善量，单位 $\times 10^{-3}$，正值=真实物理溯因）")
    ax2.grid(axis="x", alpha=0.55)
    ax2.set_title("(b) 相对溯因增益面板：Exp B v2 去混淆 I_z 与 zSwap（严格独立坐标）", loc="left")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.13), ncol=1, frameon=True, facecolor="white", fontsize=7.8)
    save_fig(fig, "fig05_physics_id_ood_and_expB_abduction_zh")


# ============================================================================
# FIGURE 6: Controller Protocol 1 (8-Domain + Macro, Repaired vs Legacy)
# ============================================================================
def plot_fig06(data: Dict[str, Any]) -> None:
    p1 = data["controller_p1"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.4, 6.5), gridspec_kw={"width_ratios": [1.15, 1.25], "wspace": 0.25})

    # Panel (a): Macro average Early / Strict / FinRed
    arms = [
        ("whatif_b1_canon", "WhatIf 原 B1", False),
        ("repaired_cf_5k", "修复 CF-5k", False),
        ("repaired_cf_20k", "修复 CF-20k k=1", False),
        ("repaired_fork_h1", "修复 Fork pairmix", False),
        ("repaired_fork_s2", "修复 Fork s2_fixed", False),
        ("repaired_lewm", "修复 LeWM 10维", False),
        ("whatif_b1_z0con", "B1 接触置零(z0con)", False),
        ("hold_a0", "静止对照(Hold)", False),
        ("legacy_cf_20k", "【历史】CF-20k", True),
        ("legacy_lewm", "【历史】LeWM", True),
        ("legacy_fork", "【历史】Fork", True),
    ]
    y = np.arange(len(arms))
    h = 0.36
    for i, (k, lbl, is_leg) in enumerate(arms):
        early = p1[k]["summary"]["early"] * 100
        strict = p1[k]["summary"]["strict"] * 100
        finr = p1[k]["summary"]["fin_red"]
        alpha = 0.45 if is_leg else 0.95
        hatch = "///" if is_leg else None
        ax1.barh(y[i] - h / 2, early, h, color="#1D4ED8", alpha=alpha, hatch=hatch, edgecolor="white" if not is_leg else "#475569", linewidth=0.5)
        ax1.barh(y[i] + h / 2, strict, h, color="#38BDF8", alpha=alpha, hatch=hatch, edgecolor="white" if not is_leg else "#475569", linewidth=0.5)
        ax1.text(early + 1.0, y[i] - h / 2, f"{early:.1f}% (距降{finr:+.1f}%)", va="center", fontsize=7.5, color="#1E3A8A", fontweight="bold" if i == 0 else "normal")
        ax1.text(strict + 1.0, y[i] + h / 2, f"{strict:.1f}%", va="center", fontsize=7.3, color="#0369A1")

    ax1.axhline(7.5, color="#94A3B8", ls="--", lw=1.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels([a[1] for a in arms], fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 96)
    ax1.set_xlabel("8 域宏平均子目标达标率（%）")
    ax1.grid(axis="x", alpha=0.5)
    ax1.set_title("(a) Protocol 1 宏平均：WhatIf vs 修复五基线（历史旧版单列）", loc="left")
    ax1.legend(
        handles=[
            mpatches.Patch(facecolor="#1D4ED8", label="Early 10块内曾达标（标注终态距降 FinRed）"),
            mpatches.Patch(facecolor="#38BDF8", label="Strict 第10块严格终态达标"),
            mpatches.Patch(facecolor="#CBD5E1", hatch="///", edgecolor="#475569", label="历史旧版 65f 基线（非最新官方对照）"),
        ],
        loc="lower right", frameon=True, facecolor="white", fontsize=7.6
    )

    # Panel (b): Per-domain 8-domain heatmap of P1 Early Reach (%)
    hm_arms = [
        ("whatif_b1_canon", "WhatIf 原 B1"),
        ("repaired_cf_5k", "修复 CF-5k"),
        ("repaired_cf_20k", "修复 CF-20k k=1"),
        ("repaired_fork_h1", "修复 Fork pairmix"),
        ("repaired_fork_s2", "修复 Fork s2_fixed"),
        ("repaired_lewm", "修复 LeWM 10维"),
        ("whatif_b1_z0con", "B1 接触置零(z0con)"),
        ("hold_a0", "静止对照(Hold)"),
    ]
    mat = np.array([[p1[k]["per_domain"][d]["early"] * 100 for d in DOMAINS] for k, _ in hm_arms])
    im = ax2.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
    ax2.set_xticks(np.arange(len(DOMAINS)))
    ax2.set_xticklabels([DOM_ZH[d] for d in DOMAINS], fontsize=7.8)
    ax2.set_yticks(np.arange(len(hm_arms)))
    ax2.set_yticklabels([lbl for _, lbl in hm_arms], fontsize=8.4)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            ax2.text(c, r, f"{v:.0f}%", ha="center", va="center", fontsize=8.0,
                     color="white" if v > 58 else "#0F172A", fontweight="bold" if r == 0 else "normal")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.036, pad=0.02)
    cbar.set_label("P1 Early 曾到达率（%）", fontsize=8.5)
    ax2.set_title("(b) Protocol 1 八物理域逐域 Early 到达率明细（每域 50 回合）", loc="left")
    save_fig(fig, "fig06_controller_p1_8dom_zh")


# ============================================================================
# FIGURE 7: Controller Protocol 2 (8-Domain + Full/NT/T16/T17)
# ============================================================================
def plot_fig07(data: Dict[str, Any]) -> None:
    p2 = data["controller_p2"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.7), gridspec_kw={"width_ratios": [1.22, 1.2], "wspace": 0.25})

    # Panel (a): Macro average 4 metrics (1S, 1S-NT, T16 Any-3, T17)
    arms = [
        ("whatif_b1_canon", "WhatIf\n原B1\n(无特权)", False),
        ("repaired_cf_20k_eq6", "修复CF20k\nk=1\n(特权eq6)", False),
        ("repaired_cf_5k_eq6", "修复CF5k\n域均衡\n(特权eq6)", False),
        ("repaired_cf_20k_prosp", "修复CF20k\nk=1\n(前瞻)", False),
        ("repaired_fork_h1", "修复Fork\npairmix\n(无特权)", False),
        ("repaired_fork_s2", "修复Fork\ns2_fixed\n(无特权)", False),
        ("repaired_lewm", "修复LeWM\n10维\n(无特权)", False),
        ("whatif_b1_z0con", "B1置零\nz0con", False),
        ("legacy_cf_20k_eq6", "【历史】\nCF20k\n(旧eq6)", True),
    ]
    x = np.arange(len(arms))
    w = 0.19
    v_1s = [p2[k]["summary"]["oneshot"] * 100 for k, _, _ in arms]
    v_nt = [p2[k]["summary"]["oneshot_nt"] * 100 for k, _, _ in arms]
    v_t16 = [p2[k]["summary"]["t16_any3"] * 100 for k, _, _ in arms]
    v_t17 = [p2[k]["summary"]["t17"] * 100 for k, _, _ in arms]

    cols = ["#1D4ED8", "#0D9488", "#7C3AED", "#EA580C"]
    lbls = ["1-Shot 全集", "1-Shot NT 去平凡", "T16 Any-3 三次重试", "T17 三步迁移重规划"]
    for j, (vals, col, lb) in enumerate(zip([v_1s, v_nt, v_t16, v_t17], cols, lbls)):
        for i, v in enumerate(vals):
            is_leg = arms[i][2]
            ax1.bar(x[i] + (j - 1.5) * w, v, w, color=col, alpha=0.45 if is_leg else 0.94,
                    hatch="///" if is_leg else None, edgecolor="white" if not is_leg else "#475569", linewidth=0.5,
                    label=lb if i == 0 else None)
            if i in (0, 1, 2, 7, 8) or j == 1:
                ax1.text(x[i] + (j - 1.5) * w, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90 if i not in (0, 1) else 0)

    ax1.axvline(7.5, color="#94A3B8", ls="--", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([a[1] for a in arms], fontsize=7.6)
    ax1.set_ylabel("8 域宏平均完成率（%）")
    ax1.set_ylim(0, 84)
    ax1.grid(axis="y", alpha=0.5)
    ax1.set_title("(a) Protocol 2 宏平均：全集 / 去平凡 / 重试 / 迁移重规划", loc="left")
    ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", fontsize=7.6)

    # Panel (b): Per-domain 8-domain heatmap of 1-Shot NT (%)
    hm_arms = [
        ("whatif_b1_canon", "WhatIf 原 B1 (无特权)"),
        ("repaired_cf_20k_eq6", "修复 CF-20k (特权eq6)"),
        ("repaired_cf_5k_eq6", "修复 CF-5k (特权eq6)"),
        ("repaired_cf_20k_prosp", "修复 CF-20k (前瞻)"),
        ("repaired_lewm", "修复 LeWM 10维"),
        ("repaired_fork_s2", "修复 Fork s2_fixed"),
        ("repaired_fork_h1", "修复 Fork pairmix"),
        ("whatif_b1_z0con", "B1 接触置零(z0con)"),
        ("hold_a0", "静止对照(Hold)"),
    ]
    mat = np.array([[p2[k]["per_domain"][d]["oneshot_nt"] * 100 for d in DOMAINS] for k, _ in hm_arms])
    im = ax2.imshow(mat, cmap="YlGn", aspect="auto", vmin=0, vmax=85)
    ax2.set_xticks(np.arange(len(DOMAINS)))
    ax2.set_xticklabels([DOM_ZH[d] for d in DOMAINS], fontsize=7.8)
    ax2.set_yticks(np.arange(len(hm_arms)))
    ax2.set_yticklabels([lbl for _, lbl in hm_arms], fontsize=8.2)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            ax2.text(c, r, f"{v:.1f}%", ha="center", va="center", fontsize=7.6,
                     color="white" if v > 50 else "#0F172A", fontweight="bold" if r == 0 else "normal")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.036, pad=0.02)
    cbar.set_label("P2 1-Shot NT 去平凡成功率（%）", fontsize=8.4)
    ax2.set_title("(b) Protocol 2 八物理域逐域去平凡（D_init ≥ 0.2）一次成功率", loc="left")
    save_fig(fig, "fig07_controller_p2_8dom_zh")


# ============================================================================
# FIGURE 8: Controller Protocol 3 (Binary Final/Any STRICTLY SEPARATED from Native)
# ============================================================================
def plot_fig08(data: Dict[str, Any]) -> None:
    p3 = data["controller_p3"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.6), gridspec_kw={"width_ratios": [1.08, 1.32], "wspace": 0.24})

    # Panel (a): Cross-8-domain STRICT BINARY Final & Any Success (%)
    arms = [
        ("whatif_b1_canon", "WhatIf 原 B1 (单JSON)", False),
        ("repaired_cf_20k", "修复 CF-20k k=1", False),
        ("repaired_fork_s2", "修复 Fork s2_fixed", False),
        ("repaired_lewm", "修复 LeWM 10维", False),
        ("repaired_cf_5k", "修复 CF-5k 域均衡", False),
        ("repaired_fork_h1", "修复 Fork pairmix", False),
        ("prior_only", "无模型先验 (Prior)", False),
        ("hold_a0", "静止对照 (Hold)", False),
        ("whatif_b1_z0con", "B1 接触置零 (z0con)", False),
        ("legacy_cf_20k", "【历史】CF-20k", True),
        ("legacy_lewm", "【历史】LeWM", True),
    ]
    y = np.arange(len(arms))
    h = 0.36
    for i, (k, lbl, is_leg) in enumerate(arms):
        fin = p3[k]["summary"]["final"] * 100
        any_s = p3[k]["summary"]["any"] * 100
        alpha = 0.45 if is_leg else 0.95
        hatch = "///" if is_leg else None
        ax1.barh(y[i] - h / 2, fin, h, color="#6D28D9", alpha=alpha, hatch=hatch, edgecolor="white" if not is_leg else "#475569", linewidth=0.5)
        ax1.barh(y[i] + h / 2, any_s, h, color="#C084FC", alpha=alpha, hatch=hatch, edgecolor="white" if not is_leg else "#475569", linewidth=0.5)
        ax1.text(fin + 0.8, y[i] - h / 2, f"{fin:.2f}%", va="center", fontsize=7.6, color="#4C1D95", fontweight="bold" if i == 0 else "normal")
        ax1.text(any_s + 0.8, y[i] + h / 2, f"{any_s:.2f}%", va="center", fontsize=7.4, color="#7E22CE")

    ax1.axhline(8.5, color="#94A3B8", ls="--", lw=1.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels([a[1] for a in arms], fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 52)
    ax1.set_xlabel("8 域严格二元官方成功率（%，不混入连续分/异质回报）")
    ax1.grid(axis="x", alpha=0.5)
    ax1.set_title("(a) Protocol 3 宏平均：官方二元 Final / Any 成功率（frozen_wm_swap）", loc="left")
    ax1.legend(
        handles=[
            mpatches.Patch(facecolor="#6D28D9", label="Official Final 严格二元终态成功"),
            mpatches.Patch(facecolor="#C084FC", label="Official Any 任一子步曾达标"),
            mpatches.Patch(facecolor="#CBD5E1", hatch="///", edgecolor="#475569", label="历史旧版 65f 基线"),
        ],
        loc="lower right", frameon=True, facecolor="white", fontsize=7.6
    )
    ax1.annotate("较修复五臂最高 >10.2×\n较接触置零 z0con >92×", xy=(36.0, 0.0), xytext=(22.5, 3.2),
                 fontsize=8.2, color="#4C1D95", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#F5F3FF", ec="#7C3AED", lw=0.9),
                 arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.2))

    # Panel (b): Per-domain strictly split: Left 4 Binary Domains (Final %) | Right 4 Native Continuous Score Domains (Native %)
    bin_doms = ["fetch_push", "fetch_slide", "ogbench_single", "ogbench_double"]
    nat_doms = ["pusht", "cw_pushing", "cw_picking", "cw_stacking2"]
    all_d = bin_doms + nat_doms
    dx = np.arange(len(all_d))
    dw = 0.145
    comp_models = [
        ("whatif_b1_canon", "WhatIf 原 B1", "#6D28D9"),
        ("repaired_cf_20k", "修复 CF-20k k=1", "#EA580C"),
        ("repaired_cf_5k", "修复 CF-5k", "#F59E0B"),
        ("repaired_fork_s2", "修复 Fork s2", "#0D9488"),
        ("repaired_lewm", "修复 LeWM 10维", "#2563EB"),
        ("whatif_b1_z0con", "B1 接触置零(z0con)", "#94A3B8"),
    ]
    ax2.axvspan(-0.5, 3.5, color="#F5F3FF", alpha=0.45, zorder=0)
    ax2.axvspan(3.5, 7.5, color="#ECFDF5", alpha=0.45, zorder=0)
    ax2.axvline(3.5, color="#334155", ls="--", lw=1.3)

    for j, (mk, mlbl, mcol) in enumerate(comp_models):
        vals = []
        for d in all_d:
            if d in bin_doms:
                vals.append(p3[mk]["per_domain"][d]["final"] * 100)
            else:
                vals.append(p3[mk]["per_domain"][d]["native"] * 100)
        bars = ax2.bar(dx + (j - 2.5) * dw, vals, dw, color=mcol, label=mlbl)
        if j == 0:
            for idx_b, bar in enumerate(bars):
                v = bar.get_height()
                if v > 0.5:
                    x_shift = 0.09 if idx_b == 4 else 0.0
                    ax2.text(bar.get_x() + bar.get_width() / 2 + x_shift, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color="#4C1D95", fontweight="bold")

    ax2.text(1.5, 102.5, "【左4域：官方二元 Final 成功率（%）】", ha="center", fontsize=8.4, color="#4C1D95", fontweight="bold")
    ax2.text(5.5, 102.5, "【右4域：官方原生连续主分（IoU / frac_success，%）】", ha="center", fontsize=8.4, color="#065F46", fontweight="bold")
    ax2.set_xticks(dx)
    ax2.set_xticklabels([DOM_ZH[d] for d in all_d], fontsize=7.8)
    ax2.set_ylabel("分域官方指标（%，左二元 / 右连续分轨）")
    ax2.set_ylim(0, 110)
    ax2.grid(axis="y", alpha=0.5)
    ax2.set_title("(b) Protocol 3 八域分轨明细：二元任务与原生连续分严格分离", loc="left")
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", fontsize=7.5, bbox_to_anchor=(1.0, 0.93))
    save_fig(fig, "fig08_controller_p3_8dom_zh")


# ============================================================================
# FIGURE 9: Controller Ablations (E2/E3/E4/E6, Prior/GMM/Joint) & Online P3
# ============================================================================
def plot_fig09(data: Dict[str, Any]) -> None:
    p3 = data["controller_p3"]
    p3d = data["controller_p3_diag_2dom"]
    p2 = data["controller_p2"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.6, 6.1), gridspec_kw={"width_ratios": [1.18, 1.05, 0.95], "wspace": 0.24})

    # Panel (a): P3 FULL 8-Domain Completed Controller Ablations & Online Closed-Loop (on20000)
    a_items = [
        ("whatif_b1_canon", "B1基线\n(on=0)"),
        ("ctrl_full_gmm_cem", "GMM-CEM\n(K=3,8域)"),
        ("ctrl_full_prior_center", "prior_ctr\n(8域)"),
        ("ctrl_full_prior_gmm", "联合\n(冲突)"),
        ("online_b1_canon", "B1在线\n(20k/域)"),
        ("online_legacy_cf_5k", "旧CF在线\n(20k/域)"),
        ("online_prior_only", "Prior在线\n(20k/域)"),
    ]
    ax1_x = np.arange(len(a_items))
    w = 0.26
    a_fin = [p3[k]["summary"]["final"] * 100 for k, _ in a_items]
    a_any = [p3[k]["summary"]["any"] * 100 for k, _ in a_items]
    a_nat = [p3[k]["summary"]["native"] * 100 for k, _ in a_items]

    b1 = ax1.bar(ax1_x - w, a_fin, w, color="#6D28D9", label="Final 严格二元（%）")
    b2 = ax1.bar(ax1_x, a_any, w, color="#A855F7", label="Any 子步曾达标（%）")
    b3 = ax1.bar(ax1_x + w, a_nat, w, color="#0D9488", label="Native 原生主分（%）")
    for idx_i in range(len(a_items)):
        ax1.text(ax1_x[idx_i] - w, a_fin[idx_i] + 0.9, f"{a_fin[idx_i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if idx_i in (1, 4) else "normal", color="#4C1D95")
        ax1.text(ax1_x[idx_i] + w, a_nat[idx_i] + 0.9, f"{a_nat[idx_i]:.1f}", ha="center", va="bottom", fontsize=6.9, color="#0F766E")

    ax1.axvline(3.5, color="#475569", ls="--", lw=1.1)
    ax1.text(1.5, 68.5, "冻结换模 (on=0)", ha="center", fontsize=8.0, color="#4C1D95", fontweight="bold")
    ax1.text(5.0, 68.5, "在线更新 (on=20k)", ha="center", fontsize=8.0, color="#0F766E", fontweight="bold")
    ax1.annotate("全8域最优 +3.51 pp\nNative +4.28 pp!", xy=(1 - w, a_fin[1] + 2.5), xytext=(0.12, 60.5),
                 fontsize=7.5, color="#15803D", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.20", fc="#F0FDF4", ec="#15803D", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.1))

    ax1.set_xticks(ax1_x)
    ax1.set_xticklabels([lb for _, lb in a_items], fontsize=7.5)
    ax1.set_ylabel("8 域宏平均指标（%）")
    ax1.set_ylim(0, 73)
    ax1.grid(axis="y", alpha=0.5)
    ax1.set_title("(a) P3 全 8 域已完成项：GMM / Prior / 联合与在线闭环", loc="left")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.3, bbox_to_anchor=(1.0, 0.91))

    # Panel (b): P3 2-Domain Diagnostic ONLY (E2/E3/E4/E6 IN PROGRESS ON 8 DOMAINS!)
    d_items = [
        ("diag_full_ref", "基线 ref"),
        ("diag_prior_center", "prior_center"),
        ("diag_gmm_cem", "GMM-CEM"),
        ("diag_prior_gmm", "联合(冲突)"),
        ("diag_E2_noanc", "E2 去锚点"),
        ("diag_E3_kl0", "E3 KL=0"),
        ("diag_E4_kap005", "E4 κ=0.05"),
        ("diag_E6_notail", "E6 去保持尾"),
    ]
    dy = np.arange(len(d_items))
    dh = 0.36
    ax2.set_facecolor("#FFFBEB")
    for i, (k, lb) in enumerate(d_items):
        fin = p3d[k]["summary"]["final"] * 100
        any_s = p3d[k]["summary"]["any"] * 100
        c_f = "#15803D" if fin > 56.3 else ("#DC2626" if fin < 56.0 else "#475569")
        ax2.barh(dy[i] - dh / 2, fin, dh, color=c_f, alpha=0.9)
        ax2.barh(dy[i] + dh / 2, any_s, dh, color="#94A3B8", alpha=0.65)
        ax2.text(fin + 1.2, dy[i] - dh / 2, f"{fin:.1f}%", va="center", fontsize=7.4, color=c_f, fontweight="bold")
        ax2.text(any_s + 1.2, dy[i] + dh / 2, f"{any_s:.1f}%", va="center", fontsize=7.0, color="#475569")

    ax2.axvline(56.25, color="#334155", ls=":", lw=1.2)
    ax2.set_yticks(dy)
    ax2.set_yticklabels([lb for _, lb in d_items], fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 96)
    ax2.set_xlabel("2 域诊断成功率（%，仅 FetchPush+Slide）")
    ax2.grid(axis="x", alpha=0.5)
    ax2.set_title("(b) P3 2 域诊断（E2/E3/E4/E6 全8域进行中，不拼全量）", loc="left")
    ax2.legend(
        handles=[
            mpatches.Patch(facecolor="#15803D", label="Final 优于基线"),
            mpatches.Patch(facecolor="#DC2626", label="Final 低于基线"),
            mpatches.Patch(facecolor="#94A3B8", alpha=0.65, label="Any 子步曾达标"),
        ],
        loc="upper center", bbox_to_anchor=(0.48, -0.13), ncol=3, frameon=True, facecolor="white", fontsize=7.2
    )
    e6_cnt = len(data["controller_live_status"]["full_p3_E6_notail_completed_domains"])
    ax2.text(
        0.5, -0.25,
        f"警示：2 域 prior_center (75%) 扩至全 8 域回落至 35.6%；全 8 域 E6 正运行（已完 {e6_cnt}/8 域）",
        transform=ax2.transAxes, ha="center", va="top", fontsize=7.3, color="#92400E",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEF3C7", ec="#D97706", lw=0.8)
    )

    # Panel (c): P2 FULL 8-Domain Controller Ablations (COMPLETED)
    p2_items = [
        ("whatif_b1_canon", "B1 基线\n(Full)"),
        ("whatif_b1_gmm_cem", "GMM-CEM\n(s65i)"),
        ("whatif_b1_E2_noanc", "E2 去锚\n(s65f)"),
        ("whatif_b1_E4_kap0", "E4 κ=0\n(s65f)"),
        ("whatif_b1_E3_kl0", "E3 KL=0\n(s65i)"),
        ("whatif_b1_z0con", "接触置零\n(z0con)"),
    ]
    cx = np.arange(len(p2_items))
    cw = 0.25
    c_nt = [p2[k]["summary"]["oneshot_nt"] * 100 for k, _ in p2_items]
    c_t16 = [p2[k]["summary"]["t16_any3"] * 100 for k, _ in p2_items]
    c_t17 = [p2[k]["summary"]["t17"] * 100 for k, _ in p2_items]

    ax3.bar(cx - cw, c_nt, cw, color="#0D9488", label="1-Shot NT 去平凡")
    ax3.bar(cx, c_t16, cw, color="#7C3AED", label="T16 Any-3 重试")
    ax3.bar(cx + cw, c_t17, cw, color="#EA580C", label="T17 三步重规划")
    for i in range(len(p2_items)):
        ax3.text(cx[i] - cw, c_nt[i] + 0.9, f"{c_nt[i]:.1f}", ha="center", va="bottom", fontsize=6.8, color="#0F766E", fontweight="bold" if i in (1, 2, 4) else "normal")
        ax3.text(cx[i], c_t16[i] + 0.9, f"{c_t16[i]:.1f}", ha="center", va="bottom", fontsize=6.7, color="#5B21B6")
        ax3.text(cx[i] + cw, c_t17[i] + 0.9, f"{c_t17[i]:.1f}", ha="center", va="bottom", fontsize=6.8, color="#C2410C")

    ax3.set_xticks(cx)
    ax3.set_xticklabels([lb for _, lb in p2_items], fontsize=7.6)
    ax3.set_ylabel("P2 8 域宏平均完成率（%）")
    ax3.set_ylim(0, 84)
    ax3.grid(axis="y", alpha=0.5)
    ax3.set_title("(c) P2 全 8 域控制器机制消融（ev=48 已完成）", loc="left")
    ax3.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.4)

    save_fig(fig, "fig09_controller_ablations_and_online_zh")


def write_source_index(st: SourceTracker, snapshot_time: str) -> None:
    entries = sorted(st.entries.values(), key=lambda e: (e["category"], e["path"]))
    idx_json = {
        "snapshot_time": snapshot_time,
        "repo_root": str(REPO_ROOT),
        "total_sources": len(entries),
        "sources": entries,
    }
    (OUT_DIR / "SOURCE_INDEX.json").write_text(json.dumps(idx_json, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 最新结果中文总报告数据源与校验索引（`SOURCE_INDEX`）",
        "",
        f"- **快照时间**：`{snapshot_time}`",
        f"- **仓库路径**：`/NFS/T5/kailais/others/WM/whatif-pushing`",
        f"- **收录来源总数**：`{len(entries)}` 份（全部来自磁盘真实只读冻结 JSON、实时训练日志、核心源码与已交付报告，零篡改）",
        "",
        "| 类别 | 相对仓库路径 | 角色说明 | 大小 (Bytes) | 修改时间 | SHA-256（前 16 位） |",
        "| :--- | :--- | :--- | ---: | :---: | :--- |",
    ]
    for e in entries:
        lines.append(
            f"| `{e['category']}` | [{e['path']}](../../{e['path']}) | {e['role']} | {e['bytes']:,} | `{e['mtime'][:19]}` | `{e['sha256'][:16]}` |"
        )
    lines.append("")
    (OUT_DIR / "SOURCE_INDEX.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    font_name = setup_chinese_font()
    st = SourceTracker()
    data = collect_all_data(st)

    (OUT_DIR / "data_summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    write_source_index(st, data["snapshot_time"])

    plot_fig01(data)
    plot_fig02(data)
    plot_fig03(data)
    plot_fig04(data)
    plot_fig05(data)
    plot_fig06(data)
    plot_fig07(data)
    plot_fig08(data)
    plot_fig09(data)

    pngs = sorted(ASSETS_DIR.glob("*.png"))
    pdfs = sorted(ASSETS_DIR.glob("*.pdf"))
    print(f"[OK] font={font_name} snapshot={data['snapshot_time']}")
    print(f"[OK] wrote data_summary.json, SOURCE_INDEX.json/md ({len(st.entries)} sources)")
    print(f"[OK] generated {len(pngs)} PNG + {len(pdfs)} PDF figures in {ASSETS_DIR}")
    for p in pngs:
        print(f"  - {p.name} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
