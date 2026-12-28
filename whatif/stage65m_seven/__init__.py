"""Stage 65m Seven-Task Experimental Suite (`whatif/stage65m_seven/`).

Isolated workspace for all 7 authorized tasks (seed=6501, 20k primary budget):
  - Task 1: Deconfounded physical abduction evaluation (same-root kinematics-matched physics twin
            + kinematics-matched same-phys vs diff-phys donor decomposition; fixes `eval_abduct_5x_s65l.py`).
  - Task 2: Versioned half-CoPhy wide-physics 5x dataset (`data/stage65m/`, 327,680 roots = 40,960/domain x 8)
            with real 6-step history (6 transitions + valid mask) & official CausalWorld experts (`PPO2` + `GraspingPolicy`)
            covering grasping, lifting, and task completion on `cw_picking` & `cw_stacking2`, PLUS 4 single-domain
            65,536-root datasets (`cw_pushing`, `cw_picking`, `cw_stacking2`, `fetch_slide`).
  - Task 3: Actor-aware contact-graph history abduction (`use_graph_hist_abd=True` with actor velocities/accelerations
            & state-only edge features, strictly action-free on passive nodes) + temporally-ordered 5-substep action
            encoder (no mean/norm collapse) + `L_abduct` on `b1_s65h_combo` base over wide-physics 5x data.
  - Task 4: 6-step real history extension of Task 3 + CUDA Graph acceleration (verified parity & throughput).
  - Task 5: 4 single-domain models & controllers (`cw_pushing`, `cw_picking`, `cw_stacking2`, `fetch_slide`),
            each aligned to 1x total = 65,536 offline roots (with grasping data for CW), evaluating prediction & control.
  - Task 6: Symmetric Brake/ZOH anchor KL fix across real called control branches (`clean_ac_mpc.py` & `ac_mpc_core_s65f.py`),
            dual-buffer online/offline sampling fix (eliminating 1,024x3=3,072 offline short-segment dilution),
            P3 `Any`-targeted optimization with `L=0` comparison (reporting full `Any/Final/Native/Return`),
            and `cw_pushing` online WM + Policy joint update vs frozen-WM matched-budget control.
  - Task 7: Precision-Weighted Shared-Episode Bayesian Belief (PWSB, `d_p=8` replacing 24D `z_con`) on top of Task 3's
            exact base with deduplicated causal episode prefixes, cold-start handling, and strictly unfrozen dynamic graph.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_S65M = ROOT / 'data/stage65m'
RES_S65M = ROOT / 'results/stage65m_seven'
CKPT_DIR_S65M = RES_S65M / 'checkpoints'
LOG_DIR_S65M = RES_S65M / 'logs'
CODEX_DIR_S65M = RES_S65M / 'codex_reviews'
REP_S65M = ROOT / 'reports/stage65m_seven'

RUNROOT = Path('/home/kailais/whatif_review_20261124')
MANIFEST_PATH_S65M = RUNROOT / 'agy_seven_exp_20261229_launch_manifest.json'
PROGRESS_MD_PATH_S65M = RUNROOT / 'agy_seven_exp_20261229_progress.md'
FINAL_ANSWER_PATH_S65M = RUNROOT / 'agy_seven_exp_20261229_answer.md'

HIST_STEPS_6_S65M = 6      # 6 real history transitions = 7 frames
HIST_FRAMES_6_S65M = 7
SINGLE_DOMAINS_4_S65M = ('cw_pushing', 'cw_picking', 'cw_stacking2', 'fetch_slide')
