"""Stage 65n Version-Isolated Experimental Suite (`whatif/stage65n_hist6_pwsb_ctrl/`).

Strictly version-isolated from Stage 65m (`whatif/stage65m_seven/`, `results/stage65m_seven/`) and all older stages:
  - **Item 1 (Two clean ablations on top of 6-step real causal history `t4_hist6_actor_abd_20k` base, wide-physics 5x 327,680 roots, 20k steps, seed=6501)**:
      * `s65n_e1a_hist6_kin2passive_20k`: Remove forced graph isolation between `M_kin` and `M_contact`, allowing
        directed kinematic edges `(PROPRIO, EE) -> OBJ` (`allow_kin_to_passive=True`, zero extra parameters).
      * `s65n_e1b_hist6_zkin8_20k`: Reduce kinematic latent dimension `z_kin_dim` from 24D to 8D (keeping `z_con_dim=24D`).
  - **Item 2 (Two wide-physics 5x 327,680-root PWSB + 6-step real history experiments, 20k steps, seed=6501)**:
      * `s65n_e2a_hist6_pwsb_base_20k`: 6-step real causal history + PWSB (`d_p=8`, deduplicated causal episode prefixes,
        unfrozen dynamic graph) on `b1_s65h_combo` base (WITHOUT actor-aware contact history graph & ordered 5-substep action enc).
      * `s65n_e2b_actor_substep_hist6_pwsb_20k`: Full 3-way combination: actor-aware contact history graph + ordered
        5-substep action encoder + 6-step real causal history + PWSB (`d_p=8`).
  - **Item 3 (Controller using latest 6-step real causal history checkpoint `wm_s65m_t4_hist6_actor_abd_20k_s6501.pt`)**:
      * Established paper global protocols P1 (`ep=50`), P2 (`ev=48`), and P3 (`n_eval=32`, 20k native steps/domain,
        GMM-CEM v2 K=3 WITHOUT E4 (`kappa_gate=0.0`), 6B dual-buffer de-dilution 85/15, default `L` capped `H+L<=5`),
        with genuine 6-step rolling live history buffer & CUDA Graph rollout acceleration!
  - **Item 4 (Two P3 scaling experiments on top of Item 3)**:
      * `4a`: P3 planner search budget aligned to P1 (`num_samples=300, num_elites=30, n_iters=6 / pusht=8`, keeping 20k
        native steps/domain, 4k updates/domain, GMM-CEM v2 no-E4, 6B dual-buffer 85/15, default `L` capped `H+L<=5`).
      * `4b`: P3 native environment steps raised to `50,000` per domain (`10,000` updates/domain, keeping standard P3
        planner budget `128/16/4`, GMM-CEM v2 no-E4, 6B dual-buffer 85/15, default `L` capped `H+L<=5`).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_S65M = ROOT / 'data/stage65m'
RES_S65M = ROOT / 'results/stage65m_seven'
T4_HIST6_CKPT_S65M = RES_S65M / 'checkpoints' / 'wm_s65m_t4_hist6_actor_abd_20k_s6501.pt'

RES_S65N = ROOT / 'results/stage65n_hist6_pwsb_ctrl'
CKPT_DIR_S65N = RES_S65N / 'checkpoints'
LOG_DIR_S65N = RES_S65N / 'logs'
CODEX_DIR_S65N = RES_S65N / 'codex_reviews'
CTRL_SHARD_DIR_S65N = RES_S65N / 'ctrl_shards'
REP_S65N = ROOT / 'reports/stage65n_hist6_pwsb_ctrl'

RUNROOT = Path('/home/kailais/whatif_review_20261124')
MANIFEST_PATH_S65N = RUNROOT / 'agy_hist6_pwsb_ctrl_20261229_launch_manifest.json'
PROGRESS_MD_PATH_S65N = RUNROOT / 'agy_hist6_pwsb_ctrl_20261229_progress.md'
FINAL_ANSWER_PATH_S65N = RUNROOT / 'agy_hist6_pwsb_ctrl_20261229_answer.md'

HIST_STEPS_6_S65N = 6
HIST_FRAMES_6_S65N = 7
