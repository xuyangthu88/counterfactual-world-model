"""Stage 65o Isolated Suite (`whatif/stage65o_t4_ablate_sd_ctrl/`):

Strictly version-isolated from Stage 65m (`whatif/stage65m_seven/`), Stage 65n (`whatif/stage65n_hist6_pwsb_ctrl/`),
and all earlier stages. Zero edits to existing datasets, checkpoints, or historical reports.

Covers ALL 5 User Experimental Themes (seed=6501, T4_hist6 architecture / Stage 65m wide physics / 20k budget):
  1. Theme 1: P1/P2/P3 parameter alignment (`kappa_gate=0.0, reg_lambda=0.02`) on `t4_hist6`
     (P1 already verified identical to P3 -> reused without fabricated contrast; P2 old vs aligned + T16 att1/2/3).
  2. Theme 2: P2 removing symmetric anchor arbitration & rolling execution on `t4_hist6`
     (explicitly separated arms: no-anchor + rolling, anchor + open-loop H=3 committed T17, joint removal).
  3. Theme 3: `T4_hist6` 4-switch independent single-factor ablation (all-on minus one) + unified-trainer T4 anchor
     on Stage 65m wide-5x (327,680 roots, real 6-step history + `hist_valid`, unified microbatch/hist-drop/selection).
  4. Theme 4: Single-domain 196,608-root (60% of 327,680 = 3x 65,536) official-expert wide-physics datasets
     (PushT official Diffusion Policy demos + CW pushing/picking/stacking2 official GraspingPolicy & PPO2)
     + `T4_hist6` single-domain WMs (from-scratch T4 arch, 20k steps) + P1/P2/P3 control (CW P3 TRUE 9D!).
  5. Theme 5: Controller comparison on fixed `T4_hist6` WM across FetchSlide, PushT, CW3 (ALL CW P3 TRUE 9D, 20k steps):
     - Group 1 (`G1_pure_cem_td`): Minimal-component standard unimodal CEM-MPC + official reward sum + multi-head (M=5)
       TD terminal value V (ZERO custom Phi / analytical stop-point / shaping / Any-max / AWR prior / anchors).
     - Group 2 (`G2_phi_termhold`): Retains existing Phi + GMM-CEM v2, fixes Any-max in BOTH value training target
       and trajectory scoring to unified terminal/end-window hold across all domains.
     - Single-factor variants on each group: baseline, L=0 only, ZOH reg only, lambda=0 only.
"""
from pathlib import Path

from whatif.effects.collect import ROOT

HIST_STEPS_6_S65O = 6
HIST_FRAMES_6_S65O = 7

RES_S65O = ROOT / 'results/stage65o_t4_ablate_sd_ctrl'
CKPT_DIR_S65O = RES_S65O / 'checkpoints'
LOG_DIR_S65O = RES_S65O / 'logs'
CODEX_DIR_S65O = RES_S65O / 'codex_reviews'
CTRL_SHARD_DIR_S65O = RES_S65O / 'ctrl_shards'
DATA_S65O = ROOT / 'data/stage65o_sd196k'
REPORT_DIR_S65O = ROOT / 'reports/stage65o_t4_ablate_sd_ctrl'

RUNROOT_S65O = Path('/home/kailais/whatif_review_20261124')
MANIFEST_PATH_S65O = RUNROOT_S65O / 'agy_t4_ablate_singledomain_ctrl_20261231_launch_manifest.json'
PROGRESS_MD_PATH_S65O = RUNROOT_S65O / 'agy_t4_ablate_singledomain_ctrl_20261231_progress.md'
ANSWER_MD_PATH_S65O = RUNROOT_S65O / 'agy_t4_ablate_singledomain_ctrl_20261231_answer.md'

T4_HIST6_CKPT_S65M = ROOT / 'results/stage65m_seven/checkpoints/wm_s65m_t4_hist6_actor_abd_20k_s6501.pt'
S65N_P1_JSON = ROOT / 'results/stage65n_hist6_pwsb_ctrl/ctrl_p1_hist6_gmmv2_ep50_d8_s6501.json'
S65N_P2_JSON = ROOT / 'results/stage65n_hist6_pwsb_ctrl/ctrl_p2_hist6_gmmv2_ev48_d8_s6501.json'
S65N_P3_20K_JSON = ROOT / 'results/stage65n_hist6_pwsb_ctrl/ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s6501.json'
S65N_P2_CALIB_JSON = ROOT / 'results/stage65n_hist6_pwsb_ctrl/calib/p2_val_calib_hist6_a91ce306806e_s6501.json'

SINGLE_DOMAINS_S65O = ('pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2')
CTRL_TARGET_DOMAINS_S65O = ('fetch_slide', 'pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2')
CW_DOMAINS_S65O = ('cw_pushing', 'cw_picking', 'cw_stacking2')

SHARDS_SD196K_PER_DOM_S65O = 24       # 24 * 8,192 = 196,608 roots (60% of 327,680 = 3x 65,536!)
ROOTS_PER_SHARD_S65O = 8_192
TOTAL_SD196K_ROOTS_PER_DOM = SHARDS_SD196K_PER_DOM_S65O * ROOTS_PER_SHARD_S65O  # 196,608
