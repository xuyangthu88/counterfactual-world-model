"""Stage 55 Primary-Source Specification Archive for Fork-JEPA (arXiv:2611.28350) & LeWM (arXiv:2603.19312).

Records verbatim equations, gradient-flow rules, loss weights, architecture specs, CEM planning
budgets, upstream commit SHAs, and the explicit state-space interface boundary so every baseline
claim in Stage 55 is independently auditable against primary sources.
"""
import json
from pathlib import Path

from whatif.effects.collect import ROOT

OUT_S55 = ROOT / 'results/stage55'


def build_paper_spec_s55():
    return {
        'stage': 55,
        'primary_sources': {
            'fork_jepa': {
                'title': 'Two Actions from One State: Fork Futures Teach JEPA World Models to Compare',
                'arxiv_id': '2611.28350',
                'arxiv_html': 'https://arxiv.org/html/2611.28350',
                'project_page': 'https://fork-jepa.github.io/',
                'official_code_status': 'Code · Coming soon (verified on https://fork-jepa.github.io/ on 2026-12-11; no public official repository released yet; paper provides verbatim Algorithm S1 & S2 pseudocode in Appendix B.4 and builds directly on LeWM architecture/planner).',
                'architecture_and_planner_quote': 'Appendix B.3: "The architecture and the planner are those of LeWM, and only E and F run at test time."',
                'latent_dim': 192,
                'history_size': 3,
                'equations': {
                    'eq1_L_base': 'L_base = E_{D_beta} ||h_hat_{t+1} - h_{t+1}||^2 + lam_sig * L_SIGReg(h)',
                    'eq3_L_fork': 'L_fork = E_pair ||Delta h_hat - sg(Delta h)||^2, where Delta h = h^a - h^{a_prime}',
                    'eq4_L_look': 'L_look = E_{D_beta} ||R_psi(h_{t+1}, a_t) - h_t||^2',
                    'eq5_total': 'L = L_base + lam_fork * L_fork + lam_look * L_look',
                },
                'verbatim_gradient_flow_rule': (
                    'Appendix B.1: "Only the fork target Delta h is detached; behavior targets and both '
                    'reverse-head inputs and targets retain gradients. Lookback recovers each predecessor '
                    'from its successor and action. Fork supervision uses one-step pairs."'
                ),
                'verbatim_backward_pairing_exclusion': (
                    'Appendix A.6: "We also examined a paired version of lookback, in which both branches '
                    'recover the shared predecessor h_t ... We therefore do not use this term; its weight '
                    'is zero in every reported result."'
                ),
                'verbatim_algorithm_s2': [
                    'o, a = D.sample(B)  # o: frames o_{t-2:t+1} (B x 4), a: blocks a_{t-2:t} (B x 3)',
                    'h = E(o)            # B x 4 x 192',
                    'L_pred = mse(F(h[:, :3], a), h[:, 1:])  # targets keep their gradient',
                    'L_sig = SIGReg(h)',
                    'L_look = mse(R(h[:, 1:], a), h[:, :3]) + mse(R(h[:, 2:], a[:, 1:]), h[:, 1:3])',
                    'o_ctx, a_ctx, a, a_alt, o_next, o_alt = forks.sample(B_f)',
                    'h_ctx = E(o_ctx)  # root clip o_{t-2:t}, gradient kept',
                    'dh_pred = F(h_ctx, cat(a_ctx, a))[:, -1] - F(h_ctx, cat(a_ctx, a_alt))[:, -1]',
                    'dh = (E(o_next) - E(o_alt)).detach()  # measured difference, stop-gradient',
                    'L_fork = mse(dh_pred, dh)',
                    'loss = L_pred + lam_sig * L_sig + lam_fork * L_fork + lam_look * L_look',
                ],
                'table_s2_weights': {
                    'lam_sig': 0.09,
                    'lam_look_all_tasks': 1.0,
                    'lam_fork_TwoRoom': 1.0,
                    'lam_fork_PushT': 0.01,
                    'lam_fork_Cube': 0.01,
                    'lam_fork_Regime': 0.1,
                    'weight_decay': 1e-3,
                    'precision': 'bf16',
                    'grad_clip_TwoRoom_Regime': 1.0,
                    'grad_clip_PushT_Cube': 0.5,
                },
                'appendix_b3_planning': {
                    'solver': 'CEM',
                    'num_samples': 300,
                    'num_elites': 30,
                    'var_scale': 1.0,
                    'num_iters_PushT': 30,
                    'num_iters_TwoRoom_Cube_other': 10,
                    'horizon_blocks': 5,
                    'action_block_steps': 5,
                    'replan_every_blocks': 1,
                    'goal_horizon_steps': 25,
                },
                'appendix_c1_probes': (
                    'Post-hoc RidgeCV readouts fitted on frozen trained latents (M-ID on predicted latents '
                    'h_hat_k; M-ID-Delta fitted on measured Delta h_k and frozen when applied to predicted Delta h_hat_k).'
                ),
            },
            'lewm': {
                'title': 'LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels',
                'arxiv_id': '2603.19312',
                'arxiv_html': 'https://arxiv.org/html/2603.19312',
                'official_github': 'https://github.com/lucas-maes/le-wm',
                'pinned_commit_sha': '8edfeb336732b5f3ce7b8b210d0ba370a09e2cac',
                'pinned_commit_date': '2026-05-22T21:30:27Z',
                'local_reimplemented_modules_matching_pinned_commit': {
                    'SIGReg': 'Re-implemented locally in whatif/stage55/fork_jepa_s55.py matching module.py:11-36 (knots=17, num_proj=1024, step-wise (T, B, D), symmetric 2*dt weights, * B; numerically verified abs_diff=0.0 in verify_stage55.json)',
                    'ARPredictor': 'Re-implemented locally matching module.py:194-226 (embed_dim=192, depth=6, heads=16, dim_head=64, mlp_dim=2048, dropout=0.1, AdaLN-Zero ConditionalBlock)',
                    'projector_and_pred_proj': 'Re-implemented locally matching module.py:173-191 + config/train/model/lewm.yaml (Linear(192,2048) -> BatchNorm1d -> GELU -> Linear(2048,192))',
                    'action_Embedder': 'Re-implemented locally matching module.py:148-170 (Conv1d(1) -> Linear -> SiLU -> Linear)',
                    'sigreg_weight': 'config/train/lewm.yaml -> 0.09',
                    'cem_solver': 'config/eval/solver/cem.yaml -> num_samples=300, topk=30, var_scale=1.0, n_steps=30 (PushT) / 10 (other envs, App. D)',
                },
                'verbatim_no_stopgrad_quote': (
                    'Section 3.1: "We do not employ stop-gradient, exponential moving averages, or additional '
                    'stabilization heuristics. Gradients are propagated through all components of the loss, '
                    'and all parameters are optimized jointly in an end-to-end manner."'
                ),
            },
        },
        'stage55_state_space_interface_boundary': {
            'honest_label': 'Paper-verified local state-space reproduction of Fork-JEPA (arXiv:2611.28350 Alg. S2) and LeWM (re-implemented locally in whatif/stage55/fork_jepa_s55.py against pinned lucas-maes/le-wm@8edfeb33 module definitions, not imported from an upstream package) — NOT the official pixel/ViT-Tiny repository.',
            'exact_matches': [
                'Monolithic single scene latent token h_t in R^{192} (ZERO object slots, ZERO graph edges).',
                'Exact official LeWM SIGReg(knots=17, num_proj=1024) applied step-wise on (T, B, D) with lam_sig=0.09.',
                'Exact official LeWM ARPredictor (depth=6, heads=16, dim_head=64, mlp_dim=2048, AdaLN-Zero causal Transformer) + BatchNorm1d projector & pred_proj.',
                'Exact Fork-JEPA Algorithm S2 behavior teacher-forcing L_pred on logged k=1 trajectory (targets retain gradients).',
                'Exact Fork-JEPA Algorithm S2 behavior-only predecessor lookback L_look on logged k=1 (BOTH inputs & targets retain gradients; ZERO fork-branch lookback per App. A.6; lam_look=1.0).',
                'Exact Fork-JEPA Algorithm S2 one-step fork-pair L_fork on single pair (k=1, k=2) with ONLY dh=(E(o_next)-E(o_alt)).detach() detached (h_ctx retains gradients; lam_fork=0.01 matching Table S2 PushT & Cube manipulation tasks).',
                'Strict TWO-PHASE training separation: ZERO decoder/probe loss during Phase 1 JEPA backbone training (0.0 probe gradient, 0.0 grad-clip interference).',
                'Paper-aligned CEM budget: H=5, P=300 candidates, E=30 elites, init_std=1.0, I=30 iters on PushT and I=10 iters on the other 7 official domains, execute 1 step before replanning.',
            ],
            'explicit_adaptations_due_to_no_vision_and_official_reward_requirements': [
                'Vision backbone excluded per user instruction: ViT-Tiny pixel encoder replaced by monolithic MLP state encoder mapping train-standardized official_obs (84D padded + obs_mask + domain_emb) -> 192D before official LeWM BN projector.',
                'Multi-domain training on our shared 8-benchmark manipulation dataset (1,536 train roots/domain, 1,000 optimizer steps, bs=12/domain, AdamW wd=1e-3, bf16) using Table S2 manipulation weights (lam_sig=0.09, lam_look=1.0, lam_fork=0.01) instead of 10-epoch single-task 2M-frame pixel training.',
                'Post-hoc frozen-latent state readout adapter D_phi trained strictly in Phase 2 AFTER freezing (E, F, R) (max_backbone_param_diff == 0.0) solely to map latent rollouts into physical state vectors for state-space R^2 evaluation and official simulator reward scoring during CEM.',
                'Action chunking boundary: PushT & OGBench-Cube use frameskip=5 (1 repeated action per 5-step block) and Fetch / CausalWorld(skip_frame=50) use frameskip=1 to match the shared Stage 54 dataset and official step interfaces (whereas pixel LeWM/Fork-JEPA concatenate 5 distinct actions per block on PushT/Cube).',
            ],
        },
        'stage54_bugs_fixed_in_stage55': [
            'Fixed reversed stop-gradient in Fork-JEPA: Stage 54 forgot .detach() on dh in L_fork AND wrongly detached target in L_look; Stage 55 strictly detaches ONLY dh and retains gradients on behavior L_pred targets and L_look inputs/targets (Alg. S2 & App. B.1).',
            'Fixed fork-branch lookback bug: Stage 54 applied L_look to both k=1 and k=2, violating App. A.6 (backward pairing weight = 0); Stage 55 applies L_look strictly to logged behavior trajectory k=1.',
            'Fixed fork horizon & weight: Stage 54 computed L_fork over H=5 with lam_fork=1.0; Stage 55 uses exact Alg. S2 1-step fork pair with Table S2 manipulation weight lam_fork=0.01.',
            'Fixed SIGReg mismatch: Stage 54 flattened (T*B, D) with 64 projections and omitted symmetric 2*dt; Stage 55 uses exact lucas-maes/le-wm@8edfeb33 SIGReg(knots=17, num_proj=1024) on (T, B, D).',
            'Removed 0.5 * L_probe from JEPA training objective: strictly separated into Phase 2 post-hoc frozen readout (0.0 backbone param change, 0.0 grad-clip distortion).',
            'Removed OGBench negative-L2 planner proxy: Stage 55 CEM uses official_simulator_reward_torch across ALL 8 domains including exact official sparse {0, 1} reward on ogbench_single & ogbench_double.',
            'Fixed cw_pushing quaternion double-cover reward discrepancy: raw-quaternion dot product from obs[35:39]/obs[52:56] reduced pointwise MaxAbsErr over 5,120 val transitions from 81.2735 to 0.0050 (MAE 1.1441 -> 0.000011).',
            'Fixed OGBench frameskip early-termination semantics (break on term=True) so terminated goal-reaching steps yield exact official reward 1.0 instead of stepping a terminated env 4 extra times.',
            'Upgraded unified CEM budget from Stage 54 local P=128, E=16, I=6 to paper-aligned P=300, E=30, init_std=1.0, I=30 (PushT) / I=10 (7 other domains), and fixed CLI default --steps 1000.',
        ],
    }


def save_paper_spec_s55():
    OUT_S55.mkdir(parents=True, exist_ok=True)
    spec = build_paper_spec_s55()
    out_p = OUT_S55 / 'fork_jepa_paper_spec_s55.json'
    out_p.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return out_p


if __name__ == '__main__':
    save_paper_spec_s55()
