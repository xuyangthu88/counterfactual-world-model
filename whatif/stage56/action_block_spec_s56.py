"""Stage 56 Primary-Source Action-Block & Goal-Protocol Specification Archive.

Records verbatim upstream code & paper evidence establishing why Stage 54/55 had an action-block
DoF simplification on frameskip=5 domains (PushT m=2 instead of m=10; OGBench Cube m=5 instead of
m=25) and documenting the exact goal-generation differences between pixel paper subgoal evals and
our unmodified official simulator tasks.
"""
import json

from whatif.effects.collect import ROOT

OUT_S56 = ROOT / 'results/stage56'


def build_action_block_spec_s56():
    return {
        'stage': 56,
        'audit_finding': (
            'CONFIRMED INTERFACE SIMPLIFICATION in Stage 54/55 on the 3 frameskip=5 domains '
            '(pusht, ogbench_single, ogbench_double): Stage 54/55 took a single native action '
            'a in R^{d_a} and repeated it identically across all 5 substeps, reducing PushT block '
            'DoF from m=10 to 2 (5x smaller) and OGBench-Cube block DoF from m=25 to 5 (5x smaller). '
            'The 5 frameskip=1 domains (fetch_push, fetch_slide, cw_pushing, cw_picking, cw_stacking2 '
            'with native CausalWorld skip_frame=50) already had full 1-step DoF (m = 1 * d_a) with no '
            'simplification.'
        ),
        'primary_sources': {
            'fork_jepa_paper': {
                'arxiv_id': '2611.28350',
                'table_1_action_blocks': {
                    'TwoRoom': {'d_a': 2, 'frameskip': 5, 'm': 10},
                    'PushT': {'d_a': 2, 'frameskip': 5, 'm': 10},
                    'OGBench_Cube': {'d_a': 5, 'frameskip': 5, 'm': 25},
                },
                'verbatim_quotes': {
                    'sec_3_2_fork_sampling': (
                        'We sample the difference delta = a - a_prime isotropically over the full '
                        'action block, giving each direction the same expected budget.'
                    ),
                    'app_b_1_action_grouping': (
                        'Actions are standardized per dimension and grouped into five-step blocks: '
                        'm=10 on TwoRoom/PushT and m=25 on Cube.'
                    ),
                    'app_b_3_planning': (
                        'CEM uses 300 candidates, 30 elites, variance coefficient 1, and 30 iterations '
                        'on PushT or 10 on TwoRoom/Cube. Plans span five five-step blocks; execute one '
                        'block before replanning, with goals 25 steps ahead.'
                    ),
                },
            },
            'lewm_official_repo': {
                'github': 'https://github.com/lucas-maes/le-wm',
                'pinned_commit_sha': '8edfeb336732b5f3ce7b8b210d0ba370a09e2cac',
                'verbatim_evidence': {
                    'train_py_line_61': 'cfg.model.action_encoder.input_dim = cfg.data.dataset.frameskip * dataset.get_dim("action")',
                    'config_pusht_yaml': 'plan_config: {horizon: 5, receding_horizon: 5, action_block: 5}; eval: {num_eval: 50, goal_offset_steps: 25, eval_budget: 50}',
                    'config_cube_yaml': 'plan_config: {horizon: 5, receding_horizon: 5, action_block: 5}; eval: {num_eval: 50, goal_offset_steps: 25, eval_budget: 50}',
                },
            },
            'stable_worldmodel_upstream': {
                'github': 'https://github.com/galilai-group/stable-worldmodel',
                'pinned_commit_sha': '21446f1ede6d5284e981bd7b47f432b994e6d812',
                'verbatim_evidence': {
                    'dataset_py_line_139': "steps['action'] = steps['action'].reshape(self.num_steps, -1)  # packs frameskip distinct actions per block",
                    'cem_py_line_65': 'def action_dim(self) -> int: return self._action_dim * self._config.action_block',
                    'policy_py_line_517': 'plan = plan.reshape(len(replan_idx), self.flatten_receding_horizon, -1)  # unpacks and pops 1 native action per env.step()',
                },
            },
        },
        'stage56_generic_multi_action_block_interface': {
            'max_block_steps': 5,
            'max_act_dim': 9,
            'block_flat_dim': 45,
            'per_domain_block_dims': {
                'fetch_push':     {'d_a': 4, 'frameskip': 1, 'm': 4},
                'fetch_slide':    {'d_a': 4, 'frameskip': 1, 'm': 4},
                'ogbench_single': {'d_a': 5, 'frameskip': 5, 'm': 25},
                'ogbench_double': {'d_a': 5, 'frameskip': 5, 'm': 25},
                'pusht':          {'d_a': 2, 'frameskip': 5, 'm': 10},
                'cw_pushing':     {'d_a': 9, 'frameskip': 1, 'm': 9},
                'cw_picking':     {'d_a': 9, 'frameskip': 1, 'm': 9},
                'cw_stacking2':   {'d_a': 9, 'frameskip': 1, 'm': 9},
            },
            'shared_across_all_models': (
                'Data collection, isotropic fork-pair sampling (k=1, k=2 on m=10 / m=25), history buffer '
                'act_hist_raw (2, 5, 9), H=5 rollout, CEM optimization tensor (P=300, H=5, m_d), and '
                'sequential env.step() execution share the EXACT same multi-action-block representation '
                'across WhatIf-v6 (Full / w/o Exo), LeWM-S56, Fork-JEPA-S56 (+forks / Alg. S2), and CF-JEPA-S56.'
            ),
            'whatif_substep_alignment': (
                'PureNeuralSCMWhatIfV6S56 uses n_substeps=5 (1-to-1 chronological alignment with 5-step '
                'action blocks a_0..a_4 on PushT/OGBench, and piecewise-constant a_0 across all 5 ODE '
                'substeps on frameskip=1 Fetch/CausalWorld via generic index (si * block_steps) // 5). '
                'Zero benchmark-specific tricks.'
            ),
        },
        'goal_generation_difference_vs_paper': {
            'paper_pixel_eval': (
                'LeWM (eval.py:100-145) & Fork-JEPA (App. B.3) sample a start state from an offline '
                'expert trajectory and set the goal to the expert frame EXACTLY 25 native steps ahead '
                '(matching CEM horizon 5 x 5 = 25 steps), with eval_budget = 50 native steps.'
            ),
            'our_official_benchmark_eval': (
                'Strictly preserves unmodified official simulator task goals, sparse/dense official rewards, '
                'observations, and time limits (NO easier 25-step subgoal benchmark fabricated!): '
                'OGBench uses official task_id=1..5 (200/400 native steps, sparse {0,1} <= 4cm); '
                'PushT uses official PushTEnv.reset() full random T-block poses (250 native steps); '
                'Fetch uses official FetchPushDense-v4/FetchSlideDense-v4 (50 steps); '
                'CausalWorld uses official CausalWorld(skip_frame=50) + sample_new_goal() (50/50/100 steps).'
            ),
        },
    }


def save_action_block_spec_s56():
    OUT_S56.mkdir(parents=True, exist_ok=True)
    spec = build_action_block_spec_s56()
    out_p = OUT_S56 / 'action_block_spec_s56.json'
    out_p.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return out_p


if __name__ == '__main__':
    save_action_block_spec_s56()
