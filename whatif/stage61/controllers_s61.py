"""Stage 61 Locked-Protocol Track A (`Colored-MPPI`), Track B (`Causal-TDMPC`) & Latency Runner for `WhatIf-v8.5`.

Reuses the EXACT locked Stage 60 control protocols, goal manifests (`eval_expert_subgoals_s60.pt`, `eval_goals_s59.pt`),
action stats, and official 32-seed test set (`9600000..9600031`) WITHOUT touching any Stage 48-60 file!
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.collect_official_s59 import DATA_S59
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, OfficialEnvS59
from whatif.stage60.causal_mppi_diff_s60 import (
    CausalMPPIDiffPlannerS60,
    Stage60TrajectoryAdapter,
    evaluate_subgoal_control_s60,
)
from whatif.stage60.causal_tdmpc_s60 import (
    CausalTDMPCControllerS60,
    HERReplayBufferS60,
    OFFICIAL_TEST_SEEDS_S60,
    OFFICIAL_TRAIN_SEED_BASE,
    _domain_obj_ee_slots,
    build_goal_state_features_torch,
    load_offline_her_episodes_s60,
)
from whatif.stage60.collect_expert_subgoals_s60 import DATA_S60
from whatif.stage61.fast_whatif_v85_s61 import FastSparseWhatIfV85
from whatif.stage61.train_and_eval_s61 import RES_S61, load_model_s61
from whatif.stage61.whatif_v85_s61 import PureNeuralSCMWhatIfV85


class Stage61TrajectoryAdapter(Stage60TrajectoryAdapter):
    """Extends `Stage60TrajectoryAdapter` cleanly for `PureNeuralSCMWhatIfV85` (`FastSparseWhatIfV85` + tuple memory)."""

    def __init__(self, model_kind, model=None, device='cuda', use_fast_sparse=True, use_compile=True, **kwargs):
        is_v85 = isinstance(model, PureNeuralSCMWhatIfV85)
        if is_v85:
            super().__init__(model_kind, model=None, device=device, use_fast_sparse=False, use_compile=False, **kwargs)
            model = model.eval()
            self.raw_model = model
            if use_fast_sparse:
                self.model = FastSparseWhatIfV85(model, use_compile=use_compile, compile_mode='reduce-overhead').to(self.device)
                self.diff_model = FastSparseWhatIfV85(model, use_compile=False).to(self.device)
                self.diff_model.freeze_weights_for_diff()
            else:
                self.model = model
                self.diff_model = model
            self.use_mem = bool(getattr(model, 'use_recurrent_mem', False))
        else:
            super().__init__(model_kind, model=model, device=device, use_fast_sparse=use_fast_sparse, use_compile=use_compile, **kwargs)
        self._is_v85 = is_v85

    @torch.no_grad()
    def prepare_step_batch(self, obs_list, env_ids, update_memory=True):
        if not self._is_v85:
            return super().prepare_step_batch(obs_list, env_ids, update_memory=update_memory)
        self._step_cache_batch = None
        self._cfj_delta_h_batch = None
        db = self._to_batch_tensors(obs_list)
        has_prev = db['hist_valid'][:, 1]
        attr, valid = extract_attr_s57(db)
        prev = None
        if self.use_mem and all(eid in self._mem_map for eid in env_ids):
            mk = torch.cat([self._mem_map[eid][0] for eid in env_ids], dim=0)
            mc = torch.cat([self._mem_map[eid][1] for eid in env_ids], dim=0)
            prev = (mk, mc)
        c = self.model.abduct_cached(
            db['ent_hist'], db['pro_hist'], db['act_hist_node'],
            attr, valid, db['domain_id'], prev_mem=prev, hist_valid=db['hist_valid'],
        )
        self._step_cache_batch = c
        if update_memory and self.use_mem:
            mk_n, mc_n = c['mem'][0].detach(), c['mem'][1].detach()
            for i, eid in enumerate(env_ids):
                if float(has_prev[i].item()) > 0.5:
                    self._mem_map[eid] = (mk_n[i:i + 1], mc_n[i:i + 1])


class CausalTDMPCControllerS61(CausalTDMPCControllerS60):
    """Extends `CausalTDMPCControllerS60` cleanly to wrap `PureNeuralSCMWhatIfV85` with `FastSparseWhatIfV85`."""

    def __init__(self, domain, arm_name, wm_model=None, wm_readout=None, device='cuda', **kwargs):
        is_v85 = isinstance(wm_model, PureNeuralSCMWhatIfV85)
        if is_v85:
            super().__init__(domain, arm_name, wm_model=None, wm_readout=None, device=device, use_world_model=False, **kwargs)
            self.use_world_model = True
            self.is_whatif = True
            self.is_jepa = False
            self.raw_wm = wm_model.eval()
            self.wm = FastSparseWhatIfV85(wm_model, use_compile=True, compile_mode='reduce-overhead').to(self.device)
            self.wm_readout = None
        else:
            super().__init__(domain, arm_name, wm_model=wm_model, wm_readout=wm_readout, device=device, **kwargs)


def run_track_a_s61(model_kind, manifest='expert_s60', domains=None, out_path=None, batch_envs=8, device='cuda'):
    RES_S61.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    if manifest == 'expert_s60':
        goals = torch.load(DATA_S60 / 'eval_expert_subgoals_s60.pt', map_location='cpu', weights_only=False)
    elif manifest == 'random_s59':
        goals = torch.load(DATA_S59 / 'eval_goals_s59.pt', map_location='cpu', weights_only=False)
    else:
        raise ValueError(manifest)
    act_stats = torch.load(DATA_S59 / 'act_norm_stats_s59.pt', map_location='cpu', weights_only=False)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    m, _, _ = load_model_s61(model_kind, dev, load_readout=False)
    adapter = Stage61TrajectoryAdapter(
        model_kind, m, device=dev, use_fast_sparse=True, use_compile=True,
        w_rot=0.60, w_vel=0.45, w_app=0.06, w_ee=0.12,
    )

    per_domain = {}
    for dom in dom_list:
        t0 = time.monotonic()
        res = evaluate_subgoal_control_s60(
            dom, adapter, goals[dom], act_stats[dom]['mean'], act_stats[dom]['std'],
            eval_blocks=10, horizon=5, num_samples=300, num_elites=30, num_iters=None,
            diff_steps=0, batch_envs=batch_envs, device=dev,
        )
        per_domain[dom] = res
        print(
            f'  [S61 TRACK-A {manifest:10s} {model_kind:22s} | {dom:15s}] '
            f'earlyStop={res["subgoal_early_stop_success_rate"]*100:5.1f}% finHold={res["final_success_rate"]*100:5.1f}% '
            f'blkAny={res["block_any_success_rate"]*100:5.1f}% '
            f'red={res["mean_dist_reduction_pct"]:+5.1f}% | ms={res["plan_ms_per_block"]:5.1f} dt={time.monotonic()-t0:.1f}s',
            flush=True,
        )

    def _avg(k):
        return float(np.mean([per_domain[d][k] for d in dom_list]))

    out = dict(
        summary=dict(
            model=model_kind, manifest=manifest, n_domains=len(dom_list),
            mean_subgoal_early_stop_success_rate=_avg('subgoal_early_stop_success_rate'),
            mean_final_success_rate=_avg('final_success_rate'),
            mean_block_any_success_rate=_avg('block_any_success_rate'),
            mean_dist_reduction_pct=_avg('mean_dist_reduction_pct'),
            mean_best_dist_reduction_pct=_avg('mean_best_dist_reduction_pct'),
            mean_plan_ms_per_block=_avg('plan_ms_per_block'),
        ),
        per_domain=per_domain,
    )
    out_p = Path(out_path) if out_path else (RES_S61 / f'track_a_s61_{manifest}_{model_kind}.json')
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'[SAVED] {out_p} | earlyStop={out["summary"]["mean_subgoal_early_stop_success_rate"]*100:.2f}% finHold={out["summary"]["mean_final_success_rate"]*100:.2f}%', flush=True)


def run_track_b_domain_s61(domain, arm_name, wm_model, online_episodes=128, offline_steps=600, device='cuda'):
    eval_seeds = list(OFFICIAL_TEST_SEEDS_S60)
    rng = np.random.default_rng(60000 + OFFICIAL_DOMAINS_S54.index(domain) * 100)
    ctrl = CausalTDMPCControllerS61(domain, arm_name, wm_model=wm_model, device=device)
    offline_buf = HERReplayBufferS60(domain, max_episodes=4000)
    online_buf = HERReplayBufferS60(domain, max_episodes=1000)

    for ep in load_offline_her_episodes_s60(domain, DATA_S59):
        offline_buf.add_episode(ep)
    t0 = time.monotonic()
    ctrl.offline_her_warmstart(offline_buf, steps=offline_steps, bs=128, rng=rng)

    env = OfficialEnvS59(domain, frameskip=BLOCK_STEPS_S59)
    oi, _ = _domain_obj_ee_slots(domain)
    train_succs = []
    try:
        for ei in range(int(online_episodes)):
            o = env.reset(seed=OFFICIAL_TRAIN_SEED_BASE + ei)
            ctrl._init_static_meta(o)
            ep_x, ep_p, ep_xn, ep_pn, ep_a, ep_r, ep_d, ep_ach = [], [], [], [], [], [], [], []
            ep_eh, ep_ph, ep_ahn, ep_ahr, ep_oh, ep_hv = [], [], [], [], [], []
            succ_any = 0.0
            for bi in range(env.max_steps):
                if ctrl.use_world_model and (bi % 2 == 0):
                    a_blk = ctrl.act_prior_guided_mppi(o, explore=True, rng_seed=ei * 1000 + bi)
                else:
                    x_t = torch.as_tensor(o['x'][None], device=ctrl.device, dtype=torch.float32)
                    p_t = torch.as_tensor(o['proprio'][None], device=ctrl.device, dtype=torch.float32)
                    g_t = torch.as_tensor(o['goal_blocks'][None], device=ctrl.device, dtype=torch.float32)
                    with torch.no_grad():
                        sf = build_goal_state_features_torch(domain, x_t, p_t, g_t)
                        a_flat, _ = ctrl.ac.sample_action(sf, deterministic=False)
                    a_blk = a_flat[0].reshape(BLOCK_STEPS_S59, env.act_dim).cpu().numpy()

                o_nxt, r_blk, term, trunc, inf = env.step(a_blk)
                succ_any = max(succ_any, float(inf.get('official_substep_any_success', inf.get('official_success', 0.0))))
                ach = np.zeros((2, 9), dtype=np.float32)
                for ci, s in enumerate(oi[:2]):
                    ach[ci, :9] = o_nxt['x'][s, :9]
                ep_x.append(o['x'].copy()); ep_p.append(o['proprio'].copy())
                ep_xn.append(o_nxt['x'].copy()); ep_pn.append(o_nxt['proprio'].copy())
                ep_a.append(a_blk.reshape(-1).copy())
                ep_r.append(float(r_blk)); ep_d.append(1.0 if term else 0.0)
                ep_ach.append(ach)
                ep_eh.append(o['ent_hist'].copy()); ep_ph.append(o['pro_hist'].copy())
                ep_ahn.append(o['act_hist_node'].copy()); ep_ahr.append(o['act_hist_raw'].copy())
                ep_oh.append(o['obs_hist'].copy()); ep_hv.append(o['hist_valid'].copy())
                o = o_nxt
                if term or trunc:
                    break
            train_succs.append(succ_any)
            online_buf.add_episode(dict(
                x=np.stack(ep_x), pro=np.stack(ep_p), x_next=np.stack(ep_xn), pro_next=np.stack(ep_pn),
                a=np.stack(ep_a), r=np.asarray(ep_r, dtype=np.float32), done=np.asarray(ep_d, dtype=np.float32),
                achieved_next=np.stack(ep_ach), goal_blocks=o['goal_blocks'].copy(),
                ent_hist=np.stack(ep_eh), pro_hist=np.stack(ep_ph), act_hist_node=np.stack(ep_ahn),
                act_hist_raw=np.stack(ep_ahr), obs_hist=np.stack(ep_oh), hist_valid=np.stack(ep_hv),
            ))
            ctrl.online_update(online_buf, offline_buf, n_updates=24, bs=128, imag_batch=24, rng=rng)

        ev_fin, ev_blk, ev_sub, ev_rew, ev_ms = [], [], [], [], []
        for si, seed in enumerate(eval_seeds):
            o = env.reset(seed=int(seed))
            ctrl._init_static_meta(o)
            tot_r, s_blk, s_sub, s_last = 0.0, 0.0, 0.0, 0.0
            for bi in range(env.max_steps):
                if torch.cuda.is_available():
                    torch.cuda.synchronize(ctrl.device)
                tp0 = time.monotonic()
                a_blk = ctrl.act_prior_guided_mppi(o, explore=False, rng_seed=960000 + si * 1000 + bi)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(ctrl.device)
                ev_ms.append((time.monotonic() - tp0) * 1000.0)
                o, r_blk, term, trunc, inf = env.step(a_blk)
                tot_r += float(r_blk)
                os_end = float(inf.get('official_success', 0.0))
                os_sub = float(inf.get('official_substep_any_success', os_end))
                s_last = os_end
                s_blk = max(s_blk, os_end)
                s_sub = max(s_sub, os_sub)
                if term or trunc:
                    break
            ev_fin.append(s_last); ev_blk.append(s_blk); ev_sub.append(s_sub); ev_rew.append(tot_r)
    finally:
        env.close()

    res = dict(
        domain=domain, arm=arm_name, online_episodes=int(online_episodes), n_eval=len(eval_seeds),
        official_final_success_rate=float(np.mean(ev_fin)),
        official_block_any_success_rate=float(np.mean(ev_blk)),
        official_substep_any_success_rate=float(np.mean(ev_sub)),
        official_reward_mean=float(np.mean(ev_rew)),
        plan_ms_per_block=float(np.mean(ev_ms)) if ev_ms else 0.0,
        train_last32_success_rate=float(np.mean(train_succs[-32:])) if train_succs else 0.0,
        wall_sec=float(time.monotonic() - t0),
    )
    print(
        f'  [S61 TRACK-B {arm_name:22s} | {domain:15s}] offSubAny={res["official_substep_any_success_rate"]*100:5.1f}% '
        f'offFin={res["official_final_success_rate"]*100:5.1f}% offR={res["official_reward_mean"]:+6.2f} '
        f'| ms={res["plan_ms_per_block"]:5.1f} dt={res["wall_sec"]:.0f}s',
        flush=True,
    )
    return res


def run_track_b_s61(arm_name, domains=None, online_episodes=128, out_path=None, device='cuda'):
    RES_S61.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    m, _, _ = load_model_s61(arm_name, dev, load_readout=False)
    per_domain = {}
    for dom in dom_list:
        per_domain[dom] = run_track_b_domain_s61(dom, arm_name, m, online_episodes=online_episodes, device=dev)
    def _avg(k):
        return float(np.mean([per_domain[d][k] for d in dom_list]))
    out = dict(
        summary=dict(
            arm=arm_name, n_domains=len(dom_list), online_episodes=int(online_episodes),
            mean_official_final_success_rate=_avg('official_final_success_rate'),
            mean_official_block_any_success_rate=_avg('official_block_any_success_rate'),
            mean_official_substep_any_success_rate=_avg('official_substep_any_success_rate'),
            mean_plan_ms_per_block=_avg('plan_ms_per_block'),
        ),
        per_domain=per_domain,
    )
    out_p = Path(out_path) if out_path else (RES_S61 / f'track_b_s61_{arm_name}.json')
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


def merge_track_b_s61(arm_name, shard_paths):
    per_domain = {}
    online_eps = 128
    for sp in shard_paths:
        d = json.loads(Path(sp).read_text())
        online_eps = d['summary'].get('online_episodes', online_eps)
        per_domain.update(d['per_domain'])
    assert set(per_domain.keys()) == set(OFFICIAL_DOMAINS_S54)
    ordered = {dom: per_domain[dom] for dom in OFFICIAL_DOMAINS_S54}
    def _avg(k):
        return float(np.mean([ordered[d][k] for d in OFFICIAL_DOMAINS_S54]))
    out = dict(
        summary=dict(
            arm=arm_name, n_domains=8, online_episodes=int(online_eps),
            mean_official_final_success_rate=_avg('official_final_success_rate'),
            mean_official_block_any_success_rate=_avg('official_block_any_success_rate'),
            mean_official_substep_any_success_rate=_avg('official_substep_any_success_rate'),
            mean_plan_ms_per_block=_avg('plan_ms_per_block'),
        ),
        per_domain=ordered,
    )
    out_p = RES_S61 / f'track_b_s61_{arm_name}.json'
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    for sp in shard_paths:
        Path(sp).unlink(missing_ok=True)
    print(f'[MERGED] {out_p} | offSubAny={out["summary"]["mean_official_substep_any_success_rate"]*100:.2f}% offFin={out["summary"]["mean_official_final_success_rate"]*100:.2f}%', flush=True)


def run_latency_s61(device='cuda'):
    RES_S61.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    goals = torch.load(DATA_S59 / 'eval_goals_s59.pt', map_location='cpu', weights_only=False)
    act_stats = torch.load(DATA_S59 / 'act_norm_stats_s59.pt', map_location='cpu', weights_only=False)
    dom = 'ogbench_single'
    env = OfficialEnvS59(dom, frameskip=BLOCK_STEPS_S59)
    ep0 = goals[dom][0]
    obs0 = env.reset(seed=int(ep0['seed']))
    for wb in ep0.get('warmup_actions', []):
        obs0, _, _, _, _ = env.step(wb)
    env.close()

    bench = {}
    for label, mk, use_fast, use_comp in (
        ('whatif_v85_full_dense_orig', 'whatif_v85_full', False, False),
        ('whatif_v85_full_fast_compile', 'whatif_v85_full', True, True),
        ('whatif_v85_no_exo_fast_compile', 'whatif_v85_no_exo', True, True),
        ('whatif_v85_no_graph_fast_compile', 'whatif_v85_no_graph', True, True),
        ('whatif_v84_full_fast_compile', 'whatif_v84_full', True, True),
        ('lewm_s59', 'lewm_s59', False, False),
        ('fork_jepa_s59', 'fork_jepa_s59', False, False),
        ('cf_jepa_s59', 'cf_jepa_s59', False, False),
    ):
        try:
            m, _, ck = load_model_s61(mk, dev, load_readout=False)
        except FileNotFoundError:
            continue
        ad = Stage61TrajectoryAdapter(
            mk, m, device=dev, cf_jepa_prosp=(mk == 'cf_jepa_s59'),
            use_fast_sparse=use_fast, use_compile=use_comp,
        )
        pl = CausalMPPIDiffPlannerS60(
            dom, act_stats[dom]['mean'], act_stats[dom]['std'],
            horizon=5, num_samples=300, num_elites=30, num_iters=10,
            diff_steps=0, device=dev,
        )
        ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
        for _ in range(3):
            pl.reset(); ad.reset_memory(); ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
            pl.plan_batch(ad, [obs0], [int(ep0['seed'])], rng_seed=0)
        torch.cuda.synchronize(dev)
        ts = []
        for rep in range(5):
            pl.reset(); ad.reset_memory(); ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
            torch.cuda.synchronize(dev)
            t0 = time.monotonic()
            pl.plan_batch(ad, [obs0], [int(ep0['seed'])], rng_seed=rep + 1)
            torch.cuda.synchronize(dev)
            ts.append((time.monotonic() - t0) * 1000.0)
        bench[label] = dict(model=mk, n_params=int(ck['n_params']), ms_mean=float(np.mean(ts)), ms_std=float(np.std(ts)))
        print(f'  [LAT bs=1 {label:34s}] {bench[label]["ms_mean"]:7.1f} +- {bench[label]["ms_std"]:4.1f} ms ({bench[label]["n_params"]:,} params)', flush=True)

    gpu_name = torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'
    out_p = RES_S61 / 'latency_bs1_same_gpu_s61.json'
    out_p.write_text(json.dumps(dict(domain=dom, gpu_name=gpu_name, budget='P=300,H=5,I=10,bs=1,Colored-MPPI', models=bench), indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['track_a', 'track_b', 'merge_track_b', 'latency'])
    ap.add_argument('--variant', type=str, default='whatif_v85_full')
    ap.add_argument('--manifest', type=str, default='expert_s60')
    ap.add_argument('--domains', nargs='+', default=None)
    ap.add_argument('--online_episodes', type=int, default=128)
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--shards', nargs='+', default=None)
    ap.add_argument('--batch_envs', type=int, default=8)
    ap.add_argument('--device', type=str, default='cuda')
    args = ap.parse_args()

    if args.mode == 'track_a':
        run_track_a_s61(args.variant, manifest=args.manifest, domains=args.domains, out_path=args.out, batch_envs=args.batch_envs, device=args.device)
    elif args.mode == 'track_b':
        run_track_b_s61(args.variant, domains=args.domains, online_episodes=args.online_episodes, out_path=args.out, device=args.device)
    elif args.mode == 'merge_track_b':
        merge_track_b_s61(args.variant, args.shards)
    elif args.mode == 'latency':
        run_latency_s61(device=args.device)


if __name__ == '__main__':
    main()
