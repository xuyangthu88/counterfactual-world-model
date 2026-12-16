"""Stage 65 Unified 4-Way Evaluation for Protocol 1 (Fork25 Subgoal), Protocol 2 (CF-Rewind/3-Step) & CEM Alignment.

Closes ALL Stage 64 Protocol 1 / 2 audit findings:
  1. Uses strictly 8-way-disjoint Stage 65 manifests (`data/stage65/manifest_*_s65.pt`, 0% overlap with train/val/probe!).
  2. Uses Stage 65 `WhatIf-v9.2` (`FastSparseWhatIfV92`) and fixed mixed-history `baselines_s65` (`decode_jepa_rollout_s65`,
     `PaperAlignedCFJEPAS65`) with train-only Stage 65 action priors (`data/stage65/act_norm_stats_s65.pt`).
  3. Captures `obs, rew, term, trunc, info = env.step(...)` EVERYWHERE:
       - Stops immediately on `term` or `trunc` (never stepping past episode boundaries!).
       - Tracks exact `native_steps_used += int(info.get('exec_len', 5))` and `n_short_blocks_lt5`.
       - Logs P1 live official native `official_return`, `official_substep_any_success_rate`, `official_final_success_rate`,
         and per-episode `termination_reasons` histogram alongside custom subgoal early-stop arrival rate!
       - Logs P2 `retry_att1..3` for BOTH RMS `< 0.2` AND physical tolerance, plus `replan3` early-term/step counts!
  4. Includes `cem_align_check`: direct Stage 65 numerical parity check of vanilla upstream-verbatim CEM
     (`le-wm@8edfeb33/planning/cem.py`: white Gaussian, unweighted elite mean/std, pure terminal L2) AND head-to-head
     8-domain comparison of Vanilla Upstream CEM vs Adapted Block-CEM across all 4 world models!
"""
import argparse
import time

import numpy as np
import torch

from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import (
    block_raw_to_pure_graph_node_action,
    pad_act_block_s57,
)
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.official_envs_s59 import (
    BLOCK_STEPS_S59,
    OFFICIAL_SPEC_S59,
    official_obs_to_pure_graph_torch_s59,
)
from whatif.stage60.causal_mppi_diff_s60 import sample_beta_colored_noise
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.collect_official_s63 import OfficialEnvS63
from whatif.stage64.collect_eval_manifests_s64 import _obj_slots
from whatif.stage64.eval_3protocols_s64 import _ee_slots, _rms_std_dist, _subgoal_reached
from whatif.stage65.baselines_s65 import PaperAlignedCFJEPAS65, decode_jepa_rollout_s65
from whatif.stage65.collect_eval_manifests_s65 import TRAJ_SOURCE_S65, restore_env_s65
from whatif.stage65.collect_official_s65 import DATA_S65, RES_S65
from whatif.stage65.fast_cuda_graph_v92_s65 import FastSparseWhatIfV92
from whatif.stage65.train_and_eval_s65 import load_model_s65
from whatif.stage65.whatif_v92_s65 import PureNeuralSCMWhatIfV92


def get_or_fit_act_stats_s65():
    p = DATA_S65 / 'act_norm_stats_s65.pt'
    if p.exists():
        return torch.load(p, map_location='cpu', weights_only=False)
    stats = {}
    for dom in OFFICIAL_DOMAINS_S54:
        adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
        d = torch.load(DATA_S65 / f'{dom}_train.pt', map_location='cpu', weights_only=False)
        a = d['a_raw_seq'][:, 0, :, :, :adim].float().reshape(-1, BLOCK_STEPS_S59 * adim)
        stats[dom] = dict(mean=a.mean(dim=0), std=a.std(dim=0).clamp(0.1, 1.0))
    torch.save(stats, p)
    return stats


class UnifiedWMPlannerAdapterS65:
    """Uniform wrapper for Stage 65 `WhatIf-v9.2` (CUDA Graph), `Fork-JEPA`, `LeWM`, and `CF-JEPA`."""

    def __init__(self, model_key: str, device: str = 'cuda:0', use_cudagraph: bool = True):
        self.model_key = str(model_key)
        self.dev = torch.device(device)
        ckpt_key = 'cf_jepa_s65' if model_key.startswith('cf_jepa_s65') else model_key
        m, rd, _ = load_model_s65(ckpt_key, self.dev)
        self.raw = m.eval()
        self.rd = rd.eval() if rd is not None else None
        self.is_whatif = isinstance(self.raw, PureNeuralSCMWhatIfV92)
        self.is_cf_jepa = isinstance(self.raw, PaperAlignedCFJEPAS65)
        self.is_jepa = (not self.is_whatif) and (not self.is_cf_jepa)
        self.fast = FastSparseWhatIfV92(self.raw, use_cudagraph=use_cudagraph).to(self.dev).eval() if self.is_whatif else None
        self._meta_cache = {}

    def _get_static(self, dom: str, obs_d: dict):
        if dom not in self._meta_cache:
            role = torch.as_tensor(obs_d['role'], device=self.dev, dtype=torch.float32)[None]
            parts = torch.as_tensor(obs_d['parts'], device=self.dev, dtype=torch.float32)[None]
            pmask = torch.as_tensor(obs_d['part_mask'], device=self.dev, dtype=torch.float32)[None]
            om = torch.as_tensor(obs_d['obs_mask'], device=self.dev, dtype=torch.float32)[None]
            attr, valid = extract_attr_s57(dict(role=role, parts=parts, part_mask=pmask))
            dom_t = torch.tensor([DOMAIN_TO_ID[dom]], device=self.dev, dtype=torch.long)
            self._meta_cache[dom] = (attr, valid, om, dom_t)
        return self._meta_cache[dom]

    @torch.no_grad()
    def prepare_root(self, dom: str, obs_d: dict):
        attr, valid, om, dom_t = self._get_static(dom, obs_d)
        ctx = dict(
            dom=dom, attr=attr, valid=valid, om=om, dom_t=dom_t,
            x0=torch.as_tensor(obs_d['x'], device=self.dev, dtype=torch.float32)[None],
            p0=torch.as_tensor(obs_d['proprio'], device=self.dev, dtype=torch.float32)[None],
            obs_hist=torch.as_tensor(obs_d['obs_hist'], device=self.dev, dtype=torch.float32)[None],
            act_hist_raw=torch.as_tensor(obs_d['act_hist_raw'], device=self.dev, dtype=torch.float32)[None],
            hist_valid=torch.as_tensor(obs_d['hist_valid'], device=self.dev, dtype=torch.float32)[None],
        )
        if self.is_whatif:
            eh = torch.as_tensor(obs_d['ent_hist'], device=self.dev, dtype=torch.float32)[None]
            ph = torch.as_tensor(obs_d['pro_hist'], device=self.dev, dtype=torch.float32)[None]
            ahn = torch.as_tensor(obs_d['act_hist_node'], device=self.dev, dtype=torch.float32)[None]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                ctx['cache'] = self.fast.abduct_cached(eh, ph, ahn, attr, valid, dom_t, prev_mem=None, hist_valid=ctx['hist_valid'])
        return ctx

    @torch.no_grad()
    def encode_goal(self, dom: str, obs_d: dict, o_goal_pad: np.ndarray):
        _, _, om, dom_t = self._get_static(dom, obs_d)
        og = torch.as_tensor(o_goal_pad, device=self.dev, dtype=torch.float32)[None]
        if self.is_jepa:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                return self.raw.encode_obs(og[:, None, :], om, dom_t)[:, 0].float()
        if self.is_cf_jepa:
            return self.raw.encode_frozen(og, om, dom_t).float()
        return None

    @torch.no_grad()
    def rollout_candidates(self, root_ctx: dict, a_cands_ph: torch.Tensor, cf_mode: str = 'prospective', obs_b0_h1_pad=None, a_b0_h1_raw=None):
        dom = root_ctx['dom']
        p_cnt, h_len = a_cands_ph.shape[:2]
        adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])

        if self.is_whatif:
            a_np = a_cands_ph.detach().cpu().numpy()[None]
            a_node = torch.from_numpy(block_raw_to_pure_graph_node_action(dom, a_np)).to(self.dev, dtype=torch.float32)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                out = self.fast.rollout_from_cache(
                    root_ctx['x0'], root_ctx['p0'], a_node,
                    root_ctx['attr'], root_ctx['valid'], root_ctx['dom_t'],
                    root_ctx['cache'], gate_soft=0.25,
                )
            return dict(pose=out['pose'][0].float(), latent=None)

        if self.is_cf_jepa and cf_mode == 'eq6_hindsight' and obs_b0_h1_pad is not None and a_b0_h1_raw is not None:
            a_b0_h = torch.as_tensor(a_b0_h1_raw, device=self.dev, dtype=torch.float32)[None, None].expand(1, h_len, 5, adim)
            a_comb = torch.cat([a_b0_h, a_cands_ph], dim=0)
            a_pad_np, _ = pad_act_block_s57(a_comb.detach().cpu().numpy()[None], adim, flat=False)
            a_pad = torch.from_numpy(a_pad_np).to(self.dev, dtype=torch.float32)
            ob0 = torch.as_tensor(obs_b0_h1_pad, device=self.dev, dtype=torch.float32)[None]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                out = self.raw.rollout_cf(
                    root_ctx['obs_hist'], root_ctx['act_hist_raw'], a_pad,
                    root_ctx['om'], root_ctx['dom_t'], hist_valid=root_ctx['hist_valid'],
                    mode='eq6_hindsight', obs_fut_b0_h1=ob0,
                )
            o_cands = out['obs_seq'][0, 1:].float()
            z_cands = out['z_seq'][0, 1:].float()
            x_seq, _ = official_obs_to_pure_graph_torch_s59(dom, o_cands)
            return dict(pose=x_seq, latent=z_cands)

        a_pad_np, _ = pad_act_block_s57(a_cands_ph.detach().cpu().numpy()[None], adim, flat=False)
        a_pad = torch.from_numpy(a_pad_np).to(self.dev, dtype=torch.float32)
        if self.is_jepa:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                dec = decode_jepa_rollout_s65(
                    self.raw, self.rd, root_ctx['obs_hist'], root_ctx['act_hist_raw'],
                    a_pad, root_ctx['om'], root_ctx['dom_t'], hist_valid=root_ctx['hist_valid'],
                )
            x_seq, _ = official_obs_to_pure_graph_torch_s59(dom, dec['obs_seq'][0].float())
            return dict(pose=x_seq, latent=dec['h_seq'][0].float())

        if self.is_cf_jepa:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                out = self.raw.rollout_cf(
                    root_ctx['obs_hist'], root_ctx['act_hist_raw'], a_pad,
                    root_ctx['om'], root_ctx['dom_t'], hist_valid=root_ctx['hist_valid'],
                    mode=('prospective' if cf_mode == 'prospective' else 'factual'),
                )
            x_seq, _ = official_obs_to_pure_graph_torch_s59(dom, out['obs_seq'][0].float())
            return dict(pose=x_seq, latent=out['z_seq'][0].float())

        raise RuntimeError(self.model_key)


def _score_p1_candidates(adapter, dom, r_ctx, out, g_lat, x_goal_t, oi, ei, jepa_scoring: str, solver_mode: str):
    """Score CEM candidates under `adapted_cem` (terminal + min-over-horizon) or `vanilla_upstream_cem` (pure terminal L2)."""
    if adapter.is_jepa and jepa_scoring == 'native_latent':
        lat = out['latent']
        d_all = (lat - g_lat[0][None, None, :]).pow(2).mean(dim=-1)
        return d_all[:, -1] if solver_mode == 'vanilla_upstream_cem' else (d_all[:, -1] + 0.35 * d_all.amin(dim=-1))
    if adapter.is_cf_jepa and jepa_scoring == 'native_latent':
        lat = out['latent']
        om_b = r_ctx['om'][0] > 0.5
        d_all = ((lat[..., om_b] - g_lat[0, om_b][None, None, :]).pow(2)).mean(dim=-1)
        return d_all[:, -1] if solver_mode == 'vanilla_upstream_cem' else (d_all[:, -1] + 0.35 * d_all.amin(dim=-1))
    p_seq = out['pose']
    d_obj = (p_seq[:, :, oi, :3] - x_goal_t[None, None, oi, :3]).pow(2).sum(dim=(-1, -2))
    d_rot = (p_seq[:, :, oi, 3:9] - x_goal_t[None, None, oi, 3:9]).pow(2).mean(dim=(-1, -2))
    d_ee = (p_seq[:, :, ei, :3] - x_goal_t[None, None, ei, :3]).pow(2).sum(dim=(-1, -2))
    step_c = d_obj + (0.45 if dom == 'pusht' else 0.15) * d_rot + 0.12 * d_ee
    return step_c[:, -1] if solver_mode == 'vanilla_upstream_cem' else (step_c[:, -1] + 0.45 * step_c.amin(dim=-1))


# ── Shared Verbatim `stable-worldmodel@21446f1e` Vanilla CEM Solver ─────────────────────────────

def solve_vanilla_upstream_cem_s65(
    eval_cost_fn,
    init_mean,
    horizon: int,
    block_steps: int,
    adim: int,
    num_samples: int,
    num_elites: int,
    n_iters: int,
    device,
    seed: int,
    clamp_eval: bool = True,
):
    """Exact `stable-worldmodel@21446f1e/planning/solver/cem.py` update loop:
    zero-padded warm-start, unit-std init, white Gaussian N(0,1), candidate-0 mean injection,
    unweighted top-E mean and `correction=0` population std, returning final elite mean.
    Action clipping `[-1, 1]` (when `clamp_eval=True`) is applied strictly at model/env boundary.
    """
    act_dim = block_steps * adim
    var = torch.ones((horizon, act_dim), device=device, dtype=torch.float32)
    if init_mean is None:
        mean = torch.zeros((horizon, act_dim), device=device, dtype=torch.float32)
    else:
        im = init_mean.to(device=device, dtype=torch.float32).reshape(-1, act_dim)
        rem = horizon - im.shape[0]
        if rem > 0:
            mean = torch.cat([im, torch.zeros((rem, act_dim), device=device, dtype=torch.float32)], dim=0)
        else:
            mean = im[:horizon].clone()
    gen = torch.Generator(device=device).manual_seed(int(seed))
    for _ in range(n_iters):
        cands = torch.randn((num_samples, horizon, act_dim), generator=gen, device=device, dtype=torch.float32)
        cands = cands * var.unsqueeze(0) + mean.unsqueeze(0)
        cands[0] = mean
        cands_eval = cands.clamp(-1.0, 1.0) if clamp_eval else cands
        costs = eval_cost_fn(cands_eval.reshape(num_samples, horizon, block_steps, adim))
        _, topk_inds = torch.topk(costs, k=num_elites, largest=False)
        elites = cands[topk_inds]
        mean = elites.mean(dim=0)
        var = elites.std(dim=0, correction=0)
    return mean.reshape(horizon, block_steps, adim)


# ── Protocol 1: 25-Step Short-Horizon Subgoal Reaching (Full Boundary & Official Metric Tracking!) ─

def eval_protocol1_fork25_s65(
    model_key: str,
    domains=None,
    n_episodes: int = 32,
    eval_blocks: int = 10,
    horizon: int = 5,
    num_samples: int = 300,
    num_elites: int = 30,
    jepa_scoring: str = 'native_latent',
    solver_mode: str = 'adapted_cem',
    device: str = 'cuda:0',
    save_json: bool = True,
):
    """Protocol 1 (`adapted_cem` or `vanilla_upstream_cem`): 50 native steps budget, strict `term/trunc/exec_len` handling."""
    assert solver_mode in ('adapted_cem', 'vanilla_upstream_cem')
    RES_S65.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    manifest = torch.load(DATA_S65 / 'manifest_fork25_s65.pt', map_location='cpu', weights_only=False)
    act_stats = get_or_fit_act_stats_s65()
    adapter = UnifiedWMPlannerAdapterS65(model_key, device=device, use_cudagraph=True)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    per_dom = {}
    for dom in dom_list:
        t0 = time.monotonic()
        adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
        n_iters = 30 if dom == 'pusht' else 10
        oi = _obj_slots(dom)
        ei = _ee_slots(dom)
        a_mu_prior = act_stats[dom]['mean'].to(dev, dtype=torch.float32).reshape(BLOCK_STEPS_S59, adim)
        a_sd_prior = act_stats[dom]['std'].to(dev, dtype=torch.float32).reshape(BLOCK_STEPS_S59, adim).clamp(0.25, 1.0)

        env = OfficialEnvS63(dom, frameskip=BLOCK_STEPS_S59)
        early_succ, fin_succ, dist_red, best_red, plan_ms, reach_blk = [], [], [], [], [], []
        native_steps_list, off_ret_list, off_sub_list, off_fin_list = [], [], [], []
        term_reasons = {'early_stop_reached': 0, 'env_terminated': 0, 'env_truncated': 0, 'budget_exhausted': 0}
        n_short_blocks = 0
        try:
            eps = manifest[dom][:int(n_episodes)]
            for ep in eps:
                obs = restore_env_s65(env, dom, ep['restore_spec'])
                x_goal_np = ep['x_goal']
                x_goal_t = torch.as_tensor(x_goal_np, device=dev, dtype=torch.float32)
                g_lat = adapter.encode_goal(dom, obs, ep['o_goal_pad'])
                _, init_d = _subgoal_reached(dom, obs['x'], x_goal_np)

                mean = a_mu_prior[None].expand(horizon, BLOCK_STEPS_S59, adim).clone()
                std = a_sd_prior[None].expand(horizon, BLOCK_STEPS_S59, adim).clone()

                reached = False
                best_d = init_d
                r_blk = eval_blocks
                steps_used = 0
                ep_off_ret = 0.0
                ep_off_sub = False
                ep_off_fin = False
                t_reason = 'budget_exhausted'

                for bi in range(eval_blocks):
                    if steps_used >= eval_blocks * BLOCK_STEPS_S59:
                        break
                    torch.manual_seed(65200 + ep['ep_id'] * 100 + bi)
                    tp0 = time.perf_counter()
                    r_ctx = adapter.prepare_root(dom, obs)

                    if solver_mode == 'vanilla_upstream_cem':
                        # Verbatim upstream `stable-worldmodel@21446f1e/planning/solver/cem.py` update:
                        # zero-padded warm-start, unit-std init, white Gaussian N(0,1), cand-0 = mean,
                        # unweighted top-E mean & correction=0 std, pure terminal L2!
                        def _eval_van(a_cands_ph):
                            out = adapter.rollout_candidates(r_ctx, a_cands_ph, cf_mode='prospective')
                            return _score_p1_candidates(adapter, dom, r_ctx, out, g_lat, x_goal_t, oi, ei, jepa_scoring, solver_mode)

                        van_init = (mean[1:] if bi > 0 else None)
                        van_mean = solve_vanilla_upstream_cem_s65(
                            _eval_van, van_init, horizon, BLOCK_STEPS_S59, adim,
                            num_samples, num_elites, n_iters, dev,
                            seed=65200 + ep['ep_id'] * 100 + bi, clamp_eval=True,
                        )
                        exec_seq = van_mean.clamp(-1.0, 1.0)
                        mean = van_mean.clone()
                    else:
                        cur_mean = mean.clone()
                        cur_std = torch.maximum(std, 0.35 * a_sd_prior[None])
                        best_c = 1e18
                        best_seq = cur_mean.clone()
                        for _it in range(n_iters):
                            noise = sample_beta_colored_noise(
                                1, num_samples, horizon * BLOCK_STEPS_S59, adim, beta=1.5, device=dev,
                            ).reshape(num_samples, horizon, BLOCK_STEPS_S59, adim)
                            a_cands = (cur_mean[None] + cur_std[None] * noise).clamp(-1.0, 1.0)
                            a_cands[0] = cur_mean.clamp(-1.0, 1.0)
                            out = adapter.rollout_candidates(r_ctx, a_cands, cf_mode='prospective')
                            cost = _score_p1_candidates(adapter, dom, r_ctx, out, g_lat, x_goal_t, oi, ei, jepa_scoring, solver_mode)
                            el_vals, el_idx = torch.topk(cost, k=num_elites, largest=False)
                            if float(el_vals[0].item()) < best_c:
                                best_c = float(el_vals[0].item())
                                best_seq = a_cands[el_idx[0]].clone()
                            elites = a_cands[el_idx]
                            tau = max(1e-3, float(el_vals.std().item()))
                            w = (-(el_vals - el_vals.min()) / tau).softmax(dim=0)
                            n_mu = (w[:, None, None, None] * elites).sum(dim=0)
                            n_sd = ((w[:, None, None, None] * (elites - n_mu[None]).pow(2)).sum(dim=0) + 1e-4).sqrt().clamp(0.05, 1.0)
                            cur_mean = 0.25 * cur_mean + 0.75 * n_mu
                            cur_std = 0.25 * cur_std + 0.75 * n_sd
                        exec_seq = best_seq
                        mean = torch.cat([best_seq[1:], a_mu_prior[None]], dim=0)
                        std = torch.cat([cur_std[1:], a_sd_prior[None]], dim=0)

                    if dev.type == 'cuda':
                        torch.cuda.synchronize(dev)
                    plan_ms.append((time.perf_counter() - tp0) * 1000.0)

                    obs, rew, term, trunc, info = env.step(exec_seq[0].cpu().numpy().astype(np.float32))
                    ex_len = int(info.get('exec_len', BLOCK_STEPS_S59))
                    if ex_len < BLOCK_STEPS_S59:
                        n_short_blocks += 1
                    steps_used += ex_len
                    ep_off_ret += float(rew)
                    ep_off_sub = ep_off_sub or bool(info.get('official_substep_any_success', False))
                    ep_off_fin = bool(info.get('official_success', False))

                    ok_now, cur_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                    best_d = min(best_d, cur_d)
                    if ok_now:
                        reached = True
                        r_blk = bi + 1
                        t_reason = 'early_stop_reached'
                        break
                    if term or trunc:
                        r_blk = bi + 1
                        t_reason = 'env_terminated' if term else 'env_truncated'
                        break

                term_reasons[t_reason] += 1
                ok_fin, fin_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                early_succ.append(float(reached))
                fin_succ.append(float(ok_fin))
                dist_red.append(float((init_d - fin_d) / max(1e-6, init_d) * 100.0))
                best_red.append(float((init_d - best_d) / max(1e-6, init_d) * 100.0))
                reach_blk.append(float(r_blk))
                native_steps_list.append(float(steps_used))
                off_ret_list.append(float(ep_off_ret))
                off_sub_list.append(float(ep_off_sub))
                off_fin_list.append(float(ep_off_fin))
        finally:
            env.close()

        per_dom[dom] = dict(
            n_episodes=len(early_succ),
            trajectory_source=TRAJ_SOURCE_S65[dom],
            solver_mode=solver_mode,
            num_iters=n_iters,
            early_stop_success_rate=float(np.mean(early_succ)),
            final_success_rate=float(np.mean(fin_succ)),
            mean_dist_reduction_pct=float(np.mean(dist_red)),
            mean_best_dist_reduction_pct=float(np.mean(best_red)),
            mean_blocks_to_reach=float(np.mean(reach_blk)),
            mean_native_steps_used=float(np.mean(native_steps_list)),
            n_short_blocks_lt5=int(n_short_blocks),
            termination_reasons=term_reasons,
            official_return_mean=float(np.mean(off_ret_list)),
            official_substep_any_success_rate=float(np.mean(off_sub_list)),
            official_final_success_rate=float(np.mean(off_fin_list)),
            plan_ms_per_block=float(np.mean(plan_ms)),
            wall_sec=float(time.monotonic() - t0),
        )
        print(
            f'  [P1-S65 {solver_mode[:7]} {model_key:24s}] {dom:15s}: EarlyStop={per_dom[dom]["early_stop_success_rate"]*100:5.1f}% '
            f'BestRed={per_dom[dom]["mean_best_dist_reduction_pct"]:+5.1f}% steps={per_dom[dom]["mean_native_steps_used"]:4.1f} '
            f'short={n_short_blocks} ({per_dom[dom]["plan_ms_per_block"]:5.1f} ms/blk)',
            flush=True,
        )

    summary = dict(
        protocol='Protocol1_ShortHorizon_25step_Subgoal_50stepBudget_EarlyStop_S65',
        solver_mode=solver_mode,
        model=model_key,
        jepa_scoring=jepa_scoring,
        n_domains=len(per_dom),
        mean_early_stop_success_rate=float(np.mean([v['early_stop_success_rate'] for v in per_dom.values()])),
        mean_final_success_rate=float(np.mean([v['final_success_rate'] for v in per_dom.values()])),
        mean_best_dist_reduction_pct=float(np.mean([v['mean_best_dist_reduction_pct'] for v in per_dom.values()])),
        mean_native_steps_used=float(np.mean([v['mean_native_steps_used'] for v in per_dom.values()])),
        total_short_blocks_lt5=int(sum(v['n_short_blocks_lt5'] for v in per_dom.values())),
        mean_plan_ms_per_block=float(np.mean([v['plan_ms_per_block'] for v in per_dom.values()])),
    )
    out = dict(summary=summary, per_domain=per_dom)
    if save_json:
        tag = model_key if jepa_scoring == 'native_latent' else f'{model_key}_{jepa_scoring}'
        if solver_mode == 'vanilla_upstream_cem':
            tag = f'{tag}_vanilla_cem'
        out_p = RES_S65 / f'protocol1_fork25_{tag}.json'
        dump_strict_json(out_p, out)
        print(f'[SAVED-P1-S65] {out_p} | 8D EarlyStop={summary["mean_early_stop_success_rate"]*100:.2f}%', flush=True)
    return out


# ── Protocol 2: CF-JEPA One-Shot / Same-Event Rewind Retry (1/2/3) & 3-Step Replanning ───────────

def _cf_jepa_cem_search_s65(
    adapter: UnifiedWMPlannerAdapterS65,
    dom: str,
    root_ctx: dict,
    x_goal_t: torch.Tensor,
    obj_std_t: torch.Tensor,
    h_len: int,
    seed: int,
    cf_mode: str = 'prospective',
    obs_b0_h1_pad=None,
    a_b0_h1_raw=None,
    num_samples: int = 256,
    num_elites: int = 32,
    num_rounds: int = 4,
):
    dev = adapter.dev
    adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
    oi = _obj_slots(dom)
    g_pos = x_goal_t[oi, :3].reshape(-1)
    rng_g = torch.Generator(device=dev).manual_seed(int(seed))

    best_cost = 1e18
    best_a = None
    mu, sd = None, None
    for rnd in range(num_rounds):
        if rnd == 0:
            a_cands = torch.empty((num_samples, h_len, BLOCK_STEPS_S59, adim), device=dev).uniform_(-1.0, 1.0, generator=rng_g)
        else:
            eps = torch.randn((num_samples, h_len, BLOCK_STEPS_S59, adim), device=dev, generator=rng_g)
            a_cands = (mu[None] + sd[None] * eps).clamp(-1.0, 1.0)

        out = adapter.rollout_candidates(
            root_ctx, a_cands, cf_mode=cf_mode,
            obs_b0_h1_pad=obs_b0_h1_pad, a_b0_h1_raw=a_b0_h1_raw,
        )
        p_end = out['pose'][:, -1, oi, :3].reshape(num_samples, -1)
        cost = ((p_end - g_pos[None, :]) / obj_std_t[None, :]).pow(2).sum(dim=-1)
        el_v, el_i = torch.topk(cost, k=num_elites, largest=False)
        if float(el_v[0].item()) < best_cost:
            best_cost = float(el_v[0].item())
            best_a = a_cands[el_i[0]].clone()
        elites = a_cands[el_i]
        mu = elites.mean(dim=0)
        sd = elites.std(dim=0, unbiased=False).clamp_min(0.02)
    return best_a


def eval_protocol2_cf_rewind_s65(model_key: str, domains=None, n_events: int = 48, device: str = 'cuda:0'):
    RES_S65.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    manifest = torch.load(DATA_S65 / 'manifest_cf_rewind_s65.pt', map_location='cpu', weights_only=False)
    adapter = UnifiedWMPlannerAdapterS65(model_key, device=device, use_cudagraph=True)
    is_hindsight = (model_key == 'cf_jepa_s65_eq6_hindsight')
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    per_dom = {}
    for dom in dom_list:
        t0 = time.monotonic()
        env = OfficialEnvS63(dom, frameskip=BLOCK_STEPS_S59)
        oneshot_std_s, oneshot_phys_s, oneshot_rms = [], [], []
        retry_att_s = [[], [], []]
        retry_att_phys = [[], [], []]
        replan3_std_s, replan3_phys_s, replan3_rms, replan3_steps = [], [], [], []
        n_short_1s, n_short_rt, n_term_1s, n_term_rt, n_early_rp3, n_final_term_rp3 = 0, 0, 0, 0, 0, 0
        try:
            evs = manifest[dom][:int(n_events)]
            for ev in evs:
                obj_std_np = ev['obj_pos_std']
                obj_std_t = torch.as_tensor(obj_std_np, device=dev, dtype=torch.float32)
                x_g1_np, x_g3_np = ev['x_goal_h1'], ev['x_goal_h3']
                x_g1_t = torch.as_tensor(x_g1_np, device=dev, dtype=torch.float32)
                x_g3_t = torch.as_tensor(x_g3_np, device=dev, dtype=torch.float32)

                # 2a. One-Shot (strict term/trunc/exec_len capture)
                obs0 = restore_env_s65(env, dom, ev['restore_spec'])
                r_ctx = adapter.prepare_root(dom, obs0)
                a_hat1 = _cf_jepa_cem_search_s65(
                    adapter, dom, r_ctx, x_g1_t, obj_std_t, h_len=1,
                    seed=65300 + ev['event_id'] * 13,
                    cf_mode=('eq6_hindsight' if is_hindsight else 'prospective'),
                    obs_b0_h1_pad=(ev['obs_b0_h1'] if is_hindsight else None),
                    a_b0_h1_raw=(ev['a_b0_h1'] if is_hindsight else None),
                )
                o_exec1, _, tm1, tr1, inf1 = env.step(a_hat1[0].cpu().numpy().astype(np.float32))
                if int(inf1.get('exec_len', 5)) < 5:
                    n_short_1s += 1
                if tm1 or tr1:
                    n_term_1s += 1
                rms1 = _rms_std_dist(dom, o_exec1['x'], x_g1_np, obj_std_np)
                ph1, _ = _subgoal_reached(dom, o_exec1['x'], x_g1_np)
                oneshot_std_s.append(float(rms1 < 0.2))
                oneshot_phys_s.append(float(ph1))
                oneshot_rms.append(rms1)

                # 2b. Same-Event Rewind Retry (Attempts 1, 2, 3; never pass truncated/short block as full hindsight anchor!)
                prev_obs_pad, prev_act_raw = None, None
                best_std_so_far, best_phys_so_far = False, False
                for att in range(3):
                    obs_r = restore_env_s65(env, dom, ev['restore_spec'])
                    r_ctx_r = adapter.prepare_root(dom, obs_r)
                    use_hs_now = (att >= 1 and is_hindsight and prev_obs_pad is not None)
                    a_att = _cf_jepa_cem_search_s65(
                        adapter, dom, r_ctx_r, x_g1_t, obj_std_t, h_len=1,
                        seed=65400 + ev['event_id'] * 31 + att * 97,
                        cf_mode=('eq6_hindsight' if use_hs_now else 'prospective'),
                        obs_b0_h1_pad=(prev_obs_pad if use_hs_now else None),
                        a_b0_h1_raw=(prev_act_raw if use_hs_now else None),
                    )
                    o_att, _, tm_a, tr_a, inf_a = env.step(a_att[0].cpu().numpy().astype(np.float32))
                    ex_a = int(inf_a.get('exec_len', 5))
                    if ex_a < 5:
                        n_short_rt += 1
                    if tm_a or tr_a:
                        n_term_rt += 1
                    rms_a = _rms_std_dist(dom, o_att['x'], x_g1_np, obj_std_np)
                    ph_a, _ = _subgoal_reached(dom, o_att['x'], x_g1_np)
                    best_std_so_far = best_std_so_far or (rms_a < 0.2)
                    best_phys_so_far = best_phys_so_far or ph_a
                    retry_att_s[att].append(float(best_std_so_far))
                    retry_att_phys[att].append(float(best_phys_so_far))
                    if (not tm_a) and (not tr_a) and (ex_a == 5):
                        prev_obs_pad = o_att['obs_pad']
                        prev_act_raw = a_att[0].cpu().numpy().astype(np.float32)
                    else:
                        prev_obs_pad, prev_act_raw = None, None

                # 2c. 3-Step Consecutive Replanning (distinguish true early termination <15 steps vs final-step termination!)
                obs_rp = restore_env_s65(env, dom, ev['restore_spec'])
                rp_steps = 0
                for st_i in range(3):
                    h_rem = 3 - st_i
                    r_ctx_rp = adapter.prepare_root(dom, obs_rp)
                    a_rp = _cf_jepa_cem_search_s65(
                        adapter, dom, r_ctx_rp, x_g3_t, obj_std_t, h_len=h_rem,
                        seed=65500 + ev['event_id'] * 43 + st_i * 7,
                        cf_mode='prospective',
                    )
                    obs_rp, _, tm_r, tr_r, inf_r = env.step(a_rp[0].cpu().numpy().astype(np.float32))
                    ex_r = int(inf_r.get('exec_len', 5))
                    rp_steps += ex_r
                    if tm_r or tr_r:
                        if st_i < 2 or ex_r < 5:
                            n_early_rp3 += 1
                        else:
                            n_final_term_rp3 += 1
                        break
                rms3 = _rms_std_dist(dom, obs_rp['x'], x_g3_np, obj_std_np)
                ph3, _ = _subgoal_reached(dom, obs_rp['x'], x_g3_np)
                replan3_std_s.append(float(rms3 < 0.2))
                replan3_phys_s.append(float(ph3))
                replan3_rms.append(rms3)
                replan3_steps.append(float(rp_steps))
        finally:
            env.close()

        per_dom[dom] = dict(
            n_events=len(oneshot_std_s),
            oneshot_std02_success_rate=float(np.mean(oneshot_std_s)),
            oneshot_phys_success_rate=float(np.mean(oneshot_phys_s)),
            oneshot_mean_rms_std=float(np.mean(oneshot_rms)),
            retry_att1_std02_success_rate=float(np.mean(retry_att_s[0])),
            retry_att2_std02_success_rate=float(np.mean(retry_att_s[1])),
            retry_att3_std02_success_rate=float(np.mean(retry_att_s[2])),
            retry_att1_phys_success_rate=float(np.mean(retry_att_phys[0])),
            retry_att2_phys_success_rate=float(np.mean(retry_att_phys[1])),
            retry_att3_phys_success_rate=float(np.mean(retry_att_phys[2])),
            replan3_std02_success_rate=float(np.mean(replan3_std_s)),
            replan3_phys_success_rate=float(np.mean(replan3_phys_s)),
            replan3_mean_rms_std=float(np.mean(replan3_rms)),
            replan3_mean_native_steps=float(np.mean(replan3_steps)),
            n_short_blocks_oneshot=int(n_short_1s),
            n_term_or_trunc_oneshot=int(n_term_1s),
            n_short_blocks_retry=int(n_short_rt),
            n_term_or_trunc_retry=int(n_term_rt),
            n_early_term_replan3=int(n_early_rp3),
            n_final_step_term_replan3=int(n_final_term_rp3),
            wall_sec=float(time.monotonic() - t0),
        )
        print(
            f'  [P2-S65 {model_key:24s}] {dom:15s}: 1Shot={per_dom[dom]["oneshot_std02_success_rate"]*100:5.1f}% '
            f'Ret3={per_dom[dom]["retry_att3_std02_success_rate"]*100:5.1f}% '
            f'Rep3={per_dom[dom]["replan3_std02_success_rate"]*100:5.1f}% (early={n_early_rp3})',
            flush=True,
        )

    summary = dict(
        protocol='Protocol2_CFJEPA_OneShot_SameEventRetry3_3StepReplanning_S65',
        model=model_key,
        n_domains=len(per_dom),
        mean_oneshot_std02=float(np.mean([v['oneshot_std02_success_rate'] for v in per_dom.values()])),
        mean_oneshot_phys=float(np.mean([v['oneshot_phys_success_rate'] for v in per_dom.values()])),
        mean_retry1_std02=float(np.mean([v['retry_att1_std02_success_rate'] for v in per_dom.values()])),
        mean_retry2_std02=float(np.mean([v['retry_att2_std02_success_rate'] for v in per_dom.values()])),
        mean_retry3_std02=float(np.mean([v['retry_att3_std02_success_rate'] for v in per_dom.values()])),
        mean_retry1_phys=float(np.mean([v['retry_att1_phys_success_rate'] for v in per_dom.values()])),
        mean_replan3_std02=float(np.mean([v['replan3_std02_success_rate'] for v in per_dom.values()])),
        mean_replan3_phys=float(np.mean([v['replan3_phys_success_rate'] for v in per_dom.values()])),
        total_short_blocks_oneshot=int(sum(v['n_short_blocks_oneshot'] for v in per_dom.values())),
        total_short_blocks_retry=int(sum(v['n_short_blocks_retry'] for v in per_dom.values())),
        total_early_term_replan3=int(sum(v['n_early_term_replan3'] for v in per_dom.values())),
        total_final_step_term_replan3=int(sum(v['n_final_step_term_replan3'] for v in per_dom.values())),
    )
    out = dict(summary=summary, per_domain=per_dom)
    out_p = RES_S65 / f'protocol2_cf_rewind_{model_key}.json'
    dump_strict_json(out_p, out)
    print(
        f'[SAVED-P2-S65] {out_p} | 8D 1Shot={summary["mean_oneshot_std02"]*100:.2f}% '
        f'Retry3={summary["mean_retry3_std02"]*100:.2f}% Replan3={summary["mean_replan3_std02"]*100:.2f}%',
        flush=True,
    )
    return out


# ── Stage 65 Direct Upstream-Vanilla CEM vs Adapted CEM Numerical Alignment Check ────────────────

def run_cem_alignment_s65(device: str = 'cuda:0', n_episodes: int = 16):
    """Direct Stage 65 upstream `stable-worldmodel@21446f1e` vanilla CEM math parity + 4-way vanilla CEM head-to-head check."""
    from whatif.stage59.verify_stage59 import _aligned_21446f1e_cem_update_reference

    dev = torch.device(device)
    # 1. Non-tautological numerical parity check of REAL `solve_vanilla_upstream_cem_s65`
    #    against independent `_aligned_21446f1e_cem_update_reference` at BOTH I=10 (Cube/Fetch/CW) and I=30 (PushT)!
    torch.manual_seed(65888)
    P, E, H, S, A = 300, 30, 5, 5, 4
    target = torch.randn((H, S * A), device=dev) * 0.5
    parity_by_iters = {}
    for n_it in (10, 30):
        init_ref = torch.randn((1, H - 1, S * A), device=dev) * 0.2
        mu_ref, _ = _aligned_21446f1e_cem_update_reference(
            lambda c: (c[:, :, -1] - target[-1][None, None]).pow(2).sum(dim=-1),
            init_ref, H, S * A, P, E, n_it, 1.0, dev, seed=65889 + n_it,
        )
        mu_ours = solve_vanilla_upstream_cem_s65(
            lambda c: (c[:, -1].reshape(P, S * A) - target[-1][None]).pow(2).sum(dim=-1),
            init_ref[0], H, S, A, P, E, n_it, dev, seed=65889 + n_it, clamp_eval=False,
        ).reshape(1, H, S * A)
        diff = float((mu_ref - mu_ours).abs().max().item())
        assert diff == 0.0, f'Vanilla CEM parity failed at I={n_it}: {diff}'
        parity_by_iters[f'I{n_it}'] = diff
    parity_diff = max(parity_by_iters.values())

    # 2. Direct Stage 65 4-way Vanilla Upstream CEM evaluation on `manifest_fork25_s65.pt` (first `n_episodes`/domain)
    vanilla_results = {}
    for mk in ('whatif_v92_main', 'fork_jepa_s65', 'lewm_s65', 'cf_jepa_s65_prospective'):
        vanilla_results[mk] = eval_protocol1_fork25_s65(
            mk, n_episodes=n_episodes, jepa_scoring='native_latent',
            solver_mode='vanilla_upstream_cem', device=device, save_json=False,
        )

    out = dict(
        upstream_reference='stable-worldmodel@21446f1e/planning/solver/cem.py (used by le-wm@8edfeb33 & Fork-JEPA: white Gaussian N(0,1), cand-0=mean, unweighted top-E mean & correction=0 std, zero-padded warm-start, pure terminal L2)',
        algorithmic_parity_max_diff=parity_diff,
        algorithmic_parity_by_iters=parity_by_iters,
        n_episodes_per_domain=int(n_episodes),
        adapted_vs_vanilla_differences=[
            'Adapted CEM uses train-set action prior init, beta=1.5 temporally colored noise, exponentially weighted elites, std floor 0.05, momentum 0.25, best-ever sequence tracking, prior-padded warm-start shift, and terminal + 0.45/0.35 min-over-horizon scoring.',
            'Vanilla Upstream CEM (`solve_vanilla_upstream_cem_s65`) uses zero-padded warm-start, unit-std init, white Gaussian N(0,1) noise, candidate-0 mean injection, unweighted top-E mean and correction=0 std, pure terminal L2 cost, and [-1, 1] clipping strictly at model/env evaluation boundary.',
        ],
        vanilla_cem_4way_summary={
            mk: vanilla_results[mk]['summary'] for mk in vanilla_results
        },
        vanilla_cem_4way_per_domain={
            mk: vanilla_results[mk]['per_domain'] for mk in vanilla_results
        },
    )
    dump_strict_json(RES_S65 / 'cem_alignment_s65.json', out)
    print(f'[CEM-ALIGN-S65] parity_diff={parity_diff:.1e} ({parity_by_iters}) -> {RES_S65 / "cem_alignment_s65.json"}', flush=True)
    return out


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('protocol', choices=['p1', 'p2', 'cem_align'])
    ap.add_argument('--model', default='whatif_v92_main')
    ap.add_argument('--jepa-scoring', default='native_latent', choices=['native_latent', 'physical_decoded'])
    ap.add_argument('--solver-mode', default='adapted_cem', choices=['adapted_cem', 'vanilla_upstream_cem'])
    ap.add_argument('--n-eps', type=int, default=32)
    ap.add_argument('--n-events', type=int, default=48)
    ap.add_argument('--domains', nargs='*', default=None)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    if args.protocol == 'p1':
        eval_protocol1_fork25_s65(
            args.model, domains=args.domains, n_episodes=args.n_eps,
            jepa_scoring=args.jepa_scoring, solver_mode=args.solver_mode, device=args.device,
        )
    elif args.protocol == 'p2':
        eval_protocol2_cf_rewind_s65(
            args.model, domains=args.domains, n_events=args.n_events, device=args.device,
        )
    elif args.protocol == 'cem_align':
        run_cem_alignment_s65(device=args.device, n_episodes=args.n_eps)


if __name__ == '__main__':
    main()
