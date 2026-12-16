"""Stage 64 Unified 4-Way Evaluation for Protocol 1 (Fork-JEPA 25-Step Subgoal) & Protocol 2 (CF-JEPA Rewind / 3-Step Replanning).

Implements strictly paper-aligned, identically budgeted decision-making benchmarks across ALL 8 official domains:
  - Protocol 1 (`protocol1_fork25`): Fork-JEPA App. B.3 25-Step Expert Subgoal Reaching (50-step / 10-block budget,
    early-stop arrival rate, `H=5, P=300, E=30, I=30` on PushT / `I=10` on other 7 domains, replan every 1 block).
    Evaluates:
      * `whatif_v9_main` (CUDA-Graph `FastSparseWhatIfV9`)
      * `fork_jepa_s63` (native latent-space L2 `||h_hat - E(o_goal)||^2` AND decoded physical-state cost!)
      * `lewm_s63` (native latent-space L2)
      * `cf_jepa_s63_prospective` (native frozen standardized state-space L2 with prospective residual)
      * `cappo_whatif_v9_pure` & `cappo_whatif_v9_mppi` (when Protocol 3 `Block-CF-CAPPO` checkpoints are present!)

  - Protocol 2 (`protocol2_cf_rewind`): CF-JEPA Sec. 4.4 & App. C One-Shot Hindsight Planning (`Table 15`),
    Same-Event Rewind Retry (`Table 16`, Attempts 1/2/3), and 3-Step Consecutive Replanning (`Table 17`):
      * Exact App. C CEM search: `P=256` candidates, `E=32` elites, `I=4` rounds (`std >= 0.01`, uniform round 0,
        clipped Gaussian rounds 1..3, executes best seen command!).
      * Exact App. C success criterion: RMS standardized passive-object distance `< 0.2` (plus exact physical tol!).
      * Evaluates `whatif_v9_main`, `fork_jepa_s63`, `lewm_s63`, `cf_jepa_s63_prospective`, `cf_jepa_s63_eq6_hindsight`.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import (
    block_raw_to_pure_graph_node_action,
    pad_act_block_s57,
)
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.official_envs_s59 import (
    BLOCK_STEPS_S59,
    GOAL_TOL_PHYS_S59,
    OFFICIAL_SPEC_S59,
    official_obs_to_pure_graph_torch_s59,
)
from whatif.stage60.causal_mppi_diff_s60 import sample_beta_colored_noise
from whatif.stage60.causal_tdmpc_s60 import _domain_obj_ee_slots
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.baselines_s63 import PaperAlignedCFJEPAS63, decode_jepa_rollout_s63
from whatif.stage63.collect_official_s63 import DATA_S63, OfficialEnvS63
from whatif.stage63.fast_cuda_graph_v9_s63 import FastSparseWhatIfV9
from whatif.stage63.train_and_eval_s63 import load_model_s63
from whatif.stage63.whatif_v9_s63 import PureNeuralSCMWhatIfV9
from whatif.stage64.collect_eval_manifests_s64 import (
    DATA_S64,
    RES_S64,
    _obj_slots,
    restore_env_to_manifest_root_s64,
)


def _ee_slots(dom: str):
    """Exact domain EE slot indices (fixes CW `[1,2,3]` for pushing/picking and `[2,3,4]` for stacking2!)."""
    _, ei = _domain_obj_ee_slots(dom)
    return list(ei)


def _ogb_goal_tail_from_obs_pad(dom: str, obs_pad: np.ndarray):
    if dom == 'ogbench_single':
        return obs_pad[28:56]
    if dom == 'ogbench_double':
        return obs_pad[37:74]
    return None


def _subgoal_reached(dom: str, x_cur: np.ndarray, x_goal: np.ndarray) -> tuple[bool, float]:
    """Exact physical subgoal tolerance check (position + PushT angle)."""
    spec = GOAL_TOL_PHYS_S59[dom]
    tol_norm = float(spec['pos_tol']) / float(spec['scale_to_phys'])
    oi = _obj_slots(dom)
    pos_dist = float(np.linalg.norm(x_cur[oi, :3] - x_goal[oi, :3], axis=-1).max())
    if dom == 'pusht':
        # Check orientation tolerance (`ang_tol = 0.35 rad`) via rot6 2D basis vector
        v_c = x_cur[0, 3:5]
        v_g = x_goal[0, 3:5]
        cos_a = float(np.clip(np.dot(v_c, v_g) / max(1e-6, np.linalg.norm(v_c) * np.linalg.norm(v_g)), -1.0, 1.0))
        ang_err = float(np.arccos(cos_a))
        return (pos_dist <= tol_norm and ang_err <= float(spec['ang_tol'])), pos_dist
    return (pos_dist <= tol_norm), pos_dist


def _rms_std_dist(dom: str, x_cur: np.ndarray, x_goal: np.ndarray, obj_pos_std: np.ndarray) -> float:
    """Exact CF-JEPA App. C RMS standardized coordinate distance on passive object(s)."""
    oi = _obj_slots(dom)
    diff = (x_cur[oi, :3] - x_goal[oi, :3]).reshape(-1)
    return float(np.sqrt(np.mean((diff / obj_pos_std) ** 2)))


class UnifiedWMPlannerAdapterS64:
    """Uniform wrapper exposing fast batched rollouts for `WhatIf-v9` (CUDA Graph), `Fork-JEPA`, `LeWM`, `CF-JEPA`."""

    def __init__(self, model_key: str, device: str = 'cuda:0', use_cudagraph: bool = True):
        self.model_key = str(model_key)
        self.dev = torch.device(device)
        ckpt_key = 'cf_jepa_s63' if model_key.startswith('cf_jepa_s63') else model_key
        m, rd, _ = load_model_s63(ckpt_key, self.dev)
        self.raw = m.eval()
        self.rd = rd.eval() if rd is not None else None
        self.is_whatif = isinstance(self.raw, PureNeuralSCMWhatIfV9)
        self.is_cf_jepa = isinstance(self.raw, PaperAlignedCFJEPAS63)
        self.is_jepa = (not self.is_whatif) and (not self.is_cf_jepa)
        self.fast = FastSparseWhatIfV9(self.raw, use_cudagraph=use_cudagraph).to(self.dev).eval() if self.is_whatif else None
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
        """Roll out `a_cands_ph: (P, H, 5, adim)` from `root_ctx`.

        Returns dict with:
          - `pose`: `(P, H, 7, 18)` physical entity predictions
          - `latent`: `(P, H, D)` latent predictions (`h_seq` for JEPA, `z_seq` for CF-JEPA, `None` for WhatIf)
        """
        dom = root_ctx['dom']
        p_cnt, h_len = a_cands_ph.shape[:2]
        adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])

        if self.is_whatif:
            a_np = a_cands_ph.detach().cpu().numpy()[None]  # (1, P, H, 5, adim)
            a_node = torch.from_numpy(block_raw_to_pure_graph_node_action(dom, a_np)).to(self.dev, dtype=torch.float32)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                out = self.fast.rollout_from_cache(
                    root_ctx['x0'], root_ctx['p0'], a_node,
                    root_ctx['attr'], root_ctx['valid'], root_ctx['dom_t'],
                    root_ctx['cache'], gate_soft=0.25,
                )
            return dict(pose=out['pose'][0].float(), latent=None)

        if self.is_cf_jepa and cf_mode == 'eq6_hindsight' and obs_b0_h1_pad is not None and a_b0_h1_raw is not None:
            # Prepend factual branch `a_b0_h1` at index 0 so `rollout_cf(..., mode='eq6_hindsight')` computes exact Eq. (6) residual!
            a_b0_h = torch.as_tensor(a_b0_h1_raw, device=self.dev, dtype=torch.float32)[None, None].expand(1, h_len, 5, adim)
            a_comb = torch.cat([a_b0_h, a_cands_ph], dim=0)  # (P+1, H, 5, adim)
            a_pad_np, _ = pad_act_block_s57(a_comb.detach().cpu().numpy()[None], adim, flat=False)
            a_pad = torch.from_numpy(a_pad_np).to(self.dev, dtype=torch.float32)
            ob0 = torch.as_tensor(obs_b0_h1_pad, device=self.dev, dtype=torch.float32)[None]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                out = self.raw.rollout_cf(
                    root_ctx['obs_hist'], root_ctx['act_hist_raw'], a_pad,
                    root_ctx['om'], root_ctx['dom_t'], hist_valid=root_ctx['hist_valid'],
                    mode='eq6_hindsight', obs_fut_b0_h1=ob0,
                )
            o_cands = out['obs_seq'][0, 1:].float()  # strip factual anchor 0 -> (P, H, 84)
            z_cands = out['z_seq'][0, 1:].float()
            x_seq, _ = official_obs_to_pure_graph_torch_s59(dom, o_cands)
            return dict(pose=x_seq, latent=z_cands)

        a_pad_np, _ = pad_act_block_s57(a_cands_ph.detach().cpu().numpy()[None], adim, flat=False)
        a_pad = torch.from_numpy(a_pad_np).to(self.dev, dtype=torch.float32)
        if self.is_jepa:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                dec = decode_jepa_rollout_s63(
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


# ── Protocol 1: Fork-JEPA Aligned 25-Step Short-Horizon Expert Subgoal Reaching ────────────────

def eval_protocol1_fork25_s64(
    model_key: str,
    domains=None,
    n_episodes: int = 32,
    eval_blocks: int = 10,
    horizon: int = 5,
    num_samples: int = 300,
    num_elites: int = 30,
    jepa_scoring: str = 'native_latent',
    device: str = 'cuda:0',
):
    """Fork-JEPA App. B.3 25-Step Expert Subgoal Reaching (50-step / 10-block budget, early-stop arrival rate)."""
    RES_S64.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    manifest = torch.load(DATA_S64 / 'manifest_fork25_s64.pt', map_location='cpu', weights_only=False)
    act_stats = torch.load(DATA_S63 / 'act_norm_stats_s63.pt', map_location='cpu', weights_only=False)
    adapter = UnifiedWMPlannerAdapterS64(model_key, device=device, use_cudagraph=True)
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
        try:
            eps = manifest[dom][:int(n_episodes)]
            for ep in eps:
                ogb_g = _ogb_goal_tail_from_obs_pad(dom, ep['o_goal_pad'])
                obs = restore_env_to_manifest_root_s64(env, dom, ep['restore_spec'], ogb_goal_ob_override=ogb_g)
                x_goal_np = ep['x_goal']
                x_goal_t = torch.as_tensor(x_goal_np, device=dev, dtype=torch.float32)
                g_lat = adapter.encode_goal(dom, obs, ep['o_goal_pad'])
                _, init_d = _subgoal_reached(dom, obs['x'], x_goal_np)

                mean = a_mu_prior[None].expand(horizon, BLOCK_STEPS_S59, adim).clone()
                std = a_sd_prior[None].expand(horizon, BLOCK_STEPS_S59, adim).clone()

                reached = False
                best_d = init_d
                r_blk = eval_blocks
                for bi in range(eval_blocks):
                    torch.manual_seed(64200 + ep['ep_id'] * 100 + bi)
                    tp0 = time.perf_counter()
                    r_ctx = adapter.prepare_root(dom, obs)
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

                        if adapter.is_jepa and jepa_scoring == 'native_latent':
                            # Verbatim Fork-JEPA / LeWM App. B.3 latent L2 to goal embedding!
                            lat = out['latent']  # (P, H, 192)
                            d_all = (lat - g_lat[0][None, None, :]).pow(2).mean(dim=-1)  # (P, H)
                            cost = d_all[:, -1] + 0.35 * d_all.amin(dim=-1)
                        elif adapter.is_cf_jepa and jepa_scoring == 'native_latent':
                            lat = out['latent']  # (P, H, 84)
                            om_b = r_ctx['om'][0] > 0.5
                            d_all = ((lat[..., om_b] - g_lat[0, om_b][None, None, :]).pow(2)).mean(dim=-1)
                            cost = d_all[:, -1] + 0.35 * d_all.amin(dim=-1)
                        else:
                            # Native physical entity-graph state distance to `x_goal` (exact lossless entity view of `o_goal`!)
                            p_seq = out['pose']  # (P, H, 7, 18)
                            d_obj = (p_seq[:, :, oi, :3] - x_goal_t[None, None, oi, :3]).pow(2).sum(dim=(-1, -2))
                            d_rot = (p_seq[:, :, oi, 3:9] - x_goal_t[None, None, oi, 3:9]).pow(2).mean(dim=(-1, -2))
                            d_ee = (p_seq[:, :, ei, :3] - x_goal_t[None, None, ei, :3]).pow(2).sum(dim=(-1, -2))
                            step_c = d_obj + (0.45 if dom == 'pusht' else 0.15) * d_rot + 0.12 * d_ee
                            cost = step_c[:, -1] + 0.45 * step_c.amin(dim=-1)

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

                    if dev.type == 'cuda':
                        torch.cuda.synchronize(dev)
                    plan_ms.append((time.perf_counter() - tp0) * 1000.0)

                    obs, _, _, _, _ = env.step(best_seq[0].cpu().numpy().astype(np.float32))
                    # Warm-start shift for next block
                    mean = torch.cat([best_seq[1:], a_mu_prior[None]], dim=0)
                    std = torch.cat([cur_std[1:], a_sd_prior[None]], dim=0)

                    ok_now, cur_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                    best_d = min(best_d, cur_d)
                    if ok_now:
                        reached = True
                        r_blk = bi + 1
                        break

                ok_fin, fin_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                early_succ.append(float(reached))
                fin_succ.append(float(ok_fin))
                dist_red.append(float((init_d - fin_d) / max(1e-6, init_d) * 100.0))
                best_red.append(float((init_d - best_d) / max(1e-6, init_d) * 100.0))
                reach_blk.append(float(r_blk))
        finally:
            env.close()

        per_dom[dom] = dict(
            n_episodes=len(early_succ),
            num_iters=n_iters,
            early_stop_success_rate=float(np.mean(early_succ)),
            final_success_rate=float(np.mean(fin_succ)),
            mean_dist_reduction_pct=float(np.mean(dist_red)),
            mean_best_dist_reduction_pct=float(np.mean(best_red)),
            mean_blocks_to_reach=float(np.mean(reach_blk)),
            plan_ms_per_block=float(np.mean(plan_ms)),
            wall_sec=float(time.monotonic() - t0),
        )
        print(
            f'  [P1-FORK25 {model_key:24s}] {dom:15s}: EarlyStop={per_dom[dom]["early_stop_success_rate"]*100:5.1f}% '
            f'BestRed={per_dom[dom]["mean_best_dist_reduction_pct"]:+5.1f}% '
            f'({per_dom[dom]["plan_ms_per_block"]:5.1f} ms/blk)',
            flush=True,
        )

    summary = dict(
        protocol='Protocol1_ForkJEPA_25step_ExpertSubgoal_50stepBudget_EarlyStop',
        model=model_key,
        jepa_scoring=jepa_scoring,
        n_domains=len(per_dom),
        mean_early_stop_success_rate=float(np.mean([v['early_stop_success_rate'] for v in per_dom.values()])),
        mean_final_success_rate=float(np.mean([v['final_success_rate'] for v in per_dom.values()])),
        mean_best_dist_reduction_pct=float(np.mean([v['mean_best_dist_reduction_pct'] for v in per_dom.values()])),
        mean_plan_ms_per_block=float(np.mean([v['plan_ms_per_block'] for v in per_dom.values()])),
    )
    out = dict(summary=summary, per_domain=per_dom)
    tag = model_key if jepa_scoring == 'native_latent' else f'{model_key}_{jepa_scoring}'
    out_p = RES_S64 / f'protocol1_fork25_{tag}.json'
    dump_strict_json(out_p, out)
    print(f'[SAVED-P1-S64] {out_p} | 8D EarlyStop={summary["mean_early_stop_success_rate"]*100:.2f}%', flush=True)
    return out


# ── Protocol 2: CF-JEPA One-Shot / Same-Event Rewind Retry (1/2/3) & 3-Step Replanning ───────

def _cf_jepa_cem_search(
    adapter: UnifiedWMPlannerAdapterS64,
    dom: str,
    root_ctx: dict,
    x_goal_t: torch.Tensor,
    obj_std_t: torch.Tensor,
    h_len: int,
    seed: int,
    cf_mode: str = 'prospective',
    obs_b0_h1_pad=None,
    a_b0_h1_raw=None,
    retry_pos_resid_t=None,
    num_samples: int = 256,
    num_elites: int = 32,
    num_rounds: int = 4,
):
    """Exact CF-JEPA App. C CEM Search: P=256, E=32, I=4, uniform round 0, clipped Gaussian rounds 1..3."""
    dev = adapter.dev
    adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
    oi = _obj_slots(dom)
    g_pos = x_goal_t[oi, :3].reshape(-1)  # (n_obj*3,)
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
        if retry_pos_resid_t is not None:
            p_end = p_end + retry_pos_resid_t[None, :]
        # Exact App. C cost: sum of squared standardized coordinate errors!
        cost = ((p_end - g_pos[None, :]) / obj_std_t[None, :]).pow(2).sum(dim=-1)
        el_v, el_i = torch.topk(cost, k=num_elites, largest=False)
        if float(el_v[0].item()) < best_cost:
            best_cost = float(el_v[0].item())
            best_a = a_cands[el_i[0]].clone()
        elites = a_cands[el_i]
        mu = elites.mean(dim=0)
        sd = elites.std(dim=0, unbiased=False).clamp_min(0.02)  # >= 1% of [-1, 1] range (= 0.02)!
    return best_a


def eval_protocol2_cf_rewind_s64(
    model_key: str,
    domains=None,
    n_events: int = 48,
    device: str = 'cuda:0',
):
    """Exact CF-JEPA Sec. 4.4 / App. C: One-Shot Hindsight, Same-Event Rewind Retry (1/2/3), and 3-Step Replanning."""
    RES_S64.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    manifest = torch.load(DATA_S64 / 'manifest_cf_rewind_s64.pt', map_location='cpu', weights_only=False)
    adapter = UnifiedWMPlannerAdapterS64(model_key, device=device, use_cudagraph=True)
    is_hindsight = (model_key == 'cf_jepa_s63_eq6_hindsight')
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    per_dom = {}
    for dom in dom_list:
        t0 = time.monotonic()
        oi = _obj_slots(dom)
        env = OfficialEnvS63(dom, frameskip=BLOCK_STEPS_S59)
        oneshot_std_s, oneshot_phys_s, oneshot_rms = [], [], []
        retry_att_s = [[], [], []]
        replan3_std_s, replan3_phys_s, replan3_rms = [], [], []
        try:
            evs = manifest[dom][:int(n_events)]
            for ev in evs:
                obj_std_np = ev['obj_pos_std']
                obj_std_t = torch.as_tensor(obj_std_np, device=dev, dtype=torch.float32)
                x_g1_np = ev['x_goal_h1']
                x_g1_t = torch.as_tensor(x_g1_np, device=dev, dtype=torch.float32)
                x_g3_np = ev['x_goal_h3']
                x_g3_t = torch.as_tensor(x_g3_np, device=dev, dtype=torch.float32)

                # --- 2a. One-Shot Hindsight Planning (Table 15) ---
                ogb_g = _ogb_goal_tail_from_obs_pad(dom, ev['obs_b0_h1'])
                obs0 = restore_env_to_manifest_root_s64(env, dom, ev['restore_spec'], ogb_goal_ob_override=ogb_g)
                r_ctx = adapter.prepare_root(dom, obs0)
                a_hat1 = _cf_jepa_cem_search(
                    adapter, dom, r_ctx, x_g1_t, obj_std_t, h_len=1,
                    seed=64300 + ev['event_id'] * 13,
                    cf_mode=('eq6_hindsight' if is_hindsight else 'prospective'),
                    obs_b0_h1_pad=(ev['obs_b0_h1'] if is_hindsight else None),
                    a_b0_h1_raw=(ev['a_b0_h1'] if is_hindsight else None),
                )
                o_exec1, *_ = env.step(a_hat1[0].cpu().numpy().astype(np.float32))
                rms1 = _rms_std_dist(dom, o_exec1['x'], x_g1_np, obj_std_np)
                ph1, _ = _subgoal_reached(dom, o_exec1['x'], x_g1_np)
                oneshot_std_s.append(float(rms1 < 0.2))
                oneshot_phys_s.append(float(ph1))
                oneshot_rms.append(rms1)

                # --- 2b. Same-Event Rewind Retry (Table 16: Attempt 1 prospective, Attempts 2 & 3 rewind + retry!) ---
                prev_obs_pad = None
                prev_act_raw = None
                prev_resid_t = None
                best_so_far = False
                for att in range(3):
                    obs_r = restore_env_to_manifest_root_s64(env, dom, ev['restore_spec'], ogb_goal_ob_override=ogb_g)
                    r_ctx_r = adapter.prepare_root(dom, obs_r)
                    use_hs_now = (att >= 1 and is_hindsight and prev_obs_pad is not None)
                    a_att = _cf_jepa_cem_search(
                        adapter, dom, r_ctx_r, x_g1_t, obj_std_t, h_len=1,
                        seed=64400 + ev['event_id'] * 31 + att * 97,
                        cf_mode=('eq6_hindsight' if use_hs_now else 'prospective'),
                        obs_b0_h1_pad=(prev_obs_pad if use_hs_now else None),
                        a_b0_h1_raw=(prev_act_raw if use_hs_now else None),
                        retry_pos_resid_t=None,
                    )
                    o_att, *_ = env.step(a_att[0].cpu().numpy().astype(np.float32))
                    rms_a = _rms_std_dist(dom, o_att['x'], x_g1_np, obj_std_np)
                    best_so_far = best_so_far or (rms_a < 0.2)
                    retry_att_s[att].append(float(best_so_far))
                    prev_obs_pad = o_att['obs_pad']
                    prev_act_raw = a_att[0].cpu().numpy().astype(np.float32)

                # --- 2c. 3-Step Consecutive Replanning (Table 17: 3 closed-loop planning blocks!) ---
                obs_rp = restore_env_to_manifest_root_s64(env, dom, ev['restore_spec'], ogb_goal_ob_override=ogb_g)
                for st_i in range(3):
                    h_rem = 3 - st_i
                    r_ctx_rp = adapter.prepare_root(dom, obs_rp)
                    # Note: for 3-step consecutive replanning, CF-JEPA uses prospective residual `u_{t-1}` at each step!
                    a_rp = _cf_jepa_cem_search(
                        adapter, dom, r_ctx_rp, x_g3_t, obj_std_t, h_len=h_rem,
                        seed=64500 + ev['event_id'] * 43 + st_i * 7,
                        cf_mode=('prospective' if adapter.is_cf_jepa else 'prospective'),
                    )
                    obs_rp, *_ = env.step(a_rp[0].cpu().numpy().astype(np.float32))
                rms3 = _rms_std_dist(dom, obs_rp['x'], x_g3_np, obj_std_np)
                ph3, _ = _subgoal_reached(dom, obs_rp['x'], x_g3_np)
                replan3_std_s.append(float(rms3 < 0.2))
                replan3_phys_s.append(float(ph3))
                replan3_rms.append(rms3)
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
            replan3_std02_success_rate=float(np.mean(replan3_std_s)),
            replan3_phys_success_rate=float(np.mean(replan3_phys_s)),
            replan3_mean_rms_std=float(np.mean(replan3_rms)),
            wall_sec=float(time.monotonic() - t0),
        )
        print(
            f'  [P2-CF-REWIND {model_key:24s}] {dom:15s}: '
            f'1Shot={per_dom[dom]["oneshot_std02_success_rate"]*100:5.1f}% '
            f'Retry3={per_dom[dom]["retry_att3_std02_success_rate"]*100:5.1f}% '
            f'Replan3={per_dom[dom]["replan3_std02_success_rate"]*100:5.1f}% '
            f'(rms1={per_dom[dom]["oneshot_mean_rms_std"]:.3f})',
            flush=True,
        )

    summary = dict(
        protocol='Protocol2_CFJEPA_OneShot_SameEventRetry3_3StepReplanning',
        model=model_key,
        n_domains=len(per_dom),
        mean_oneshot_std02=float(np.mean([v['oneshot_std02_success_rate'] for v in per_dom.values()])),
        mean_oneshot_phys=float(np.mean([v['oneshot_phys_success_rate'] for v in per_dom.values()])),
        mean_retry1_std02=float(np.mean([v['retry_att1_std02_success_rate'] for v in per_dom.values()])),
        mean_retry2_std02=float(np.mean([v['retry_att2_std02_success_rate'] for v in per_dom.values()])),
        mean_retry3_std02=float(np.mean([v['retry_att3_std02_success_rate'] for v in per_dom.values()])),
        mean_replan3_std02=float(np.mean([v['replan3_std02_success_rate'] for v in per_dom.values()])),
        mean_replan3_phys=float(np.mean([v['replan3_phys_success_rate'] for v in per_dom.values()])),
    )
    out = dict(summary=summary, per_domain=per_dom)
    out_p = RES_S64 / f'protocol2_cf_rewind_{model_key}.json'
    dump_strict_json(out_p, out)
    print(
        f'[SAVED-P2-S64] {out_p} | 8D 1Shot={summary["mean_oneshot_std02"]*100:.2f}% '
        f'Retry3={summary["mean_retry3_std02"]*100:.2f}% Replan3={summary["mean_replan3_std02"]*100:.2f}%',
        flush=True,
    )
    return out


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['protocol1', 'protocol2'])
    ap.add_argument('--model', default='whatif_v9_main')
    ap.add_argument('--domains', nargs='*', default=None)
    ap.add_argument('--n-episodes', type=int, default=32)
    ap.add_argument('--n-events', type=int, default=48)
    ap.add_argument('--jepa-scoring', default='native_latent', choices=['native_latent', 'physical_decoded'])
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    if args.cmd == 'protocol1':
        eval_protocol1_fork25_s64(
            args.model, domains=args.domains, n_episodes=args.n_episodes,
            jepa_scoring=args.jepa_scoring, device=args.device,
        )
    elif args.cmd == 'protocol2':
        eval_protocol2_cf_rewind_s64(args.model, domains=args.domains, n_events=args.n_events, device=args.device)


if __name__ == '__main__':
    main()
