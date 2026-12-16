"""Stage 64 Phase 2: `Block-CF-CAPPO` — Clean 2-Term Shared-Context Counterfactual-Advantage Policy Optimization
for 5-Substep Independent Native Action Blocks with CUDA-Graph-Accelerated `WhatIf-v9`.

Clean ICML-Mainline Design (upgraded from simple `wo_online` CF-CAPPO — ZERO energy heuristic, ZERO hand-crafted
harm probability, ZERO ad-hoc frontier shaping; live evaluation uses 100% official simulator `env.step()` rewards & success):
  1. Goal-Conditioned Causal-Graph Block Actor-Critic (`BlockCausalActorCriticV9`):
     - Reads current entity+proprio+goal features AND (for WhatIf-v9) abducted physics/graph context
       `(z_kin, z_con, prior_g_ee_obj)` directly from Pillar 1 (`abduct_cached(..., prev_mem=None)`).
     - Outputs a squashed Gaussian `TanhNormal` over full 5-substep independent native action blocks
       `a_blk in [-1, 1]^{5 x adim}` + Twin-Q critic `Q_1, Q_2(s, a_blk, g)`.
  2. Shared-Context `K`-Sibling Counterfactual Advantage Update:
     - Single root abduction -> parallel `K=16` candidate action blocks (`8` on-policy + `8` temporally colored
       exploration) rolled out in ONE batched `FastSparseWhatIfV9` CUDA Graph pass (`H_cf=1` block).
     - Official 5-substep block reward/done function (`official_block_reward_and_done_s62_torch`: analytical for
       OGBench sparse 0/1; endpoint approximation for Fetch/PushT/CW) + HER Twin-Q terminal bootstrap:
         `Q_cf(s, a_k, g) = r_0_norm + alive_0 * gamma * min(Q_targ_1, Q_targ_2)(s_1, ctx, pi_det(s_1, ctx))`
     - Exact Leave-One-Out Counterfactual Advantage in the SAME abducted world:
         `adv_raw = Q_cf(s, a_k, g) - mean_{j!=k} Q_cf(s, a_j, g)`
         `A_cf(s, a_k, g) = clip(adv_raw / max(std_j(adv_raw), 0.05), -4, 4)`
     - Clean 2-Term Policy Loss (`L_Boltz + beta_clip * L_Clip - alpha_ent * H(pi)`):
         `L_Boltz = -sum_k softmax(A_cf / tau) * log pi(a_k | s, g, z)`
         `L_Clip  = -mean_{k in on} min(rho_k * A_cf, clip(rho_k, 1-eps, 1+eps) * A_cf)`
  3. Supports ALL 4 World Models (`whatif_v9_main`, `fork_jepa_s63`, `lewm_s63`, `cf_jepa_s63`) + `sac_her`
     under identical offline/online budgets, identical HER buffers, and identical official simulator evaluation!
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    STATE_DIM_S57,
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
from whatif.stage60.causal_tdmpc_s60 import (
    _domain_obj_ee_slots,
    build_goal_state_features_torch,
    extract_achieved_goal_blocks_torch,
)
from whatif.stage62.causal_tdmpc_s62 import HERReplayBufferS62
from whatif.stage62.official_rewards_s62 import (
    dump_strict_json,
    official_block_reward_and_done_s62_torch,
)
from whatif.stage63.baselines_s63 import (
    PaperAlignedCFJEPAS63,
    decode_jepa_rollout_s63,
)
from whatif.stage63.collect_official_s63 import DATA_S63, OfficialEnvS63
from whatif.stage63.fast_cuda_graph_v9_s63 import FastSparseWhatIfV9
from whatif.stage63.train_and_eval_s63 import load_model_s63
from whatif.stage63.whatif_v9_s63 import PureNeuralSCMWhatIfV9

DATA_S64 = ROOT / 'data/stage64'
RES_S64 = ROOT / 'results/stage64'

ABDUCT_CTX_DIM_S64 = 34  # z_kin_ee(16) + z_con_obj(16) + prior_g_ee_obj_max(1) + prior_g_ee_obj_mean(1)
ONLINE_TRAIN_SEED_BASE_S64 = 8300000


def _zero_abduct_ctx(b_sz: int, device, dtype=torch.float32):
    return torch.zeros((b_sz, ABDUCT_CTX_DIM_S64), device=device, dtype=dtype)


@torch.no_grad()
def extract_whatif_abduct_ctx_s64(domain: str, cache: dict) -> torch.Tensor:
    """Extract compact 34D causal-physics context `(z_kin_ee, z_con_obj, prior_g_stats)` from `WhatIf-v9.abduct_cached`."""
    oi, ei = _domain_obj_ee_slots(domain)
    z_kin_ee = cache['z_kin'][:, ei].mean(dim=1)         # (B, 16)
    z_con_obj = cache['z_con'][:, oi].mean(dim=1)        # (B, 16)
    pg = cache['prior_g'][:, oi][:, :, ei]               # (B, n_obj, n_ee)
    pg_max = pg.amax(dim=(1, 2), keepdim=False).unsqueeze(-1)
    pg_mean = pg.mean(dim=(1, 2), keepdim=False).unsqueeze(-1)
    return torch.cat([z_kin_ee, z_con_obj, pg_max, pg_mean], dim=-1).float()


class BlockCausalActorCriticV9(nn.Module):
    """Goal-Conditioned Causal-Graph Actor-Critic for 5-Substep Independent Native Action Blocks."""

    def __init__(self, state_dim: int, act_blk_dim: int, ctx_dim: int = ABDUCT_CTX_DIM_S64, hidden: int = 384):
        super().__init__()
        self.state_dim = int(state_dim)
        self.act_blk_dim = int(act_blk_dim)
        self.ctx_dim = int(ctx_dim)

        in_pi = self.state_dim + self.ctx_dim
        self.actor_net = nn.Sequential(
            nn.Linear(in_pi, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        self.mu_head = nn.Linear(hidden, act_blk_dim)
        self.log_std_head = nn.Linear(hidden, act_blk_dim)
        nn.init.normal_(self.mu_head.weight, std=1e-2)
        nn.init.zeros_(self.mu_head.bias)
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.constant_(self.log_std_head.bias, -0.45)

        in_q = self.state_dim + self.ctx_dim + act_blk_dim
        self.q1 = nn.Sequential(
            nn.Linear(in_q, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_q, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def _dist(self, s_feat: torch.Tensor, ctx: torch.Tensor):
        h = self.actor_net(torch.cat([s_feat, ctx], dim=-1))
        mu = 2.6 * torch.tanh(self.mu_head(h) / 2.6)
        log_std = self.log_std_head(h).clamp(-2.8, 0.20)
        return Normal(mu, log_std.exp()), mu, log_std

    def sample_actor(self, s_feat: torch.Tensor, ctx: torch.Tensor, deterministic: bool = False):
        dist, mu, _ = self._dist(s_feat, ctx)
        u = mu if deterministic else dist.rsample()
        a = torch.tanh(u)
        logp = (dist.log_prob(u) - torch.log((1.0 - a.square()).clamp_min(1e-6))).sum(dim=-1, keepdim=True)
        return a, logp

    def sample_k(self, s_feat: torch.Tensor, ctx: torch.Tensor, k: int):
        """Sample `k` independent action blocks per state: returns `a: (B, K, D_a)` & `logp: (B, K)`."""
        dist, _, _ = self._dist(s_feat, ctx)
        u = dist.rsample((int(k),)).transpose(0, 1)  # (B, K, D_a)
        a = torch.tanh(u)
        logp = (dist.log_prob(u.transpose(0, 1)).transpose(0, 1) - torch.log((1.0 - a.square()).clamp_min(1e-6))).sum(dim=-1)
        return a, logp

    def log_prob_actions(self, s_feat: torch.Tensor, ctx: torch.Tensor, a_blk: torch.Tensor):
        """Evaluate exact squashed-Gaussian `log pi(a_blk | s, g, ctx)` and Gaussian entropy for `(B, K, D_a)`."""
        dist, mu, log_std = self._dist(s_feat, ctx)
        a_cl = a_blk.clamp(-0.999, 0.999)
        u = 0.5 * (torch.log1p(a_cl) - torch.log1p(-a_cl))  # atanh
        if a_cl.ndim == 3:
            # Broadcast (B, 1, D_a) against (B, K, D_a)
            d3 = Normal(mu.unsqueeze(1), log_std.exp().unsqueeze(1))
            lp = (d3.log_prob(u) - torch.log((1.0 - a_cl.square()).clamp_min(1e-6))).sum(dim=-1)
        else:
            lp = (dist.log_prob(u) - torch.log((1.0 - a_cl.square()).clamp_min(1e-6))).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        return lp, ent

    def q_values(self, s_feat: torch.Tensor, ctx: torch.Tensor, a_blk: torch.Tensor):
        inp = torch.cat([s_feat, ctx, a_blk], dim=-1)
        return self.q1(inp), self.q2(inp)


def load_offline_her_episodes_s64(domain: str, max_roots: int = 1024):
    """Load offline Stage 63 trajectories (`K=3`, valid len >= 2) with sliding 3-frame history and `official_block_reward_and_done_s62_torch` labels."""
    d = torch.load(DATA_S63 / f'{domain}_train.pt', map_location='cpu', weights_only=False)
    adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
    n_tot = len(d['domain_id'])
    oi, _ = _domain_obj_ee_slots(domain)
    idx_roots = np.linspace(0, n_tot - 1, min(n_tot, max_roots)).round().astype(int)
    eps = []

    for i in idx_roots:
        eh_root = d['ent_hist'][i].numpy()
        ph_root = d['pro_hist'][i].numpy()
        ah_node = d['act_hist_node'][i].numpy()
        ah_raw = d['act_hist_raw'][i].numpy()
        oh_root = d['obs_hist'][i].numpy()
        hv_root = d['hist_valid'][i].numpy()
        for k in range(3):
            v = d['valid_step_fut'][i, k].numpy()
            n_v = int((v > 0.5).sum())
            if n_v < 2:
                continue
            ef = d['ent_fut'][i, k, :n_v].numpy()
            pf = d['pro_fut'][i, k, :n_v].numpy()
            of = d['obs_fut'][i, k, :n_v].numpy()
            af_raw_full = d['a_raw_seq'][i, k, :n_v].numpy()
            af_node_full = d['a_node_seq'][i, k, :n_v].numpy()
            af = af_raw_full[:, :, :adim].reshape(n_v, BLOCK_STEPS_S59 * adim)
            x_seq = np.concatenate([eh_root[2:3], ef[:-1]], axis=0)
            p_seq = np.concatenate([ph_root[2:3], pf[:-1]], axis=0)
            ach = np.zeros((n_v, 2, 9), dtype=np.float32)
            for ci, s in enumerate(oi[:2]):
                ach[:, ci, :9] = ef[:, s, :9]
            gb_final = ach[-1].copy()
            with torch.no_grad():
                r_off, d_off = official_block_reward_and_done_s62_torch(
                    domain,
                    torch.from_numpy(x_seq), torch.from_numpy(ef),
                    torch.from_numpy(np.repeat(gb_final[None], n_v, axis=0)),
                    prev_pro=torch.from_numpy(p_seq), cur_pro=torch.from_numpy(pf),
                )
            r_np = r_off.numpy().astype(np.float32)
            d_np = d_off.numpy().astype(np.float32)
            term_idxs = np.where(d_np > 0.5)[0]
            if len(term_idxs) > 0:
                end_len = int(term_idxs[0]) + 1
                x_seq, p_seq, ef, pf, of, af_raw_full, af_node_full, af, ach, r_np, d_np = (
                    x_seq[:end_len], p_seq[:end_len], ef[:end_len], pf[:end_len], of[:end_len],
                    af_raw_full[:end_len], af_node_full[:end_len], af[:end_len], ach[:end_len],
                    r_np[:end_len], d_np[:end_len],
                )
                n_v = end_len

            # Exact sliding 3-frame state & 2-block action history aligned with every transition t in 0..n_v-1!
            e_all = np.concatenate([eh_root, ef], axis=0)
            p_all = np.concatenate([ph_root, pf], axis=0)
            o_all = np.concatenate([oh_root, of], axis=0)
            an_all = np.concatenate([ah_node, af_node_full], axis=0)
            ar_all = np.concatenate([ah_raw, af_raw_full], axis=0)
            hv_all = np.concatenate([hv_root, np.ones((n_v,), dtype=np.float32)], axis=0)
            eh_sl = np.stack([e_all[t:t + 3] for t in range(n_v)], axis=0).astype(np.float32)
            ph_sl = np.stack([p_all[t:t + 3] for t in range(n_v)], axis=0).astype(np.float32)
            oh_sl = np.stack([o_all[t:t + 3] for t in range(n_v)], axis=0).astype(np.float32)
            ahn_sl = np.stack([an_all[t:t + 2] for t in range(n_v)], axis=0).astype(np.float32)
            ahr_sl = np.stack([ar_all[t:t + 2] for t in range(n_v)], axis=0).astype(np.float32)
            hv_sl = np.stack([hv_all[t:t + 3] for t in range(n_v)], axis=0).astype(np.float32)

            eps.append(dict(
                x=x_seq.astype(np.float32), pro=p_seq.astype(np.float32),
                x_next=ef.astype(np.float32), pro_next=pf.astype(np.float32),
                a=af.astype(np.float32), achieved_next=ach,
                goal_blocks=gb_final, r=r_np, done=d_np,
                ent_hist=eh_sl, pro_hist=ph_sl, act_hist_node=ahn_sl,
                act_hist_raw=ahr_sl, obs_hist=oh_sl, hist_valid=hv_sl,
            ))
    return eps


class BlockCFCAPPOControllerS64:
    """Upgraded `Block-CF-CAPPO` Controller supporting `WhatIf-v9` (CUDA Graph), `Fork-JEPA`, `LeWM`, `CF-JEPA`, and `SAC+HER`."""

    def __init__(
        self,
        domain: str,
        arm_name: str,
        wm_model=None,
        wm_readout=None,
        device: str = 'cuda:0',
        gamma: float = 0.96,
        lr: float = 3e-4,
        k_on: int = 8,
        k_wide: int = 8,
        tau_boltz: float = 0.25,
        beta_clip: float = 0.35,
        use_cudagraph: bool = True,
        seed: int = 6401,
    ):
        self.domain = str(domain)
        self.arm_name = str(arm_name)
        self.dev = torch.device(device)
        self.gamma = float(gamma)
        self.adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
        self.act_blk_dim = BLOCK_STEPS_S59 * self.adim
        self.obs_dim = int(OFFICIAL_SPEC_S59[domain]['obs_dim'])
        self.dom_id = int(DOMAIN_TO_ID[domain])
        self.k_on = int(k_on)
        self.k_wide = int(k_wide)
        self.k_tot = self.k_on + self.k_wide
        self.tau_boltz = float(tau_boltz)
        self.beta_clip = float(beta_clip)
        self.rng = np.random.default_rng(int(seed) + self.dom_id * 101)

        torch.manual_seed(int(seed) + self.dom_id * 17)
        if self.dev.type == 'cuda':
            torch.cuda.manual_seed_all(int(seed) + self.dom_id * 17)

        self.is_whatif = isinstance(wm_model, PureNeuralSCMWhatIfV9)
        self.is_cf_jepa = isinstance(wm_model, PaperAlignedCFJEPAS63)
        self.is_jepa = (wm_model is not None) and (not self.is_whatif) and (not self.is_cf_jepa)
        self.wm_raw = wm_model.eval() if wm_model is not None else None
        self.wm_readout = wm_readout.eval() if wm_readout is not None else None
        if self.is_whatif:
            self.wm_fast = FastSparseWhatIfV9(wm_model, use_cudagraph=use_cudagraph).to(self.dev).eval()
        else:
            self.wm_fast = None

        # Static domain metadata
        env0 = OfficialEnvS63(domain, frameskip=BLOCK_STEPS_S59)
        o0 = env0.reset(seed=0)
        env0.close()
        self.role_1 = torch.as_tensor(o0['role'], device=self.dev, dtype=torch.float32)[None]
        self.parts_1 = torch.as_tensor(o0['parts'], device=self.dev, dtype=torch.float32)[None]
        self.pmask_1 = torch.as_tensor(o0['part_mask'], device=self.dev, dtype=torch.float32)[None]
        self.obs_mask_1 = torch.as_tensor(o0['obs_mask'], device=self.dev, dtype=torch.float32)[None]
        self.attr_1, self.valid_1 = extract_attr_s57(dict(role=self.role_1, parts=self.parts_1, part_mask=self.pmask_1))
        self.dom_t_1 = torch.tensor([self.dom_id], device=self.dev, dtype=torch.long)

        dummy_s = build_goal_state_features_torch(
            domain,
            torch.zeros((1, N_SLOTS_S57, STATE_DIM_S57), device=self.dev),
            torch.zeros((1, PROPRIO_DIM_S57), device=self.dev),
            torch.zeros((1, 2, 9), device=self.dev),
        )
        self.state_dim = int(dummy_s.shape[-1])
        self.ac = BlockCausalActorCriticV9(self.state_dim, self.act_blk_dim, ctx_dim=ABDUCT_CTX_DIM_S64, hidden=384).to(self.dev)
        self.ac_targ = copy.deepcopy(self.ac).eval()

        self.opt_actor = torch.optim.AdamW(
            list(self.ac.actor_net.parameters()) + list(self.ac.mu_head.parameters()) + list(self.ac.log_std_head.parameters()),
            lr=lr, weight_decay=1e-4,
        )
        self.opt_critic = torch.optim.AdamW(
            list(self.ac.q1.parameters()) + list(self.ac.q2.parameters()),
            lr=lr, weight_decay=1e-4,
        )
        self.alpha_ent = 0.04
        self.r_scale = 1.0

        self.online_buf = HERReplayBufferS62(domain, max_episodes=1024)
        self.offline_buf = HERReplayBufferS62(domain, max_episodes=4096)

    @torch.no_grad()
    def _abduct_batch(self, ent_hist, pro_hist, act_hist_node, hist_valid):
        b = ent_hist.size(0)
        if not self.is_whatif:
            return None, _zero_abduct_ctx(b, self.dev)
        attr = self.attr_1.expand(b, -1, -1)
        valid = self.valid_1.expand(b, -1)
        dom = self.dom_t_1.expand(b)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
            cache = self.wm_fast.abduct_cached(
                ent_hist, pro_hist, act_hist_node, attr, valid, dom, prev_mem=None, hist_valid=hist_valid,
            )
        ctx = extract_whatif_abduct_ctx_s64(self.domain, cache)
        return cache, ctx

    @torch.no_grad()
    def _wm_rollout_blocks(self, b_dict, cache, a_blocks_raw_bkh: torch.Tensor):
        """Roll out `a_blocks_raw_bkh: (B, K, H, 5, adim)` through the active world model -> `(pose, pro)`."""
        b, k, h_len = a_blocks_raw_bkh.shape[:3]
        if self.is_whatif:
            a_np = a_blocks_raw_bkh.detach().cpu().numpy()
            a_node = torch.from_numpy(block_raw_to_pure_graph_node_action(self.domain, a_np)).to(self.dev, dtype=torch.float32)
            attr = self.attr_1.expand(b, -1, -1)
            valid = self.valid_1.expand(b, -1)
            dom = self.dom_t_1.expand(b)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                out = self.wm_fast.rollout_from_cache(
                    b_dict['x'], b_dict['pro'], a_node, attr, valid, dom, cache, gate_soft=0.25,
                )
            return out['pose'].float(), out['proprio'].float()

        a_pad_np, _ = pad_act_block_s57(a_blocks_raw_bkh.detach().cpu().numpy(), self.adim, flat=False)
        a_pad = torch.from_numpy(a_pad_np).to(self.dev, dtype=torch.float32)
        om = self.obs_mask_1.expand(b, -1)
        dom = self.dom_t_1.expand(b)
        if self.is_jepa:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                dec = decode_jepa_rollout_s63(
                    self.wm_raw, self.wm_readout, b_dict['obs_hist'], b_dict['act_hist_raw'],
                    a_pad, om, dom, hist_valid=b_dict['hist_valid'],
                )
            x_seq, pro_seq = official_obs_to_pure_graph_torch_s59(self.domain, dec['obs_seq'].float())
            return x_seq, pro_seq

        if self.is_cf_jepa:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                out = self.wm_raw.rollout_cf(
                    b_dict['obs_hist'], b_dict['act_hist_raw'], a_pad, om, dom,
                    hist_valid=b_dict['hist_valid'], mode='prospective',
                )
            x_seq, pro_seq = official_obs_to_pure_graph_torch_s59(self.domain, out['obs_seq'].float())
            return x_seq, pro_seq

        raise RuntimeError(f'No world model attached to arm {self.arm_name}')

    @torch.no_grad()
    def _sample_real_batch(self, bs: int, her_ratio: float = 0.80):
        """Exact Stage 62 Bug #7 fix: stratified 75% online / 25% offline real replay once online_buf >= 32."""
        if len(self.online_buf) < 32:
            if len(self.offline_buf) > 0:
                return self.offline_buf.sample_batch(bs, her_ratio=max(her_ratio, 0.90), device=self.dev, rng=self.rng)
            return self.online_buf.sample_batch(bs, her_ratio=her_ratio, device=self.dev, rng=self.rng)
        if len(self.offline_buf) == 0:
            return self.online_buf.sample_batch(bs, her_ratio=her_ratio, device=self.dev, rng=self.rng)
        n_on = int(round(0.75 * bs))
        n_off = bs - n_on
        b1 = self.online_buf.sample_batch(n_on, her_ratio=her_ratio, device=self.dev, rng=self.rng)
        b2 = self.offline_buf.sample_batch(n_off, her_ratio=0.90, device=self.dev, rng=self.rng)
        return {k: torch.cat([b1[k], b2[k]], dim=0) for k in b1.keys()}

    def _critic_update(self, s_feat, ctx, a_blk, r, done, sn_feat, ctx_n, det_next: bool = False):
        r_norm = (r / max(0.5, self.r_scale)).clamp(-10.0, 10.0)
        with torch.no_grad():
            an, logpn = self.ac.sample_actor(sn_feat, ctx_n, deterministic=det_next)
            qt1, qt2 = self.ac_targ.q_values(sn_feat, ctx_n, an)
            v_next = torch.minimum(qt1, qt2) - (0.0 if det_next else self.alpha_ent * logpn)
            y = r_norm + (1.0 - done) * self.gamma * v_next
        q1, q2 = self.ac.q_values(s_feat, ctx, a_blk)
        loss_q = F.smooth_l1_loss(q1, y) + F.smooth_l1_loss(q2, y)
        self.opt_critic.zero_grad(set_to_none=True)
        loss_q.backward()
        torch.nn.utils.clip_grad_norm_(list(self.ac.q1.parameters()) + list(self.ac.q2.parameters()), 5.0)
        self.opt_critic.step()
        with torch.no_grad():
            for p, pt in zip(self.ac.parameters(), self.ac_targ.parameters()):
                pt.data.mul_(0.99).add_(p.data, alpha=0.01)
        return float(loss_q.item())

    def _awr_offline_actor_update(self, s_feat, ctx, a_beh):
        """In-support Advantage-Weighted Regression warmstart on offline Stage 63 trajectories (zero OOD Q-blowup!)."""
        with torch.no_grad():
            a_pi, _ = self.ac.sample_actor(s_feat, ctx, deterministic=True)
            q_pi = torch.minimum(*self.ac_targ.q_values(s_feat, ctx, a_pi))
            q_beh = torch.minimum(*self.ac_targ.q_values(s_feat, ctx, a_beh))
            adv = (q_beh - q_pi).clamp(-5.0, 5.0)
            w_awr = torch.exp(2.0 * adv).clamp(0.05, 10.0)
        _, mu, _ = self.ac._dist(s_feat, ctx)
        a_pred = torch.tanh(mu)
        loss_pi = (w_awr * (a_pred - a_beh).pow(2).mean(dim=-1, keepdim=True)).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(self.ac.parameters(), 2.0)
        self.opt_actor.step()
        return float(loss_pi.item())

    def _sac_actor_update(self, s_feat, ctx):
        a_pi, logp = self.ac.sample_actor(s_feat, ctx, deterministic=False)
        q1, q2 = self.ac.q_values(s_feat, ctx, a_pi)
        loss_pi = (self.alpha_ent * logp - torch.minimum(q1, q2)).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(self.ac.parameters(), 2.0)
        self.opt_actor.step()
        return float(loss_pi.item())

    def _block_cf_cappo_update(self, b_cf: dict):
        """Clean 2-Term Shared-Context `Block-CF-CAPPO` Policy Update + Dyna Counterfactual Critic Update."""
        bs = b_cf['x'].size(0)
        with torch.no_grad():
            cache, ctx = self._abduct_batch(b_cf['ent_hist'], b_cf['pro_hist'], b_cf['act_hist_node'], b_cf['hist_valid'])
            s_feat = build_goal_state_features_torch(self.domain, b_cf['x'], b_cf['pro'], b_cf['goal_blocks'])

            # Sample K = k_on + k_wide counterfactual sibling action blocks in the SAME abducted world!
            a_on, lp_on = self.ac.sample_k(s_feat, ctx, self.k_on)  # (B, k_on, D_a)
            mu_det, _ = self.ac.sample_actor(s_feat, ctx, deterministic=True)  # (B, D_a)
            noise_w = sample_beta_colored_noise(
                bs, self.k_wide, BLOCK_STEPS_S59, self.adim, beta=1.5, device=self.dev,
            ).reshape(bs, self.k_wide, self.act_blk_dim)
            a_wide = (mu_det[:, None, :] + 0.55 * noise_w).clamp(-0.995, 0.995)
            a_sibs = torch.cat([a_on, a_wide], dim=1)  # (B, K, D_a)
            a_sibs_bkh = a_sibs.reshape(bs, self.k_tot, 1, BLOCK_STEPS_S59, self.adim)

            # Roll out Block 1 across all K siblings in ONE batched world-model pass!
            x1_seq, pro1_seq = self._wm_rollout_blocks(b_cf, cache, a_sibs_bkh)  # (B, K, 1, 7, 18), (B, K, 1, 24)
            x1 = x1_seq[:, :, 0]
            pro1 = pro1_seq[:, :, 0]

            x0_e = b_cf['x'][:, None].expand(bs, self.k_tot, N_SLOTS_S57, STATE_DIM_S57)
            p0_e = b_cf['pro'][:, None].expand(bs, self.k_tot, PROPRIO_DIM_S57)
            gb_e = b_cf['goal_blocks'][:, None].expand(bs, self.k_tot, 2, 9)

            r0, d0 = official_block_reward_and_done_s62_torch(
                self.domain,
                x0_e.reshape(-1, N_SLOTS_S57, STATE_DIM_S57),
                x1.reshape(-1, N_SLOTS_S57, STATE_DIM_S57),
                gb_e.reshape(-1, 2, 9),
                prev_pro=p0_e.reshape(-1, PROPRIO_DIM_S57),
                cur_pro=pro1.reshape(-1, PROPRIO_DIM_S57),
            )
            r0 = r0.reshape(bs, self.k_tot)
            d0 = d0.reshape(bs, self.k_tot)

            # Terminal Twin-Q value bootstrap V_targ(s_1, g, ctx) using predicted `pro1` (Bug #3 fixed!)
            s1_feat = build_goal_state_features_torch(
                self.domain,
                x1.reshape(-1, N_SLOTS_S57, STATE_DIM_S57),
                pro1.reshape(-1, PROPRIO_DIM_S57),
                gb_e.reshape(-1, 2, 9),
            )
            ctx_e = ctx[:, None].expand(bs, self.k_tot, ABDUCT_CTX_DIM_S64).reshape(-1, ABDUCT_CTX_DIM_S64)
            a1_greedy, _ = self.ac.sample_actor(s1_feat, ctx_e, deterministic=True)
            qt1, qt2 = self.ac_targ.q_values(s1_feat, ctx_e, a1_greedy)
            v1 = torch.minimum(qt1, qt2).reshape(bs, self.k_tot)

            # Exact Shared-Context Counterfactual Q (r_scale normalized!) & Leave-One-Out Advantage
            r0_n = (r0 / max(0.5, self.r_scale)).clamp(-10.0, 10.0)
            q_cf = r0_n + (1.0 - d0) * self.gamma * v1
            q_loo = (q_cf.sum(dim=-1, keepdim=True) - q_cf) / float(max(1, self.k_tot - 1))
            adv_raw = q_cf - q_loo
            adv_norm = (adv_raw / adv_raw.std(dim=-1, keepdim=True).clamp_min(0.05)).clamp(-4.0, 4.0)
            w_boltz = (adv_norm / self.tau_boltz).softmax(dim=-1)

            # Select best + 1 random counterfactual imagined transition per root for Dyna critic batch!
            best_idx = q_cf.argmax(dim=-1)
            ar = torch.arange(bs, device=self.dev)
            rand_idx = torch.randint(0, self.k_tot, (bs,), device=self.dev)
            dyn_s = torch.cat([s_feat, s_feat], dim=0)
            dyn_ctx = torch.cat([ctx, ctx], dim=0)
            dyn_a = torch.cat([a_sibs[ar, best_idx], a_sibs[ar, rand_idx]], dim=0)
            dyn_r = torch.cat([r0[ar, best_idx], r0[ar, rand_idx]], dim=0).unsqueeze(-1)
            dyn_d = torch.cat([d0[ar, best_idx], d0[ar, rand_idx]], dim=0).unsqueeze(-1)
            s1_2d = s1_feat.reshape(bs, self.k_tot, -1)
            dyn_sn = torch.cat([s1_2d[ar, best_idx], s1_2d[ar, rand_idx]], dim=0)

        # Clean 2-Term Block-CF-CAPPO Policy Update: Boltzmann Counterfactual M-step + Clipped Trust Region!
        for _ep in range(2):
            lp_new, ent = self.ac.log_prob_actions(s_feat, ctx, a_sibs)
            loss_boltz = -(w_boltz * lp_new).sum(dim=-1).mean()
            ratio_on = (lp_new[:, :self.k_on] - lp_on).exp()
            adv_on = adv_norm[:, :self.k_on]
            loss_clip = -torch.minimum(ratio_on * adv_on, ratio_on.clamp(0.8, 1.2) * adv_on).mean()
            loss_pi = loss_boltz + self.beta_clip * loss_clip - (0.015 * self.alpha_ent) * ent.mean()
            self.opt_actor.zero_grad(set_to_none=True)
            loss_pi.backward()
            torch.nn.utils.clip_grad_norm_(self.ac.parameters(), 2.0)
            self.opt_actor.step()

        return dict(s=dyn_s, ctx=dyn_ctx, a=dyn_a, r=dyn_r, d=dyn_d, sn=dyn_sn)

    def train_step(self, do_cf_cappo: bool = True, offline_awr: bool = False):
        bs = 128
        her_r = 0.95 if offline_awr else 0.80
        if offline_awr:
            b_real = self._sample_real_batch(bs, her_ratio=her_r)
            with torch.no_grad():
                _, ctx_r = self._abduct_batch(b_real['ent_hist'], b_real['pro_hist'], b_real['act_hist_node'], b_real['hist_valid'])
                s_r = build_goal_state_features_torch(self.domain, b_real['x'], b_real['pro'], b_real['goal_blocks'])
                sn_r = build_goal_state_features_torch(self.domain, b_real['x_next'], b_real['pro_next'], b_real['goal_blocks'])
            self._critic_update(s_r, ctx_r, b_real['a'], b_real['r'], b_real['done'], sn_r, ctx_r, det_next=True)
            self._awr_offline_actor_update(s_r, ctx_r, b_real['a'])
        elif self.wm_raw is not None and do_cf_cappo:
            # Exact stratified 75/25 online/offline real half (`48 online + 16 offline = 64`) + `64` CF-imagined = `128`!
            b_real = self._sample_real_batch(bs // 2, her_ratio=her_r)
            b_cf = self._sample_real_batch(32, her_ratio=0.50)
            with torch.no_grad():
                _, ctx_r = self._abduct_batch(b_real['ent_hist'], b_real['pro_hist'], b_real['act_hist_node'], b_real['hist_valid'])
                s_r = build_goal_state_features_torch(self.domain, b_real['x'], b_real['pro'], b_real['goal_blocks'])
                sn_r = build_goal_state_features_torch(self.domain, b_real['x_next'], b_real['pro_next'], b_real['goal_blocks'])
            dyn = self._block_cf_cappo_update(b_cf)
            s_all = torch.cat([s_r, dyn['s']], dim=0)
            ctx_all = torch.cat([ctx_r, dyn['ctx']], dim=0)
            a_all = torch.cat([b_real['a'], dyn['a']], dim=0)
            r_all = torch.cat([b_real['r'], dyn['r']], dim=0)
            d_all = torch.cat([b_real['done'], dyn['d']], dim=0)
            sn_all = torch.cat([sn_r, dyn['sn']], dim=0)
            self._critic_update(s_all, ctx_all, a_all, r_all, d_all, sn_all, ctx_all)
        else:
            # Stratified real Twin-Q + SAC actor update (`96 online + 32 offline = 128`)
            b_real = self._sample_real_batch(bs, her_ratio=her_r)
            with torch.no_grad():
                _, ctx_r = self._abduct_batch(b_real['ent_hist'], b_real['pro_hist'], b_real['act_hist_node'], b_real['hist_valid'])
                s_r = build_goal_state_features_torch(self.domain, b_real['x'], b_real['pro'], b_real['goal_blocks'])
                sn_r = build_goal_state_features_torch(self.domain, b_real['x_next'], b_real['pro_next'], b_real['goal_blocks'])
            self._critic_update(s_r, ctx_r, b_real['a'], b_real['r'], b_real['done'], sn_r, ctx_r)
            self._sac_actor_update(s_r, ctx_r)

    @torch.no_grad()
    def act_pure_policy(self, obs_d: dict, goal_blocks_override=None, deterministic: bool = True) -> np.ndarray:
        """Zero-Search `Block-CF-CAPPO` Pure Policy action."""
        x = torch.as_tensor(obs_d['x'], device=self.dev, dtype=torch.float32)[None]
        pro = torch.as_tensor(obs_d['proprio'], device=self.dev, dtype=torch.float32)[None]
        gb_src = goal_blocks_override if goal_blocks_override is not None else obs_d['goal_blocks']
        gb = torch.as_tensor(gb_src, device=self.dev, dtype=torch.float32)[None]
        eh = torch.as_tensor(obs_d['ent_hist'], device=self.dev, dtype=torch.float32)[None]
        ph = torch.as_tensor(obs_d['pro_hist'], device=self.dev, dtype=torch.float32)[None]
        ahn = torch.as_tensor(obs_d['act_hist_node'], device=self.dev, dtype=torch.float32)[None]
        hv = torch.as_tensor(obs_d['hist_valid'], device=self.dev, dtype=torch.float32)[None]
        _, ctx = self._abduct_batch(eh, ph, ahn, hv)
        s = build_goal_state_features_torch(self.domain, x, pro, gb)
        a_flat, _ = self.ac.sample_actor(s, ctx, deterministic=deterministic)
        return a_flat[0].reshape(BLOCK_STEPS_S59, self.adim).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def act_cappo_mppi(
        self, obs_d: dict, goal_blocks_override=None,
        horizon: int = 3, num_samples: int = 128, num_elites: int = 16, num_iters: int = 4,
    ) -> np.ndarray:
        """Policy-Guided Counterfactual MPPI (`Block-CF-CAPPO + CF-MPPI`) scoring rollouts with `official_block_reward_and_done_s62_torch` + Twin-Q terminal value."""
        if self.wm_raw is None:
            return self.act_pure_policy(obs_d, goal_blocks_override=goal_blocks_override, deterministic=True)

        x0 = torch.as_tensor(obs_d['x'], device=self.dev, dtype=torch.float32)[None]
        p0 = torch.as_tensor(obs_d['proprio'], device=self.dev, dtype=torch.float32)[None]
        gb_src = goal_blocks_override if goal_blocks_override is not None else obs_d['goal_blocks']
        gb = torch.as_tensor(gb_src, device=self.dev, dtype=torch.float32)[None]
        b_dict = dict(
            x=x0, pro=p0,
            ent_hist=torch.as_tensor(obs_d['ent_hist'], device=self.dev, dtype=torch.float32)[None],
            pro_hist=torch.as_tensor(obs_d['pro_hist'], device=self.dev, dtype=torch.float32)[None],
            act_hist_node=torch.as_tensor(obs_d['act_hist_node'], device=self.dev, dtype=torch.float32)[None],
            act_hist_raw=torch.as_tensor(obs_d['act_hist_raw'], device=self.dev, dtype=torch.float32)[None],
            obs_hist=torch.as_tensor(obs_d['obs_hist'], device=self.dev, dtype=torch.float32)[None],
            hist_valid=torch.as_tensor(obs_d['hist_valid'], device=self.dev, dtype=torch.float32)[None],
        )
        cache, ctx0 = self._abduct_batch(b_dict['ent_hist'], b_dict['pro_hist'], b_dict['act_hist_node'], b_dict['hist_valid'])

        # Roll out `Block-CF-CAPPO` prior policy to initialize MPPI mean (20% actor proposals + 80% colored MPPI)
        s0 = build_goal_state_features_torch(self.domain, x0, p0, gb)
        a_pi0, _ = self.ac.sample_actor(s0, ctx0, deterministic=True)
        mean = a_pi0.reshape(1, BLOCK_STEPS_S59, self.adim).expand(horizon, BLOCK_STEPS_S59, self.adim).clone()
        std = torch.full_like(mean, 0.45)

        n_pi = max(8, num_samples // 5)
        n_cem = num_samples - n_pi
        best_ret = -1e9
        best_a0 = mean[0].clone()

        for it in range(num_iters):
            noise = sample_beta_colored_noise(
                1, n_cem, horizon * BLOCK_STEPS_S59, self.adim, beta=1.5, device=self.dev,
            ).reshape(n_cem, horizon, BLOCK_STEPS_S59, self.adim)
            a_cem = (mean[None] + std[None] * noise).clamp(-1.0, 1.0)
            a_pi_k, _ = self.ac.sample_k(s0, ctx0, n_pi)
            a_pi_seq = a_pi_k[0].reshape(n_pi, 1, BLOCK_STEPS_S59, self.adim).expand(n_pi, horizon, BLOCK_STEPS_S59, self.adim).clone()
            if horizon > 1:
                a_pi_seq[:, 1:] = (a_pi_seq[:, 1:] + 0.25 * torch.randn_like(a_pi_seq[:, 1:])).clamp(-1.0, 1.0)
            a_all = torch.cat([a_pi_seq, a_cem], dim=0)[None]  # (1, P, H, 5, adim)

            pose_seq, pro_seq = self._wm_rollout_blocks(b_dict, cache, a_all)  # (1, P, H, 7, 18), (1, P, H, 24)
            p_seq = pose_seq[0]   # (P, H, 7, 18)
            pr_seq = pro_seq[0]   # (P, H, 24)
            prev_x = torch.cat([x0.expand(num_samples, -1, -1)[:, None], p_seq[:, :-1]], dim=1)
            prev_pr = torch.cat([p0.expand(num_samples, -1)[:, None], pr_seq[:, :-1]], dim=1)
            gb_ph = gb.expand(num_samples, -1, -1)[:, None].expand(num_samples, horizon, 2, 9)

            r_ph, d_ph = official_block_reward_and_done_s62_torch(
                self.domain,
                prev_x.reshape(-1, N_SLOTS_S57, STATE_DIM_S57),
                p_seq.reshape(-1, N_SLOTS_S57, STATE_DIM_S57),
                gb_ph.reshape(-1, 2, 9),
                prev_pro=prev_pr.reshape(-1, PROPRIO_DIM_S57),
                cur_pro=pr_seq.reshape(-1, PROPRIO_DIM_S57),
            )
            r_ph = r_ph.reshape(num_samples, horizon)
            d_ph = d_ph.reshape(num_samples, horizon)

            # Exact upstream termination mask (Stage 62 Bug #6!) + r_scale matched to Twin-Q critic!
            alive = torch.ones((num_samples,), device=self.dev)
            ret = torch.zeros((num_samples,), device=self.dev)
            disc = 1.0
            r_ph_n = (r_ph / max(0.5, self.r_scale)).clamp(-10.0, 10.0)
            for hi in range(horizon):
                ret = ret + alive * disc * r_ph_n[:, hi]
                alive = alive * (1.0 - d_ph[:, hi])
                disc *= self.gamma

            # Terminal Twin-Q bootstrap using predicted terminal proprio (Bug #3!)
            sf_end = build_goal_state_features_torch(self.domain, p_seq[:, -1], pr_seq[:, -1], gb.expand(num_samples, -1, -1))
            ctx_end = ctx0.expand(num_samples, -1)
            a_end, _ = self.ac.sample_actor(sf_end, ctx_end, deterministic=True)
            qt1, qt2 = self.ac_targ.q_values(sf_end, ctx_end, a_end)
            ret = ret + alive * disc * torch.minimum(qt1, qt2).squeeze(-1)

            top_vals, top_idx = torch.topk(ret, k=num_elites)
            if float(top_vals[0].item()) > best_ret:
                best_ret = float(top_vals[0].item())
                best_a0 = a_all[0, top_idx[0], 0].clone()

            elites = a_all[0, top_idx]  # (E, H, 5, adim)
            w = ((top_vals - top_vals.max()) / max(0.08, float(top_vals.std().item()))).softmax(dim=0)
            new_mean = (w[:, None, None, None] * elites).sum(dim=0)
            new_std = ((w[:, None, None, None] * (elites - new_mean[None]).pow(2)).sum(dim=0) + 1e-4).sqrt().clamp(0.08, 0.70)
            mean = 0.30 * mean + 0.70 * new_mean
            std = 0.30 * std + 0.70 * new_std

        return best_a0.cpu().numpy().astype(np.float32)


def run_block_cf_cappo_domain_s64(
    domain: str,
    arm_name: str,
    wm_model=None,
    wm_readout=None,
    online_episodes: int = 128,
    offline_steps: int = 600,
    n_eval: int = 32,
    device: str = 'cuda:0',
    save_ckpt: bool = True,
):
    """Train `Block-CF-CAPPO` (or baseline arm) on `domain` and evaluate on Official Native Task (Protocol 3)."""
    t0 = time.monotonic()
    ctrl = BlockCFCAPPOControllerS64(domain, arm_name, wm_model=wm_model, wm_readout=wm_readout, device=device)

    # 1. Pre-load offline Stage 63 trajectories with exact official rewards & terminations + calibrate `r_scale`
    off_eps = load_offline_her_episodes_s64(domain, max_roots=1024)
    for ep in off_eps:
        ctrl.offline_buf.add_episode(ep)
    b0_cal = ctrl.offline_buf.sample_batch(min(512, max(64, len(ctrl.offline_buf))), her_ratio=0.95, device=ctrl.dev, rng=ctrl.rng)
    ctrl.r_scale = max(0.5, float(b0_cal['r'].abs().mean().item()))
    for _st in range(int(offline_steps)):
        ctrl.train_step(do_cf_cappo=False, offline_awr=True)

    # 2. Online closed-loop interaction (`online_episodes` on disjoint seeds `8300000+`)
    env = OfficialEnvS63(domain, frameskip=BLOCK_STEPS_S59)
    max_blks = int(OFFICIAL_SPEC_S59[domain]['max_steps'])
    try:
        for ei in range(int(online_episodes)):
            seed = ONLINE_TRAIN_SEED_BASE_S64 + ctrl.dom_id * 10000 + ei
            obs = env.reset(seed=seed)
            xs, pros, xns, prons, acts, achs, rs, ds = [], [], [], [], [], [], [], []
            ehs, phs, ahns, ahrs, ohs, hvs = [], [], [], [], [], []
            expl_std = max(0.06, 0.22 * (1.0 - float(ei) / float(max(1, online_episodes))))
            for bi in range(max_blks):
                if (wm_model is not None) and (ei >= 8) and (ei % 2 == 0):
                    a_blk = ctrl.act_cappo_mppi(obs, horizon=3, num_samples=96, num_elites=12, num_iters=3)
                    a_blk = np.clip(a_blk + ctrl.rng.normal(0.0, 0.5 * expl_std, size=a_blk.shape), -1.0, 1.0).astype(np.float32)
                else:
                    a_blk = ctrl.act_pure_policy(obs, deterministic=False)
                    a_blk = np.clip(a_blk + ctrl.rng.normal(0.0, expl_std, size=a_blk.shape), -1.0, 1.0).astype(np.float32)

                obs_n, rew, term, trunc, info = env.step(a_blk)
                xs.append(obs['x'].copy())
                pros.append(obs['proprio'].copy())
                xns.append(obs_n['x'].copy())
                prons.append(obs_n['proprio'].copy())
                acts.append(a_blk.reshape(-1).copy())
                ach_n = extract_achieved_goal_blocks_torch(
                    domain, torch.from_numpy(obs_n['x'])[None],
                )[0].numpy()
                achs.append(ach_n)
                rs.append(float(rew))
                ds.append(float(term))
                ehs.append(obs['ent_hist'].copy())
                phs.append(obs['pro_hist'].copy())
                ahns.append(obs['act_hist_node'].copy())
                ahrs.append(obs['act_hist_raw'].copy())
                ohs.append(obs['obs_hist'].copy())
                hvs.append(obs['hist_valid'].copy())
                obs = obs_n
                if term or trunc:
                    break

            ctrl.online_buf.add_episode(dict(
                x=np.stack(xs), pro=np.stack(pros), x_next=np.stack(xns), pro_next=np.stack(prons),
                a=np.stack(acts), achieved_next=np.stack(achs), goal_blocks=obs['goal_blocks'].copy(),
                r=np.asarray(rs, dtype=np.float32), done=np.asarray(ds, dtype=np.float32),
                ent_hist=np.stack(ehs), pro_hist=np.stack(phs), act_hist_node=np.stack(ahns),
                act_hist_raw=np.stack(ahrs), obs_hist=np.stack(ohs), hist_valid=np.stack(hvs),
            ))
            n_upd = 24
            for ui in range(n_upd):
                ctrl.train_step(do_cf_cappo=(wm_model is not None and (ui % 2 == 1)), offline_awr=False)

        # 3. Evaluate on Fixed Held-Out Official Task Test Manifest (`8200000+`, ZERO seed overlap!)
        man = torch.load(DATA_S64 / 'manifest_official_task_s64.pt', map_location='cpu', weights_only=False)
        eval_seeds = man[domain][:int(n_eval)]

        def _eval_mode(use_mppi: bool):
            fin_s, blk_s, sub_s, rets, plan_ms = [], [], [], [], []
            for sd in eval_seeds:
                obs = env.reset(seed=int(sd))
                ep_ret, any_blk, any_sub, last_s = 0.0, False, False, False
                for _bi in range(max_blks):
                    tp0 = time.perf_counter()
                    if use_mppi and wm_model is not None:
                        a_blk = ctrl.act_cappo_mppi(obs, horizon=3, num_samples=128, num_elites=16, num_iters=4)
                    else:
                        a_blk = ctrl.act_pure_policy(obs, deterministic=True)
                    if ctrl.dev.type == 'cuda':
                        torch.cuda.synchronize(ctrl.dev)
                    plan_ms.append((time.perf_counter() - tp0) * 1000.0)
                    obs, rew, term, trunc, info = env.step(a_blk)
                    ep_ret += float(rew)
                    b_succ = bool(float(info.get('official_success', 0.0)) > 0.5)
                    s_succ = bool(float(info.get('official_substep_any_success', info.get('official_success', 0.0))) > 0.5)
                    any_blk = any_blk or b_succ
                    any_sub = any_sub or s_succ
                    last_s = b_succ
                    if term or trunc:
                        break
                fin_s.append(float(last_s))
                blk_s.append(float(any_blk))
                sub_s.append(float(any_sub))
                rets.append(float(ep_ret))
            return dict(
                official_final_success_rate=float(np.mean(fin_s)),
                official_block_any_success_rate=float(np.mean(blk_s)),
                official_substep_any_success_rate=float(np.mean(sub_s)),
                official_return_mean=float(np.mean(rets)),
                plan_ms_per_block=float(np.mean(plan_ms)),
            )

        res_pure = _eval_mode(use_mppi=False)
        res_mppi = _eval_mode(use_mppi=True) if wm_model is not None else res_pure
    finally:
        env.close()

    if save_ckpt:
        ckpt_dir = RES_S64 / 'checkpoints'
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(dict(
            domain=domain, arm=arm_name, state_dict={k: v.cpu() for k, v in ctrl.ac.state_dict().items()},
        ), ckpt_dir / f'cappo_s64_{arm_name}_{domain}.pt')

    out = dict(
        domain=domain,
        arm=arm_name,
        online_episodes=int(online_episodes),
        offline_steps=int(offline_steps),
        n_eval=int(len(eval_seeds)),
        wall_sec=float(time.monotonic() - t0),
        pure_policy=res_pure,
        cappo_mppi=res_mppi,
    )
    print(
        f'  [BLOCK-CF-CAPPO {arm_name:18s}] {domain:15s}: '
        f'Pure(SubAny={res_pure["official_substep_any_success_rate"]*100:5.1f}% Fin={res_pure["official_final_success_rate"]*100:5.1f}% {res_pure["plan_ms_per_block"]:4.1f}ms) | '
        f'MPPI(SubAny={res_mppi["official_substep_any_success_rate"]*100:5.1f}% Fin={res_mppi["official_final_success_rate"]*100:5.1f}% {res_mppi["plan_ms_per_block"]:5.1f}ms) '
        f'[{out["wall_sec"]:.0f}s]',
        flush=True,
    )
    return out


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='whatif_v9_main', choices=['whatif_v9_main', 'fork_jepa_s63', 'lewm_s63', 'cf_jepa_s63', 'sac_her'])
    ap.add_argument('--domains', nargs='*', default=list(OFFICIAL_DOMAINS_S54))
    ap.add_argument('--online-episodes', type=int, default=128)
    ap.add_argument('--offline-steps', type=int, default=600)
    ap.add_argument('--n-eval', type=int, default=32)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    RES_S64.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    if args.arm == 'sac_her':
        m, rd = None, None
    else:
        m, rd, _ = load_model_s63(args.arm, dev)

    per_dom = {}
    for dom in args.domains:
        per_dom[dom] = run_block_cf_cappo_domain_s64(
            dom, args.arm, wm_model=m, wm_readout=rd,
            online_episodes=args.online_episodes, offline_steps=args.offline_steps,
            n_eval=args.n_eval, device=args.device,
        )

    summary = dict(
        arm=args.arm,
        n_domains=len(per_dom),
        online_episodes=int(args.online_episodes),
        offline_steps=int(args.offline_steps),
        pure_policy_mean_substep_any=float(np.mean([v['pure_policy']['official_substep_any_success_rate'] for v in per_dom.values()])),
        pure_policy_mean_final=float(np.mean([v['pure_policy']['official_final_success_rate'] for v in per_dom.values()])),
        pure_policy_mean_ms=float(np.mean([v['pure_policy']['plan_ms_per_block'] for v in per_dom.values()])),
        cappo_mppi_mean_substep_any=float(np.mean([v['cappo_mppi']['official_substep_any_success_rate'] for v in per_dom.values()])),
        cappo_mppi_mean_final=float(np.mean([v['cappo_mppi']['official_final_success_rate'] for v in per_dom.values()])),
        cappo_mppi_mean_ms=float(np.mean([v['cappo_mppi']['plan_ms_per_block'] for v in per_dom.values()])),
    )
    out = dict(summary=summary, per_domain=per_dom)
    out_p = Path(args.out) if args.out else (RES_S64 / f'protocol3_official_cappo_{args.arm}.json')
    dump_strict_json(out_p, out)
    print(f'[SAVED-P3-S64] {out_p}', flush=True)


if __name__ == '__main__':
    main()
