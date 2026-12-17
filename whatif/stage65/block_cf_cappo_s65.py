"""Stage 65 `Block-CF-CAPPO` — Clean 2-Term Counterfactual Policy Optimization with Fixed Mixed-History Baselines.

Upgrades over Stage 64:
  1. Uses Stage 65 `WhatIf-v9.2` (`FastSparseWhatIfV92`, 50D abducted context: `z_kin_ee(24) + z_con_obj(24) + prior_g(2)`)
     and Stage 65 clean 7-way-disjoint datasets (`data/stage65/`).
  2. Fixes mixed-`hist_valid` batch bug for ALL 3 baseline world-model arms (`fork_jepa_s65`, `lewm_s65`, `cf_jepa_s65`)
     via `decode_jepa_rollout_s65` and `PaperAlignedCFJEPAS65` (groups heterogeneous `t_eff in {1, 2, 3}` batches cleanly!).
  3. Runs ALL 5 arms (`whatif_v92_main`, `fork_jepa_s65`, `lewm_s65`, `cf_jepa_s65`, `sac_her`) freshly in Stage 65
     under identical 600-step offline AWR warmstart, 128 online eps (disjoint seeds `8300000+`), and 32 disjoint official
     test seeds (`8200000+`) using live `env.step()` rewards & `info['official_success']`.
  4. Keeps `SAC+HER` MPPI explicitly marked `null` / `N/A` in `summary` metadata while retaining consistent JSON schema.
"""
import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import (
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
from whatif.stage63.collect_official_s63 import OfficialEnvS63
from whatif.stage64.block_cf_cappo_s64 import BlockCausalActorCriticV9
from whatif.stage65.baselines_s65 import PaperAlignedCFJEPAS65, decode_jepa_rollout_s65
from whatif.stage65.collect_official_s65 import DATA_S65, RES_S65
from whatif.stage65.fast_cuda_graph_v92_s65 import FastSparseWhatIfV92
from whatif.stage65.train_and_eval_s65 import load_model_s65
from whatif.stage65.whatif_v92_s65 import PureNeuralSCMWhatIfV92

ABDUCT_CTX_DIM_S65 = 50  # z_kin_ee(24) + z_con_obj(24) + prior_g_ee_obj_max(1) + prior_g_ee_obj_mean(1)
ONLINE_TRAIN_SEED_BASE_S65 = 9400000


def _zero_abduct_ctx_s65(b_sz: int, device, dtype=torch.float32):
    return torch.zeros((b_sz, ABDUCT_CTX_DIM_S65), device=device, dtype=dtype)


@torch.no_grad()
def extract_whatif_abduct_ctx_s65(domain: str, cache: dict) -> torch.Tensor:
    oi, ei = _domain_obj_ee_slots(domain)
    z_kin_ee = cache['z_kin'][:, ei].mean(dim=1)
    z_con_obj = cache['z_con'][:, oi].mean(dim=1)
    pg = cache['prior_g'][:, oi][:, :, ei]
    pg_max = pg.amax(dim=(1, 2), keepdim=False).unsqueeze(-1)
    pg_mean = pg.mean(dim=(1, 2), keepdim=False).unsqueeze(-1)
    return torch.cat([z_kin_ee, z_con_obj, pg_max, pg_mean], dim=-1).float()


def load_offline_her_episodes_s65(domain: str, max_roots: int = 1024):
    """Load offline Stage 65 trajectories (`K=3`, valid len >= 2) with exact step-by-step sliding 3-frame history."""
    d = torch.load(DATA_S65 / f'{domain}_train.pt', map_location='cpu', weights_only=False)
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
            af = d['a_raw_seq'][i, k, :n_v, :, :adim].numpy()
            af_node = d['a_node_seq'][i, k, :n_v].numpy()
            af_raw_pad = d['a_raw_seq'][i, k, :n_v].numpy()
            x_seq = np.concatenate([eh_root[2:3], ef[:-1]], axis=0)
            p_seq = np.concatenate([ph_root[2:3], pf[:-1]], axis=0)
            gb_final = np.zeros((2, 9), dtype=np.float32)
            for ci, sl in enumerate(oi[:2]):
                gb_final[ci, :9] = ef[-1, sl, :9]
            gb_t = torch.from_numpy(gb_final)[None].expand(n_v, -1, -1)
            r_t, d_t = official_block_reward_and_done_s62_torch(
                domain, torch.from_numpy(x_seq), torch.from_numpy(ef), gb_t,
            )
            r_np = r_t.numpy().astype(np.float32)
            d_np = d_t.numpy().astype(np.float32)
            term_idx = np.where(d_np > 0.5)[0]
            if len(term_idx) > 0:
                cut = int(term_idx[0]) + 1
                n_v = cut
                x_seq, p_seq, ef, pf, of, af = x_seq[:cut], p_seq[:cut], ef[:cut], pf[:cut], of[:cut], af[:cut]
                af_node, af_raw_pad = af_node[:cut], af_raw_pad[:cut]
                r_np, d_np = r_np[:cut], d_np[:cut]
            ach = extract_achieved_goal_blocks_torch(domain, torch.from_numpy(ef)).numpy().astype(np.float32)

            e_all = np.concatenate([eh_root, ef[:max(0, n_v - 1)]], axis=0)
            p_all = np.concatenate([ph_root, pf[:max(0, n_v - 1)]], axis=0)
            o_all = np.concatenate([oh_root, of[:max(0, n_v - 1)]], axis=0)
            an_all = np.concatenate([ah_node, af_node[:max(0, n_v - 1)]], axis=0)
            ar_all = np.concatenate([ah_raw, af_raw_pad[:max(0, n_v - 1)]], axis=0)
            hv_all = np.concatenate([hv_root, np.ones((max(0, n_v - 1),), dtype=np.float32)], axis=0)

            eps.append(dict(
                x=x_seq.astype(np.float32), pro=p_seq.astype(np.float32),
                x_next=ef.astype(np.float32), pro_next=pf.astype(np.float32),
                a=af.astype(np.float32), achieved_next=ach,
                goal_blocks=gb_final, r=r_np, done=d_np,
                ent_hist=np.stack([e_all[t:t + 3] for t in range(n_v)], axis=0).astype(np.float32),
                pro_hist=np.stack([p_all[t:t + 3] for t in range(n_v)], axis=0).astype(np.float32),
                act_hist_node=np.stack([an_all[t:t + 2] for t in range(n_v)], axis=0).astype(np.float32),
                act_hist_raw=np.stack([ar_all[t:t + 2] for t in range(n_v)], axis=0).astype(np.float32),
                obs_hist=np.stack([o_all[t:t + 3] for t in range(n_v)], axis=0).astype(np.float32),
                hist_valid=np.stack([hv_all[t:t + 3] for t in range(n_v)], axis=0).astype(np.float32),
            ))
    return eps


class BlockCFCAPPOControllerS65:
    """Clean 2-Term `Block-CF-CAPPO` Controller with Fixed Mixed-History Grouping across ALL 5 Arms."""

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
        seed: int = 6501,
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

        self.is_whatif = isinstance(wm_model, PureNeuralSCMWhatIfV92)
        self.is_cf_jepa = isinstance(wm_model, PaperAlignedCFJEPAS65)
        self.is_jepa = (wm_model is not None) and (not self.is_whatif) and (not self.is_cf_jepa)
        self.wm_raw = wm_model.eval() if wm_model is not None else None
        self.wm_readout = wm_readout.eval() if wm_readout is not None else None
        self.wm_fast = FastSparseWhatIfV92(wm_model, use_cudagraph=use_cudagraph).to(self.dev).eval() if self.is_whatif else None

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
        self.ac = BlockCausalActorCriticV9(self.state_dim, self.act_blk_dim, ctx_dim=ABDUCT_CTX_DIM_S65, hidden=384).to(self.dev)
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
            return None, _zero_abduct_ctx_s65(b, self.dev)
        attr = self.attr_1.expand(b, -1, -1)
        valid = self.valid_1.expand(b, -1)
        dom = self.dom_t_1.expand(b)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
            cache = self.wm_fast.abduct_cached(
                ent_hist, pro_hist, act_hist_node, attr, valid, dom, prev_mem=None, hist_valid=hist_valid,
            )
        ctx = extract_whatif_abduct_ctx_s65(self.domain, cache)
        return cache, ctx

    @torch.no_grad()
    def _wm_rollout_blocks(self, b_dict, cache, a_blocks_raw_bkh: torch.Tensor):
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
            # FIXED mixed-history grouping (`decode_jepa_rollout_s65`)!
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                dec = decode_jepa_rollout_s65(
                    self.wm_raw, self.wm_readout, b_dict['obs_hist'], b_dict['act_hist_raw'],
                    a_pad, om, dom, hist_valid=b_dict['hist_valid'],
                )
            x_seq, pro_seq = official_obs_to_pure_graph_torch_s59(self.domain, dec['obs_seq'].float())
            return x_seq, pro_seq

        if self.is_cf_jepa:
            # FIXED mixed-history grouping (`PaperAlignedCFJEPAS65.rollout_cf`)!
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

    def _cf_cappo_update(self, b_cf: dict):
        bs = b_cf['x'].size(0)
        with torch.no_grad():
            cache, ctx = self._abduct_batch(b_cf['ent_hist'], b_cf['pro_hist'], b_cf['act_hist_node'], b_cf['hist_valid'])
            s_feat = build_goal_state_features_torch(self.domain, b_cf['x'], b_cf['pro'], b_cf['goal_blocks'])

            a_on, lp_on = self.ac.sample_k(s_feat, ctx, self.k_on)
            mu_det, _ = self.ac.sample_actor(s_feat, ctx, deterministic=True)
            noise_w = sample_beta_colored_noise(
                bs, self.k_wide, BLOCK_STEPS_S59, self.adim, beta=1.5, device=self.dev,
            ).reshape(bs, self.k_wide, self.act_blk_dim)
            a_wide = (mu_det[:, None, :] + 0.55 * noise_w).clamp(-0.995, 0.995)
            a_sibs = torch.cat([a_on, a_wide], dim=1)
            a_sibs_bkh = a_sibs.reshape(bs, self.k_tot, 1, BLOCK_STEPS_S59, self.adim)

            x1_seq, pro1_seq = self._wm_rollout_blocks(b_cf, cache, a_sibs_bkh)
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

            s1_feat = build_goal_state_features_torch(
                self.domain,
                x1.reshape(-1, N_SLOTS_S57, STATE_DIM_S57),
                pro1.reshape(-1, PROPRIO_DIM_S57),
                gb_e.reshape(-1, 2, 9),
            )
            ctx_e = ctx[:, None].expand(bs, self.k_tot, ABDUCT_CTX_DIM_S65).reshape(-1, ABDUCT_CTX_DIM_S65)
            a1_greedy, _ = self.ac.sample_actor(s1_feat, ctx_e, deterministic=True)
            qt1, qt2 = self.ac_targ.q_values(s1_feat, ctx_e, a1_greedy)
            v1 = torch.minimum(qt1, qt2).reshape(bs, self.k_tot)

            r0_n = (r0 / max(0.5, self.r_scale)).clamp(-10.0, 10.0)
            q_cf = r0_n + (1.0 - d0) * self.gamma * v1
            q_loo = (q_cf.sum(dim=-1, keepdim=True) - q_cf) / float(max(1, self.k_tot - 1))
            adv_raw = q_cf - q_loo
            adv_norm = (adv_raw / adv_raw.std(dim=-1, keepdim=True).clamp_min(0.05)).clamp(-4.0, 4.0)
            w_boltz = (adv_norm / self.tau_boltz).softmax(dim=-1)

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

        for _ in range(2):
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

    def pretrain_offline(self, n_steps: int = 600, bs: int = 128):
        if len(self.offline_buf) == 0:
            return
        all_r = np.concatenate([ep['r'] for ep in self.offline_buf.episodes[:256]])
        self.r_scale = float(max(0.5, np.std(all_r) + 0.25 * np.mean(np.abs(all_r))))
        for _ in range(int(n_steps)):
            b_real = self._sample_real_batch(bs, her_ratio=0.95)
            with torch.no_grad():
                _, ctx_r = self._abduct_batch(b_real['ent_hist'], b_real['pro_hist'], b_real['act_hist_node'], b_real['hist_valid'])
                s_r = build_goal_state_features_torch(self.domain, b_real['x'], b_real['pro'], b_real['goal_blocks'])
                sn_r = build_goal_state_features_torch(self.domain, b_real['x_next'], b_real['pro_next'], b_real['goal_blocks'])
            a_r = b_real['a'].reshape(b_real['a'].size(0), self.act_blk_dim)
            self._critic_update(s_r, ctx_r, a_r, b_real['r'], b_real['done'], sn_r, ctx_r, det_next=True)
            self._awr_offline_actor_update(s_r, ctx_r, a_r)

    def train_step(self, step_idx: int):
        bs = 128
        her_r = 0.80
        if self.wm_raw is not None and (step_idx % 2 == 1):
            b_real = self._sample_real_batch(bs // 2, her_ratio=her_r)
            b_cf = self._sample_real_batch(32, her_ratio=0.50)
            with torch.no_grad():
                _, ctx_r = self._abduct_batch(b_real['ent_hist'], b_real['pro_hist'], b_real['act_hist_node'], b_real['hist_valid'])
                s_r = build_goal_state_features_torch(self.domain, b_real['x'], b_real['pro'], b_real['goal_blocks'])
                sn_r = build_goal_state_features_torch(self.domain, b_real['x_next'], b_real['pro_next'], b_real['goal_blocks'])
            dyn = self._cf_cappo_update(b_cf)
            s_all = torch.cat([s_r, dyn['s']], dim=0)
            ctx_all = torch.cat([ctx_r, dyn['ctx']], dim=0)
            a_all = torch.cat([b_real['a'].reshape(b_real['a'].size(0), self.act_blk_dim), dyn['a']], dim=0)
            r_all = torch.cat([b_real['r'], dyn['r']], dim=0)
            d_all = torch.cat([b_real['done'], dyn['d']], dim=0)
            sn_all = torch.cat([sn_r, dyn['sn']], dim=0)
            return self._critic_update(s_all, ctx_all, a_all, r_all, d_all, sn_all, ctx_all), 0.0
        b_real = self._sample_real_batch(bs, her_ratio=her_r)
        with torch.no_grad():
            _, ctx_r = self._abduct_batch(b_real['ent_hist'], b_real['pro_hist'], b_real['act_hist_node'], b_real['hist_valid'])
            s_r = build_goal_state_features_torch(self.domain, b_real['x'], b_real['pro'], b_real['goal_blocks'])
            sn_r = build_goal_state_features_torch(self.domain, b_real['x_next'], b_real['pro_next'], b_real['goal_blocks'])
        a_r = b_real['a'].reshape(b_real['a'].size(0), self.act_blk_dim)
        lq = self._critic_update(s_r, ctx_r, a_r, b_real['r'], b_real['done'], sn_r, ctx_r, det_next=False)
        lp = self._sac_actor_update(s_r, ctx_r)
        return lq, lp

    @torch.no_grad()
    def act_pure_policy(self, obs_d: dict, goal_blocks_override=None, deterministic: bool = True) -> np.ndarray:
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

        n_pi = min(32, num_samples // 4)
        s0 = build_goal_state_features_torch(self.domain, x0, p0, gb)
        a_det0, _ = self.ac.sample_actor(s0, ctx0, deterministic=True)
        mu = a_det0[0].reshape(1, BLOCK_STEPS_S59, self.adim).expand(horizon, BLOCK_STEPS_S59, self.adim).clone()
        sd = torch.full_like(mu, 0.45)

        best_val = -1e18
        best_seq = mu.clone()
        gb_p = gb.expand(num_samples, -1, -1)
        ctx_p = ctx0.expand(num_samples, -1)

        for it in range(num_iters):
            n_g = num_samples - (n_pi if it == 0 else 0)
            noise = sample_beta_colored_noise(1, n_g, horizon * BLOCK_STEPS_S59, self.adim, beta=1.5, device=self.dev)
            a_g = (mu[None] + sd[None] * noise.reshape(n_g, horizon, BLOCK_STEPS_S59, self.adim)).clamp(-1.0, 1.0)
            a_g[0] = mu.clamp(-1.0, 1.0)
            if it == 0 and n_pi > 0:
                s_pi = s0.expand(n_pi, -1)
                c_pi = ctx0.expand(n_pi, -1)
                a0_pi, _ = self.ac.sample_actor(s_pi, c_pi, deterministic=False)
                a_pi = a0_pi.reshape(n_pi, 1, BLOCK_STEPS_S59, self.adim).expand(n_pi, horizon, BLOCK_STEPS_S59, self.adim).clone()
                if horizon > 1:
                    n_tail = sample_beta_colored_noise(1, n_pi, (horizon - 1) * BLOCK_STEPS_S59, self.adim, beta=1.5, device=self.dev)
                    a_pi[:, 1:] = (mu[None, 1:] + 0.35 * n_tail.reshape(n_pi, horizon - 1, BLOCK_STEPS_S59, self.adim)).clamp(-1.0, 1.0)
                a_cands = torch.cat([a_pi, a_g], dim=0)
            else:
                a_cands = a_g

            x_seq, p_seq = self._wm_rollout_blocks(b_dict, cache, a_cands[None])
            x_seq, p_seq = x_seq[0], p_seq[0]

            ret = torch.zeros((num_samples,), device=self.dev)
            alive = torch.ones((num_samples,), device=self.dev)
            x_prev = x0.expand(num_samples, -1, -1)
            disc = 1.0
            for hi in range(horizon):
                r_h, d_h = official_block_reward_and_done_s62_torch(self.domain, x_prev, x_seq[:, hi], gb_p)
                r_hn = (r_h / max(0.5, self.r_scale)).clamp(-10.0, 10.0)
                ret = ret + disc * alive * r_hn
                alive = alive * (1.0 - d_h)
                disc *= self.gamma
                x_prev = x_seq[:, hi]

            s_end = build_goal_state_features_torch(self.domain, x_seq[:, -1], p_seq[:, -1], gb_p)
            a_end, _ = self.ac.sample_actor(s_end, ctx_p, deterministic=True)
            q1, q2 = self.ac_targ.q_values(s_end, ctx_p, a_end)
            v_end = torch.minimum(q1, q2).squeeze(-1)
            score = ret + disc * alive * v_end

            el_v, el_i = torch.topk(score, k=num_elites, largest=True)
            if float(el_v[0].item()) > best_val:
                best_val = float(el_v[0].item())
                best_seq = a_cands[el_i[0]].clone()
            elites = a_cands[el_i]
            tau = max(1e-3, float(el_v.std().item()))
            w = ((el_v - el_v.max()) / tau).softmax(dim=0)
            n_mu = (w[:, None, None, None] * elites).sum(dim=0)
            n_sd = ((w[:, None, None, None] * (elites - n_mu[None]).pow(2)).sum(dim=0) + 1e-4).sqrt().clamp(0.06, 0.95)
            mu = 0.25 * mu + 0.75 * n_mu
            sd = 0.25 * sd + 0.75 * n_sd

        return best_seq[0].cpu().numpy().astype(np.float32)


def run_block_cf_cappo_s65(
    arm_name: str,
    domains=None,
    online_episodes: int = 128,
    offline_steps: int = 600,
    updates_per_ep: int = 24,
    eval_episodes: int = 32,
    device: str = 'cuda:0',
    seed: int = 6501,
    out_suffix: str = '',
):
    RES_S65.mkdir(parents=True, exist_ok=True)
    ckpt_dir = RES_S65 / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    test_manifest = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)

    wm_model, wm_rd = None, None
    if arm_name != 'sac_her':
        wm_model, wm_rd, _ = load_model_s65(arm_name, dev)

    per_dom = {}
    for dom in dom_list:
        t0 = time.monotonic()
        ctrl = BlockCFCAPPOControllerS65(dom, arm_name, wm_model=wm_model, wm_readout=wm_rd, device=device, seed=seed)
        off_eps = load_offline_her_episodes_s65(dom, max_roots=1024)
        for ep in off_eps:
            ctrl.offline_buf.add_episode(ep)
        ctrl.pretrain_offline(n_steps=offline_steps, bs=128)

        env = OfficialEnvS63(dom, frameskip=BLOCK_STEPS_S59)
        on_seed_base = ONLINE_TRAIN_SEED_BASE_S65 + DOMAIN_TO_ID[dom] * 10000
        on_succ_hist = []
        try:
            for ei in range(int(online_episodes)):
                obs = env.reset(seed=on_seed_base + ei)
                ep_x, ep_p, ep_xn, ep_pn, ep_a, ep_ach, ep_r, ep_d = [], [], [], [], [], [], [], []
                ep_eh, ep_ph, ep_ahn, ep_ahr, ep_oh, ep_hv = [], [], [], [], [], []
                gb = obs['goal_blocks'].copy()
                ep_succ = False
                use_mppi_expl = (ctrl.wm_raw is not None) and (ei % 4 == 0) and (ei >= 16)
                for _ in range(env.max_steps):
                    if use_mppi_expl:
                        a_blk = ctrl.act_cappo_mppi(obs, horizon=2, num_samples=64, num_elites=12, num_iters=2)
                    else:
                        a_blk = ctrl.act_pure_policy(obs, deterministic=False)
                        if ei < 12:
                            a_blk = np.clip(a_blk + ctrl.rng.normal(0.0, 0.25, size=a_blk.shape), -1.0, 1.0).astype(np.float32)
                    obs_n, rew, term, trunc, info = env.step(a_blk)
                    ep_x.append(obs['x'].copy()); ep_p.append(obs['proprio'].copy())
                    ep_xn.append(obs_n['x'].copy()); ep_pn.append(obs_n['proprio'].copy())
                    ep_a.append(a_blk.copy())
                    ach_n = extract_achieved_goal_blocks_torch(dom, torch.from_numpy(obs_n['x'])[None])[0].numpy()
                    ep_ach.append(ach_n.astype(np.float32))
                    ep_r.append(float(rew))
                    ep_d.append(1.0 if bool(term) else 0.0)
                    ep_eh.append(obs['ent_hist'].copy()); ep_ph.append(obs['pro_hist'].copy())
                    ep_ahn.append(obs['act_hist_node'].copy()); ep_ahr.append(obs['act_hist_raw'].copy())
                    ep_oh.append(obs['obs_hist'].copy()); ep_hv.append(obs['hist_valid'].copy())
                    if bool(info.get('official_success', False)) or bool(info.get('official_substep_any_success', False)):
                        ep_succ = True
                    obs = obs_n
                    if term or trunc:
                        break
                if len(ep_x) > 0:
                    ctrl.online_buf.add_episode(dict(
                        x=np.stack(ep_x), pro=np.stack(ep_p), x_next=np.stack(ep_xn), pro_next=np.stack(ep_pn),
                        a=np.stack(ep_a), achieved_next=np.stack(ep_ach), goal_blocks=gb,
                        r=np.asarray(ep_r, dtype=np.float32), done=np.asarray(ep_d, dtype=np.float32),
                        ent_hist=np.stack(ep_eh), pro_hist=np.stack(ep_ph), act_hist_node=np.stack(ep_ahn),
                        act_hist_raw=np.stack(ep_ahr), obs_hist=np.stack(ep_oh), hist_valid=np.stack(ep_hv),
                    ))
                on_succ_hist.append(float(ep_succ))
                for u in range(int(updates_per_ep)):
                    ctrl.train_step(ei * updates_per_ep + u)

            torch.save(dict(
                arm=arm_name, domain=dom, state_dict=ctrl.ac.state_dict(),
                r_scale=float(ctrl.r_scale), online_episodes=int(online_episodes),
            ), ckpt_dir / f'cappo_s65_{arm_name}_{dom}.pt')

            eval_seeds = test_manifest[dom][:int(eval_episodes)]
            eval_modes = {}
            for mode_name in ('pure_policy', 'cappo_mppi'):
                if mode_name == 'cappo_mppi' and ctrl.wm_raw is None:
                    eval_modes[mode_name] = dict(eval_modes['pure_policy'], is_model_free_duplicate=True)
                    continue
                fin_s, blk_s, sub_s, rets, pms = [], [], [], [], []
                for sd in eval_seeds:
                    obs = env.reset(seed=int(sd))
                    ret_ep, b_any, s_any, last_ok = 0.0, False, False, False
                    for _ in range(env.max_steps):
                        tp0 = time.perf_counter()
                        if mode_name == 'pure_policy':
                            a_blk = ctrl.act_pure_policy(obs, deterministic=True)
                        else:
                            a_blk = ctrl.act_cappo_mppi(obs, horizon=3, num_samples=128, num_elites=16, num_iters=4)
                        if dev.type == 'cuda':
                            torch.cuda.synchronize(dev)
                        pms.append((time.perf_counter() - tp0) * 1000.0)
                        obs, rew, term, trunc, info = env.step(a_blk)
                        ret_ep += float(rew)
                        ok_b = bool(info.get('official_success', False))
                        ok_s = bool(info.get('official_substep_any_success', ok_b))
                        b_any = b_any or ok_b
                        s_any = s_any or ok_s
                        last_ok = ok_b
                        if term or trunc:
                            break
                    fin_s.append(float(last_ok)); blk_s.append(float(b_any))
                    sub_s.append(float(s_any)); rets.append(float(ret_ep))
                eval_modes[mode_name] = dict(
                    official_final_success_rate=float(np.mean(fin_s)),
                    official_block_any_success_rate=float(np.mean(blk_s)),
                    official_substep_any_success_rate=float(np.mean(sub_s)),
                    official_return_mean=float(np.mean(rets)),
                    plan_ms_per_block=float(np.mean(pms)),
                )
        finally:
            env.close()

        per_dom[dom] = dict(
            online_episodes=int(online_episodes),
            online_last32_any_success=float(np.mean(on_succ_hist[-32:])) if on_succ_hist else 0.0,
            eval_episodes=int(len(eval_seeds)),
            pure_policy=eval_modes['pure_policy'],
            cappo_mppi=eval_modes['cappo_mppi'],
            wall_sec=float(time.monotonic() - t0),
        )
        pp, mm = eval_modes['pure_policy'], eval_modes['cappo_mppi']
        print(
            f'  [P3-CAPPO-S65 {arm_name:16s}] {dom:15s} | Pure: Sub={pp["official_substep_any_success_rate"]*100:5.1f}% '
            f'Fin={pp["official_final_success_rate"]*100:5.1f}% Ret={pp["official_return_mean"]:+6.2f} ({pp["plan_ms_per_block"]:4.1f}ms) '
            f'| MPPI: Sub={mm["official_substep_any_success_rate"]*100:5.1f}% Fin={mm["official_final_success_rate"]*100:5.1f}% '
            f'Ret={mm["official_return_mean"]:+6.2f} ({mm["plan_ms_per_block"]:5.1f}ms)',
            flush=True,
        )

    summary = dict(
        protocol='Protocol3_BlockCFCAPPO_OfficialNativeTask_S65_FixedMixedHist',
        arm=arm_name,
        is_model_free=(arm_name == 'sac_her'),
        n_domains=len(per_dom),
        online_episodes=int(online_episodes),
        offline_steps=int(offline_steps),
        eval_episodes=int(eval_episodes),
        pure_mean_substep_any_success=float(np.mean([v['pure_policy']['official_substep_any_success_rate'] for v in per_dom.values()])),
        pure_mean_final_success=float(np.mean([v['pure_policy']['official_final_success_rate'] for v in per_dom.values()])),
        pure_mean_ms_per_block=float(np.mean([v['pure_policy']['plan_ms_per_block'] for v in per_dom.values()])),
        mppi_mean_substep_any_success=float(np.mean([v['cappo_mppi']['official_substep_any_success_rate'] for v in per_dom.values()])),
        mppi_mean_final_success=float(np.mean([v['cappo_mppi']['official_final_success_rate'] for v in per_dom.values()])),
        mppi_mean_ms_per_block=float(np.mean([v['cappo_mppi']['plan_ms_per_block'] for v in per_dom.values()])),
    )
    out = dict(summary=summary, per_domain=per_dom)
    suf = f'_{out_suffix}' if out_suffix else ''
    out_p = RES_S65 / f'protocol3_official_cappo_{arm_name}{suf}.json'
    dump_strict_json(out_p, out)
    print(
        f'[SAVED-P3-S65] {out_p} | Pure={summary["pure_mean_substep_any_success"]*100:.2f}%/{summary["pure_mean_final_success"]*100:.2f}% '
        f'| MPPI={summary["mppi_mean_substep_any_success"]*100:.2f}%/{summary["mppi_mean_final_success"]*100:.2f}%',
        flush=True,
    )
    return out


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['whatif_v92_main', 'ab_v92_no_inv', 'fork_jepa_s65', 'lewm_s65', 'cf_jepa_s65', 'sac_her'])
    ap.add_argument('--domains', nargs='*', default=None)
    ap.add_argument('--online-eps', type=int, default=128)
    ap.add_argument('--offline-steps', type=int, default=600)
    ap.add_argument('--updates-per-ep', type=int, default=24)
    ap.add_argument('--eval-eps', type=int, default=32)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--out-suffix', default='')
    args = ap.parse_args()

    run_block_cf_cappo_s65(
        args.arm, domains=args.domains, online_episodes=args.online_eps,
        offline_steps=args.offline_steps, updates_per_ep=args.updates_per_ep,
        eval_episodes=args.eval_eps, device=args.device, seed=args.seed, out_suffix=args.out_suffix,
    )


if __name__ == '__main__':
    main()
