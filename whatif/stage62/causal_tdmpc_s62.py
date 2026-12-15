"""Stage 62 Bug-Fixed Track B Official-Task Controller (`Causal-TDMPC-S62`).

Fixes ALL FIVE Track B audit bugs identified in `background_audit_20261215_032342_report.json` cleanly
without modifying Stage 60 files:
  - Audit Bug #3: Uses predicted denormalized `pro_seq` from `FastSparseWhatIfV86` for Dyna next-states
    and terminal Q (matching JEPA's predicted `pro_seq`; NEVER freezes `t=0` proprio!).
  - Audit Bug #4: Computes exact goal-conditioned `(r, done)` for offline HER episodes (`goal_blocks = ach[-1]`)
    via `official_block_reward_and_done_s62_torch` and truncates after first `done=1` (ZERO zeroed placeholders!).
  - Audit Bug #5: Uses `official_block_reward_and_done_s62_torch` across HER relabeling, Dyna imagination,
    and Prior-Guided MPPI planning (exact CausalWorld 5-step telescoping sum `0.04*progress + 0.20*overlap`,
    fixing the 25x progress / 5x overlap timescale bug!).
  - Audit Bug #6: Enforces exact upstream termination mask `alive_h = cumprod(1 - done)` in Prior-Guided MPPI
    planning (`ret = sum_h alive_h * gamma^h * r_h + alive_H * gamma^H * V_term`) and exact upstream `done`
    in HER relabeling & Dyna imagination across ALL domains (both OGBench AND PushT!).
  - Audit Bug #7: Uses exact stratified 75/25 online/offline real sampling (`48 online + 16 offline = 64 real`
    + `64 imagined = 128`) on Dyna update steps instead of slicing `b[:64]` (which took 100% online!).
"""
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID
from whatif.stage57.official_py310_worker_s57 import (
    ACT_DIM_NODE_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    STATE_DIM_S57,
)
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.official_envs_s59 import (
    BLOCK_STEPS_S59,
    OFFICIAL_SPEC_S59,
    block_raw_to_pure_graph_node_action,
    official_obs_to_pure_graph_torch_s59,
    pad_act_block_s57,
)
from whatif.stage59.fork_jepa_s59 import decode_rollout_with_readout_s59
from whatif.stage60.causal_mppi_diff_s60 import sample_beta_colored_noise
from whatif.stage60.causal_tdmpc_s60 import (
    OFFICIAL_TEST_SEEDS_S60,
    OFFICIAL_TRAIN_SEED_BASE,
    GoalEntityActorCriticS60,
    _domain_obj_ee_slots,
    build_goal_state_features_torch,
    extract_achieved_goal_blocks_torch,
)
from whatif.stage62.fast_whatif_v86_s62 import FastSparseWhatIfV86
from whatif.stage62.official_rewards_s62 import (
    OfficialEnvS62,
    official_block_reward_and_done_s62_torch,
)
from whatif.stage62.whatif_v86_s62 import PureNeuralSCMWhatIfV86


class HERReplayBufferS62:
    """Episode replay buffer with Stage 62 exact 5-substep HER reward AND termination relabeling (Bugs #5 & #6)."""

    def __init__(self, domain: str, max_episodes: int = 4096):
        self.domain = str(domain)
        self.max_episodes = int(max_episodes)
        self.episodes = []

    def add_episode(self, ep_dict):
        if len(ep_dict['x']) == 0:
            return
        self.episodes.append(ep_dict)
        if len(self.episodes) > self.max_episodes:
            self.episodes.pop(0)

    def __len__(self):
        return len(self.episodes)

    def sample_batch(self, batch_size: int, her_ratio: float = 0.80, device='cuda', rng=None):
        if rng is None:
            rng = np.random.default_rng()
        n_ep = len(self.episodes)
        ep_idxs = rng.integers(0, n_ep, size=batch_size)
        use_her_flags = rng.random(size=batch_size) < float(her_ratio)

        xs, pros, xns, prons, acts, gbs, rews, dones = [], [], [], [], [], [], [], []
        ent_hists, pro_hists, act_hists_node, act_hists_raw, obs_hists, hist_valids = [], [], [], [], [], []
        for bi in range(batch_size):
            ep = self.episodes[int(ep_idxs[bi])]
            T = len(ep['x'])
            t = int(rng.integers(0, T))
            xs.append(ep['x'][t])
            pros.append(ep['pro'][t])
            xns.append(ep['x_next'][t])
            prons.append(ep['pro_next'][t])
            acts.append(ep['a'][t])
            ent_hists.append(ep['ent_hist'][t])
            pro_hists.append(ep['pro_hist'][t])
            act_hists_node.append(ep['act_hist_node'][t])
            act_hists_raw.append(ep['act_hist_raw'][t])
            obs_hists.append(ep['obs_hist'][t])
            hist_valids.append(ep['hist_valid'][t])

            if use_her_flags[bi]:
                t_fut = int(rng.integers(t, T))
                gbs.append(ep['achieved_next'][t_fut])
                rews.append(0.0)
                dones.append(0.0)
            else:
                gbs.append(ep['goal_blocks'])
                rews.append(float(ep['r'][t]))
                dones.append(float(ep['done'][t]))

        dev = torch.device(device)
        x_t = torch.as_tensor(np.stack(xs), device=dev, dtype=torch.float32)
        pro_t = torch.as_tensor(np.stack(pros), device=dev, dtype=torch.float32)
        xn_t = torch.as_tensor(np.stack(xns), device=dev, dtype=torch.float32)
        pron_t = torch.as_tensor(np.stack(prons), device=dev, dtype=torch.float32)
        a_t = torch.as_tensor(np.stack(acts), device=dev, dtype=torch.float32)
        gb_t = torch.as_tensor(np.stack(gbs), device=dev, dtype=torch.float32)
        r_real = torch.as_tensor(np.asarray(rews, dtype=np.float32), device=dev)
        d_real = torch.as_tensor(np.asarray(dones, dtype=np.float32), device=dev)
        is_her = torch.as_tensor(use_her_flags, device=dev, dtype=torch.bool)

        # Exact Stage 62 5-substep official reward + upstream termination flag (fixes Bugs #5 & #6!)
        r_her, d_her = official_block_reward_and_done_s62_torch(
            self.domain, x_t, xn_t, gb_t, prev_pro=pro_t, cur_pro=pron_t,
        )
        r_out = torch.where(is_her, r_her, r_real).unsqueeze(-1)
        d_out = torch.where(is_her, d_her, d_real).unsqueeze(-1)

        return dict(
            x=x_t, pro=pro_t, x_next=xn_t, pro_next=pron_t, a=a_t, goal_blocks=gb_t, r=r_out, done=d_out,
            ent_hist=torch.as_tensor(np.stack(ent_hists), device=dev, dtype=torch.float32),
            pro_hist=torch.as_tensor(np.stack(pro_hists), device=dev, dtype=torch.float32),
            act_hist_node=torch.as_tensor(np.stack(act_hists_node), device=dev, dtype=torch.float32),
            act_hist_raw=torch.as_tensor(np.stack(act_hists_raw), device=dev, dtype=torch.float32),
            obs_hist=torch.as_tensor(np.stack(obs_hists), device=dev, dtype=torch.float32),
            hist_valid=torch.as_tensor(np.stack(hist_valids), device=dev, dtype=torch.float32),
        )


def load_offline_her_episodes_s62(domain: str, data_dir: Path):
    """Load offline Stage 59 training trajectories with EXACT goal-conditioned `(r, done)` labels (fixes Bug #4!)."""
    d = torch.load(data_dir / f'{domain}_train.pt', map_location='cpu', weights_only=False)
    adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
    N = len(d['domain_id'])
    oi, _ = _domain_obj_ee_slots(domain)
    eps = []

    for i in range(0, N, 2):  # Same 768 roots x 4 branches budget as Stage 60!
        eh_root = d['ent_hist'][i].numpy()       # (3, 7, 18)
        ph_root = d['pro_hist'][i].numpy()       # (3, 24)
        ah_node = d['act_hist_node'][i].numpy()  # (2, 5, 7, 10)
        ah_raw = d['act_hist_raw'][i].numpy()    # (2, 5, 9)
        oh_root = d['obs_hist'][i].numpy()       # (3, 84)
        hv_root = d['hist_valid'][i].numpy()     # (3,)
        for k in range(4):
            v = d['valid_step_fut'][i, k].numpy()
            n_v = int((v > 0.5).sum())
            if n_v < 2:
                continue
            ef = d['ent_fut'][i, k, :n_v].numpy()       # (T, 7, 18)
            pf = d['pro_fut'][i, k, :n_v].numpy()       # (T, 24)
            af = d['a_raw_seq'][i, k, :n_v, :, :adim].numpy().reshape(n_v, BLOCK_STEPS_S59 * adim)
            x_seq = np.concatenate([eh_root[2:3], ef[:-1]], axis=0)
            p_seq = np.concatenate([ph_root[2:3], pf[:-1]], axis=0)
            ach = np.zeros((n_v, 2, 9), dtype=np.float32)
            for ci, s in enumerate(oi[:2]):
                ach[:, ci, :9] = ef[:, s, :9]

            gb_final = ach[-1].copy()
            # Compute EXACT official block rewards & termination flags for `goal_blocks = ach[-1]` (Bug #4 FIXED!)
            with torch.no_grad():
                r_off, d_off = official_block_reward_and_done_s62_torch(
                    domain,
                    torch.from_numpy(x_seq),
                    torch.from_numpy(ef),
                    torch.from_numpy(np.repeat(gb_final[None], n_v, axis=0)),
                    prev_pro=torch.from_numpy(p_seq),
                    cur_pro=torch.from_numpy(pf),
                )
            r_np = r_off.numpy().astype(np.float32)
            d_np = d_off.numpy().astype(np.float32)
            # Respect upstream early termination: truncate trajectory cleanly after first `done == 1.0`!
            term_idxs = np.where(d_np > 0.5)[0]
            if len(term_idxs) > 0:
                end_len = int(term_idxs[0]) + 1
                x_seq, p_seq, ef, pf, af, ach, r_np, d_np = (
                    x_seq[:end_len], p_seq[:end_len], ef[:end_len], pf[:end_len],
                    af[:end_len], ach[:end_len], r_np[:end_len], d_np[:end_len],
                )
                n_v = end_len

            eh_arr = np.repeat(eh_root[None], n_v, axis=0)
            ph_arr = np.repeat(ph_root[None], n_v, axis=0)
            ahn_arr = np.repeat(ah_node[None], n_v, axis=0)
            ahr_arr = np.repeat(ah_raw[None], n_v, axis=0)
            oh_arr = np.repeat(oh_root[None], n_v, axis=0)
            hv_arr = np.repeat(hv_root[None], n_v, axis=0)
            eps.append(dict(
                x=x_seq.astype(np.float32), pro=p_seq.astype(np.float32),
                x_next=ef.astype(np.float32), pro_next=pf.astype(np.float32),
                a=af.astype(np.float32), achieved_next=ach,
                goal_blocks=gb_final, r=r_np, done=d_np,
                ent_hist=eh_arr, pro_hist=ph_arr, act_hist_node=ahn_arr,
                act_hist_raw=ahr_arr, obs_hist=oh_arr, hist_valid=hv_arr,
            ))
    return eps


class CausalTDMPCControllerS62:
    """Stage 62 Bug-Fixed Track B Official-Task Controller (`Causal-TDMPC` / `SAC+HER` / `JEPA+TDMPC`)."""

    def __init__(
        self,
        domain: str,
        arm_name: str,
        wm_model=None,
        wm_readout=None,
        device='cuda',
        gamma=0.96,
        lr=3e-4,
        alpha_ent=0.05,
        use_world_model=True,
        plan_horizon=3,
        plan_samples=96,
        plan_prior_k=24,
        plan_iters=4,
    ):
        self.domain = str(domain)
        self.arm_name = str(arm_name)
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.alpha_ent = float(alpha_ent)
        self.use_world_model = bool(use_world_model and wm_model is not None)
        self.plan_horizon = int(plan_horizon)
        self.plan_samples = int(plan_samples)
        self.plan_prior_k = int(plan_prior_k)
        self.plan_iters = int(plan_iters)

        self.act_dim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
        self.block_dim = int(BLOCK_STEPS_S59 * self.act_dim)
        self.is_v86 = isinstance(wm_model, PureNeuralSCMWhatIfV86)
        self.is_whatif = self.use_world_model and (self.is_v86 or arm_name.startswith('whatif_') or arm_name.startswith('ab_'))
        self.is_jepa = self.use_world_model and (not self.is_whatif)

        if self.is_whatif:
            self.raw_wm = wm_model.eval()
            assert self.is_v86, 'CausalTDMPCControllerS62 expects PureNeuralSCMWhatIfV86 for WhatIf arms!'
            self.wm = FastSparseWhatIfV86(wm_model, use_compile=True, compile_mode='reduce-overhead').to(self.device)
            self.wm_readout = None
        elif self.is_jepa:
            self.raw_wm = wm_model.eval()
            self.wm = wm_model.eval()
            self.wm_readout = wm_readout.eval() if wm_readout is not None else None
        else:
            self.raw_wm = None
            self.wm = None
            self.wm_readout = None

        dum_x = torch.zeros((1, N_SLOTS_S57, STATE_DIM_S57), device=self.device)
        dum_p = torch.zeros((1, PROPRIO_DIM_S57), device=self.device)
        dum_g = torch.zeros((1, 2, 9), device=self.device)
        self.s_dim = int(build_goal_state_features_torch(domain, dum_x, dum_p, dum_g).shape[-1])

        self.ac = GoalEntityActorCriticS60(self.s_dim, self.act_dim, BLOCK_STEPS_S59, hid=256).to(self.device)
        self.ac_targ = copy.deepcopy(self.ac).eval()
        self.opt_q = torch.optim.AdamW(
            list(self.ac.enc.parameters()) + list(self.ac.q1.parameters()) + list(self.ac.q2.parameters()),
            lr=lr, weight_decay=1e-4,
        )
        self.opt_pi = torch.optim.AdamW(
            list(self.ac.pi_net.parameters()) + list(self.ac.pi_mu.parameters()) + list(self.ac.pi_logstd.parameters()),
            lr=lr, weight_decay=1e-4,
        )
        self.r_scale = 1.0
        self._static_meta = None

    def _init_static_meta(self, obs_dict):
        if self._static_meta is not None:
            return
        role = torch.as_tensor(obs_dict['role'][None], device=self.device, dtype=torch.float32)
        parts = torch.as_tensor(obs_dict['parts'][None], device=self.device, dtype=torch.float32)
        pmask = torch.as_tensor(obs_dict['part_mask'][None], device=self.device, dtype=torch.float32)
        obs_mask = torch.as_tensor(obs_dict['obs_mask'][None], device=self.device, dtype=torch.float32)
        attr, valid = extract_attr_s57(dict(role=role, parts=parts, part_mask=pmask))
        dom_id = torch.tensor([DOMAIN_TO_ID[self.domain]], device=self.device, dtype=torch.long)
        self._static_meta = dict(attr=attr, valid=valid, dom_id=dom_id, obs_mask=obs_mask)

    def _rollout_wm_states(self, batch_src, a_seqs_flat):
        """Roll out world model `B x K x H` -> BOTH `(x_seq, pro_seq)` from true model predictions (Bug #3 FIXED!)."""
        b_sz, k_cnt, h_len, _ = a_seqs_flat.shape
        m = self._static_meta
        dom_id = m['dom_id'].expand(b_sz)
        if self.is_whatif:
            attr = m['attr'].expand(b_sz, -1, -1)
            valid = m['valid'].expand(b_sz, -1)
            exo_w = 1.0 if self.wm.exo_mode == 'neural' else 0.0
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.device.type == 'cuda')):
                c = self.wm.abduct_cached(
                    batch_src['ent_hist'], batch_src['pro_hist'], batch_src['act_hist_node'],
                    attr, valid, dom_id, prev_mem=None, hist_valid=batch_src['hist_valid'],
                )
                a_node = block_raw_to_pure_graph_node_action(self.domain, a_seqs_flat, flat=True)
                out_wm = self.wm.rollout_from_cache(
                    batch_src['ent_hist'][:, 2], batch_src['pro_hist'][:, 2], a_node,
                    attr, valid, dom_id, c, gate_soft=0.25, exo_weight=exo_w, return_inv=False,
                )
            return out_wm['pose'].float(), out_wm['proprio'].float()
        else:
            obs_mask = m['obs_mask'].expand(b_sz, -1)
            a_pad, _ = pad_act_block_s57(a_seqs_flat, self.act_dim, flat=True)
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.device.type == 'cuda')):
                obs_pred = decode_rollout_with_readout_s59(
                    self.wm, self.wm_readout,
                    batch_src['obs_hist'], batch_src['act_hist_raw'], a_pad,
                    obs_mask, dom_id, hist_valid=batch_src['hist_valid'],
                )['obs_seq'].float()
                x_seq, pro_seq = official_obs_to_pure_graph_torch_s59(self.domain, obs_pred)
            return x_seq.float(), pro_seq.float()

    def _update_step(self, x, pro, xn, pron, a, gb, r, done, iql_only=False):
        s_f = build_goal_state_features_torch(self.domain, x, pro, gb)
        sn_f = build_goal_state_features_torch(self.domain, xn, pron, gb)
        r_norm = (r / max(0.1, self.r_scale)).clamp(-10.0, 10.0)

        with torch.no_grad():
            an, logp_n = self.ac.sample_action(sn_f, deterministic=iql_only)
            q1_t, q2_t = self.ac_targ.q_values(sn_f, an)
            q_next = torch.minimum(q1_t, q2_t) - (0.0 if iql_only else self.alpha_ent * logp_n)
            y_targ = r_norm + self.gamma * (1.0 - done) * q_next

        q1, q2 = self.ac.q_values(s_f, a)
        loss_q = F.smooth_l1_loss(q1, y_targ) + F.smooth_l1_loss(q2, y_targ)
        self.opt_q.zero_grad(set_to_none=True)
        loss_q.backward()
        torch.nn.utils.clip_grad_norm_(self.ac.parameters(), 5.0)
        self.opt_q.step()

        if iql_only:
            with torch.no_grad():
                a_pi, _ = self.ac.sample_action(s_f, deterministic=True)
                q_pi = torch.minimum(*self.ac_targ.q_values(s_f, a_pi))
                q_beh = torch.minimum(*self.ac_targ.q_values(s_f, a))
                adv = (q_beh - q_pi).clamp(-5.0, 5.0)
                w_awr = torch.exp(adv * 2.0).clamp(0.05, 10.0)
            mu, _ = self.ac.policy_dist(s_f.detach())
            a_pred = torch.tanh(mu)
            loss_pi = (w_awr * (a_pred - a).pow(2).mean(dim=-1, keepdim=True)).mean()
        else:
            a_pi, logp_pi = self.ac.sample_action(s_f.detach(), deterministic=False)
            q1_p, q2_p = self.ac.q_values(s_f.detach(), a_pi)
            loss_pi = (self.alpha_ent * logp_pi - torch.minimum(q1_p, q2_p)).mean()

        self.opt_pi.zero_grad(set_to_none=True)
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(self.ac.parameters(), 5.0)
        self.opt_pi.step()

        with torch.no_grad():
            for pt, p in zip(self.ac_targ.parameters(), self.ac.parameters()):
                pt.mul_(0.99).add_(p, alpha=0.01)

    def offline_her_warmstart(self, buf: HERReplayBufferS62, steps=600, bs=128, rng=None):
        b0 = buf.sample_batch(min(512, max(64, len(buf))), her_ratio=0.95, device=self.device, rng=rng)
        self.r_scale = max(0.5, float(b0['r'].abs().mean().item()))
        for _ in range(int(steps)):
            b = buf.sample_batch(bs, her_ratio=0.95, device=self.device, rng=rng)
            self._update_step(b['x'], b['pro'], b['x_next'], b['pro_next'], b['a'], b['goal_blocks'], b['r'], b['done'], iql_only=True)

    def _sample_real_75_25(self, online_buf: HERReplayBufferS62, offline_buf: HERReplayBufferS62, n_total: int, rng):
        """Exact stratified 75/25 online/offline real sampling (Bug #7 FIXED for BOTH even and odd Dyna steps!)."""
        n_on = (3 * n_total) // 4 if len(online_buf) >= 32 else 0
        n_off = n_total - n_on
        if n_on > 0 and n_off > 0:
            b_on = online_buf.sample_batch(n_on, her_ratio=0.80, device=self.device, rng=rng)
            b_off = offline_buf.sample_batch(n_off, her_ratio=0.90, device=self.device, rng=rng)
            return {k: torch.cat([b_on[k], b_off[k]], dim=0) for k in b_on.keys()}
        elif n_on > 0:
            return online_buf.sample_batch(n_total, her_ratio=0.80, device=self.device, rng=rng)
        return offline_buf.sample_batch(n_total, her_ratio=0.90, device=self.device, rng=rng)

    def online_update(self, online_buf: HERReplayBufferS62, offline_buf: HERReplayBufferS62, n_updates=32, bs=128, imag_batch=24, rng=None):
        for ui in range(int(n_updates)):
            if self.use_world_model and (ui % 2 == 1) and len(online_buf) >= 16:
                half = bs // 2
                # Exact 75/25 online/offline real half (`48 online + 16 offline = 64`) + `64` imagined! (Bug #7 FIXED!)
                b_real = self._sample_real_75_25(online_buf, offline_buf, half, rng)
                b_im = online_buf.sample_batch(imag_batch, her_ratio=0.50, device=self.device, rng=rng)
                with torch.no_grad():
                    sf0 = build_goal_state_features_torch(self.domain, b_im['x'], b_im['pro'], b_im['goal_blocks'])
                    a_pi0, _ = self.ac.sample_action(sf0, deterministic=False)
                    k_cf = 4
                    a_seq = a_pi0[:, None, None, :].expand(imag_batch, k_cf, 2, self.block_dim).clone()
                    noise = sample_beta_colored_noise(imag_batch, k_cf - 1, 2 * BLOCK_STEPS_S59, self.act_dim, beta=1.5, device=self.device)
                    a_seq[:, 1:] = (a_seq[:, 1:] + 0.35 * noise.reshape(imag_batch, k_cf - 1, 2, self.block_dim)).clamp(-1.0, 1.0)
                    x_seq, pro_seq = self._rollout_wm_states(b_im, a_seq)

                    x0 = b_im['x'][:, None].expand(imag_batch, k_cf, N_SLOTS_S57, STATE_DIM_S57).reshape(-1, N_SLOTS_S57, STATE_DIM_S57)
                    p0 = b_im['pro'][:, None].expand(imag_batch, k_cf, PROPRIO_DIM_S57).reshape(-1, PROPRIO_DIM_S57)
                    x1 = x_seq[:, :, 0].reshape(-1, N_SLOTS_S57, STATE_DIM_S57)
                    p1 = pro_seq[:, :, 0].reshape(-1, PROPRIO_DIM_S57)
                    a0 = a_seq[:, :, 0].reshape(-1, self.block_dim)
                    gb_real = b_im['goal_blocks'][:, None].expand(imag_batch, k_cf, 2, 9).reshape(-1, 2, 9)
                    gb_im = extract_achieved_goal_blocks_torch(self.domain, x_seq[:, :, 1]).reshape(-1, 2, 9)
                    use_im_g = (torch.rand(x0.size(0), device=self.device) < 0.5)[:, None, None]
                    gb_syn = torch.where(use_im_g, gb_im, gb_real)
                    # Exact Stage 62 5-substep reward + termination flag (Bugs #5 & #6 FIXED!)
                    r_syn, d_syn = official_block_reward_and_done_s62_torch(
                        self.domain, x0, x1, gb_syn, prev_pro=p0, cur_pro=p1,
                    )
                    r_syn = r_syn.unsqueeze(-1)
                    d_syn = d_syn.unsqueeze(-1)

                x_m = torch.cat([b_real['x'], x0[:half]], dim=0)
                p_m = torch.cat([b_real['pro'], p0[:half]], dim=0)
                xn_m = torch.cat([b_real['x_next'], x1[:half]], dim=0)
                pn_m = torch.cat([b_real['pro_next'], p1[:half]], dim=0)
                a_m = torch.cat([b_real['a'], a0[:half]], dim=0)
                gb_m = torch.cat([b_real['goal_blocks'], gb_syn[:half]], dim=0)
                r_m = torch.cat([b_real['r'], r_syn[:half]], dim=0)
                d_m = torch.cat([b_real['done'], d_syn[:half]], dim=0)
                self._update_step(x_m, p_m, xn_m, pn_m, a_m, gb_m, r_m, d_m, iql_only=False)
            else:
                b = self._sample_real_75_25(online_buf, offline_buf, bs, rng)
                self._update_step(b['x'], b['pro'], b['x_next'], b['pro_next'], b['a'], b['goal_blocks'], b['r'], b['done'], iql_only=False)

    @torch.no_grad()
    def act_prior_guided_mppi(self, obs_dict, explore=False, rng_seed=0):
        self._init_static_meta(obs_dict)
        dev = self.device
        x0 = torch.as_tensor(obs_dict['x'][None], device=dev, dtype=torch.float32)
        p0 = torch.as_tensor(obs_dict['proprio'][None], device=dev, dtype=torch.float32)
        gb = torch.as_tensor(obs_dict['goal_blocks'][None], device=dev, dtype=torch.float32)

        if not self.use_world_model:
            sf = build_goal_state_features_torch(self.domain, x0, p0, gb)
            a, _ = self.ac.sample_action(sf, deterministic=(not explore))
            return a[0].reshape(BLOCK_STEPS_S59, self.act_dim).cpu().numpy()

        H = self.plan_horizon
        P = self.plan_samples
        Kp = self.plan_prior_k
        src = dict(
            x=x0, pro=p0,
            ent_hist=torch.as_tensor(obs_dict['ent_hist'][None], device=dev, dtype=torch.float32),
            pro_hist=torch.as_tensor(obs_dict['pro_hist'][None], device=dev, dtype=torch.float32),
            act_hist_node=torch.as_tensor(obs_dict['act_hist_node'][None], device=dev, dtype=torch.float32),
            act_hist_raw=torch.as_tensor(obs_dict['act_hist_raw'][None], device=dev, dtype=torch.float32),
            obs_hist=torch.as_tensor(obs_dict['obs_hist'][None], device=dev, dtype=torch.float32),
            hist_valid=torch.as_tensor(obs_dict['hist_valid'][None], device=dev, dtype=torch.float32),
        )

        sf0 = build_goal_state_features_torch(self.domain, x0, p0, gb)
        a_pi0, _ = self.ac.sample_action(sf0, deterministic=True)
        mu = a_pi0[:, None, :].expand(1, H, self.block_dim).clone()
        std = torch.full_like(mu, 0.45 if not explore else 0.65)
        gen = torch.Generator(device=dev).manual_seed(int(rng_seed))

        sf_rep = sf0.expand(Kp, -1)
        a_pr0, _ = self.ac.sample_action(sf_rep, deterministic=False)
        prior_cands = a_pr0[None, :, None, :].expand(1, Kp, H, self.block_dim).clone()
        if H > 1:
            eps_p = sample_beta_colored_noise(1, Kp, (H - 1) * BLOCK_STEPS_S59, self.act_dim, beta=1.5, generator=gen, device=dev)
            prior_cands[:, :, 1:] = (prior_cands[:, :, 1:] + 0.35 * eps_p.reshape(1, Kp, H - 1, self.block_dim)).clamp(-1.0, 1.0)
        prior_cands[:, 0] = mu[0]

        best_seq = mu[0].clone()
        best_val = -1e18
        gb_exp = gb[:, None, None].expand(1, P, H, 2, 9)
        gb_term = gb[:, None].expand(1, P, 2, 9)
        disc = torch.tensor([self.gamma ** h for h in range(H)], device=dev, dtype=torch.float32)[None, None, :]

        for _it in range(self.plan_iters):
            n_mppi = P - Kp
            eps = sample_beta_colored_noise(1, n_mppi, H * BLOCK_STEPS_S59, self.act_dim, beta=1.5, generator=gen, device=dev)
            mppi_cands = (mu.unsqueeze(1) + eps.reshape(1, n_mppi, H, self.block_dim) * std.unsqueeze(1)).clamp(-1.0, 1.0)
            cands = torch.cat([prior_cands, mppi_cands], dim=1)

            x_seq, pro_seq = self._rollout_wm_states(src, cands)
            x_prev = torch.cat([x0[:, None, None].expand(1, P, 1, N_SLOTS_S57, STATE_DIM_S57), x_seq[:, :, :-1]], dim=2)
            p_prev = torch.cat([p0[:, None, None].expand(1, P, 1, PROPRIO_DIM_S57), pro_seq[:, :, :-1]], dim=2)

            # Exact Stage 62 5-substep reward + strict upstream termination mask `alive_h` (Bugs #5 & #6 FIXED!)
            r_h, d_h = official_block_reward_and_done_s62_torch(
                self.domain, x_prev, x_seq, gb_exp, prev_pro=p_prev, cur_pro=pro_seq,
            )
            r_h = r_h / max(0.1, self.r_scale)  # (1, P, H)
            ones_a = torch.ones((1, P, 1), device=dev, dtype=torch.float32)
            not_done_cum = torch.cumprod(1.0 - d_h, dim=-1)  # (1, P, H)
            alive_h = torch.cat([ones_a, not_done_cum[:, :, :-1]], dim=-1)  # alive BEFORE step h!
            alive_term = not_done_cum[:, :, -1]                             # alive AFTER step H-1!
            ret = (alive_h * r_h * disc).sum(dim=-1)                        # (1, P)

            sf_H = build_goal_state_features_torch(self.domain, x_seq[:, :, -1], pro_seq[:, :, -1], gb_term)
            a_H, _ = self.ac.sample_action(sf_H.reshape(P, -1), deterministic=True)
            q1_H, q2_H = self.ac.q_values(sf_H.reshape(P, -1), a_H)
            v_term = torch.minimum(q1_H, q2_H).reshape(1, P)
            vals = ret + alive_term * (self.gamma ** H) * v_term

            e_vals, topk = torch.topk(vals, k=16, dim=1, largest=True)
            elites = torch.gather(cands, 1, topk[:, :, None, None].expand(1, 16, H, self.block_dim))
            if float(e_vals[0, 0].item()) > best_val:
                best_val = float(e_vals[0, 0].item())
                best_seq = elites[0, 0].clone()

            tau = (e_vals.std(dim=1, keepdim=True) * 0.5).clamp_min(1e-3)
            w = torch.softmax((e_vals - e_vals[:, 0:1]) / tau, dim=1)[:, :, None, None]
            mu_new = (w * elites).sum(dim=1)
            std_new = (w * (elites - mu_new.unsqueeze(1)).pow(2)).sum(dim=1).clamp_min(0.08 * 0.08).sqrt().clamp(0.08, 0.8)
            mu = 0.3 * mu + 0.7 * mu_new
            std = 0.3 * std + 0.7 * std_new

        a_out = best_seq[0]
        if explore:
            a_out = (a_out + 0.12 * torch.randn_like(a_out)).clamp(-1.0, 1.0)
        return a_out.reshape(BLOCK_STEPS_S59, self.act_dim).cpu().numpy()


def run_track_b_domain_s62(
    domain: str,
    arm_name: str,
    wm_model=None,
    wm_readout=None,
    online_episodes: int = 128,
    offline_steps: int = 600,
    n_eval: int = 32,
    device: str = 'cuda',
    seed_base: int = 9600000,
    data_dir: Path = None,
):
    """Run one official domain under Stage 62 Bug-Fixed `Causal-TDMPC-S62` (128 online eps, 32 disjoint test seeds)."""
    from whatif.stage59.collect_official_s59 import DATA_S59

    if data_dir is None:
        data_dir = DATA_S59
    t0 = time.monotonic()
    rng = np.random.default_rng(int(seed_base) + DOMAIN_TO_ID[domain] * 1009 + 62)
    torch.manual_seed(6200 + DOMAIN_TO_ID[domain])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(6200 + DOMAIN_TO_ID[domain])

    use_wm = (arm_name != 'sac_her') and (wm_model is not None)
    ctrl = CausalTDMPCControllerS62(
        domain=domain, arm_name=arm_name, wm_model=wm_model, wm_readout=wm_readout,
        device=device, use_world_model=use_wm,
    )
    offline_buf = HERReplayBufferS62(domain, max_episodes=4096)
    online_buf = HERReplayBufferS62(domain, max_episodes=512)
    for ep in load_offline_her_episodes_s62(domain, data_dir):
        offline_buf.add_episode(ep)

    ctrl.offline_her_warmstart(offline_buf, steps=offline_steps, bs=128, rng=rng)

    env = OfficialEnvS62(domain, frameskip=BLOCK_STEPS_S59)
    adim = env.act_dim
    oi, _ = _domain_obj_ee_slots(domain)

    def _run_episode(ep_seed: int, explore: bool, record: bool, rng_seed_base: int = 0):
        obs = env.reset(seed=int(ep_seed))
        ctrl._init_static_meta(obs)
        ep_rec = dict(
            x=[], pro=[], x_next=[], pro_next=[], a=[], achieved_next=[], r=[], done=[],
            ent_hist=[], pro_hist=[], act_hist_node=[], act_hist_raw=[], obs_hist=[], hist_valid=[],
            goal_blocks=obs['goal_blocks'].copy(),
        )
        tot_r = 0.0
        sub_any_s = 0.0
        blk_any_s = 0.0
        fin_s = 0.0
        plan_ms = []

        for step_i in range(env.max_steps):
            if torch.cuda.is_available():
                torch.cuda.synchronize(ctrl.device)
            tp = time.perf_counter()
            if explore and len(online_buf) < 8:
                a_blk = rng.uniform(-1.0, 1.0, size=(BLOCK_STEPS_S59, adim)).astype(np.float32)
            else:
                a_blk = ctrl.act_prior_guided_mppi(obs, explore=explore, rng_seed=rng_seed_base + step_i)
            if torch.cuda.is_available():
                torch.cuda.synchronize(ctrl.device)
            plan_ms.append((time.perf_counter() - tp) * 1000.0)

            obs_n, r_off, term, trunc, info = env.step(a_blk)
            tot_r += float(r_off)
            blk_s = float(info.get('official_success', 0.0))
            sub_s = float(info.get('official_substep_any_success', blk_s))
            blk_any_s = max(blk_any_s, blk_s)
            sub_any_s = max(sub_any_s, sub_s)
            fin_s = blk_s

            if record:
                ach_n = np.zeros((2, 9), dtype=np.float32)
                for ci, s in enumerate(oi[:2]):
                    ach_n[ci, :9] = obs_n['x'][s, :9]
                ep_rec['x'].append(obs['x'].copy())
                ep_rec['pro'].append(obs['proprio'].copy())
                ep_rec['x_next'].append(obs_n['x'].copy())
                ep_rec['pro_next'].append(obs_n['proprio'].copy())
                ep_rec['a'].append(a_blk.reshape(-1).astype(np.float32))
                ep_rec['achieved_next'].append(ach_n)
                ep_rec['r'].append(float(r_off))
                ep_rec['done'].append(1.0 if bool(term) else 0.0)
                ep_rec['ent_hist'].append(obs['ent_hist'].copy())
                ep_rec['pro_hist'].append(obs['pro_hist'].copy())
                ep_rec['act_hist_node'].append(obs['act_hist_node'].copy())
                ep_rec['act_hist_raw'].append(obs['act_hist_raw'].copy())
                ep_rec['obs_hist'].append(obs['obs_hist'].copy())
                ep_rec['hist_valid'].append(obs['hist_valid'].copy())

            obs = obs_n
            if term or trunc:
                break

        if record and len(ep_rec['x']) > 0:
            for k in ('x', 'pro', 'x_next', 'pro_next', 'a', 'achieved_next', 'r', 'done',
                      'ent_hist', 'pro_hist', 'act_hist_node', 'act_hist_raw', 'obs_hist', 'hist_valid'):
                ep_rec[k] = np.stack(ep_rec[k], axis=0)
            online_buf.add_episode(ep_rec)

        return dict(
            seed=int(ep_seed),
            official_reward=float(tot_r),
            official_final_success=float(fin_s),
            official_block_any_success=float(blk_any_s),
            official_substep_any_success=float(sub_any_s),
            plan_ms_per_block=float(np.mean(plan_ms)) if plan_ms else 0.0,
        )

    eval_seeds = list(OFFICIAL_TEST_SEEDS_S60[:int(n_eval)])
    train_succs = []
    try:
        for ei in range(int(online_episodes)):
            tr_seed = int(OFFICIAL_TRAIN_SEED_BASE) + DOMAIN_TO_ID[domain] * 10000 + ei
            ep_res = _run_episode(tr_seed, explore=True, record=True, rng_seed_base=tr_seed * 100)
            train_succs.append(ep_res['official_substep_any_success'])
            ctrl.online_update(online_buf, offline_buf, n_updates=24, bs=128, imag_batch=24, rng=rng)

        eval_eps = []
        for si, ev_seed in enumerate(eval_seeds):
            eval_eps.append(_run_episode(int(ev_seed), explore=False, record=False, rng_seed_base=960000 + si * 1000))
    finally:
        env.close()

    res = dict(
        domain=domain,
        arm=arm_name,
        online_episodes=int(online_episodes),
        offline_steps=int(offline_steps),
        n_eval=int(n_eval),
        eval_seeds=[e['seed'] for e in eval_eps],
        official_final_success_rate=float(np.mean([e['official_final_success'] for e in eval_eps])),
        official_block_any_success_rate=float(np.mean([e['official_block_any_success'] for e in eval_eps])),
        official_substep_any_success_rate=float(np.mean([e['official_substep_any_success'] for e in eval_eps])),
        official_reward_mean=float(np.mean([e['official_reward'] for e in eval_eps])),
        plan_ms_per_block=float(np.mean([e['plan_ms_per_block'] for e in eval_eps])),
        train_last32_success_rate=float(np.mean(train_succs[-32:])) if train_succs else 0.0,
        wall_sec=float(time.monotonic() - t0),
        episodes=eval_eps,
    )
    print(
        f'  [TRACK-B-S62 {arm_name:20s}] {domain:15s}: '
        f'SubAny={res["official_substep_any_success_rate"]*100:5.1f}% Fin={res["official_final_success_rate"]*100:5.1f}% '
        f'Ret={res["official_reward_mean"]:+7.2f} ({res["plan_ms_per_block"]:5.1f} ms/blk, wall={res["wall_sec"]:.0f}s)',
        flush=True,
    )
    return res
