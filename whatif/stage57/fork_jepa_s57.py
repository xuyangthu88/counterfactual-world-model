"""Stage 57 Paper-Verified Local State-Space Fork-JEPA & LeWM (`F=5` All-8-Domains, Zero `hold_still`).

Preserves 100% of Stage 55/56 primary-source Algorithm S2 (`arXiv:2611.28350`) and LeWM (`lucas-maes/le-wm@8edfeb33`)
architecture, loss, stop-gradient (`ONLY dh_true` detached!), per-domain `OfficialLeWMSIGReg`, BN projector,
`ARPredictor`, and strictly frozen two-phase readout (`drift == 0.0`), updated ONLY for Stage 57's 4-independent-branch
layout (ZERO `hold_still` branch: `k = 0` is logged behavior trajectory, `k = 1` is Alg. S1 isotropic block fork!).

CRITICAL TEST-TIME PLANNING INVARIANT:
  During Stage 57 Fork-JEPA-aligned goal-state CEM planning, JEPA baselines run STRICTLY ONLY `(E, F)` —
  NEVER invoking `PostHocStateReadoutS55`! The frozen Phase-2 readout is used EXCLUSIVELY for offline
  state-space `R²` comparison tables so JEPA and WhatIf-v8 can be compared on identical physical units!
"""
import torch
import torch.nn.functional as F

from whatif.stage55.fork_jepa_s55 import (
    OfficialLeWMSIGReg,
    PostHocStateReadoutS55,
    decode_rollout_with_readout,
)
from whatif.stage56.fork_jepa_s56 import PaperAlignedJEPAS56, flatten_action_block


def compute_paper_aligned_jepa_loss_s57(
    model,
    sigreg_mod,
    batch,
    use_fork=True,
    lam_sig=0.09,
    lam_fork=0.01,
    lam_look=1.0,
    return_parts=False,
):
    """EXACT Verbatim Algorithm S2 (`arXiv:2611.28350`) & LeWM Loss on Stage 57's 4-Independent-Branch Dataset.

    Branch mapping (`ZERO hold_still`):
      - `k = 0`: logged behavior trajectory (`5` independent actions per block × `5` blocks)
      - `k = 1`: exact Alg. S1 isotropic full-rank block-fork from `k = 0` at `h = 0`
    Stop-gradient & loss invariants (100% verbatim Alg. S2):
      - `L_pred = mse(F(h[:, :3], a), h[:, 1:])` (targets RETAIN gradients!)
      - `L_sig  = mean_d OfficialLeWMSIGReg(h_d.transpose(0, 1))`
      - `L_look = mse(R(h[:, 1:], a), h[:, :3]) + mse(R(h[:, 2:], a[:, 1:]), h[:, 1:3])` (k=0 ONLY; gradients KEPT!)
      - `L_fork = mse(dh_pred, dh_true.detach())` on `(k=0, k=1)` (ONLY `dh_true` detached; `h_ctx` keeps gradients!)
    """
    obs_hist = batch['obs_hist']                                      # (B, 3, 84)
    act_hist_raw = flatten_action_block(batch['act_hist_raw'])        # (B, 2, 45)
    a_raw_seq = flatten_action_block(batch['a_raw_seq'])              # (B, 4, 5, 45)
    obs_fut = batch['obs_fut']                                        # (B, 4, 5, 84)
    obs_mask = batch['obs_mask']                                      # (B, 84)
    dom_id = batch['domain_id']                                       # (B,)

    b = obs_hist.size(0)
    # Contiguous 8-frame logged behavior trajectory `k = 0` (NO hold_still in Stage 57!)
    o_beh = torch.cat([obs_hist, obs_fut[:, 0]], dim=1)               # (B, 8, 84)
    a_beh = torch.cat([act_hist_raw, a_raw_seq[:, 0]], dim=1)         # (B, 7, 45)

    n_clips = o_beh.size(1) - 3
    if model.training:
        starts = torch.randint(0, n_clips, (b,), device=obs_hist.device)
        ar = torch.arange(b, device=obs_hist.device)
        o_clips = torch.stack([o_beh[ar, starts + k] for k in range(4)], dim=1)
        a_clips = torch.stack([a_beh[ar, starts + k] for k in range(3)], dim=1)
    else:
        o_clips = o_beh[:, :4]
        a_clips = a_beh[:, :3]

    h_clips = model.encode_obs(o_clips, obs_mask, dom_id)             # (B, 4, 192)
    h_pred = model.predict_window(h_clips[:, :3], a_clips, dom_id)    # (B, 3, 192)
    l_pred = F.mse_loss(h_pred, h_clips[:, 1:])

    sig_terms = []
    for d_val in dom_id.unique():
        sel = (dom_id == d_val)
        if int(sel.sum().item()) >= 4:
            sig_terms.append(sigreg_mod(h_clips[sel].transpose(0, 1)))
    l_sig = torch.stack(sig_terms).mean() if sig_terms else sigreg_mod(h_clips.transpose(0, 1))

    if not use_fork:
        loss = l_pred + float(lam_sig) * l_sig
        if return_parts:
            return loss, dict(l_pred=l_pred, l_sig=l_sig)
        return loss

    if float(lam_look) > 0.0 and model.with_lookback:
        l_look = (
            F.mse_loss(model.lookback_predecessor(h_clips[:, 1:], a_clips, dom_id), h_clips[:, :3])
            + F.mse_loss(model.lookback_predecessor(h_clips[:, 2:], a_clips[:, 1:], dom_id), h_clips[:, 1:3])
        )
    else:
        l_look = l_pred.new_zeros(())

    # Exact Alg. S2 1-step fork pair `(k=0 logged, k=1 Alg. S1 isotropic fork)` from `o_ctx = obs_hist`
    h_ctx = model.encode_obs(obs_hist, obs_mask, dom_id)
    a_logged_1 = torch.cat([act_hist_raw, a_raw_seq[:, 0, 0:1]], dim=1)  # (B, 3, 45)
    a_alt_1 = torch.cat([act_hist_raw, a_raw_seq[:, 1, 0:1]], dim=1)     # (B, 3, 45)
    dh_pred = (
        model.predict_window(h_ctx, a_logged_1, dom_id)[:, -1]
        - model.predict_window(h_ctx, a_alt_1, dom_id)[:, -1]
    )
    with torch.no_grad():
        o_pair_1 = torch.stack([obs_fut[:, 0, 0], obs_fut[:, 1, 0]], dim=1)
        h_pair_1 = model.encode_obs(o_pair_1, obs_mask, dom_id)
        dh_true = (h_pair_1[:, 0] - h_pair_1[:, 1]).detach()
    l_fork = F.mse_loss(dh_pred, dh_true)

    loss = l_pred + float(lam_sig) * l_sig + float(lam_fork) * l_fork + float(lam_look) * l_look
    if return_parts:
        return loss, dict(l_pred=l_pred, l_sig=l_sig, l_fork=l_fork, l_look=l_look)
    return loss


def decode_rollout_with_readout_s57(jepa_model, readout_head, obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id, hist_valid=None):
    return decode_rollout_with_readout(
        jepa_model, readout_head, obs_hist,
        flatten_action_block(act_hist_raw),
        flatten_action_block(a_seq_raw),
        obs_mask, dom_id, hist_valid=hist_valid,
    )


__all__ = [
    'OfficialLeWMSIGReg',
    'PaperAlignedJEPAS56',
    'PostHocStateReadoutS55',
    'compute_paper_aligned_jepa_loss_s57',
    'decode_rollout_with_readout_s57',
    'flatten_action_block',
]
