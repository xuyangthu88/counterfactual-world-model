"""Stage 59 Paper-Aligned Local State-Space Fork-JEPA & LeWM (`arXiv:2611.28350` & `le-wm@8edfeb33`).

Adds TWO faithful primary-source refinements flagged in `background_audit_20261214_041339_report.json`:
  1. Per-Dimension Train-Only Action Standardization (`set_act_norm`, matching `le-wm@8edfeb33/train.py:65`
     and Fork-JEPA App. B.1: "Actions are standardized per dimension and grouped into five-step blocks").
  2. Strict Early-Termination Clip Masking (`valid_step_fut`) in `compute_paper_aligned_jepa_loss_s59` so ZERO
     post-termination transitions enter `L_pred`, `L_sig`, `L_look`, or `L_fork`!
Preserves 100% of verbatim Algorithm S2 stop-gradient (`ONLY dh_true` detached!), `OfficialLeWMSIGReg`,
`ARPredictor` (13.06M/13.56M), and strict Phase-1/Phase-2 readout isolation (`drift == 0.0`, NEVER used in CEM!).
"""
import torch
import torch.nn.functional as F

from whatif.stage55.fork_jepa_s55 import (
    OfficialLeWMSIGReg,
    PostHocStateReadoutS55,
    decode_rollout_with_readout,
)
from whatif.stage56.fork_jepa_s56 import PaperAlignedJEPAS56, flatten_action_block
from whatif.stage59.official_envs_s59 import BLOCK_FLAT_DIM_S59, OFFICIAL_DOMAINS_S54

N_DOMAINS_S59 = len(OFFICIAL_DOMAINS_S54)


class PaperAlignedJEPAS59(PaperAlignedJEPAS56):
    """Stage 59 `PaperAlignedJEPAS56` with built-in per-domain per-dimension train-standardized action blocks."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        n_dom = int(kwargs.get('n_domains', N_DOMAINS_S59))
        adim = int(kwargs.get('act_block_dim', BLOCK_FLAT_DIM_S59))
        self.register_buffer('act_mean', torch.zeros(n_dom, adim))
        self.register_buffer('act_std', torch.ones(n_dom, adim))
        self.register_buffer('act_valid_mask', torch.ones(n_dom, adim))

    def set_act_norm(self, act_mean, act_std, act_valid_mask):
        dev, dt = self.act_mean.device, self.act_mean.dtype
        self.act_mean.copy_(act_mean.to(dev, dt))
        self.act_std.copy_(act_std.to(dev, dt).clamp_min(0.10))
        self.act_valid_mask.copy_(act_valid_mask.to(dev, dt))

    def norm_act(self, a_flat, dom_id):
        """Standardize padded flat action block `(..., 45)` per domain & per dim (padded dims strictly 0.0!)."""
        mu = self.act_mean[dom_id]
        sd = self.act_std[dom_id]
        mk = self.act_valid_mask[dom_id]
        while mu.ndim < a_flat.ndim:
            mu = mu.unsqueeze(1)
            sd = sd.unsqueeze(1)
            mk = mk.unsqueeze(1)
        return ((a_flat - mu) / sd).clamp(-10.0, 10.0) * mk

    def predict_window(self, h_ctx, a_ctx_raw, dom_id):
        a_n = self.norm_act(flatten_action_block(a_ctx_raw), dom_id)
        return super().predict_window(h_ctx, a_n, dom_id)

    def lookback_predecessor(self, h_succ, a_raw, dom_id):
        a_n = self.norm_act(flatten_action_block(a_raw), dom_id)
        return super().lookback_predecessor(h_succ, a_n, dom_id)

    def rollout_latents(self, obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id, hist_valid=None):
        # `super().rollout_latents` calls `self.predict_window`, which automatically applies `self.norm_act`!
        return super().rollout_latents(
            obs_hist,
            flatten_action_block(act_hist_raw),
            flatten_action_block(a_seq_raw),
            obs_mask,
            dom_id,
            hist_valid=hist_valid,
        )


def compute_paper_aligned_jepa_loss_s59(
    model,
    sigreg_mod,
    batch,
    use_fork=True,
    lam_sig=0.09,
    lam_fork=0.01,
    lam_look=1.0,
    return_parts=False,
):
    """Exact Algorithm S2 (`arXiv:2611.28350`) & LeWM Loss with action standardization & `valid_step_fut` hygiene."""
    obs_hist = batch['obs_hist']
    act_hist_raw = flatten_action_block(batch['act_hist_raw'])
    a_raw_seq = flatten_action_block(batch['a_raw_seq'])
    obs_fut = batch['obs_fut']
    obs_mask = batch['obs_mask']
    dom_id = batch['domain_id']
    v_step = batch.get('valid_step_fut', None)

    b = obs_hist.size(0)
    o_beh = torch.cat([obs_hist, obs_fut[:, 0]], dim=1)       # (B, 8, 84)
    a_beh = torch.cat([act_hist_raw, a_raw_seq[:, 0]], dim=1) # (B, 7, 45)

    # Number of valid contiguous future blocks on logged branch k=0 (always >= 1 since H1 valid verified at collect!)
    if v_step is not None:
        n_val_k0 = v_step[:, 0].sum(dim=-1).long().clamp(min=1, max=obs_fut.size(2))  # (B,) in 1..5
    else:
        n_val_k0 = torch.full((b,), obs_fut.size(2), device=obs_hist.device, dtype=torch.long)

    # Clip of length 4 starting at `s` uses future indices up to `s + 3 - 3 = s`, i.e., `s <= n_val_k0 - 1`!
    if model.training:
        u = torch.rand((b,), device=obs_hist.device)
        starts = (u * n_val_k0.float()).long().clamp(min=0)
        ar = torch.arange(b, device=obs_hist.device)
        o_clips = torch.stack([o_beh[ar, starts + k] for k in range(4)], dim=1)
        a_clips = torch.stack([a_beh[ar, starts + k] for k in range(3)], dim=1)
    else:
        o_clips = o_beh[:, :4]
        a_clips = a_beh[:, :3]

    h_clips = model.encode_obs(o_clips, obs_mask, dom_id)
    h_pred = model.predict_window(h_clips[:, :3], a_clips, dom_id)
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

    # Exact Alg. S2 1-step fork pair `(k=0, k=1)` (both guaranteed valid H1 transitions!)
    h_ctx = model.encode_obs(obs_hist, obs_mask, dom_id)
    a_logged_1 = torch.cat([act_hist_raw, a_raw_seq[:, 0, 0:1]], dim=1)
    a_alt_1 = torch.cat([act_hist_raw, a_raw_seq[:, 1, 0:1]], dim=1)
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


def decode_rollout_with_readout_s59(jepa_model, readout_head, obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id, hist_valid=None):
    return decode_rollout_with_readout(
        jepa_model, readout_head, obs_hist,
        flatten_action_block(act_hist_raw),
        flatten_action_block(a_seq_raw),
        obs_mask, dom_id, hist_valid=hist_valid,
    )


__all__ = [
    'OfficialLeWMSIGReg',
    'PaperAlignedJEPAS59',
    'PostHocStateReadoutS55',
    'compute_paper_aligned_jepa_loss_s59',
    'decode_rollout_with_readout_s59',
    'flatten_action_block',
]
