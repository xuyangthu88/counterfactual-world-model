"""Stage 56 Multi-Action-Block Paper-Verified Local State-Space Fork-JEPA & LeWM.

Identical to Stage 55 (`whatif/stage55/fork_jepa_s55.py`) in EVERY loss, stop-gradient, SIGReg,
ARPredictor, BN projector, and two-phase probe isolation invariant, with ONLY the action-block
interface upgraded from 9D single-step to `BLOCK_FLAT_DIM = 45` (`MAX_BLOCK_STEPS=5 × MAX_ACT_DIM=9`),
directly matching `lucas-maes/le-wm@8edfeb33/train.py:61` (`input_dim = frameskip * action_dim`)
and Fork-JEPA `arXiv:2611.28350` Tab. 1 (`PushT m=10, Cube m=25`)!
"""
import torch

from whatif.stage55.fork_jepa_s55 import (
    OfficialLeWMSIGReg,
    PaperAlignedJEPA,
    PostHocStateReadoutS55,
    compute_paper_aligned_jepa_loss,
    decode_rollout_with_readout,
)
from whatif.stage56.official_envs_s56 import BLOCK_FLAT_DIM, HIST_LEN, MAX_OBS_DIM, OFFICIAL_DOMAINS_S54

N_DOMAINS = len(OFFICIAL_DOMAINS_S54)


def flatten_action_block(a_blk):
    """Flatten `(..., 5, 9)` action-block tensor to `(..., 45)` cleanly (pass-through if already `(..., 45)`)."""
    if a_blk.ndim >= 2 and a_blk.shape[-2:] == (5, 9):
        return a_blk.flatten(-2)
    return a_blk


class PaperAlignedJEPAS56(PaperAlignedJEPA):
    """Stage 56 `PaperAlignedJEPA` accepting full `45D` multi-step action blocks `(..., 5, 9)` or `(..., 45)`."""

    def __init__(
        self,
        obs_dim=MAX_OBS_DIM,
        act_block_dim=BLOCK_FLAT_DIM,
        n_domains=N_DOMAINS,
        history_size=HIST_LEN,
        embed_dim=192,
        depth=6,
        heads=16,
        dim_head=64,
        mlp_dim=2048,
        proj_hidden=2048,
        dropout=0.1,
        with_lookback=False,
    ):
        super().__init__(
            obs_dim=obs_dim,
            act_dim=act_block_dim,
            n_domains=n_domains,
            history_size=history_size,
            embed_dim=embed_dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            proj_hidden=proj_hidden,
            dropout=dropout,
            with_lookback=with_lookback,
        )

    def rollout_latents(self, obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id, hist_valid=None):
        return super().rollout_latents(
            obs_hist,
            flatten_action_block(act_hist_raw),
            flatten_action_block(a_seq_raw),
            obs_mask,
            dom_id,
            hist_valid=hist_valid,
        )


def decode_rollout_with_readout_s56(jepa_model, readout_head, obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id, hist_valid=None):
    return decode_rollout_with_readout(
        jepa_model, readout_head, obs_hist,
        flatten_action_block(act_hist_raw),
        flatten_action_block(a_seq_raw),
        obs_mask, dom_id, hist_valid=hist_valid,
    )


def compute_paper_aligned_jepa_loss_s56(
    model,
    sigreg_mod,
    batch,
    use_fork=True,
    lam_sig=0.09,
    lam_fork=0.01,
    lam_look=1.0,
    return_parts=False,
):
    flat_batch = dict(batch)
    flat_batch['act_hist_raw'] = flatten_action_block(batch['act_hist_raw'])
    flat_batch['a_raw_seq'] = flatten_action_block(batch['a_raw_seq'])
    return compute_paper_aligned_jepa_loss(
        model, sigreg_mod, flat_batch,
        use_fork=use_fork, lam_sig=lam_sig, lam_fork=lam_fork, lam_look=lam_look,
        return_parts=return_parts,
    )


__all__ = [
    'OfficialLeWMSIGReg', 'PaperAlignedJEPAS56', 'PostHocStateReadoutS55',
    'compute_paper_aligned_jepa_loss_s56', 'decode_rollout_with_readout_s56', 'flatten_action_block',
]
