"""Stage 53 Unsupervised Suite-9 Causal Graph Discovery Comparison: WhatIf-v6 vs WhatIf-v5 / NRI / ACD."""
import json
import numpy as np
import torch

from whatif.neural_scm.model import valid_pair_mask
from whatif.stage52.causal_discovery_s52 import _best_val_threshold, _graph_metrics_s52
from whatif.stage52.manifest_s52 import OUT_S52
from whatif.stage53.train_and_eval_s53 import OUT_S53, build_s53_model
from whatif.suite9.data import ALL_DOMAINS_9, load_9, transfer_split_9


@torch.no_grad()
def _score_whatif_split(wmdl, ds, dev):
    n_sc = len(ds['x'])
    sc_chunks = []
    for lo in range(0, n_sc, 64):
        hi = min(n_sc, lo + 64)
        sub = {k: v[lo:hi].to(dev) for k, v in ds.items() if torch.is_tensor(v) and k != 'edge'}
        sub['has_concurrent_fact'] = True
        o = wmdl(sub, soft=0.0)
        ep = o['edge'].amax(dim=2).sigmoid()
        sc_chunks.append(ep.cpu())
    return torch.cat(sc_chunks, 0)


def run_suite9_cd_v6(device='cuda'):
    dev = torch.device(device)
    va_s9 = {dom: load_9(dom, 'val', device='cpu', labels=True) for dom in ALL_DOMAINS_9}
    ood_s9 = {dom: load_9(dom, transfer_split_9(dom), device='cpu', labels=True) for dom in ALL_DOMAINS_9}

    valid_doms = [d for d in ALL_DOMAINS_9 if ('edge' in ood_s9[d]) and (ood_s9[d]['edge'].float().sum() > 0)]
    base_cd = json.loads((OUT_S52 / 'causal_discovery_s52.json').read_text())['suite9_contact_ood']
    out = dict(
        nri_unsup_s52=base_cd['nri_unsup_s52'],
        acd_unsup_s52=base_cd['acd_unsup_s52'],
        whatif_v5_no_exo_unsup=base_cd['whatif_v5_no_exo_unsup'],
        whatif_v5_mem_unsup=base_cd['whatif_v5_mem_unsup'],
    )

    for mk in ('whatif_v6_no_exo', 'whatif_v6_mem'):
        ck = OUT_S53 / f'wm_all13_{mk}.pt'
        if not ck.exists():
            print(f'[WARN] Missing {ck}, skipping {mk}.', flush=True)
            continue
        m = build_s53_model(mk, dev)
        m.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)['model'])
        m.eval()
        tag = f'{mk}_unsup'
        pd = {}
        for dom in valid_doms:
            ds_va, ds_ood = va_s9[dom], ood_s9[dom]
            v_val = (ds_va['role'].sum(-1) > 0.5).float()
            pm_va = (valid_pair_mask(v_val) > 0.5)
            gt_va = torch.maximum(ds_va['edge'].float().amax(dim=2), ds_va['edge'].float().amax(dim=2).transpose(-1, -2))
            pm_va_bk = pm_va[:, None].expand_as(gt_va)
            sc_va = _score_whatif_split(m, ds_va, dev)
            v_thr = _best_val_threshold(gt_va[pm_va_bk].numpy(), sc_va[pm_va_bk].numpy())

            v_oo = (ds_ood['role'].sum(-1) > 0.5).float()
            pm_oo = (valid_pair_mask(v_oo) > 0.5)
            gt_oo = torch.maximum(ds_ood['edge'].float().amax(dim=2), ds_ood['edge'].float().amax(dim=2).transpose(-1, -2))
            pm_oo_bk = pm_oo[:, None].expand_as(gt_oo)
            sc_oo = _score_whatif_split(m, ds_ood, dev)
            n_graphs = len(ds_ood['x']) * ds_ood['a'].size(1)
            pd[dom] = _graph_metrics_s52(
                gt_oo[pm_oo_bk].numpy(), sc_oo[pm_oo_bk].numpy(), val_thresh=v_thr, n_graphs=n_graphs,
            )
        mean_d = {
            k: round(float(np.mean([pd[d][k] for d in valid_doms])), 4)
            for k in ('graph_auroc', 'graph_ap', 'val_f1', 'best_f1', 'shd_per_graph', 'edge_p_mean', 'edge_p_std')
        }
        out[tag] = dict(per_domain=pd, mean=mean_d)
        print(
            f'  [S53-CD:{tag:24s}] MEAN({len(valid_doms)} doms): AUROC={mean_d["graph_auroc"]:.4f} '
            f'AP={mean_d["graph_ap"]:.4f} ValF1={mean_d["val_f1"]:.4f} SHD={mean_d["shd_per_graph"]:.2f}',
            flush=True,
        )

    out_p = OUT_S53 / 'causal_discovery_v6_vs_s52.json'
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


if __name__ == '__main__':
    run_suite9_cd_v6()
