"""Independent correlation reconstruction and length-stratified matching controls."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta

from common import OUT, RESULTS
from probe_checkpoint import atomic_json


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
THRESHOLDS = np.arange(1, 10) / 10


def load_profiles(model):
    path = RESULTS / 'sae_features' / model / 'residue/protein_summaries.h5'
    with h5py.File(path) as handle:
        ids = handle['protein_ids'].asstr()[:]
        order = np.argsort(ids)
        assert len(np.unique(ids)) == len(ids)
        data = handle['protein_max_activations'][:][order]
        lengths = handle['offsets'][:, 1][order]
    fields = np.flatnonzero(data.max(0) > 0)
    return ids[order], lengths, fields, torch.from_numpy(data[:, fields]).to(DEVICE)


def bins(lengths):
    order = np.argsort(lengths, kind='stable')
    parts = list(np.split(order, np.arange(50, len(order), 50)))
    if len(parts) > 1 and len(parts[-1]) < 25:
        parts[-2:] = [np.concatenate(parts[-2:])]
    return parts


def normalized(data, strata=None):
    a = data.double()
    if strata is None:
        a -= a.mean(0)
    else:
        for rows in strata:
            a[rows] -= a[rows].mean(0)
    norms = torch.linalg.vector_norm(a, dim=0)
    return a / torch.where(norms > 0, norms, 1.), norms > 0


def array(t):
    return t.detach().cpu().numpy()


def coverage(scores, denominator=None):
    denominator = len(scores) if denominator is None else denominator
    return {str(t): int(np.sum(scores > t)) / denominator for t in THRESHOLDS}


def heldout(x, y, length, discovery, adjusted):
    scores = []
    for rows in (discovery, ~discovery):
        strata = bins(length[rows]) if adjusted else None
        a, va = normalized(x[rows], strata)
        b, vb = normalized(y[rows], strata)
        if not scores:
            source = torch.where(va)[0]
            target = torch.where(vb)[0]
            corr = a[:, source].T @ b[:, target]
            pairs = [(source, target[corr.argmax(1)]), (target, source[corr.argmax(0)])]
            scores.append(None)
        else:
            for left, right in (pairs[0], pairs[1][::-1]):
                score = (a[:, left] * b[:, right]).sum(0)
                score[~(va[left] & vb[right])] = torch.nan
                scores.append(array(score))
    return [{'eligible': len(s), 'undefined': int(np.isnan(s).sum()), 'coverage': coverage(s)}
            for s in scores[1:]]


def null(x, y, strata, length, rng, ids):
    a, av = normalized(x)
    b, bv = normalized(y)
    sample = np.sort(rng.choice(np.flatnonzero(array(av)), 256, replace=False))
    a, b = a[:, sample].contiguous(), b[:, bv].contiguous()
    obs = array((a.T @ b).amax(1))
    dist, distance = [], []
    for _ in range(99):
        p = np.arange(len(length))
        for g in strata:
            p[g] = rng.permutation(g)
        distance.append(np.abs(length-length[p]).mean())
        dist.append(float(np.mean(array((a[p].T @ b).amax(1)) > .3)))
    above = int(np.sum(dist >= np.mean(obs > .3)))
    return {'source_ids': ids[sample].tolist(), 'target_count': b.shape[1],
            'observed': coverage(obs), 'null_fraction_gt_03': dist,
            'mean_null': float(np.mean(dist)), 'range95': np.quantile(dist,[.025,.975]).tolist(),
            'mean_absolute_permuted_length_difference': float(np.mean(distance)),
            'exceedances': above, 'add_one_p': (1+above)/100,
            'mc_binomial_interval': [float(beta.ppf(.025,above,100-above)) if above else 0.,
                                     float(beta.ppf(.975,above+1,99-above)) if above<99 else 1.]}


def main():
    torch.set_num_threads(4)
    ids, length, f3, x = load_profiles('esm3')
    other, other_length, f2, y = load_profiles('esm2')
    assert np.array_equal(ids, other) and np.array_equal(length, other_length)
    assignment = json.loads((OUT/'clusters.json').read_text())
    clusters = np.asarray([assignment[p] for p in ids])
    group, rep = np.unique(clusters, return_index=True)
    randomized = np.random.default_rng(2288).permutation(group)
    discovery = np.isin(group,randomized[:len(group)//2])
    rng = np.random.default_rng(1204)
    out = {'analysis_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'ordered_models':['esm3','esm2'], 'proteins':len(ids), 'clusters':len(group),
           'split_seed':2288,'sampling_seed':1204,'device':DEVICE}
    a, _ = normalized(x)
    b, _ = normalized(y)
    c = array(a.T @ b)
    for i,j in [(0,0),(4,13),(40,91),(139,472)]:
        assert abs(c[i,j]-np.corrcoef(array(x[:,i]),array(y[:,j]))[0,1]) < 1e-10
    toy, varies = normalized(torch.tensor([[0.,1.,0.],[0.,1.,2.],[2.,1.,0.]]))
    assert varies.tolist()==[True,False,True] and abs((toy.T@toy)[0,2].item()+.5)<1e-12
    del a,b
    left, right = c.argmax(1), c.argmax(0)
    rs, cs = linear_sum_assignment(c, maximize=True)
    score = c[rs,cs]
    with np.load(OUT/'matching_pairs.npz') as previous:
        assert np.array_equal(previous['source_ids'], f3) and np.array_equal(previous['target_ids'], f2)
        old = np.searchsorted(f2, previous['best_target'])
    diff = c[np.arange(len(left)),left]-c[np.arange(len(left)),old]
    out['implementation_comparison'] = {'changed_forward_choices':int(np.sum(old!=left)),
        'largest_double_precision_score_gap':float(diff.max()),
        'threshold_class_changes':int(np.sum((c.max(1)>.3)!=(c[np.arange(len(left)),old]>.3)))}
    mutual = right[left] == np.arange(len(left))
    reciprocal_scores = c[np.flatnonzero(mutual),left[mutual]]
    out['full'] = [{'active':size,'unique_targets':len(np.unique(best)),
                    'best':coverage(best_r), 'assignment':coverage(score,size),
                    'reciprocal':coverage(reciprocal_scores,size)}
                   for size,best,best_r in [(len(f3),left,c.max(1)),(len(f2),right,c.max(0))]]
    np.savez_compressed(OUT/'independent_matching_pairs.npz',esm3=f3,esm2=f2,
                        esm3_best=f2[left],esm2_best=f3[right],assignment_esm3=f3[rs],
                        assignment_esm2=f2[cs],assignment_r=score,
                        best_r_esm3=c.max(1),best_r_esm2=c.max(0),
                        representative_ids=ids[rep].astype(str),discovery=discovery)
    del c
    x,y,length=x[rep],y[rep],length[rep]
    strata = bins(length)
    out['bins']=[[int(length[s].min()),int(length[s].max()),len(s)] for s in strata]
    out['discovery_validation_sizes']=[int(discovery.sum()),int((~discovery).sum())]
    for adjusted in (False,True):
        out['heldout_centered' if adjusted else 'heldout_raw']=heldout(x,y,length,discovery,adjusted)
    for source,target,name,fields in [(x,y,'esm3',f3),(y,x,'esm2',f2)]:
        out['restricted_null_'+name]=null(source,target,strata,length,rng,fields)
    atomic_json(OUT/'independent_matching_review.json',out)
    print('Finished independent matching and restricted permutations.',flush=True)


if __name__=='__main__':
    main()
