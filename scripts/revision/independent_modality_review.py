"""Reconstruct paired activity, cohort identity, and cluster-representative classifications."""
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import torch
from Bio.Data.PDBData import protein_letters_3to1
from scipy.stats import false_discovery_control, wilcoxon

from common import ROOT, RESULTS, OUT
from probe_checkpoint import atomic_json


def classify(s, st, rows):
    pvals, effects, masks = [], [], []
    for start in range(0,s.shape[1],96):
        cols = slice(start,start+96)
        a,b = s[rows,cols],st[rows,cols]
        d = b.astype(float)-a
        sd = d.std(0)
        effects.extend(np.divide(d.mean(0),sd,out=np.zeros_like(sd),where=sd>0))
        masks.extend(np.column_stack([a.max(0)>0,b.max(0)>0,np.count_nonzero(d,axis=0)>=10]))
        for v in d.T:
            u = v[v!=0]
            pvals.append(wilcoxon(u).pvalue if len(u)>=10 else 1.)
    sa,ta,eligible = np.array(masks).T
    active = sa|ta
    q = np.ones(len(active))
    q[active] = false_discovery_control(np.array(pvals)[active])
    effect = np.array(effects)
    cats=np.select([~active,(q<.05)&(effect>.2),(q<.05)&(effect<-.2)],
                   ['inactive','enhanced','suppressed'],default='unclassified')
    return cats, {'proteins':len(rows),'eligible':int(eligible.sum()),
                  'both':int((sa&ta).sum()),'only_s':int((sa&~ta).sum()),'only_st':int((ta&~sa).sum()),
                  'counts':dict(Counter(cats)), 'only_st_by_category':dict(Counter(cats[ta&~sa]))}


def structure_sequence(path):
    atoms={}
    with path.open('rb') as handle:
        for line in handle:
            if line.startswith(b'ATOM  ') and line[21:22]==b'A' and line[12:16].strip()==b'CA':
                atoms[line[22:27]]=protein_letters_3to1.get(line[17:20].decode(),'X')
    return ''.join(atoms.values())


def main():
    sequences=json.loads((ROOT/'data/eval_expanded/sequences.json').read_text())
    structures=ROOT/'data/eval_expanded/structures'
    group=json.loads((OUT/'clusters.json').read_text())
    with np.load(OUT/'cross_modal_protein_means.npz') as f:
        ids,s,st=f['ids'],f['s'],f['sst']
    assert len(np.unique(ids))==len(ids)
    index={p:i for i,p in enumerate(ids)}
    paired=RESULTS/'cross_modal'
    state=torch.load(ROOT/'models/sae_1.5M/esm3_residue_ef8_k64/best.pt',map_location='cpu',weights_only=False)
    weights=state['model_state_dict']
    good, length_errors, traces, missing=[],[],[],[]
    max_trace_difference = 0.
    seen=set()
    for src in sorted((paired/'S_only/residue_L33').glob('*.h5')):
        with h5py.File(src) as f, h5py.File(paired/'S_St/residue_L33'/src.name) as h:
            names=f['ids'].asstr()[:]
            offsets=f['offsets'][:]
            assert np.array_equal(names,h['ids'].asstr()[:]) and np.array_equal(offsets,h['offsets'][:])
            for name,(_,off,n) in zip(names,offsets):
                assert name not in seen
                seen.add(name)
                path=structures/(name+'.pdb')
                if not path.exists():
                    missing.append(name)
                    continue
                seq=structure_sequence(path)
                if len(seq)!=n:
                    length_errors.append([name,len(seq),int(n)])
                if seq==sequences[name] and len(seq)==n:
                    good.append(index[name])
                if len(traces)<3:
                    errs=[]
                    for handle, ref in ((f,s),(h,st)):
                        x=torch.from_numpy(handle['activations'][off:off+n].astype('f4'))
                        v=torch.nn.functional.linear(x-weights['pre_bias'],weights['encoder.weight'],weights['encoder.bias'])
                        top,coord=v.topk(64)
                        means=torch.zeros(s.shape[1],dtype=torch.float64)
                        means.scatter_add_(0,coord.flatten(),top.clamp_min(0).flatten().double())
                        err=float(np.max(np.abs(means.numpy()/n-ref[index[name]])))
                        errs.append(err)
                    traces.append([name,int(n),errs])
                    max_trace_difference=max(max_trace_difference,*errs)
    assert seen==set(ids)
    good=np.array(sorted(good))
    order=np.argsort(ids)
    _,first=np.unique([group[p] for p in ids[order]],return_index=True)
    primary, report=classify(s,st,np.arange(len(ids)))
    existing=json.loads((OUT/'cross_modal_complete.json').read_text())['per_feature']
    assert list(primary)==[r['category'] for r in sorted(existing,key=lambda r:r['feature_id'])]
    sensitivity, reduced=classify(s,st,order[first])
    record={'primary':report,'cluster_representatives':reduced,
            'cluster_transitions':dict(Counter('/'.join(p) for p in zip(primary,sensitivity))),
            'evaluation_sequence_exact':len(good),'pdb_length_differences':length_errors,
            'missing_structures':missing,'sequence_mismatch_ids':sorted(set(ids)-set(ids[good])),
            'manual_encoder_traces':traces,'max_trace_abs_difference':max_trace_difference,
            'excluded_evaluation_proteins':len(set(sequences)-seen),
            'cohort_median_evaluation_length':{k:float(np.median([len(sequences[p]) for p in cohort]))
                 for k,cohort in [('included',seen),('excluded',set(sequences)-seen)]}}
    if len(good)!=len(ids):
        record['exact_sequence_sensitivity']=classify(s,st,good)[1]
    atomic_json(OUT/'independent_modality_review.json',record)
    print(report,reduced,len(good),max_trace_difference,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
