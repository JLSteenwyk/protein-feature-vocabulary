"""Recover submitted GO summaries and compare annotation burden on exact size support."""
import json
from collections import Counter, defaultdict

import h5py
import numpy as np
from scipy import sparse, stats

from common import OUT, RESULTS, ROOT
from probe_checkpoint import atomic_json


def main():
    meta=json.loads((ROOT/'data/eval_expanded/metadata.json').read_text())
    path=RESULTS/'sae_features/esm3/residue/protein_summaries.h5'
    with h5py.File(path) as f:
        ids=f['protein_ids'].asstr()[:]
        annotations=[{g['id'] for g in meta[p]['go_terms'] if g.get('id')} for p in ids]
        bg=np.flatnonzero([bool(a) for a in annotations])
        anns=[annotations[i] for i in bg]
        pop=Counter(t for a in anns for t in a)
        allterms=sorted(pop)
        with np.load(OUT/'go_complete_tests/esm3_tests.npz') as z:
            fid, counts=z['feature_ids'],z['n_enriched']
            assert np.array_equal(z['background_protein_ids'],ids[bg]) and list(z['term_ids'])==allterms
            studies=sparse.csr_matrix((z['study_data'],z['study_indices'],z['study_indptr']),shape=z['study_shape'])
            ns=np.diff(studies.indptr)
            burden=(studies@np.array(list(map(len,anns))))/np.maximum(ns,1)
            checked=[]
            eligible=np.flatnonzero(z['eligible'])
            for ri in np.random.default_rng(1204).choice(eligible,12,replace=False):
                v=f['protein_max_activations'][:,fid[ri]][bg]
                chosen=np.flatnonzero(v>=np.quantile(v[v>0],.9))
                assert np.array_equal(chosen,studies.getrow(ri).indices)
                overlaps=Counter(t for i in chosen for t in anns[i])
                p=np.ones(len(allterms))
                for j,t in enumerate(allterms):
                    k=overlaps[t]
                    if k:
                        table=[[k,len(chosen)-k],[pop[t]-k,len(bg)-len(chosen)-pop[t]+k]]
                        p[j]=stats.fisher_exact(table,alternative='greater').pvalue
                passed=(stats.false_discovery_control(p)<.05)&np.array([overlaps[t]>=2 for t in allterms])
                assert passed.sum()==counts[ri]
                checked.append([int(fid[ri]),int(ns[ri]),int(passed.sum())])
    per=json.loads((OUT/'cross_modal_complete.json').read_text())['per_feature']
    cats=np.array([r['category'] for r in sorted(per,key=lambda r:r['feature_id'])])[fid]
    groups={c:{'total':int((cats==c).sum()),'zero':int(np.sum((cats==c)&(counts==0))),
               'median':float(np.median(counts[cats==c])),
               'enriched_only_median':float(np.median(counts[(cats==c)&(counts>0)])) if np.any((cats==c)&(counts>0)) else None}
            for c in np.unique(cats)}
    controls=defaultdict(list)
    for i in np.flatnonzero((cats=='unclassified')&(ns>=3)):
        controls[ns[i]].append(i)
    pairs=[]
    for i in sorted(np.flatnonzero((cats=='enhanced')&(ns>=3)),key=lambda i:(ns[i],fid[i])):
        options=controls[ns[i]]
        if options:
            j=min(options,key=lambda j:(abs(burden[i]-burden[j]),fid[j]))
            pairs.append((i,j))
            options.remove(j)
    a,b=np.array(pairs).T
    diff=counts[a]-counts[b]
    old=json.loads((RESULTS/'decoder_pca.json').read_text())['feature_metadata']
    historical={}
    for cat in ['enhanced','invariant']:
        vals=[r['n_go_terms'] for r in old if r['cross_modal_category']==cat and r['n_go_terms']>0]
        historical[cat]=[len(vals),float(np.median(vals))]
    def describe(a,b):
        return {'size_medians':[float(np.median(ns[i])) for i in (a,b)],
                'burden_means':[float(burden[i].mean()) for i in (a,b)],
                'burden_standardized_difference':float((burden[a].mean()-burden[b].mean())/
                      np.sqrt((burden[a].var(ddof=1)+burden[b].var(ddof=1))/2)),
                'term_medians':[float(np.median(counts[i])) for i in (a,b)]}
    oldmain=json.loads((RESULTS/'cross_modal_convergence_analysis.json').read_text())
    res={'submitted_ed9':historical,'submitted_fig3':oldmain['cross_modal_go_enrichment'],
         'recalculated_term_families':checked,'n_background':[len(bg),len(allterms)],'groups':groups,
         'before':describe(np.flatnonzero((cats=='enhanced')&(ns>=3)),np.flatnonzero((cats=='unclassified')&(ns>=3))),
         'matched':describe(a,b),'median_paired_difference':float(np.median(diff)),
         'pairs':np.column_stack([fid[a],fid[b]]).tolist(),'n_pairs':len(a),
         'untestable_enhanced':int(np.sum((cats=='enhanced')&(ns<3)))}
    atomic_json(OUT/'independent_go_review.json',res)
    print({k:v for k,v in res.items() if k not in ['pairs','recalculated_term_families']})


if __name__=='__main__':
    main()
