"""Trace accession/residue labels and independently score both probe cohorts."""
import json
from itertools import combinations

import h5py
import numpy as np
from scipy import sparse, stats

from common import OUT, RESULTS, ROOT, full_column_shuffle, within_protein_shuffle
from probe_checkpoint import atomic_json
from run_probe_controls import legacy_shuffle


def auc(y,s):
    pos=y.astype(bool)
    n=pos.sum()
    ranks=stats.rankdata(s)
    return float((ranks[pos].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def ap(y,s):
    seq=np.argsort(-s,kind='stable')
    y,s=y[seq],s[seq]
    end=np.r_[np.flatnonzero(np.diff(s)),len(s)-1]
    hits=y.cumsum()[end]
    return float(np.sum(np.diff(hits,prepend=0)*hits/(end+1))/hits[-1])


def toy_controls():
    groups=np.repeat([0,1],4)
    x=sparse.csr_matrix([[1,0],[0,6],[2,0],[0,0],[0,7],[3,0],[0,8],[4,0]])
    old=legacy_shuffle(x,1204).toarray()
    global_x=full_column_shuffle(x,1204).toarray()
    within=within_protein_shuffle(x,groups,1204).toarray()
    orig=x.toarray()
    assert np.array_equal(old>0,orig>0) and not np.array_equal(old,orig)
    assert np.array_equal(np.sort(global_x,axis=0),np.sort(orig,axis=0))
    assert not np.array_equal(global_x>0,orig>0)
    assert all(sorted(map(tuple,within[groups==g]))==sorted(map(tuple,orig[groups==g])) for g in [0,1])
    assert not np.array_equal(within,orig)
    return {'input':orig.tolist(),'legacy':old.tolist(),'global':global_x.tolist(),'within':within.tolist()}


def main():
    clusters=json.loads((OUT/'clusters.json').read_text())
    seqs=json.loads((ROOT/'data/eval_expanded/sequences.json').read_text())
    meta=json.loads((ROOT/'data/eval_expanded/metadata.json').read_text())
    hom=set(json.loads((OUT/'training_homology_audit.json').read_text())['evaluation_ids_identity50'])
    with h5py.File(RESULTS/'sae_features/esm3/residue/protein_summaries.h5') as f:
        ids=f['protein_ids'].asstr()[:].astype(str)
        starts,length=f['offsets'][:].T
    assert np.array_equal(list(map(len,[seqs[p] for p in ids])),length)
    labels=np.zeros(sum(length),dtype=bool)
    for pid,start,n in zip(ids,starts,length):
        for annot in meta[pid]['features']:
            if annot['type'] in ['Binding site','Metal binding','Active site','Site']:
                begin,end=annot['start'],annot['end']
                if begin is not None and end is not None:
                    loci=np.arange(max(begin,1),min(end,n)+1)
                    labels[start+loci-1]=True
    result={'toy_shuffles':toy_controls(),'cohorts':{}}
    for directory in [OUT,OUT/'probes_overlap_excluded']:
        split=json.loads((directory/'probe_split.json').read_text())
        saved=json.loads((directory/'combined_probe_controls.json').read_text())
        report={'partitions':{},'metrics':{},'selected_C_warnings':[]}
        partitions={key:set(split[key]) for key in ['train','validation','test']}
        for a,b in combinations(partitions.values(),2):
            assert a.isdisjoint(b)
            assert {clusters[p] for p in a}.isdisjoint({clusters[p] for p in b})
            assert {seqs[p] for p in a}.isdisjoint({seqs[p] for p in b})
        assert set.union(*partitions.values())==(set(ids) if directory==OUT else set(ids)-hom)
        with np.load(directory/'probe_rows.npz') as rows:
            for key in partitions:
                r=rows[key]
                pi=np.searchsorted(starts,r,side='right')-1
                assert len(np.unique(r))==len(r) and set(ids[pi])<=partitions[key]
                report['partitions'][key]=[len(partitions[key]),len(r),int(labels[r].sum())]
            test=rows['test']
        pi=np.searchsorted(starts,test,side='right')-1
        proteins=ids[pi]
        groups=np.array([clusters[p] for p in proteins])
        y=labels[test]
        rows_by_protein=np.split(np.arange(len(test)),np.flatnonzero(np.diff(pi))+1)
        mixed=[r for r in rows_by_protein if 0<y[r].sum()<len(r)]
        report['mixed_proteins']=len(mixed)
        report['positive_examples']=[[str(proteins[i]),int(test[i]-starts[pi[i]]+1)] for i in np.flatnonzero(y)[:5]]
        for model,items in saved['prediction_files'].items():
            for name,where in items.items():
                with np.load(ROOT/where['path']) as pred:
                    for k,v in [('y',y),('cluster',groups),('protein',proteins)]:
                        assert np.array_equal(v,pred[k]),(model,name,k)
                    score=pred['score']
                record=saved['models'][model][name]
                values=[auc(y,score),ap(y,score),float(np.mean([auc(y[r],score[r]) for r in mixed]))]
                assert np.allclose(values,[record[k] for k in ['auroc','average_precision','macro_within_protein_auroc']],atol=1e-10,rtol=0)
                grid={float(c):val for c,val in record['selection_grid'].items()}
                assert grid[record['selected_C']]==max(grid.values())
                if record['convergence_warning']:
                    report['selected_C_warnings'].append([model,name])
                report['metrics'][model+'/'+name]=values
        result['cohorts'][directory.name]=report
    atomic_json(OUT/'independent_probe_review.json',result)
    for key,value in result['cohorts'].items():
        print(key,value['partitions'],value['mixed_proteins'],len(value['metrics']),value['selected_C_warnings'])


if __name__=='__main__':
    main()
