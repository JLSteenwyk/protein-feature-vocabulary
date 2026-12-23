"""Independent arithmetic for reported head, steering and circuit contrasts."""
import json
import numpy as np
from scipy.special import softmax, rel_entr

from common import OUT, RESULTS
from probe_checkpoint import atomic_json


def read(path):
    return json.loads(path.read_text())


def heads():
    folder=OUT/'corrected_head_evaluation'
    clusters=read(OUT/'clusters.json')
    data={}
    for path in sorted(folder.glob('*.npz')):
        row={}
        with np.load(path) as z:
            for modality in ['S','S_St']:
                def calls(name):
                    logits=z[f'{modality}__{name}__ss8_logits'].astype(float)
                    prob=softmax(logits[:,3:],axis=1)
                    return np.stack([prob[:,:3].sum(1),prob[:,[4,5]].sum(1),prob[:,[3,6,7]].sum(1)]).argmax(0)
                base=calls('normal')
                names=[k.split('__')[1] for k in z if k.startswith(modality+'__') and k.endswith('ss8_logits')]
                row[modality]={k:float(np.mean(calls(k)!=base)) for k in names}
        data[path.stem]=row
    array=np.array([[r[m]['target_L0H7'] for m in ['S','S_St']] for r in data.values()])
    groups=np.array([clusters[p] for p in data])
    delta=array[:,1]-array[:,0]
    choices=[np.flatnonzero(groups==c) for c in np.unique(groups)]
    rng=np.random.default_rng(1204)
    resamples=[delta[np.concatenate([choices[i] for i in rng.integers(len(choices),size=len(choices))])].mean() for _ in range(2000)]
    atlas=read(RESULTS/'attention_atlas.json')
    m=np.array(atlas['mean_jsd_matrix'])
    peak=np.unravel_index(np.argmax(m),m.shape)
    return {'proteins':len(data),'clusters':len(choices),'head_ss3_means':array.mean(0).tolist(),
            'ss3_paired_delta':float(delta.mean()),'cluster_interval_seed1204':np.quantile(resamples,[.025,.975]).tolist(),
            'largest_noop':max(r[m]['noop'] for r in data.values() for m in r),
            'atlas_peak':list(map(int,peak)), 'atlas_peak_jsd':float(m[peak]),'l0h7_jsd':float(m[0,7]),
            'responsive_2_9':int(np.sum(m[2:10]>.1)), 'responsive_total':int(np.sum(m>.1))}


def steering():
    folder=OUT/'steering_controls'
    identity=read(folder/'identity.json')
    target=identity['directions']['target']['feature_ids']
    cols=[identity['monitored_feature_ids'].index(fid) for fid in target]
    out={}
    for strength in [-50,50]:
        rows=[]
        for p in identity['cohort']['evaluation']:
            base=folder/'records'/p
            with np.load(base/'normal.npz') as f:
                prob=softmax(f['sequence_logits'].astype(float),axis=1)
                z=f['monitored_activations'][:,cols].astype(float)
            kls=[]
            for direction in ['target']+[f'decoder_{s}' for s in range(2288,2293)]:
                with np.load(base/f'{direction}_alpha_{strength}.npz') as f:
                    pert=softmax(f['sequence_logits'].astype(float),axis=1)
                    kls.append(rel_entr(prob,pert).sum(1).mean())
                    if direction=='target':
                        disagreement=np.mean(prob.argmax(1)!=pert.argmax(1))
                        change=(f['monitored_activations'][:,cols]-z).mean()
            rows.append([disagreement,change,kls[0]-np.mean(kls[1:])])
        out[str(strength)]=np.mean(rows,axis=0).tolist()
    return out


def circuits():
    out={}
    for model,pair in [('esm2','16_24'),('esm3','16_33'),('esm3','33_42')]:
        directory=OUT/'circuit_controls'/model/pair
        rows=[]
        for path in sorted(directory.glob('*.npz')):
            labels=read(path.with_suffix('.json'))['conditions']
            with np.load(path) as f:
                m=f['downstream_mean'].astype(float)
            normal,recon=m[labels.index('normal')],m[labels.index('reconstruction')]
            assert np.array_equal(normal,m[labels.index('noop')])
            corrected=m[[i for i,s in enumerate(labels) if s.startswith('reconstruction_')]]-recon
            residual=m[[i for i,s in enumerate(labels) if s.startswith('residual_preserving_')]]-normal
            assert corrected.shape==residual.shape==(100,50)
            rows.append([np.abs(recon-normal).mean(),np.abs(corrected).mean(),np.abs(residual).mean()])
        assert len(rows)==100
        out[model+'/'+pair]=np.mean(rows,axis=0).tolist()
    return out


if __name__=='__main__':
    out={'heads':heads(),'steering':steering(),'circuits':circuits()}
    atomic_json(OUT/'independent_intervention_review.json',out)
    print(out)
