"""Check the matched 10-case finite-shot comparison and reproduce the plotted RMSEs."""
from pathlib import Path
import hashlib, json, csv
import numpy as np
D=Path(__file__).resolve().parents[1]/'data'
J='Derandomize_Dense_Balance'
H='Derandomize_Dense_H'
R='Random_Dense_Balance'
ORDER=['n2@1.10','co','n2@1.80','c2','h2o2_c1_10e8o','c2h3f_c1_8e8o','o3_12e10o','naph_10e10o','cr2_r168_12e12o','cr2_r240_12e12o']
def summarize(row,seed):
    assert row['fs_streams']==64
    for key in 'HF':
        z=np.asarray(row[key.lower()+'_streams'])
        assert z.shape==(64,) and np.isfinite(z).all()
        rmse=float(np.sqrt(np.mean(z*z)))
        assert np.isclose(rmse,row['fs_rmse_'+key],rtol=1e-8)
        assert np.isclose(z.mean(),row['fs_bias_'+key],atol=1e-8)
    rng=np.random.default_rng(seed)
    stats=np.sqrt(np.mean(rng.choice(z,(10000,len(z)))**2,axis=1))
    return [rmse,*map(float,np.quantile(stats,[.025,.975]))]
def read_results():
    src=D/'results_10_dense_10mol_24q.json'
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    table=json.loads(src.read_text())['molecules']
    f=D/'matched_haar10_64.json'
    if not f.exists():raise FileNotFoundError('Run scripts/complete_haar10.py in the original PySCF environment first.')
    rand=json.loads(f.read_text())
    assert set(rand)==set(table)==set(ORDER)
    result={}
    for i,tag in enumerate(ORDER):
        v=table[tag];r=rand[tag];d=v[R]
        assert r['spec']==tag and r['sha256']==digest
        assert r['K']==d['K']==v[J]['K']
        assert r['budget']==v['budget']==v[J]['fs_budget']==v[H]['fs_budget']==(120000 if i<4 else 240000)
        assert r['mc_seed']==20261210+sum(map(ord,tag))
        assert len(r['seeds'])==5 and np.all(np.diff(r['seeds'])==37)
        target=np.array([d['var_H_seeds'],d['var_F_seeds']]).T
        np.testing.assert_allclose(r['variances_H_F'],target,rtol=2e-5,atol=1e-7)
        assert r['draw']==1+np.argsort(target[:,1])[2]
        assert np.isclose(target[r['draw']-1,1],d['var_F_med'])
        vals=[summarize(a,7120+3*i+j) for j,a in enumerate((v[J],v[H],r))]
        result[tag]=dict(shots=r['budget'],K=r['K'],K_H=v[H]['K'],draw=r['draw'],
                         seed=r['seeds'][r['draw']-1],rmse_H=r['fs_rmse_H'],rmse_F=r['fs_rmse_F'],stats=vals)
    return result
if __name__=='__main__':
    res=read_results()
    with (D/'matched_haar10_64.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['system','shots','K_joint_random','K_Honly','draw','seed','random_rmse_H']+
                   [a+'_'+q for a in ('joint','Honly','random') for q in ('rmse_F','lo95','hi95')])
        for tag,r in res.items():
            w.writerow([tag,*[r[k] for k in ('shots','K','K_H','draw','seed','rmse_H')],*sum(r['stats'],[])])
            print(tag,r['draw'],*[round(x[0],4) for x in r['stats']])
    print('Total Haar shots:',64*sum(z['shots'] for z in res.values()))
