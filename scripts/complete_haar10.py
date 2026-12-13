"""Finite-shot matched-K Haar controls for Fig. 4. Run with the original PySCF stack."""
from pathlib import Path
import os, sys, time, json, hashlib, pickle, importlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'
M=ROOT
sys.path[:0]=[str(p) for p in (M,M/'r2_support')]
import numpy as np
from tads.design import Design, task_variances
from tads.frames import HaarFamily, identity_frame
from tads.estimator import Acquisition, cross_fitted_gls
exp=importlib.import_module('10_full_10mol_24q_new_scheme')
J='Derandomize_Dense_Balance'
R='Random_Dense_Balance'
source=D/'results_10_dense_10mol_24q.json'
base=json.loads(source.read_text())['molecules']
digest=hashlib.sha256(source.read_bytes()).hexdigest()
dest=D/'haar10_streams'
dest.mkdir(exist_ok=True)
def write(path,res):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(res,indent=2,allow_nan=False,default=float)+'\n')
    tmp.replace(path)
def simulate(spec):
    start=time.monotonic()
    rec=base[spec]
    path=dest/(spec+'.json')
    if path.exists():
        cached=json.loads(path.read_text())
        if cached['sha256']==digest and len(cached['f_streams'])==len(cached['h_streams'])==64:
            return cached
    print('Building',spec,flush=True)
    s,ref,mdl,_,tasks,_,_=exp.build_mol(spec)
    order=pickle.loads((D/'designs_10mol_dense.pkl').read_bytes())[spec]['chain_order']
    B=rec['budget']
    K=rec[J]['K']
    assert K==rec[R]['K'] and rec[J]['fs_budget']==B and rec[J]['fs_streams']==64
    w=np.full(K,1./K)
    hf=HaarFamily(s.n_orb,order)
    seeds=[9100+37*i+sum(map(ord,s.name)) for i in range(5)]
    target=np.array([rec[R]['var_H_seeds'],rec[R]['var_F_seeds']]).T
    chosen=int(np.argsort(target[:,1])[2])
    rows=[]
    for i,seed in enumerate(seeds):
        rng=np.random.default_rng(seed)
        for attempt in range(16):
            frames=[identity_frame(s.n_orb)]+[hf.sample(rng) for _ in range(K-1)]
            v=1e6*task_variances(s.chart,frames,w,s.oracle,tasks)/B
            if np.all(np.isfinite(v)) and np.max(v)<1.e8:
                break
        else:
            raise RuntimeError((spec,seed,'no full-rank draw'))
        rows.append([float(v[0]),float(v[1])])
        np.testing.assert_allclose(v,target[i],rtol=2e-5,atol=1e-7,err_msg=f'{spec}: draw {i+1}')
        if i==chosen:
            des=Design(frames=frames,weights=w)
    assert int(np.argsort(np.array(rows)[:,1])[2])==chosen
    assert sum(des.shots(B))==B and np.ptp(des.shots(B))<=1
    seed_mc=20261210+sum(map(ord,spec))
    rng=np.random.default_rng(seed_mc)
    acq=Acquisition(s.chart,des,mdl,target='uniform')
    eh0,ef0=s.e_casci,s.energy_pdft(s.dm1,s.dm2)
    res=dict(sha256=digest,spec=spec,K=K,budget=B,mc_seed=seed_mc,draw=chosen+1,
             seeds=seeds,variances_H_F=rows,h_streams=[],f_streams=[])
    print(spec,'verified all 5 draws, sampling draw',chosen+1,flush=True)
    for n in range(64):
        est=cross_fitted_gls(acq.simulate(s.oracle,B,rng,n_folds=5))
        eh,ef=s.energies(est.z(s.chart))
        res['h_streams'].append(float(1000*(eh-eh0)))
        res['f_streams'].append(float(1000*(ef-ef0)))
        if (n+1)%16==0:
            print(spec,n+1,'of 64',round(time.monotonic()-start,1),'s',flush=True)
    for t in ('H','F'):
        x=np.asarray(res[t.lower()+'_streams'])
        res['fs_rmse_'+t]=float(np.sqrt(np.mean(x*x)))
        res['fs_bias_'+t]=float(x.mean())
    res['fs_streams']=64
    write(path,res)
    print(spec,'RMSE',res['fs_rmse_F'],flush=True)
    return res
if __name__=='__main__':
    import fcntl
    lock=(dest/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as pool:
        results={r['spec']:r for r in pool.map(simulate,base)}
    assert len(results)==10
    write(D/'matched_haar10_64.json',results)
    print('Finished all 640 streams.',flush=True)
