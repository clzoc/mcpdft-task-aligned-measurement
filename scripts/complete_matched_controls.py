"""Reproduce matched-K Haar controls with the original Linux/PySCF stack.
Run from R2_manuscript with python scripts/complete_matched_controls.py.
Writes a separate result file and checks the old run before changing K.
"""
import os,sys,json,math,pickle
from pathlib import Path
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
ROOT=Path(__file__).resolve().parents[1]
TADS=ROOT
sys.path[:0]=[str(TADS),str(TADS/'r2_support')]
import numpy as np
import run_01_budget_and_controls as b
import run_02_n2_11pt_pes as p
from tads.frames import HaarFamily
from tads.design import task_variances
from tads.systems import build_system
D=ROOT/'data'
a=json.loads((D/'results_01_budget_and_controls_eq.json').read_text())
s=json.loads((D/'results_02_n2_11pt_pes_eq.json').read_text())
j='Derandomize_Dense_Balance'
r='MatchedK_RandHaar'
out=D/'matched_dense_controls.json'
res={'budget':{},'scan':{}}
def flush():
    out.with_suffix('.tmp').write_text(json.dumps(res,indent=2,allow_nan=False,default=float))
    out.with_suffix('.tmp').replace(out)
def choose(system,order,K,seed,n):
    t=np.vstack([system.h_vec,system.gradient_pdft(system.dm1,system.dm2)])
    family=HaarFamily(system.n_orb,order)
    designs=[]
    for i in range(n):
        d=b.make_matched_random_design(family,K,seed+i,True)
        v=float(1e6*task_variances(system.chart,d.frames,d.weights,system.oracle,t)[1]/120000)
        designs.append((v,seed+i,d))
    v,chosen,d=sorted(designs,key=lambda u:u[0])[n//2]
    assert len(d.frames)==K and np.allclose(d.weights,1/K)
    return d,t,dict(seed=chosen,pool_variances=[v for v,_,_ in designs],median_var=v)
def summary():
    g=[res['scan'][k] for k in s['geometries']]
    stats={}
    for x in 'hf':
        M=np.array([z[x+'_streams'] for z in g])
        assert M.shape==(11,32)
        R=M-M[3]
        rms=lambda m:float(np.sqrt(np.mean(m*m)))
        stats[x]=dict(pooled=rms(M),maximum=max(map(rms,M)),relative=rms(np.delete(R,3,0)),endpoint=rms(R[-1]),npe=float(np.ptp(M,axis=0).mean()))
    res['summary']=stats
    flush()
if __name__=='__main__':
    design=pickle.loads((D/'designs_dense_balance.pkl').read_bytes())
    for key in ['co','n2']:
        rec=a['molecules'][key]
        obj=build_system(key)
        assert abs(obj.e_casci-rec['exact_Ha']['H'])<1e-7
        K=rec['arms'][j]['K']
        order=design['bench01'][key]['chain_order']
        d,t,info=choose(obj,order,K,2000,9)
        x=b.eval_arm_budgets(obj,d,t,order,'Haar_dense_matched',40000,budgets=a['budgets'],n_streams=32)
        assert x['K']==K
        res['budget'][key]=dict(x,**info)
        print(key,K,info,flush=True)
        flush()
    for i,(key,rec) in enumerate(s['geometries'].items()):
        bond=rec['bond_angstrom']
        obj=build_system('n2',bond_length=bond,orbitals='rhf',otxc='ftPBE',grid_level=1)
        assert abs(obj.e_casci-rec['e_h_exact_ha'])<1e-7
        assert abs(obj.energy_pdft(obj.dm1,obj.dm2)-rec['e_f_exact_ha'])<1e-7
        K=rec['arms'][j]['K']
        order=design['bench02'][key]['chain_order']
        d,t,info=choose(obj,order,K,5000+100*i,5)
        x=p.eval_arm(obj,d,t,order,20261208+round(1000*bond)+3)
        assert x['K']==K and len(x['f_streams'])==32
        res['scan'][key]=dict(x,**info)
        print(key,K,x["f_rmse"],flush=True)
        flush()
    summary()
    print(res["summary"])
