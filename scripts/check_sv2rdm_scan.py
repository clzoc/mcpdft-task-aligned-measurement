"""Validate the independent N2 sv2RDM scan, preserve all budget runs and verify FCS.
Run from the revision root. Default is check-only. Use --publish to replace the scan
in the active literature JSON after the solver has finished successfully.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys
import numpy as np
BASE=Path(__file__).resolve().parents[1]
D=BASE/'data'
RUN=D/'sv2rdm_independent32'
LIT=D/'results_literature_fcs_sv2rdm.json'
OLD=D/'results_literature_fcs_sv2rdm_shared32.json'
BONDS=[80,90,100,110,125,145,160,180,200,220,250]
TAGS=[f'n2_r{i:03d}' for i in BONDS]
REF=BONDS.index(110)
N=32
def read(p):return json.loads(p.read_bytes())
def rms(x):return float(np.sqrt(np.mean(np.square(x))))
def require(b,why):
    if not b:raise ValueError(why)
def validate_fcs(d):
    cache=read(D/'sv2rdm_cache/fcs_all.json')
    for mol,n in [('c2',64),('co',32)]:
        f=d['equilibrium'][mol]['FCS']
        require(f==cache['eq'][mol] and f['n_streams']==n,'FCS '+mol)
        for budget,v in f['by_budget'].items():
            for k in ('H','F','C','ot'):
                a=np.array(v[k]['streams'])
                require(len(a)==n and np.isclose(v[k]['rmse'],rms(a)) and np.isclose(v[k]['bias'],a.mean()),mol+budget+k)
            np.testing.assert_allclose(v['F']['streams'],np.add(v['C']['streams'],v['ot']['streams']),atol=1e-7)
        s=d['equilibrium'][mol]['sv2RDM']
        require(s['n_streams']==8 and all(len(g['F']['streams'])==8 for g in s['by_budget'].values()),'Fig 2 stream count')
    f=d['n2_scan_120k']['FCS']
    require(f['geometries']==cache['n2_geoms'] and f['summary']==cache['n2_sum'],'FCS scan')
    for k in ['h','f']:
        a=np.array([f['geometries'][t][k+'_streams'] for t in TAGS])
        require(a.shape==(11,32) and np.isclose(rms(a),f['summary']['pooled_'+k.upper()+'_rmse']),'FCS pooled')
        np.testing.assert_allclose(np.ptp(a,axis=0),f['summary']['npe_'+k.upper()+'_streams'])
def read_one(idx):
    b,i=idx
    t=f'n2_r{b:03d}'
    x=read(RUN/f'{t}_b120000_r{i}.json')
    seed=202610018100+104729*(200+i+(0 if b==110 else 32*b))
    require((x['tag'],x['stream'],x['K'],x['budget'],x['seed'])==(t,i,30,120000,seed),str(idx))
    if b==110:
        require(x['source']=='retained_r110',str(idx))
    else:
        require(x['source']=='independent' and x['status']=='optimal' and x['exact_residual']<1e-6 and x['rank']>0,str(idx))
    vals=[x[k] for k in ['h_err','f_err','c_err','ot_err','tr_E','seconds','d2_err','gamma_err']]
    require(np.all(np.isfinite(vals)) and min(vals[4:])>0 and abs(vals[1]-vals[2]-vals[3])<1e-7,str(idx))
    return x
def collect():
    files=list(RUN.glob('n2_r*_b120000_r*.json'))
    require(len(files)==352,f'Incomplete scan ({len(files)}/352). No changes made.')
    with ThreadPoolExecutor(8) as pool:
        rows=list(pool.map(read_one,[(b,i) for b in BONDS for i in range(N)]))
    require(len({x['seed'] for x in rows})==352,'seed collision')
    require(len({(x['f_err'],x['h_err']) for x in rows})==352,'duplicate result')
    mat=lambda k:np.array([r[k] for r in rows]).reshape(11,N)
    return {k:mat(k) for k in ('h_err','f_err','c_err','ot_err','seconds','seed','tr_E')}
def aggregate(arr):
    s={'n_streams':N,'mean_seconds':float(arr['seconds'].mean()),'tr_E_mean':float(arr['tr_E'].mean()),
       'min_seconds':float(arr['seconds'].min()),'max_seconds':float(arr['seconds'].max())}
    g={t:dict(tr_E_mean=float(arr['tr_E'][j].mean()),seeds=arr['seed'][j].tolist()) for j,t in enumerate(TAGS)}
    rel={f'{b/100:.2f}':{} for b in BONDS if b!=110}
    for k in ('h','f'):
        u=k.upper()
        a=arr[k+'_err']
        d=a-a[REF]
        v=np.ptp(a,axis=0)
        for j,t in enumerate(TAGS):
            g[t].update({k+'_rmse':rms(a[j]),k+'_bias':float(a[j].mean()),k+'_streams':a[j].tolist()})
            if j!=REF:rel[f'{BONDS[j]/100:.2f}'][u+'_rel_rmse']=rms(d[j])
        s.update({f'pooled_{u}_rmse':rms(a),f'max_{u}_rmse':max(map(rms,a)),
          f'pooled_rel_{u}_rmse':rms(np.delete(d,REF,0)),f'De_{u}_rmse':rms(d[-1]),
          f'npe_{u}_mean':float(v.mean()),f'npe_{u}_streams':v.tolist()})
        np.testing.assert_allclose(v,[max(x)-min(x) for x in d.T])
    s['rel_per_R']=rel
    return {'K':30,'lambda':1.0,'column_space_projected':True,'geometries':g,'summary':s,
            'sampling':'32 streams, disjoint seeds across 11 geometries; 30 fixed rotations, 4000 shots per setting.'}
def verified():
    d=read(LIT)
    validate_fcs(d)
    arr=collect()
    g=aggregate(arr)
    if OLD.exists():
        old=read(OLD)
        require(old['equilibrium']==d['equilibrium'],'budget data changed')
        for i,t in enumerate(TAGS):
            prev=old['n2_scan_120k']['sv2RDM']['geometries'][t]
            for k in ('h_streams','f_streams'):
                prior=np.array(prev[k]);fresh=np.array(g['geometries'][t][k])
                if i==REF:np.testing.assert_array_equal(prior,fresh)
                else:require(not np.any(prior==fresh),'stale result '+t)
    d['n2_scan_120k']['sv2RDM']=g
    d['metadata']['fcs_definition']='Spin-coupled Haar FCS, Gaussian approximation for mean RDM coordinates, full nonlinear ftPBE. Covariance from 4000 rotations for C2/CO and 3000 per N2 geometry.'
    d['metadata']['sv2rdm_streams']='32 independent streams per N2 geometry; 8 per C2 and CO budget. Unprojected diagnostics are unchanged.'
    return d,arr
if __name__=='__main__':
    d,a=verified()
    if '--publish' in sys.argv:
        p=LIT.with_suffix('.json.tmp')
        p.write_bytes((json.dumps(d,indent=2)+'\n').encode())
        p.replace(LIT)
    else:require(read(LIT)==d,'active JSON differs from verified scan')
    print('352 records passed, 352 distinct seeds. Figure 2 budgets and FCS cache verified.')
    print({k:round(v,5) for k,v in d['n2_scan_120k']['sv2RDM']['summary'].items() if type(v) in (int,float)})
