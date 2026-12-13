"""Audit finite-shot data independently of plot generation. Python 3.9+, stdlib."""
from pathlib import Path
import json,csv,statistics,math
D=Path(__file__).resolve().parents[1]/'data'
def read(key):return json.loads((D/(key+'.json')).read_text())
a=read('results_01_budget_and_controls_eq')
s=read('results_02_n2_11pt_pes_eq')['geometries']
z=read('matched_dense_controls')
J='Derandomize_Dense_Balance'
R='MatchedK_RandHaar'
def rms(xx):return math.sqrt(statistics.mean(x*x for x in xx))
def check(run,kind,n):
    out=[]
    for x in ('h','f'):
        y=run[x+'_streams']
        assert len(y)==n and all(map(math.isfinite,y))
        expected=run[x+'_rmse'] if kind=='scan' else run[x.upper()]['rmse']
        assert math.isclose(rms(y),expected,abs_tol=1e-7)
        out.append(rms(y))
    return out
def median_check(run,count):
    assert len(run['pool_variances'])==count
    assert run['median_var']==statistics.median(run['pool_variances'])
rows=[]
for mol in ('co','n2','c2'):
    arms=a['molecules'][mol]['arms']
    joint=arms[J]
    rand=z['budget'].get(mol,arms[R])
    assert joint['K']==rand['K']
    if mol!='c2':median_check(rand,9)
    for B in a['budgets']:
        n=64 if mol=='c2' else 32
        row=['budget',mol,'',B,n,joint['K'],rand.get('seed','')]
        for arm in (joint,rand):
            run=arm['by_budget'][str(B)]
            assert run['n_ok']==n and run['n_fail']==0
            row+=check(run,'budget',n)
        rows.append(row+['',''])
for key,g in s.items():
    joint=g['arms'][J]
    rand=z['scan'][key]
    assert joint['K']==rand['K']
    median_check(rand,5)
    rows.append(['scan','n2',g['bond_angstrom'],120000,32,joint['K'],rand['seed'],
                 *check(joint,'scan',32),*check(rand,'scan',32),g['ref_err_mEh']['F'],g['cos_g_sp']])
assert len(s)==len(z['scan'])==11
for x in 'hf':
    for name,arm in [('joint',{k:v['arms'][J] for k,v in s.items()}),('random',z['scan'])]:
        errors=[arm[k][x+'_streams'] for k in s]
        base=arm['n2_r110'][x+'_streams']
        diffs=[[v-w for v,w in zip(e,base)] for e in errors]
        summary=dict(pooled=rms(v for e in errors for v in e),maximum=max(map(rms,errors)),
                     relative=rms(v for e in diffs for v in e) * math.sqrt(11/10),
                     endpoint=rms(diffs[-1]),npe=statistics.mean(max(t)-min(t) for t in zip(*errors)))
        print(x,name,{k:round(v,2) for k,v in summary.items()})
        if name=='random':
            assert all(math.isclose(v,z['summary'][x][k],abs_tol=1e-8) for k,v in summary.items())
with (D/'matched_comparisons.csv').open('w',newline='',encoding='utf8') as f:
    c=csv.writer(f)
    c.writerow(['series','molecule','bond_angstrom_scan','shots','streams_per_arm','K_both','new_seed',
                'joint_H_rmse_mEh','joint_F_rmse_mEh','random_H_rmse_mEh','random_F_rmse_mEh',
                'SP_F_signed_error_mEh_scan','SP_CASCI_gradient_cosine_scan'])
    c.writerows(rows)
print(len(rows),'pairs checked')

