"""Validate both noise sweeps. Use --apply only after all six adaptive fits finish.
--legacy-check verifies column mapping on the archived run without modifying files.
"""
from pathlib import Path
import argparse, json, math, re
p=argparse.ArgumentParser()
m=p.add_mutually_exclusive_group()
m.add_argument('--legacy-check',action='store_true')
m.add_argument('--apply',action='store_true')
args=p.parse_args()
root=Path(__file__).resolve().parents[1]
def read(f):return (root/f).read_text(encoding='utf8')
def load(k):return json.loads(read('data/'+k+'.json'))
a=load('results_03_noisy_hardware_eq')
b=load('results_04_wukong_jem_eq')
r='MatchedK_RandHaar_1D'
j='Derandomize_Dense_Balance_1D'
h='Derandomize_Dense_H_1D'
if not args.legacy_check:
    for old,key in [(a,'matched_noise_sweep'),(b,'matched_noise_calibrated')]:
        new=load(key)
        assert new['budget']==old['budget']==120000 and new['n_streams']==old['n_streams']==32
        assert new['shot_allocation']==old['shot_allocation']
        for mol in ('n2','co'):
            x=old['molecules'][mol];y=new['molecules'][mol]
            if old is a:x,y=x['part_a_2q_depol'],y['part_a_2q_depol']
            assert x.keys()==y.keys()
            for key in x:x[key][r]=y[key][r]
    pending=[]
    for mol,expected_k in [('n2',16),('co',26)]:
        for rate,entry in a['molecules'][mol]['part_a_2q_depol'].items():
            rand=entry[r]
            assert rand['K']==entry[j]['K']==expected_k
            assert 0 < rand['survival_rate'] <= 1
            for e in 'hf':
                vals=rand[e+'_streams']
                assert len(vals)==32
                assert math.isclose(rand[e+'_rmse'],math.sqrt(sum(v*v for v in vals)/32),abs_tol=1e-8)
        for scale,entry in b['molecules'][mol].items():
            for fit in ('GateOnly_Post_AJEM','REM_Post_AJEM'):
                if fit not in entry[r]:
                    pending.append((mol,scale,fit))
                    continue
                stats=entry[r][fit]
                for e in 'hf':
                    rms=math.hypot(stats[e+'_bias'],stats[e+'_sd']*math.sqrt(31/32))
                    assert abs(rms-stats[e+'_rmse'])<0.013, (mol,scale,fit,e)
    if pending:
        raise SystemExit('Incomplete adaptive results: '+str(pending))
s=read('si-noise-content.tex')
def row4(q):
    return [q[k][x+'_rmse'] for k in ('GateOnly_Post','GateOnly_Post_AJEM','GateRO_Post_noREM','REM_Post','REM_Post_AJEM') for x in ('f' if k=='GateOnly_Post_AJEM' else 'hf')]
def best(v,others):
    st=f'{v:.2f}'
    return r'\textbf{'+st+'}' if v==min(others) else st
cz=[];final=[]
for mol,label in [('n2','N$_2$'),('co','CO')]:
    aa=a['molecules'][mol]['part_a_2q_depol']
    bb=b['molecules'][mol]
    k=aa['0.0000'][r]['K']
    if not args.legacy_check:assert k==aa['0.0000'][j]['K']==load('matched_dense_controls')['budget'][mol]['K']
    cz.append(aa['0.0000'][r]['mean_cz'])
    for key,arms in aa.items():
        assert arms[r]['K']==k
        indices=[i for i,line in enumerate(s.splitlines()) if line.startswith(label+' & '+key+' & ')]
        assert len(indices)==1
        line=s.splitlines()[indices[0]]
        entries=[label,key]
        for idx in [j,h,r]:
            q=arms[idx]
            entries.append(f"{100*q['survival_rate']:.1f}"+r'\%')
            for x in ['h','f']:
                v=q[x+'_rmse']
                assert math.isfinite(v)
                assert len(q[x+'_streams'])==32
                entries.append(best(v,[arms[l][x+'_rmse'] for l in (j,h,r)]))
        target=' & '.join(entries)+r' \\'
        if args.legacy_check:assert line==target,(line,target)
        s=s.replace(line,target)
    for key,arms in bb.items():
        assert abs(arms[r]['mean_cz']-cz[-1])<.06
        vals=[row4(arms[l]) for l in [j,h,r]]
        for n,idx in enumerate([j,h,r]):
            tag=label+' & '+key+r'$\times$ & '+['joint design','H-only design','random Haar'][n]
            lines=[l for l in s.splitlines() if l.startswith(tag)]
            assert len(lines)==1
            line=lines[0]
            prefix=line.split(' & ',3)[:3]
            if n==2:prefix[2]=f'random Haar ({cz[-1]:.1f})'
            entries=[best(v,[row[i] for row in vals]) if i not in (3,4) else f'{v:.2f}' for i,v in enumerate(vals[n])]
            target=' & '.join(prefix+entries)+r' \\'
            if args.legacy_check:assert line==target,(line,target)
            s=s.replace(line,target)
    final.append(row4(bb['1.00'][r])[-1])
    print(mol,k,cz[-1],final[-1])
if not args.legacy_check:
    assert final[0]>4.36 and final[1]>4.68,'Review interpretation of full-noise comparison'
    s=s.replace('the random control uses 22 and 31','the random control matches the joint design at 16 and 26')
    s=s.replace('$106.9$--$108.4$ for budget-matched random Haar',f'$%s/%s$ for matched random Haar' % (format(cz[0],'.1f'),format(cz[1],'.1f')))
    s=s.replace('Haar (107--108)',f'Haar ({cz[0]:.0f}--{cz[1]:.0f})')
    t=read('sec-4.tex').replace('allowing the number of settings to differ across protocols','with 16 settings for N$_2$ and 26 for CO in both the joint and random designs')
    t=t.replace('compared with 107 for random settings',f'compared with {cz[0]:.0f} for random settings')
    t=t.replace('from 9.73 to 4.36',f'from {final[0]:.2f} to 4.36').replace('from 11.14 to 4.68',f'from {final[1]:.2f} to 4.68')
    assert 'random control matches' in s and 'both the joint and random designs' in t
    if args.apply:
        for f,txt in [('si-noise-content.tex',s),('sec-4.tex',t)]:
            (root/f).write_text(txt,encoding='utf8')
print('Noise data checks passed.')

