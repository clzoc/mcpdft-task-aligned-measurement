"""Synchronize text and tables with verified independent streams. Run from scripts/."""
from pathlib import Path
import re,os,sys,subprocess,shutil,math,json,tempfile
from check_sv2rdm_scan import BASE, LIT, OLD, REF, RUN, TAGS, N, verified, read, rms, validate_fcs
import numpy as np

def replace(t,a,b):
    if t.count(a)!=1:raise RuntimeError('Source mismatch: '+a[:95])
    return t.replace(a,b)
def paragraph(t,start,content):
    i=t.index(start)
    return t[:i]+content+t[t.index('\n',i):]

def updates(root,d,a):
    sv=d['n2_scan_120k']['sv2RDM']
    s=sv['summary']
    f=d['n2_scan_120k']['FCS']['summary']
    fcs=f"{f['pooled_F_rmse']:.2f}"
    pooled=f"{s['pooled_F_rmse']:.2f}"
    relative=f"{s['pooled_rel_F_rmse']:.2f}"
    seconds=s['mean_seconds']
    edits={}
    def load(name):return (root/(name+'.tex')).read_text(encoding='utf-8')
    for name in ['sn-article','Intro']:
        t=load(name)
        t=replace(t,r'4.76~m$E_{\rm h}$ for both FCS and sv2RDM.',
                  fcs+r'~m$E_{\rm h}$ for a Gaussian approximation to FCS and '+pooled+r'~m$E_{\rm h}$ for sv2RDM.')
        if name=='Intro':
            t=replace(t,'through an analytical inverse map','through an inverse map')
        edits[name]=t
    m=load('sec-2')
    m=replace(m,r'FCS and sv2RDM also change the reconstruction. Shading gives 95\% bootstrap intervals.',
      r'FCS uses a Gaussian approximation for the reconstructed RDM. For sv2RDM we fit sampled occupations. Shading gives 95\% bootstrap intervals across repetitions.')
    m=replace(m,r'For the complete-protocol comparison we implement FCS with a fresh spin-coupled Haar rotation per shot and analytical channel inversion, and sv2RDM with 30 Haar settings and a $D,Q,G$-constrained semidefinite program~\cite{low2022classical,avdic2024fewer,avdic2026constrained}. These comparisons change both acquisition and reconstruction. SI Sections~S6 and S12 specify the implementations and computational costs.',
      r'''The comparisons with FCS and sv2RDM change both acquisition and reconstruction.

FCS assigns a fresh spin-coupled Haar rotation to each shot~\cite{low2022classical}. We approximate the distribution of the resulting mean RDM coordinates by a Gaussian centered on the exact coordinates. Its covariance includes both random rotations and occupation noise. We evaluate the full nonlinear functional on each draw. For sv2RDM we sample bitstrings in 30 Haar settings, project the means onto the affine space of consistent measurements and solve a $D,Q,G$-constrained semidefinite program~\cite{avdic2024fewer,avdic2026constrained}. SI Sections~S6 and S12 detail both simulations.''')
    edits['sec-2']=m
    r=load('sec-4')
    r=replace(r,'Each protocol uses 32 scans except sv2RDM (8).',
              'Each method uses 32 complete scans. FCS uses Gaussian draws of the mean RDM coordinates. The other methods use sampled bitstrings.')
    r=replace(r,r'and mean nonparallelity error (NPE). \textbf{e}',r'and mean nonparallelity error (NPE). Bars are scaled within each column. \textbf{e}')
    r=replace(r,'The corresponding errors were 5.53 and 5.90 for FCS','The Gaussian approximation to FCS gave 5.53 and 5.90')
    r=replace(r,'The Gaussian approximation to FCS gave 5.53 and 5.90 and 6.72 and 4.68 for sv2RDM.',r'The corresponding RMSEs were 5.53 and 5.90~m$E_{\rm h}$ for the Gaussian approximation to FCS and 6.72 and 4.68~m$E_{\rm h}$ for sv2RDM.')
    r=replace(r,r'Both FCS and sv2RDM gave a pooled RMSE of 4.76~m$E_{\rm h}$. Matching both $K$ and the shot budget at every geometry, random rotations with the same 5-batch fit gave 1.64~m$E_{\rm h}$ (mean $K=20.5$ in both arms).',
       r'Random rotations with the same 5-batch fit gave 1.64~m$E_{\rm h}$ at matched shot budgets and setting counts (mean $K=20.5$ in both arms). Across 32 scans per method, the pooled RMSEs were '+fcs+r'~m$E_{\rm h}$ for the Gaussian approximation to FCS and '+pooled+r'~m$E_{\rm h}$ for sv2RDM.')
    r=replace(r,'The equal pooled errors for FCS and sv2RDM conceal a difference in the quality of the curves. If a measurement protocol shifted every geometry by the same amount, it would affect the absolute energy but leave the dissociation curve unchanged after alignment.',
              'How well does each method reproduce the shape of the curve? A constant offset affects the absolute energies but leaves all energy differences unchanged.')
    r=replace(r,r'5.10~m$E_{\rm h}$ for sv2RDM.',relative+r'~m$E_{\rm h}$ for sv2RDM.')
    r=replace(r,r'For comparison, the sv2RDM solver alone averaged 122~s per N$_2$ geometry.',r'Across the N$_2$ scan, the sv2RDM solver averaged '+f'{seconds:.0f}'+r'~s per fit, excluding data generation.')
    edits['sec-4']=r
    # S2 contains the projected N2 scan reference row. The independent control
    # of the projection itself still has eight paired projected/raw samples.
    si=load('si')
    si=paragraph(si,'Under independent finite-shot bitstrings',r'''With 30 settings, 3,600 pair-occupation means constrain only 171 measurable coordinates for C$_2$ and N$_2$ at equilibrium and 305 for CO. Finite sampling can make the means inconsistent with any single 2-RDM. Let $U_{\rm col}$ span the column space of the stacked measurement map with orthonormal columns and let $\mathbf y_0$ be a fixed affine offset. We use
\[
 \widehat{\mathbf y}_{\rm proj}=\mathbf y_0+U_{\rm col}U_{\rm col}^{T}(\widehat{\mathbf y}_{\rm raw}-\mathbf y_0).
\]
This removes the component of the sampling error that no RDM can reproduce. We then solve the same $D,Q,G$-constrained problem with $\lambda=1$. Table~\ref{tab:si-components} distinguishes this implementation from the unprojected diagnostic. At 120,000 shots the mean slack trace after projection was 0.083 for C$_2$, '''+f"{a['tr_E'][REF].mean():.3f}"+r''' for N$_2$ at 1.10~\AA\ and 0.201 for CO. The projected N$_2$ row uses 32 repetitions. The archived unprojected diagnostic uses the first 8, so the 2 rows do not constitute a matched 32-stream comparison.''')
    si=paragraph(si,r'\caption{\textbf{Unscaled energy-component',r'''\caption{\textbf{Energy-component RMSEs and signed means in parentheses (m$E_{\rm h}$).} The 3 weighted fits use uniform shot allocation and 5 batches. N$_2$ results for these fits come from the separate budget study. These fits and the Gaussian approximation to FCS use 64 repetitions for C$_2$ and 32 for N$_2$ and CO. The projected sv2RDM baseline ($K=30$, $\lambda=1$) uses 32 repetitions for N$_2$ at 1.10~\AA\ and 8 per budget for C$_2$ and CO. All unprojected diagnostics use 8 repetitions. Dashes indicate unavailable component data.}''')
    def cell(v):return f'{rms(v):.2f} ($' + f'{v.mean():+.2f}' + '$)'
    vals=[a[k][REF] for k in ('h_err','f_err','c_err','ot_err')]
    si=paragraph(si,r'N$_2$ & sv2RDM & 120 &',r'N$_2$ & sv2RDM & 120 & '+' & '.join(map(cell,vals))+f' & {rms(vals[0]-vals[2]):.2f} '+r'\\')
    si=replace(si,'FCS instead uses a fresh spin-coupled Haar rotation for each shot and the symmetry-reduced analytical inverse',
               'The target FCS estimator for $B$ shots uses a fresh spin-coupled Haar rotation per shot and the inverse channel on the measurable coordinates,')
    si=paragraph(si,'For sv2RDM we use 30 equally sampled settings',r'''We simulate the distribution of the FCS average by a Gaussian approximation. Write $\mathbf u_U=A_U^TA_U\mathbf x_\star$ on the measurable space. We estimate $G_{\rm Haar}$ and both covariance terms in
\[
 \Sigma_{\rm FCS}=G_{\rm Haar}^{-1}
 \left[\Exp_U(A_U^T S_U A_U)+\operatorname{Cov}_U(\mathbf u_U)\right]G_{\rm Haar}^{-1}
\]
using 4,000 Haar rotations for each of C$_2$ and CO and 3,000 per N$_2$ geometry. The first term accounts for occupation noise conditional on the rotation. The second accounts for variation between rotations. We invert the estimated channel numerically and draw RDM coordinates from $\mathcal N(\mathbf x_\star,\Sigma_{\rm FCS}/B)$ and evaluate both energies, including the full ftPBE functional. For C$_2$ and CO we use nested Gaussian increments across budgets. The bootstrap intervals for FCS exclude uncertainty in the estimated covariance and departures from Gaussianity.

For sv2RDM we sample bitstrings at 30 equally weighted settings and minimize $E_H[D]+\lambda\,\tr(E^++E^-)$ with $\lambda=1$ and MOSEK tolerance $10^{-8}$ after the projection in Section~S6. Each N$_2$ geometry uses the same 30 rotations, 4,000 shots per setting and 32 independent repetitions. We assign distinct sampling seeds to all 352 geometry--repetition pairs. Combining the estimates with the same repetition index across geometries gives 32 complete scans.''')
    si=replace(si,r'the mean sv2RDM solve took 122.1 s on the N$_2$ scan.',r'the 352 sv2RDM solves in the N$_2$ scan averaged '+f'{seconds:.1f}'+r'~s each (range '+f"{s['min_seconds']:.1f}--{s['max_seconds']:.1f}"+r'~s). These times cover the solver call and exclude model construction.')
    si=replace(si,'We used 32 streams per protocol except for sv2RDM (8). SP is deterministic.',r'Each protocol uses 32 scans. For FCS, $B$ settings describe the target protocol and errors use the Gaussian approximation. SP is deterministic.')
    for heading,metric in [('Pooled curve RMSE','pooled_{}_rmse'),('Maximum pointwise RMSE','max_{}_rmse'),('Pooled relative','pooled_rel_{}_rmse'),('Endpoint RMSE','De_{}_rmse'),('Mean per-stream NPE','npe_{}_mean')]:
        i=si.index('\n'+heading+' ')+1
        j=si.index('\n',i)
        fields=si[i:j].split(' & ')
        assert len(fields)==7
        fields[5]=' / '.join(f'{s[metric.format(k)]:.2f}' for k in 'HF')
        si=si[:i]+' & '.join(fields)+si[j:]
    si=replace(si,r'\begin{siwide}[htbp]{168mm}'+'\n'+r'\caption{\textbf{Correspondence',r'\clearpage'+'\n'+r'\begin{siwide}[!htbp]{168mm}'+'\n'+r'\caption{\textbf{Correspondence')
    edits['si']=si
    r=load('Response_to_Reviewers')
    r=replace(r,'In this second comparison, both the measurements and the reconstruction change.', 'In this comparison, both the measurements and the reconstruction change. We describe the Gaussian approximation used to simulate FCS in Section~2.6 and SI Section~S12.')
    r=replace(r,r'Their pooled $E_F$ RMSEs on N$_2$ are each 4.76~m$E_{\rm h}$.',
          r'For N$_2$ we evaluated 32 complete scans per method. For sv2RDM we sampled 4,000 shots at each of 30 settings with distinct random seeds across geometries and repetitions. For FCS we used a Gaussian approximation for the mean RDM coordinates and evaluated the full functional on each draw. The pooled $E_F$ RMSEs were '+pooled+r'~m$E_{\rm h}$ for sv2RDM and '+fcs+r'~m$E_{\rm h}$ for FCS.')
    edits['Response_to_Reviewers']=r
    return edits

def command(root,*args):
    p=subprocess.run(args,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
    if p.returncode:
        print(p.stdout[-1550:],flush=True)
        raise RuntimeError(args)
    print('OK',args[-1],*[l for l in p.stdout.splitlines() if 'Output written' in l or 'entries checked' in l],flush=True)

def compile_all(root):
    from pypdf import PdfReader,PdfWriter
    command(root,sys.executable,'scripts/author_figures.py','3')
    command(root,'pdftoppm','-scale-to','1500','-singlefile','-png','figures/author_F3.pdf','figures/author_F3')
    for name in ['si','sn-article','Response_to_Reviewers','si','sn-article','Response_to_Reviewers','si','sn-article']:
        command(root,'pdflatex','-halt-on-error','-interaction=nonstopmode',name+'.tex')
    for name in ['si','sn-article','Response_to_Reviewers']:
        log=(root/(name+'.log')).read_text(encoding='utf8',errors='ignore')
        bad=[l for l in log.splitlines() if re.search(r'Overfull|undefined|multiply defined|Missing character|^!|Rerun to get|Label\(s\) may have changed',l)]
        if bad:print(name,bad[:6],flush=True)
        assert not [l for l in bad if 'Overfull' not in l]
        t=subprocess.check_output(['pdftotext','-layout',str(root/(name+'.pdf')),'-']).decode('utf8',errors='ignore').split('\f')[:-1]
        print(name,len(t),'pages',flush=True)
        assert not any('??' in p for p in t)
        if name=='Response_to_Reviewers':
            start=next(i for i,p in enumerate(t) if 'Reply to Reviewer 3' in p)
            assert len(t)-start==5
            w=PdfWriter()
            w.append(PdfReader(root/(name+'.pdf')),pages=(start,len(t)),import_outline=False)
            w.add_metadata({'/Title':'Reply to Reviewer 3 | ct-2026-014455.R1'})
            w.write(root/'Response_Reviewer_3.pdf')
def edit(root,d,a):
    texts=updates(root,d,a)
    r=root/'Response_to_Reviewers.tex'
    extract=lambda s:re.findall(r'^\\reviewcomment.*$',s,re.M)
    assert extract(r.read_text(encoding='utf8'))==extract(texts['Response_to_Reviewers'])
    for name,t in texts.items():
        (root/(name+'.tex')).write_bytes(t.encode())
    (root/'data'/LIT.name).write_bytes((json.dumps(d,indent=2)+'\n').encode())
def stage(root):
    from zipfile import ZipFile
    with ZipFile(BASE/'Revision-source.zip') as z:
        for name in z.namelist():
            if name=='README.md':continue
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            dest=root/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(z.read(name))
    for p in [*BASE.glob('*.tex'),BASE/'scripts/author_figures.py',BASE/'si.aux',BASE/'sn-article.aux',BASE/'sn-article.bbl',BASE/'sn-bibliography.bib']:
        if p.is_file():shutil.copyfile(p,root/p.relative_to(BASE))
def publish():
    d,a=verified()
    with tempfile.TemporaryDirectory(prefix='indep32_') as temp:
        root=Path(temp)
        stage(root)
        edit(root,d,a)
        compile_all(root)
        for name in ['sn-article','Intro','sec-2','sec-4','si','Response_to_Reviewers']:
            assert (BASE/(name+'.tex')).read_bytes()==(BASE.parent/'before_independent32_20261213'/(name+'.tex')).read_bytes(),name+' changed externally'
        for f in [*(name+'.tex' for name in ['sn-article','Intro','sec-2','sec-4','si','Response_to_Reviewers']),
                  *(name+'.'+ext for name in ['sn-article','si','Response_to_Reviewers'] for ext in ['pdf','log','aux','out'] if (root/(name+'.'+ext)).exists()),
                  'data/'+LIT.name,'Response_Reviewer_3.pdf','figures/author_F3.pdf','figures/author_F3.png']:
            tmp=BASE/(f+'.pending')
            shutil.copyfile(root/f,tmp)
            tmp.replace(BASE/f)
    command(BASE,sys.executable,'scripts/check_sv2rdm_scan.py')
    command(BASE,sys.executable,'scripts/editorial_diff.py')
    command(BASE,sys.executable,'scripts/package_revision.py')
    print('Independent scan incorporated. See compiled manuscript, response, SI and source.',flush=True)
if __name__=='__main__':
    publish()
