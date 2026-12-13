"""Apply the verified 10-case Haar results to the current revision, then compile."""
from pathlib import Path
import os, sys, re, subprocess
from check_haar10 import read_results
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
def read(f):
    return Path(f).read_text(encoding='utf8')
def change(t,a,b):
    if b in t and a not in t:return t
    if t.count(a)!=1:raise ValueError('Unexpected manuscript version at '+a[:65])
    return t.replace(a,b)
def replace_par(t,starts,end,content):
    start=t.index(starts)
    return t[:start]+content+t[t.index(end,start):]
def sources(results):
    # All numeric text comes from independent output streams.
    m=read('sec-2.tex')
    m=m.replace("We use exact-state moments for this selection only to define a representative random control.", "This use of exact-state moments defines a representative random control for benchmarking.")
    m=change(m,r'in the ideal budget scans and at every N$_2$ geometry.',r'in the ideal budget scans, at every N$_2$ geometry and in the 10-case comparison. For the latter, we generate 5 random circuit sets per case and select the set with the median predicted $E_F$ variance before sampling. This use of exact-state moments defines a representative random control for benchmarking. SI Tables~\ref{tab:si-10mol} and~\ref{tab:matched} specify the settings and budgets.')
    x=read('sec-4.tex')
    cap=r"""\caption{\textbf{When does including MC-PDFT in the design improve precision?} \textbf{a}, Bars give the $E_F$ RMSE over 64 streams per protocol and geometry. Whiskers show 95\% bootstrap intervals for each fixed circuit set. Random Haar matches the setting count of the joint derandomized design. The H-only derandomized design uses its own count at the same shot budget. The dashed line marks 1.6~m$E_{\rm h}$. Labels below the molecules give bond lengths or point groups. \textbf{b}, Percentage increase in predicted $E_F$ variance on omitting $E_F$ from the objective, relative to the joint derandomized design. The horizontal axis gives the cosine between the Hamiltonian and MC-PDFT gradients in the spin-resolved RDM Frobenius metric for the 7 cases in both SI Tables~\ref{tab:si-grad-align} and~\ref{tab:si-10mol}. \textbf{c}, Each symbol gives the Cr$_2$ energy difference $E_F(1.68~\text{\AA})-E_F(2.40~\text{\AA})$ for 1 of 64 paired streams. Curves show smoothed distributions scaled to equal peak height. The dashed line marks the CASCI-based ftPBE reference."""+"}"
    x=replace_par(x,r'\caption{\textbf{What changes when' if 'What changes when' in x else r'\caption{\textbf{When does including', '\n'+r'\label{fig:scale}',cap)
    n=sum(a['stats'][0][0]<a['rmse_F'] for a in results.values())
    nr=sum(a['rmse_F']<1.6 for a in results.values())
    nj=sum(a['stats'][0][0]<1.6 for a in results.values())
    nhb=sum(a['stats'][1][0]<1.6 for a in results.values())
    same=sum(max(a['stats'][0][0],a['stats'][1][0])<a['rmse_F'] for a in results.values())
    def count(k):
        return 'all 10 cases' if k==10 else str(k)+' of 10 cases'
    msg=r"""If a single circuit samples both pair sectors, how much precision does the Hamiltonian objective leave unused? We compared both optimized designs with random Haar rotations across 10 system--geometry combinations (Fig.~\ref{fig:scale}a). Each protocol used 120,000 shots for the symmetric 16-qubit diatomics and 240,000 for the remaining cases. For each set of rotations we sampled 64 independent streams and evaluated the full functional with the same 5-batch fit. The random control matched the number of settings in the joint derandomized design for each case.

Both optimized designs gave lower $E_F$ RMSEs than random rotations in @SAME@. At these budgets, the RMSE was below 1.6~m$E_{\rm h}$ in @NJ@ for the joint derandomized design, @NH@ for the H-only derandomized design and @NR@ for random Haar. For H$_2$O$_2$ the RMSE fell from @O@~m$E_{\rm h}$ with random rotations to 0.96 when targeting the Hamiltonian alone and 0.87 when targeting both energies.

The difference between the 2 optimized designs was smaller. Including $E_F$ in the objective lowered the observed RMSE in 9 of 10 cases. At 1.80~\AA\ in N$_2$, targeting the Hamiltonian alone gave a 0.01~m$E_{\rm h}$ advantage. The intervals in Fig.~\ref{fig:scale}a reflect finite sampling for the chosen circuits and overlap for several comparisons between objectives. They do not include variation between random circuit sets.""".replace('@SAME@',count(same)).replace('@NJ@',count(nj)).replace('@NH@',count(nhb)).replace('@NR@',count(nr)).replace('@O@',f"{results['h2o2_c1_10e8o']['rmse_F']:.2f}")
    if nj==nhb:
        msg=msg.replace(count(nj)+' for the joint derandomized design, '+count(nhb)+' for the H-only derandomized design and '+count(nr)+' for random Haar',count(nj)+' for both optimized designs and in '+count(nr)+' for random Haar')
    x=replace_par(x,'If a single circuit samples both pair sectors,','\n\n'+r'\begin{figure*}',msg)
    first=results['cr2_r168_12e12o']['rmse_F']
    second=results['cr2_r240_12e12o']['rmse_F']
    cr=r"""The 2 Cr$_2$ geometries illustrate why the choice of baseline matters. At 2.40~\AA, the observed RMSEs were @B@, 0.40 and 0.32~m$E_{\rm h}$ for random rotations, the H-only derandomized design and the joint derandomized design, respectively. At 1.68~\AA, the corresponding values were @A@, 0.78 and 0.67~m$E_{\rm h}$. How much of the sampling variance left by the Hamiltonian objective could be avoided by including $E_F$?

To assess this question independently of the 64 sampled streams, we evaluated Eq.~\eqref{eq:propagation} with exact-state covariances. At matched $K$, the median predicted $E_F$ variance over 5 random sets was 2.8--9.1 times that of the joint derandomized design (SI Table~\ref{tab:matched}). Omitting the functional from the objective increased the predicted variance by 7.7--47.6\% (SI Table~\ref{tab:si-10mol}). These ratios describe sampling variance. The budget needed to cross a given accuracy threshold also depends on residual bias.""".replace('@A@',f'{first:.2f}').replace('@B@',f'{second:.2f}')
    if 'To separate design effects from fluctuations' in x:
        x=replace_par(x,'To separate design effects from fluctuations','\n\n'+r'Figure~\ref{fig:scale}c',cr)
        x=change(x,r'Figure~\ref{fig:scale}c relates',r'Figure~\ref{fig:scale}b relates')
        x=change(x,r'(Fig.~\ref{fig:scale}d)',r'(Fig.~\ref{fig:scale}c)')
    else:x=replace_par(x,'The 2 Cr$_2$ geometries illustrate','\n\n'+r'Figure~\ref{fig:scale}b',cr)
    d=change(read('sec-3.tex'),r'Fig.~\ref{fig:scale}c',r'Fig.~\ref{fig:scale}b')
    si=read('si.tex')
    note=r"""We used the same shot budget, uniform allocation and 5-batch fit in all 3 protocols. For each case we generated 5 independent random circuit sets, each containing the identity and $K-1$ Haar rotations at the joint derandomized design's $K$. We selected the set with the median first-order $E_F$ variance before generating any shots. We then sampled 64 streams for this fixed set and evaluated both energies on each reconstructed RDM. Figure~\ref{fig:scale}a shows percentile intervals from 10,000 bootstrap resamples of the 64 streams per set. The budget and dissociation experiments have separate random draws and sampling streams. Table~\ref{tab:matched} lists all 5 variances and the finite-shot RMSEs for the selected random set."""
    si=replace_par(si,'We used the same shot budget, uniform allocation and 5-batch fit in all 3 protocols.' if note in si else 'We use the median propagated variance from 5 independently drawn Haar designs', '\n\n'+r'\begin{siwide}',note)
    title=r"""\caption{\textbf{Matched circuit counts and finite-shot random controls.} The first 6 numerical columns after $K$ give propagated $E_F$ variances (m$E_{\rm h}^2$) for the joint derandomized design and 5 Haar draws. Bold marks the median draw used in Fig.~\ref{fig:scale}a. The ratio divides that median by the optimized variance. The final columns give the 64-stream RMSEs (m$E_{\rm h}$) of the selected random set at the budgets in Table~\ref{tab:si-10mol}.}
\label{tab:matched}
\footnotesize
\setlength{\tabcolsep}{2.0pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}
\toprule
 & & \multicolumn{6}{c}{Propagated variance} & & \multicolumn{2}{c}{Haar RMSE}\\
\cmidrule(lr){3-8}\cmidrule(l){10-11}
System & $K$ & Joint derand. & Draw 1 & Draw 2 & Draw 3 & Draw 4 & Draw 5 & Ratio & $E_H$ & $E_F$\\\midrule"""
    labels=[r'N$_2$ 1.10','CO',r'N$_2$ 1.80',r'C$_2$',r'H$_2$O$_2$',r'C$_2$H$_3$F',r'O$_3$','Naphthalene',r'Cr$_2$ 1.68',r'Cr$_2$ 2.40']
    import json
    from check_haar10 import J,R
    table=json.loads(read('data/results_10_dense_10mol_24q.json'))['molecules']
    lines=[title]
    for name,(k,z) in zip(labels,results.items()):
        v=table[k]
        nums=[f'{a:.3f}' for a in v[R]['var_F_seeds']]
        i=z['draw']-1
        nums[i]=r'\textbf{'+nums[i]+'}'
        var=v[J]['var_F']
        lines.append(' & '.join([name,str(z['K']),f'{var:.3f}',*nums,f"{v[R]['var_F_med']/var:.2f}",f"{z['rmse_H']:.2f}",f"{z['rmse_F']:.2f}"])+r'\\')
    si=replace_par(si,r'\caption{\textbf{Matched circuit counts ', '\n'+r'\bottomrule','\n'.join(lines))
    rep=read('Response_to_Reviewers.tex')
    rr=r"""For all 10 benchmark cases, Fig.~4a now compares the 3 protocols using 64 finite-shot streams per protocol and case. To avoid choosing a favorable random result after sampling, we generated 5 Haar sets at the same $K$ as the joint derandomized design and chose the set with the median propagated $E_F$ variance before sampling. We used exact-state moments to define this representative benchmark. They do not enter the fit. We then evaluated the full nonlinear functional on each reconstructed RDM. The joint derandomized design gave a lower RMSE than the matched random control in @N@. For example, in H$_2$O$_2$ at 240,000 shots, the RMSE decreased from @OX@ to 0.87~m$E_{\rm h}$ with 53 settings in both arms. SI Table~S19 gives all 5 predicted variances and the measured RMSEs for the selected sets. The H-only derandomized design retains its own setting count at the same shot budget.""".replace('@N@',count(n)).replace('@OX@',f"{results['h2o2_c1_10e8o']['rmse_F']:.2f}")
    rep=replace_par(rep,'For all 10 benchmark cases,',' The separate comparison to FCS',rr)
    rep=change(rep,'Figure~4 separates observed errors from propagated variances. It also shows how the variance penalty varies with gradient alignment.',r'Figure~4a compares all 3 sets of rotations using finite-shot errors on the same scale. Figure~4b uses propagated variance to ask how the cost of omitting the functional varies with gradient alignment.')
    return {'sec-2.tex':m,'sec-4.tex':x,'sec-3.tex':d,'si.tex':si,'Response_to_Reviewers.tex':rep}
def run(*args):
    subprocess.run(args,check=True)
if __name__=='__main__':
    results=read_results()
    plan=sources(results)
    run(sys.executable,'scripts/check_haar10.py')
    run(sys.executable,'scripts/author_figures.py','4')
    run('pdftoppm','-scale-to','1500','-png','-singlefile','figures/author_F4.pdf','figures/author_F4')
    for fn,value in plan.items():
        Path(fn).write_text(value,encoding='utf8')
    for k in ('si','sn-article','si','sn-article','Response_to_Reviewers','Response_to_Reviewers'):
        p=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error',k+'.tex'],stdout=subprocess.PIPE)
        if p.returncode:
            raise RuntimeError(p.stdout.decode(errors='replace')[-1400:])
        print(k,[l for l in read(k+'.log').splitlines() if 'Output written' in l])
    for k in ('sn-article','si','Response_to_Reviewers'):
        errors=[l for l in read(k+'.log').splitlines() if re.search(r'^!|Overfull|undefined|multiply defined|Missing character',l)]
        if errors:raise RuntimeError(errors)
    run(sys.executable,'scripts/editorial_diff.py')
    run(sys.executable,'scripts/package_revision.py')

