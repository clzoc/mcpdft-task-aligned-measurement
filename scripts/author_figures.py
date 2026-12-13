"""Prepare vector figures from source plots and the corresponding numerical data.
Run in R2_manuscript with NumPy, ReportLab and pypdf installed.
"""
import os,math,re,json,sys
from pathlib import Path
from io import BytesIO
import numpy as np
from pypdf import PdfReader,PdfWriter,PageObject,Transformation
from pypdf.generic import RectangleObject
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
os.chdir(Path(__file__).resolve().parents[1])
for name,f,linux in [('A','arial','LiberationSans-Regular'),('B','arialbd','LiberationSans-Bold'),('I','ariali','LiberationSans-Italic')]:
    paths=[Path('C:/Windows/Fonts/'+f+'.ttf'),Path('/usr/share/fonts/truetype/liberation2/'+linux+'.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if name=='B' else '')+'.ttf')]
    pdfmetrics.registerFont(TTFont(name,str(next(p for p in paths if p.exists()))))
def read(k):return json.loads(Path('data/'+k+'.json').read_text())
eq=read('results_01_budget_and_controls_eq');lit=read('results_literature_fcs_sv2rdm');scan=read('results_02_n2_11pt_pes_eq');ten=read('results_10_dense_10mol_24q');match=read('matched_dense_controls')
J,H,R='Derandomize_Dense_Balance','Derandomize_Dense_H','MatchedK_RandHaar'
for mol,v in match['budget'].items():eq['molecules'][mol]['arms'][R]=v
for k,v in match['scan'].items():scan['geometries'][k]['arms'][R]=v
keys=[J,H,R,'FCS','sv2RDM']
labs=['Joint derandomized design','H-only derandomized design','Random Haar','FCS','sv2RDM']
ink,mut,grid,wh='#231F20','#4F565E','#CED5DC','#FFFFFF'
bl,gn,og,gy,pu=colors=['#0173B2','#029E73','#D55E00','#7A8088','#5E4FA2']
fills=['#3288BD','#CBECE0','#E57A44','#A4AAB2','#7E6BC4']
def new(w,h):
    global c,buf,page
    page=PageObject.create_blank_page(width=w,height=h)
    buf=BytesIO();c=Canvas(buf,pagesize=(w,h),initialFontName='A',invariant=1)
def save(k):
    c.showPage();c.save();buf.seek(0);page.merge_page(PdfReader(buf).pages[0])
    out=PdfWriter();out.add_page(page);out.add_metadata({'/Title':'MC-PDFT | '+k})
    out.write('figures/author_'+k+'.pdf')
def clip(src,rect,x,y,scale=1,remove=(),omit_group=None):
    # Keep the original vector artwork and remove text anchors outside the chosen panel.
    r=PdfReader('figures/'+src+'.pdf')
    p=r.pages[0];w=PdfWriter();p=w.add_page(p)
    x1,y1,x2,y2=rect
    cs=p.get_contents();ops=[];skip=False;stack=[];pos=(0.,0.)
    # A math label contains separate glyph paths as well as PDF text.
    # Remove its complete graphics group before merging the source panel.
    if omit_group is not None:
        seq=cs.operations
        u,v=omit_group
        i,=[i for i,(ar,op) in enumerate(seq) if op==b'cm' and
            abs(float(ar[4])-u)<.01 and abs(float(ar[5])-v)<.01]
        if i==0 or seq[i-1][1]!=b'q':
            raise ValueError('Expected a separate group for the workflow label')
        depth=1
        for j in range(i+1,len(seq)):
            depth+=(seq[j][1]==b'q')-(seq[j][1]==b'Q')
            if depth==0:
                cs.operations=seq[:i-1]+seq[j+1:]
                break
        else:
            raise ValueError('Unclosed workflow label graphics group')
    for ar,op in cs.operations:
        if op==b'q':stack.append(pos)
        if op==b'Q':pos=stack.pop()
        if op==b'cm':pos=tuple(map(float,ar[4:]))
        if op==b'BT':
            u,v=pos
            skip=not (x1<=u<=x2 and y1<=v<=y2) or any(abs(u-a)<.85 and abs(v-b)<.85 for a,b in remove)
        if not skip:ops.append((ar,op))
        if op==b'ET':skip=False
    cs.operations=ops;p.replace_contents(cs)
    p.cropbox=RectangleObject(rect)
    page.merge_transformed_page(p,Transformation().scale(scale).translate(x-scale*x1,y-scale*y1))
def text(x,y,t,size=8,col=ink,face='A',anchor='l',rot=0):
    c.saveState();c.translate(x,y);c.rotate(rot)
    runs=re.split(r'([₀-₉]+|(?<=E)h\b|(?<=E)ot\b|(?<=E)[HFC]\b)',str(t))
    vals=[]
    for i,s in enumerate(runs):
        s=s.translate(str.maketrans('₀₁₂₃₄₅₆₇₈₉','0123456789'));z=size*(.74 if i%2 else 1)
        vals.append((s,z,-.19*size if i%2 else 0,pdfmetrics.stringWidth(s,face,z)))
    x={'l':0,'r':-1,'c':-.5}[anchor]*sum(v[-1] for v in vals)
    c.setFillColor(HexColor(col))
    for s,z,dy,wd in vals:c.setFont(face,z);c.drawString(x,dy,s);x+=wd
    c.restoreState()
def path(pts,col=ink,w=.8,dash=(),fill=None):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.setDash(list(dash));p=c.beginPath();p.moveTo(*pts[0])
    for u,v in pts[1:]:p.lineTo(u,v)
    if fill:c.setFillColor(HexColor(fill),alpha=(.12 if len(pts)==10 else 1));p.close()
    c.drawPath(p,stroke=int(w>0),fill=int(bool(fill)))
def line(x,y,u,v,*args):path([(x,y),(u,v)],*args)
def box(x,y,w,h,fill=None,edge=ink,lw=.65):path([(x,y),(x+w,y),(x+w,y+h),(x,y+h),(x,y)],edge,lw,fill=fill)
def marker(x,y,i,r=2.3,fc=wh,lw=1.2):
    col=colors[i];c.setLineWidth(lw);c.setDash([]);c.setStrokeColor(HexColor(col));c.setFillColor(HexColor(fc))
    if i==0:c.circle(x,y,r,fill=1,stroke=1);return
    if i==1:box(x-r*.86,y-r*.86,1.72*r,1.72*r,fc,col,lw);return
    n=4 if i==2 else 3;sg=-1 if i==4 else 1
    path([(x+r*(.85 if i==2 else 1.16)*math.sin(j*2*math.pi/n),y+sg*1.24*r*math.cos(j*2*math.pi/n)) for j in range(n)],col,lw,fill=fc)
def hd(x,y,tag,title):
    text(x,y,tag,14,ink,'B');text(x+16,y+1,title,9.6,ink,'B')
ls=[(),(4,2),(4,1.6,1,1.6),(1.3,1.8),(5,1.7,1,1.7)]
def key(x,y,i,z=8.2,custom=None,bar=False,radius=2.3):
    if bar:box(x,y-.3,10,6.5,fills[i])
    else:line(x,y+2.7,x+16,y+2.7,colors[i],1.25,ls[i]);marker(x+8,y+2.7,i,radius)
    text(x+(13 if bar else 19),y,custom or labs[i],z)
def legend(y):
    for i,x in enumerate([21,153,296,383,440]):key(x,y,i,8.15)
def axes(x,y,w,h,xr,yr,xt,yt,label,log=False):
    f=math.log if log else float
    X=lambda a:x+w*(a-xr[0])/(xr[1]-xr[0]);Y=lambda a:y+h*(f(a)-f(yr[0]))/(f(yr[1])-f(yr[0]))
    for a in xt:
        v,t=a if isinstance(a,tuple) else (a,a)
        line(X(v),y,X(v),y-3);text(X(v),y-12,t,8,ink,'A','c')
    for v in yt:
        line(x-3,Y(v),x,Y(v));text(x-5.5,Y(v)-2.8,v,8,ink,'A','r')
    box(x,y,w,h,None,ink,.8)
    if label:text(x-27,y+h/2,label,8.8,ink,'A','c',90)
    return X,Y
def f1():
    new(540,551)
    old='fig1_workflow_circuit'
    clip(old,(0,331,540,553),0,331,remove=[(444,348.2)],omit_group=(200.104,376.255))
    text(241,376.4,'Reduce uncertainty in both energies',7.25,mut,'A','c')
    text(480,346,'Fit to observed occupations',8,mut,'A','c')
    line(5,330,535,330,grid,.7)
    hd(3,317,'b','Spin blocks of the 2-RDM')
    clip(old,(0,194,247,304),0,204,1.035)
    hd(272,317,'c','Which spatial pairs contribute?')
    clip('rev_F1',(0,213,201,334),285,177,1.086)
    text(296,162,'S',9,bl,'B');text(308,162,'Symmetric pairs (singlet)',8.4)
    text(422,162,'T',9,gn,'B');text(434,162,'Antisymmetric (triplet)',8.4)
    text(12,185,'At coalescence, the antisymmetric spatial wave function',8.5)
    text(12,172,'vanishes. Only the singlet block contributes directly',8.5)
    text(12,159,'to the on-top pair density.',8.5)
    line(263,155,263,324,grid,.7);line(5,149,535,149,grid,.7)
    hd(3,131,'d','Orbital rotations and occupation fluctuations')
    clip(old,(254,167,540,278),0,0,1.00)
    text(80,120,labs[2],8.5,og,'B','c');text(209,120,labs[0],8.2,bl,'B','c')
    hd(290,131,'e','Joint energy uncertainty')
    clip('rev_F1',(256,10,527.26,146.3),289,2,.885,remove=[(317.1,122.1)])
    text(343,101.2,labs[0],6.9)
    text(408,122,'N₂  ·  16 settings  ·  120,000 shots',7.6,ink,'B','c')
    text(125,114,'Var(n)',6,mut,'A','c');text(256,114,'Var(n)',6,mut,'A','c')
    save('F1')
def budget(m,i):
    return (eq['molecules'][m]['arms'][keys[i]] if i<3 else lit['equilibrium'][m][keys[i]])['by_budget']
def f2():
    new(540,512)
    for i,x in enumerate([9,155,307,402,462]):
        box(x,499,7,6,fills[i]);key(x+10,499,i,8.1,radius=2.95 if i==0 else 2.73)
    budgets=['12000','30000','60000','120000','240000']
    for j,mol in enumerate(('c2','co')):
        for row,energy in enumerate(('F','H')):
            x=40+269*j;y=348-153*row
            hd(x-38,y+126,'abcd'[2*j+row],['C₂  ·  1.25 Å','CO  ·  1.128 Å'][j]+'    '+['MC-PDFT','Hamiltonian'][row])
            X,Y=axes(x,y,223,119,(-.18,4.18),[(.32,57),(.45,92)][row],list(enumerate(['12k','30k','60k','120k','240k'])),[[.5,1,2,4,8,16,32],[.5,1,2,4,8,16,32,64]][row],'RMSE (mEh)',True)
            if not row:
                # Diatomic bond and atoms.
                a=x+186;b=y+103
                for dy in [-1.1,1.1]:line(a,b+dy,a+18,b+dy,mut,.75)
                for n,col in enumerate(['#79858F','#DB664C' if j else '#79858F']):
                    c.setDash([]);c.setLineWidth(.7);c.setStrokeColor(HexColor(ink));c.setFillColor(HexColor(col));c.circle(a+18*n,b,4,fill=1)
                    c.setFillColor(HexColor('#F2F4F6'));c.circle(a+18*n-1,b+1,1.05,fill=1,stroke=0)
            c.saveState();p=c.beginPath();p.rect(x,y,223,119);c.clipPath(p,stroke=0)
            for i in [4,3,2,1,0]:
                obs=[budget(mol,i)[k][energy] for k in budgets]
                pts=[(X(t),Y(z['rmse'])) for t,z in enumerate(obs)]
                band=[(X(t),Y(z['ci95'][0])) for t,z in enumerate(obs)]+[(X(t),Y(z['ci95'][1])) for t,z in reversed(list(enumerate(obs)))]
                c.saveState();path(band,colors[i],0,fill=colors[i]);c.restoreState()
            line(x,Y(1.6),x+223,Y(1.6),'#8695A4',.8,(3,2))
            for i in [3,4,2,1,0]:
                vals=[budget(mol,i)[k][energy]['rmse'] for k in budgets]
                pts=[(X(t),Y(z)) for t,z in enumerate(vals)]
                path(pts,colors[i],1.7 if i==0 else 1.28,ls[i])
                for a,b in pts:marker(a,b,i,3.16 if not i else 2.86)
            c.restoreState()
            text(x+6,Y(1.6)-9,'1.6',7.8,mut)
            if not row:
                k=2-j;u=X(k);v=Y(budget(mol,0)[budgets[k]]['F']['rmse'])
                line(u-3,v-4,u-14,v-18,bl,.8);path([(u-3,v-4),(u-7,v-6.8),(u-4.8,v-8.1)],bl,0,fill=bl)
                text(u-16,v-23,'1.54' if j==0 else '1.35',8.3,bl,'B','c')
            else:text(x+112,y-26,'Total shots',9,ink,'A','c')
    line(4,160,535,160,grid,.7)
    hd(3,142,'e','Component RMSE');hd(186,142,'f','Mean signed errors');hd(368,142,'g','Split and unsplit fits')
    for u,mode in enumerate(('rmse','mean')):
        x=33+182*u
        X,Y=axes(x,31,140,103,(-.52,3.52),(0,8) if not u else (-1.7,6.6),[],[0,2,4,6,8] if not u else [-1,0,2,4,6],'RMSE (mEh)' if not u else 'Mean error (mEh)',False)
        if u:line(x,Y(0),x+140,Y(0),mut,.65,(2,2))
        line(X(1.5),31,X(1.5),134,grid,.65)
        for k in range(4):
            text(X(k),18,['EC','Eot'][k%2],8.8,ink,'I','c')
            for i in range(5):
                z=budget(['c2','co'][k//2],i)['120000'][['C','ot'][k%2]]
                v=z['rmse'] if not u else z.get('mean',z.get('bias'));base=Y(0)
                xc=X(k)+5.78*(i-2)
                box(xc-2.55,min(base,Y(v)),5.1,abs(Y(v)-base),fills[i],ink,.45)
        for j in range(2):text(X(2*j+.5),5,['C₂','CO'][j],8.5,ink,'B','c')
    fitcol={0:'#244456',2:'#8C405E'}
    def symbol(x,y,i):
        if i==0:
            c.setFillColor(HexColor(fitcol[i]))
            c.circle(x,y,3.15,fill=1,stroke=0)
        else:
            box(x-2.9,y-2.9,5.8,5.8,wh,fitcol[i],1.15)
    X,Y=axes(398,31,137,103,(-.52,3.52),(-4,1.3),[],[-4,-3,-2,-1,0,1],'Mean error (mEh)')
    line(398,Y(0),535,Y(0),mut,.7,(2,2));line(X(1.5),31,X(1.5),134,grid)
    for j,mol in enumerate(['c2','co']):
        for h in [0,1]:
            text(X(2*j+h),18,['EH','EF'][h],8.8,ink,'I','c')
            for i,mode in [(0,'cross'),(2,'pooled')]:
                z=eq['molecules'][mol]['bias_control_120k_dense'][mode];xx=X(2*j+h+(.135 if i else -.135));v=z['HF'[h]+'_bias'];e=1.96*z['HF'[h]+'_bias_se']
                line(xx,Y(v-e),xx,Y(v+e),fitcol[i],1.1)
                for q in [v-e,v+e]:line(xx-3.25,Y(q),xx+3.25,Y(q),fitcol[i],1)
                symbol(xx,Y(v),i)
        text(X(2*j+.5),5,['C₂','CO'][j],8.5,ink,'B','c')
    for x,i,t in [(410,0,'Split fit'),(477,2,'Unsplit fit')]:
        symbol(x,40.2,i)
        text(x+6,37.6,t,8.2)
    save('F2')

def f3():
    new(529,559)
    src='rev_F3_table'
    # Reuse panel c's vector paths (joint, H-only, Haar, FCS, sv2RDM) at native size.
    shapes=PdfReader('figures/'+src+'.pdf').pages[0]['/Resources']['/XObject']
    symbols=[shapes['/M'+str(j)].get_data().decode('ascii') for j in (8,7,6,4,5)]
    clip(src,(0,199,529,382),0,177+199,remove=[(209,244.6)])
    text(209,177+244.6,'Joint derand.',6.8)
    legend(365)
    # Only panels a,b come from the earlier vector artwork. All of c--e are
    # recomputed together from the same complete scans, in physical bond order.
    g=sorted(scan['geometries'].items(),key=lambda tv:tv[1]['bond_angstrom'])
    bonds=np.array([v['bond_angstrom'] for _,v in g])
    ref,=np.where(np.isclose(bonds,1.10))[0]
    runs=[];metrics=[];point=[]
    for i,k in enumerate(keys):
        records=[v['arms'][k] if i<3 else lit['n2_scan_120k'][k]['geometries'][t] for t,v in g]
        V=np.array([a['f_streams'] for a in records])
        assert V.shape==(11,32) and np.all(np.isfinite(V))
        runs.append(V)
        D=V-V[ref]
        rms=lambda x:float(np.mean(x**2)**.5)
        point.append(np.array([rms(m) for m in V]))
        metrics.append([rms(V),rms(np.delete(D,ref,axis=0)),rms(D[-1]),np.ptp(V,axis=0).mean()])
    metrics=np.array(metrics)
    hd(2,344,'c','Error at each geometry')
    hd(264,344,'d','Accuracy across the curve (mEh)')
    X,Yc=axes(44,208,213,126,(.73,2.57),(.22,12.2),[.8,1.2,1.6,2.,2.5],[.3,.5,1,2,5,10],'MC-PDFT RMSE (mEh)',True)
    text(150.5,182,'Bond length (Å)',8.8,ink,'A','c')
    line(44,Yc(1.6),257,Yc(1.6),'#89949F',.72,(3,2))
    text(246,Yc(1.6)+5,'1.6 mEh',7.4,mut,'A','r')
    assert np.min(point)>.22 and np.max(point)<12.2
    for i in (3,4,2,1,0):
        pts=[(X(b),Yc(q)) for b,q in zip(bonds,point[i])]
        path(pts,colors[i],1.8 if i==0 else 1.46,ls[i])
        for xx,yy in pts:
            c.saveState();c.translate(xx,yy)
            c.setStrokeColor(HexColor(colors[i]));c.setFillColor(HexColor(wh))
            c.setLineWidth(1.35);c.setDash([]);c.addLiteral(symbols[i]);c.restoreState()
    text(53,219,f'Maximum RMSE   {max(point[0]):.2f} mEh',7.6,bl,'B')
    cols=[373,417.5,462,506.5]
    for x,nm in zip(cols,('Curve','Relative','Endpoint','NPE')):
        text(x,329.5,nm,8.1,ink,'B','c')
    line(275,322,527,322,ink,.95)
    line(275,209.5,527,209.5,ink,.95)
    for i in range(5):
        y=308.5-21.1*i
        if i==0:box(275,y-9,252,17.4,'#EFF6FC',wh,0)
        if i<2:
            text(279,y+1,('Joint' if i==0 else 'H-only')+' derandomized',6.75,colors[i],'B')
            text(279,y-6.3,'design',6.75,colors[i],'B')
        else:text(279,y-2.7,labs[i],8.25,colors[i],'B')
        for j,x in enumerate(cols):
            v=metrics[i,j];best=i==np.argmin(metrics[:,j])
            text(x,y-1.2,f'{v:.2f}',8.4,colors[i] if best else ink,'B' if best else 'A','c')
            box(x-18.5,y-8,37,3.2,'#E9EDF2',wh,0)
            box(x-18.5,y-8,37*v/metrics[:,j].max(),3.2,('#31AC88' if i==1 else fills[i]),wh,0)
    hd(2,162,'e','Nonparallelity error for each independent scan')
    text(518,163,'Vertical bar = median',8,mut,'A','r')
    X,Y=axes(132,26,387,130,(0,28),(-.5,4.5),range(0,29,4),[],'')
    text(325,2,'NPE (mEh)',8.5,ink,'A','c')
    for k in range(4,28,4): line(X(k),26,X(k),156,'#DFE4EB',.45)
    for j in range(4):line(133,Y(j+.5),518,Y(j+.5),'#E4E9EE',.44)
    for i,k in enumerate(keys):
        n=np.ptp(runs[i],axis=0)
        assert n.min()>0 and n.max()<28 and np.isclose(n.mean(),metrics[i,3])
        y=Y(4-i);text(125,y-2.6,labs[i],8.05,colors[i],'B','r')
        line(133,y,518,y,'#E9EDF2',.5)
        # Keep all NPE values exact. Offset only in the vertical direction to separate nearby observations.
        placed=[]
        for v in sorted(n):
            xx=X(v)
            nearby=[(u,w) for u,w in placed if xx-u<2.6]
            options=[0.]
            for u,w in nearby:
                gap=math.sqrt(2.6**2-(xx-u)**2)
                options.extend([w+gap,w-gap])
            dy=min((d for d in options if all((d-w)**2+(xx-u)**2>=2.6**2-1e-7 for u,w in nearby)),key=abs)
            placed.append((xx,dy))
        # Gentle vertical offsets leave the measured NPE unchanged. Translucent
        # interiors and edges let multiple scans darken the same region.
        scale=min(1.,7.2/max(1.,max(abs(d) for _,d in placed)))
        c.saveState()
        c.setStrokeColor(HexColor(colors[i]));c.setFillColor(HexColor(colors[i]))
        c.setStrokeAlpha(.58);c.setFillAlpha(.22);c.setLineWidth(1.35);c.setDash([])
        for xx,dy in placed:
            c.saveState();c.translate(xx,y+dy*scale)
            c.addLiteral(symbols[i])
            c.restoreState()
        c.restoreState()
        xx=X(np.median(n));line(xx,y-10.6,xx,y+10.6,ink,1.0)
    save('F3')
def f4():
    from check_haar10 import read_results
    plot_haar10(read_results(),'F4')
def plot_haar10(comparison,filename):
    new(525,442)
    hd(2,427,'a','MC-PDFT error across 10 benchmark cases')
    for x,i in [(75,0),(222,1),(389,2)]:
        if i<len(next(iter(comparison.values()))["stats"]): key(x,407,i,8.6,bar=True)
    # Retain the vector structures and the bond-length/point-group labels.
    clip('rev_F4',(40,293,520.5,325.6),40,367)
    clip('rev_F4',(39,180.5,521.7,208.2),39,180.5)
    y0=209;y1=366
    upper=max(s[2] for r in comparison.values() for s in r['stats'])
    step=.4 if upper<=3.5 else .5
    top=step*math.ceil((max(2.65,upper)+.12)/step)
    X,Y=axes(38.5,y0,483,y1-y0,(-.62,9.62),(0,top),[],[round(i*step,1) for i in range(1+round(top/step))],'MC-PDFT RMSE (mEh)')
    for k in [3.5,5.5,7.5]:line(X(k),y0,X(k),y1,grid,.6,(3,2))
    line(38.5,Y(1.6),521.5,Y(1.6),'#778496',.85,(3,2))
    for i,r in enumerate(comparison.values()):
        for j,(value,low,high) in enumerate(r['stats']):
            x=X(i)+(j-(len(r['stats'])-1)/2)*11
            box(x-5.05,y0,10.1,Y(value)-y0,fills[j],ink,.57)
            line(x,Y(low),x,Y(high),ink,.63)
            for e in [low,high]:line(x-2.45,Y(e),x+2.45,Y(e),ink,.63)
    text(515,427,'64 streams per protocol',8.5,mut,'A','r')
    clip('rev_F4',(0,0,525,175),0,0,remove=[(316,110.6),(316,102.1),(316,61),(316,52.4)])
    for h,v,cl in [('Joint',106,bl),('H-only',56,gn)]:
        text(315,v+6,h,7.5,cl,'B');text(315,v-3,'derand.',7.5,cl,'B')
    save(filename)
def f5():
    new(523,188)
    clip('rev_F5',(0,0,523,188),0,0,remove=[(49.34,137.87),(403.62,145.62),(403.62,137.79)])
    for x,y,k in [(49.34,137.87,0),(403.62,145.62,1),(403.62,137.79,0)]:
        text(x,y,labs[k],7.35)
    save('F5')
def f6():
    new(530,548)
    # Original device schematic and panel letter are embedded together at native size.
    clip('fig6_tianyan176_qpu',(0,236,244,430),0,337)
    text(21.5,517.79,'Physical qubit layout',9.6,ink,'B')
    # Left frame edges are native to the topology in a. Right edges follow d after translation.
    L,W=46.436320,180.102180
    R0,WR=264+38.782080,209.783012
    src='rev_F6'
    hw=json.loads(Path('hardware_tianyan176/report_tianyan176_dense_n2_8q.json').read_text())
    hd(265,516.79,'b','Particle-number survival')
    X,Y=axes(R0,389,WR,119.26,(3.5,33.5),(34,105),[6,14,22,26,30],[40,60,80,100],'Sector survival (%)')
    text(R0+WR/2,364,'Compiled CZ gate count',9,ink,'A','c')
    line(X(28),390,X(28),Y(52.6),grid,.65,(2,1.4))
    line(X(28),Y(58.7),X(28),Y(71),grid,.65,(2,1.4))
    # Offset settings only at shared CZ counts to keep individual observations visible.
    for i,tag in [(0,'Derandomize'),(2,'Random')]:
        arm=hw['arms'][tag+'_Dense_Balance_eq33k']
        cz=arm['cz_per_frame'];ss=arm['surv_rem_per_frame']
        assert cz[0]==6 and ss[0]==95.49
        if not i:
            a,b=X(6),Y(ss[0])
            path([(a+math.sin(j*math.pi/5)*[6,2.65][j%2],b+math.cos(j*math.pi/5)*[6,2.65][j%2]) for j in range(10)],ink,1.15,fill=wh)
            text(a+9,b-2.5,'Unrotated   95.5%',7.6,ink,'B')
        for count in sorted(set(cz[1:])):
            vals=sorted(v for n,v in zip(cz[1:],ss[1:]) if n==count)
            if count==30:
                offsets=[-1.61,-.94,-.27,.40] if i==0 else [1.42,2.29,1.13,1.83,2.53,.55,1.30,2.05,-.20,1.30]
            else:offsets=(np.arange(len(vals))-(len(vals)-1)*.5)*.88
            assert len(offsets)==len(vals)
            for v,dx in zip(vals,offsets):marker(X(count+dx),Y(v),i,2.23,wh,1.05)
        x,y=X(np.mean(cz)),Y(np.mean(ss))
        box(x-3.7,y-3.7,7.4,7.4,fills[i],ink,.7)
        ax,ay=(X(14),Y(50)) if not i else (X(25.5),Y(85))
        text(ax,ay,f"Mean {np.mean(cz):.1f} CZ",7.5,colors[i],'B','c')
        text(ax,ay-8.8,f"({np.mean(ss):.1f}%)",7.5,colors[i],'B','c')
        if i:line(ax+3,ay-11,x-1,y+5,colors[i],.9)
        else:line(ax+26,ay+1,x-6,y-1,colors[i],.9)
    key(13,536,0,8.25);key(149,536,2,8.25)
    box(236,536,7,6,'#8994A0');text(247,536,'Arm mean',8.15)
    box(308,536,10,6,'#D9F1E8',gn,.45);text(323,536,'±1.6 mEh',8.15)
    text(388,536,'N₂  ·  1.80 Å  ·  33,000 shots per arm',8,mut,'B')
    clip(src,(0,0,266,175),264,179,remove=[(2.2,162.3)])
    text(265,341.3,'d',14,ink,'B')
    stage_names=[('Post-sel.','only'),('Readout','corr.'),('Fixed','J-EM'),('Adaptive','J-EM')]
    stages=['Raw_Post','REM_Post','J_EM_frame','Adaptive_JEM']
    hd(5.5,341.3,'c','MC-PDFT error after mitigation')
    X,Y=axes(L,215.300625,W,117.732853,(-.55,3.55),(-2.5,38.5),[],[0,10,20,30],'Signed error (mEh)')
    box(L+.45,Y(-1.6),W-.9,Y(1.6)-Y(-1.6),'#D9F1E8',wh,0)
    line(L,Y(0),L+W,Y(0),gn,.52)
    for k,nm in enumerate(stage_names):
        for j,t in enumerate(nm):text(X(k),203-9*j,t,7.8,ink,'A','c')
        for i,tag,offset,ramp in [(0,'Derandomize',-.18,[wh,'#CFE5F5','#7AB4DC',fills[0]]),(2,'Random',.18,[wh,'#F9D6C0','#F0A47A',fills[2]])]:
            r=hw['arms'][tag+'_Dense_Balance_eq33k']['methods'][stages[k]]
            v,se=r['dE_F'],r['se_F'];xx=X(k+offset)
            box(xx-7.2,Y(0),14.4,Y(v)-Y(0),ramp[k],ink if k else colors[i],.7)
            line(xx,Y(v-se),xx,Y(v+se),ink,.9)
            for q in (v-se,v+se):line(xx-2.4,Y(q),xx+2.4,Y(q),ink,.8)
            if k==3:text(xx+(-3.8 if not i else 2),Y(v+se)+5,f'{v:+.2f}',7.25,colors[i],'B','c')
    hd(5.5,163,'e','Contributions to the residual error')
    X,Y=axes(L,37.300625,W,117.732853,(0,6.5),(0,30.5),[],[0,5,10,15,20,25],'Signed error (mEh)')
    line(X(3.25),Y(0),X(3.25),Y(30.5),grid,.58,(3,2))
    for i,tag,x0,subtitle in [(0,'Derandomize',0,'same sign'),(2,'Random',3.25,'partial cancellation')]:
        cx=X(x0+1.625)
        text(cx,143,labs[i],6.65 if not i else 8,colors[i],'B','c')
        text(cx,133.5,subtitle,7.35,mut,'I','c')
        r=hw['arms'][tag+'_Dense_Balance_eq33k']['methods']['Adaptive_JEM']
        ot,cl,tot=[r[s] for s in ('dE_ot','dE_C','dE_F')]
        assert abs(ot+cl-tot)<.011
        for j,(nm,base,num) in enumerate([('On-top',0,ot),('Class.',ot,cl),('Total',0,tot)]):
            xx=X(x0+.60+1.025*j)
            y=base+num
            box(xx-9.3,Y(min(base,y)),18.6,abs(Y(y)-Y(base)),fills[i] if j==2 else ['#60A5CF',None,'#EA9566'][i],ink,.63)
            if j!=2:line(xx+9.3,Y(y),X(x0+.6+1.025*(j+1))-9.3,Y(y),mut,.6,(2,1))
            text(xx,Y(y)+(4.5 if num>0 else -8.6),f'{num:+.2f}',7.1,colors[i],'B','c')
            text(xx,25,nm,7.6,ink,'A','c')
    hd(265,163,'f','2-RDM error after mitigation')
    X,Y=axes(R0,37.300625,WR,117.732853,(-.5,3.5),(.30,.70),[],[.3,.4,.5,.6,.7],'Frobenius error')
    for k,labels in enumerate([('Post-sel.','only'),('Readout','corr.'),('Fixed','J-EM'),('Adaptive','J-EM')]):
        for j,t in enumerate(labels):text(X(k),24-9*j,t,7.8,ink,'A','c')
    for i,tag in [(0,'Derandomize'),(2,'Random')]:
        arm=hw['arms'][tag+'_Dense_Balance_eq33k']
        vals=[arm['methods'][q]['err_D2'] for q in ('Raw_Post','REM_Post','J_EM_frame','Adaptive_JEM')]
        pts=[(X(j),Y(v)) for j,v in enumerate(vals)]
        path(pts,colors[i],1.45,ls[i])
        for j,(xx,yy) in enumerate(pts):
            marker(xx,yy,i,2.5)
            if j in [0,3]:text(xx,yy+(5 if i else -11),f'{vals[j]:.3f}',7.8,colors[i],'B','c')
    save('F6')
def ftoc():
    new(232.33,121.2)
    clip('rev_toc',(0,0,232.33,121.2),0,0,remove=[(15.3,113.3),(50.4,77.8),(199.2,55)])
    text(39,114,'Joint derandomized design',5.72,bl,'B','c')
    text(58,77.8,'Optimized',6,bl,'B','c')
    text(193,55,'Measured',6.1,bl,'B')
    save('toc')
def freply():
    for i in [1,2,3]:
        src='../'+next(Path('figures_rebuttal').glob('figR'+str(i)+'_*.pdf')).with_suffix('').as_posix()
        p=PdfReader('figures/'+src+'.pdf').pages[0]
        w,h=float(p.mediabox.width),float(p.mediabox.height)
        if i==1:
            new(w,h)
            clip(src,(0,0,w,183),0,0,remove=[(57,131),(57,123.2),(45.95,162.62)])
            text(57,131,labs[1],6.8);text(57,123.2,labs[0],6.8)
            text(137,162.62,'Predicted variance ratios at fixed reconstruction',8.35,ink,'B','c')
            # Figure R1 displays the same budget series as the manuscript, alongside Table R1.
            rows=[s for s in Path('Response_to_Reviewers.tex').read_text(encoding='utf8').splitlines()
                  if re.search(r'\((?:30|60|120|240)k\) & ',s) and len(s.split('&'))==7 and 'scan' not in s]
            assert len(rows)==8
            names=['.R2 '+labs[0],'.R1 Select15 (μ = 2)','.R1 Random15 (μ = 2)','.R1 Uniform30 (μ = 0)','.R1 Uniform30 (μ = 2)']
            for pos,k in zip([10,164,318,10,164],[3,4,0,2,1]):
                key(pos,393 if k in [3,4,0] else 381,k,8.1,names[k])
            for j,mol in enumerate(['n2','co']):
                hd(2+245*j,358,'ab'[j],['N₂  ·  1.10 Å','CO  ·  1.128 Å'][j])
                x=37+246*j
                X,Y=axes(x,216,201,134,(-.17,3.17),(.32,34),list(enumerate(['30k','60k','120k','240k'])),[.5,1,2,4,8,16,32],'MC-PDFT RMSE (mEh)',True)
                line(x,Y(1.6),x+201,Y(1.6),'#8190A1',.7,(3,2))
                text(x+100,190,'Total shots',8.8,ink,'A','c')
                for k,col in [(3,1),(4,2),(2,6),(1,4),(0,None)]:
                    if k:
                        ys=[float(re.search(r'/\s*([\d.]+)',s.split('&')[col])[1]) for s in rows[4*j:4*j+4]]
                    else:ys=[budget(mol,0)[str(b)]['F']['rmse'] for b in (30000,60000,120000,240000)]
                    pts=[(X(idx),Y(val)) for idx,val in enumerate(ys)]
                    path(pts,colors[k],1.65 if k==0 else 1.2,ls[k])
                    for xx,yy in pts:marker(xx,yy,k,2.6)
                text(X(2),Y(ys[2])-12,f'{ys[2]:.2f}',8,bl,'B','c')
        if i==2:
            new(w,h)
            clip(src,(0,0,w,h),0,0,remove=[(124.3,189.5),(298.5,166.2),(456.1,73.5)])
            text(395,166.2,"Classical time by calculation stage",8.9,ink,"B","c")
            text(124.3,189.5,'.R2 '+labs[0],7.1)
        if i==3:
            new(w,h+6)
            pts=[121.42,140.5,279.74,298.01,449.88,470.37]
            clip(src,(0,0,w,h),0,6,remove=[(a,9.71) for a in pts])
            for j,a in enumerate(pts):
                text(a,15.7,['H-only','Joint'][j%2],6)
                if j%2:
                    left=pts[j-1]+8; right=a+6
                    path([(left,14),(left,12.7),(right,12.7),(right,14)],mut,.45)
                    text((left+right)/2,6.4,'derand.',6,ink,'A','c')
        save('R'+str(i))
def freviewer3():
    # R4 is schematic. R5 uses the 32-stream scan, separate from the 10-case control.
    _r4_workflow()
    _r5_scan()

def _r4_workflow():
    new(540,211)
    sp='#A64F94'; violet='#F8EDF5'; light='#E0F2FA'; jade='#007F62'
    charcoal='#34475A'; faint='#E5EBF0'
    def mid(x,y,t,z=9,col=ink,face='A'):text(x,y,t,z,col,face,'c')
    def arr(x,y,u,v,col=charcoal,lw=1,cap=4):
        a=math.atan2(v-y,u-x);dx,dy=cap*math.cos(a),cap*math.sin(a)
        line(x,y,u-.72*dx,v-.72*dy,col,lw)
        path([(u,v),(u-dx-.55*dy,v-dy+.55*dx),(u-dx+.55*dy,v-dy-.55*dx)],col,0,fill=col)
    def span(x,y,u,t,col):
        half=pdfmetrics.stringWidth(t,'B',10.8)/2+5;ctr=(x+u)/2
        path([(x,y-4),(x,y+4)],col,1)
        path([(u,y-4),(u,y+4)],col,1)
        line(x,y,ctr-half,y,col,.85);line(ctr+half,y,u,y,col,.85)
        mid(ctr,y-3.6,t,10.8,col,'B')
    for tag,lo,hi,title,col in [('a',2,164,'Design',sp),('b',185,353,'Measurement',bl),('c',374,538,'Reconstruction',jade)]:
        text(lo,198,tag,14,ink,'B');span(lo+15,202,hi,title,col)
    for x in [174,363]:
        line(x,184,x,133,grid,.65);line(x,89,x,8,grid,.65)
        path([(x-9,115),(x-1,115),(x-1,122),(x+9,110),(x-1,98),(x-1,105),(x-9,105)],'#BDCAD6',0,fill='#BDCAD6')
    # One factor of the separated-pair reference, shown in its own orbital basis.
    mid(83,177,'SP reference',10,ink,'B')
    for x,k in [(56,0),(124,1)]:
        c.setFillColor(HexColor(violet));c.setStrokeColor(HexColor('#C888B8'))
        c.setLineWidth(.65);c.setDash([])
        c.roundRect(x-19,128,38,40,4,stroke=1,fill=1)
        for row in [0,1]:
            y=134+row*17
            line(x-12,y,x+12,y,ink,.9)
            if row==k:
                arr(x-3,y+1,x-3,y+12,sp,1.1,3.8);arr(x+3,y+12,x+3,y+1,sp,1.1,3.8)
    mid(26,145,'c₁',11,sp,'I');mid(84,145,'+',12);mid(96,145,'c₂',11,sp,'I')
    mid(83,112,'MC-PDFT sensitivity',9.4,ink,'B')
    mid(83,99,'and covariances of occupation products',8.2)
    arr(83,93,83,80,sp)
    mid(83,67,'Optimize orbital rotations',9.5)
    mid(83,52,'16 settings',11.7,sp,'B')
    line(19,38,147,38,sp,.7,(3,2))
    mid(83,22,'The role of SP ends here',9.1,sp,'B')
    # A possible occupation string in a rotated basis. Each spin count is 5.
    mid(269,177,'120,000 shots',10,ink,'B')
    mid(269,163,'7,500 per setting',9.3,bl,'B')
    mid(269,144,'Example shot in a rotated basis',9.2)
    for j,bits in enumerate(['11101010','01110110']):
        assert sum(map(int,bits))==5
        y=119-18*j
        text(211,y+3.7,'αβ'[j],11,ink,'I','r')
        for ix,bit in enumerate(bits):
            x=216+16.2*ix
            col=('#FFEDD6' if ix==2 else light) if bit=='1' else '#F4F6F8'
            box(x,y,14.6,15,col,'#96ABBD',.53)
            mid(x+7.3,y+4,bit,9.6,(og if ix==2 else bl) if bit=='1' else mut,'B')
    box(247.6,100,16.2,35,None,og,1.15)
    arr(255.7,98,255.7,89,og,.85,3.5)
    mid(269,78,'Double occupancy  1 × 1 = 1',8.95,og,'B')
    mid(269,62,'Average occupation products',9.1)
    arr(269,56,269,44,bl)
    mid(269,29,'55 independent combinations',9.4,bl,'B')
    mid(269,17,'per setting',9.1,bl,'B')
    # Columns are batches. The diagonal changes the batch supplying the mean.
    mid(456,177,'5-batch weighted fit',10,ink,'B')
    for j in range(5):
        mid(392+j*11,161,str(j+1),7.6,mut)
        for k in range(5):
            box(387+11*j,150-k*8.8,10,7.8, jade if j==k else '#CDEDE3', '#669E96',.36)
    for j,(title,detail) in enumerate([('Mean','1,500 shots'),('Weights','6,000 shots')]):
        y=146-25*j
        box(451,y,8,8,jade if j==0 else '#CDEDE3','#669E96',.45)
        text(464,y,title,9.15,ink,'B');text(464,y-10,detail,8.65,mut)
    mid(456,96,'171 fitted RDM coordinates',9.55,jade,'B')
    mid(456,81,'2-RDM',9.35,ink,'B')
    line(456,77,456,70,charcoal,.85)
    line(416,70,497,70,charcoal,.85)
    for x in [416,497]:arr(x,70,x,62,charcoal,.85,3.5)
    mid(416,50,'1-RDM',9.25)
    mid(497,50,'On-top density',9.25)
    line(384,42,529,42,grid,.7)
    mid(456,29,'RMSE across 32 runs (mEh)',8.8,mut)
    mid(416,12,'EH   1.45',10.8,bl,'B')
    mid(497,12,'EF   0.75',10.8,jade,'B')
    save('R4')

def _r5_scan():
    gs=sorted(scan['geometries'].values(),key=lambda v:v['bond_angstrom'])
    r=np.array([v['bond_angstrom'] for v in gs])
    err=np.array([v['ref_err_mEh']['F'] for v in gs])
    cos=np.array([v['cos_g_sp'] for v in gs])
    assert len(gs)==11 and scan['n_streams']==32 and scan['budget']==120000
    assert np.allclose(err,[1000*(v['e_f_ref_ha']-v['e_f_exact_ha']) for v in gs])
    assert all(v['arms'][J]['K']==v['arms'][R]['K'] for v in gs)
    rms=[]
    for keyname in (J,H,R):
        arms=[v['arms'][keyname] for v in gs]
        samples=np.array([a['f_streams'] for a in arms])
        assert samples.shape==(11,32)
        rms.append(np.sqrt(np.mean(samples**2,axis=1)))
        assert np.allclose(rms[-1],[a['f_rmse'] for a in arms])
    new(540,300)
    magenta='#A64F94'
    left,right=58,534
    X=lambda t:left+13+(t-.80)*(right-left-26)/1.70
    def frame(tag,title,bottom,top,low,high,ticks,ytitle):
        Y=lambda v:bottom+(v-low)*(top-bottom)/(high-low)
        text(2,top+6,tag,14,ink,'B')
        text(18,top+7,title,10.4,ink,'B')
        for v in [1.1,2.5]:
            box(X(v)-9,bottom,18,top-bottom,'#F0F4F8',wh,0)
        for t in ticks:
            y=Y(t)
            if y>bottom+.5 and y<top-.5:line(left,y,right,y,'#E0E5EB',.45)
            line(left-3,y,left,y,ink,.65)
            text(left-6,y-3,f'{t:.3f}' if tag=='b' else f'{t:g}',8.55,ink,'A','r')
        text(12,(top+bottom)/2,ytitle,9.1,ink,'A','c',90)
        for t in r:
            line(X(t),bottom,X(t),bottom-2.6,ink,.65)
            if tag=='c':text(X(t),bottom-13,f'{t:.2f}',8.8,ink,'B' if t in [1.10,2.50] else 'A','c')
        box(left,bottom,right-left,top-bottom,None,ink,.75)
        return Y
    ya=frame('a','SP energy error',220,281,-16,84,[0,40,80],'Error (mEh)')
    yb=frame('b','Agreement of SP and CASCI energy gradients',143,196,.998,1.,[.998,.999,1],'Cosine')
    yc=frame('c','MC-PDFT energy error',29,111,0,2.32,[0,.5,1,1.5,2],'RMSE (mEh)')
    text(534,288,'N₂   ·   CAS(10e,8o)',9.2,mut,'B','r')
    # Keep the same symbol convention and line patterns as manuscript Figure 3.
    line(left,ya(0),right,ya(0),'#AD8DA7',.65,(3,2))
    for values,Y,col,fill,dash in [(err,ya,magenta,'#F7EDF5',(5,2)),(cos,yb,gn,'#EBF7F3',())]:
        pp=[(X(t),Y(v)) for t,v in zip(r,values)]
        baseline=Y(0) if Y is ya else Y(.998)
        path([(pp[0][0],baseline)]+pp+[(pp[-1][0],baseline)],col,0,fill=fill)
        path(pp,col,1.5,dash)
        for x,y in pp:
            if Y is ya:path([(x-2.65,y+2.2),(x+2.65,y+2.2),(x,y-2.8)],col,1.25,fill=wh)
            else:marker(x,y,1,2.75,wh,1.2)
    text(X(1.10),ya(err[3])+8,'−4.38',9,magenta,'B','c')
    text(X(2.50)-5,ya(err[-1])-13,'+70.88',9,magenta,'B','r')
    text(X(1.10),yb(cos[3])+7,'0.99925',8.9,'#007F62','B','c')
    text(X(2.50)-3,yb(cos[-1])+8,'0.99847',8.9,'#007F62','B','r')
    for i,x in enumerate([150,294,445]):key(x,118,i,8.8,radius=2.65)
    for i in [2,1,0]:
        pp=[(X(t),yc(v)) for t,v in zip(r,rms[i])]
        path(pp,colors[i],1.75 if i==0 else 1.38,ls[i])
        for x,y in pp:marker(x,y,i,2.65,wh,1.22)
    text(X(1.10),yc(rms[0][3])-14,'0.75',9,bl,'B','c')
    text(X(2.50)-4,yc(rms[0][-1])+8,'0.29',9,bl,'B','r')
    text((left+right)/2,2,'N₂ bond length (Å)',9.8,ink,'A','c')
    save('R5')

if __name__=='__main__':
    for k in sys.argv[1:] or ['1','2','3','4','5','6','toc','reply','reviewer3']:globals()['f'+k]()

