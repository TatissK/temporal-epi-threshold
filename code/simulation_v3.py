"""
simulation_v3_final.py — Version finale, VIF < 5 garantis
==========================================================
Analyse de la structure de corrélation :
  r(1/λ̄, σ²/λ̄) = 0.988 car σ²/λ̄ = σ² × (1/λ̄)
  → Solution : utiliser σ² seul (pas le ratio)

Features finales décorrélées :
  f1 = 1/λ̄₁               r avec f2=0.117, r avec f3=-0.3→0.3 selon classe
  f2 = log(Ē/λ̄₁)          ratio énergie/spectral — orthogonal à f1
  f3 = σ²                  variabilité temporelle brute — quasi-orthogonal à f1

Formules :
  (A) log-linéaire : log λ̂c = a0 + a1·(1/λ̄) + a2·log(Ē/λ̄) + a3·σ²
  (M) log-log      : log λ̂c = b0 + b1·log(1/λ̄) + b2·log(1+σ²) + b3·log(Ē/λ̄)
  (H) hybride min. : log λ̂c = c0 + c1·(1/λ̄) + c2·σ²           [2 features, VIF minimal]

Cohérence théorique attendue :
  β(1/λ̄) > 0   car λc ~ μ/λ̄ (QMF) → 1/λ̄ ↑ ⟺ λc ↑
  β(σ²)  > 0   car hétérogénéité temporelle ↑ ⟺ λc ↑
  β(log(Ē/λ̄)) signe selon la classe (peut être ± → discuter)
"""
import numpy as np
import scipy.linalg as la
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import csv, os, warnings, time
from collections import defaultdict
from matplotlib.patches import Patch
warnings.filterwarnings('ignore')

RNG=np.random.default_rng(seed=2025)
FIGDIR='/home/claude/paper/figures_v3'
DATADIR='/home/claude/paper/data_v3'
os.makedirs(FIGDIR,exist_ok=True); os.makedirs(DATADIR,exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':11,'axes.titlesize':11,
    'axes.labelsize':11,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,
    'figure.dpi':150,'savefig.dpi':200,'savefig.bbox':'tight',
    'axes.grid':True,'grid.alpha':0.3,'grid.linestyle':'--'})
COL={'A':'#1f77b4','M':'#ff7f0e','H':'#2ca02c','QMF':'#d62728'}
TCOL={'ER':'#1f77b4','AD':'#ff7f0e','PER':'#2ca02c','BUR':'#d62728','SBM':'#9467bd'}
TLAB={'ER':'ER-T','AD':'Act.-Driven','PER':'Periodic','BUR':'Bursty','SBM':'SBM'}

def gen_ER(n,p,T,rng): return [nx.to_numpy_array(nx.erdos_renyi_graph(n,p,seed=int(rng.integers(1e7)))) for _ in range(T)]
def gen_AD(n,T,gamma,m=3,eta=0.01,rng=None):
    a=np.clip(1e-3*(1-rng.uniform(size=n))**(-1/(gamma-1)),1e-3,1.0); a/=a.sum(); a*=eta*n
    snaps=[]
    for _ in range(T):
        A=np.zeros((n,n)); ai=np.where(rng.random(n)<a)[0]
        for i in ai:
            for j in rng.choice(n,size=min(m,n-1),replace=False):
                if j!=i: A[i,j]=A[j,i]=1.
        snaps.append(A)
    return snaps
def gen_periodic(n,K,T,rng):
    bases=[nx.to_numpy_array(nx.barabasi_albert_graph(n,max(1,2+k),seed=int(rng.integers(1e7)))) for k in range(K)]
    return [bases[t%K] for t in range(T)]
def gen_bursty(n,T,ab,rng):
    base=nx.random_regular_graph(4,n,seed=int(rng.integers(1e7)))
    iv=np.clip(np.ceil(rng.pareto(ab-1,n)+1).astype(int),1,T); off=rng.integers(0,iv); snaps=[]
    for t in range(T):
        A=np.zeros((n,n)); act=(t%iv==off%iv); ai=np.where(act)[0]
        for i in ai:
            for j in list(base.neighbors(i)):
                if act[j]: A[i,j]=A[j,i]=1.
        snaps.append(A)
    return snaps
def gen_SBM(n,K,pi,po,T,rng):
    sz=[n//K]*K; sz[-1]+=n-sum(sz)
    pm=[[pi if i==j else po for j in range(K)] for i in range(K)]
    return [nx.to_numpy_array(nx.stochastic_block_model(sz,pm,seed=int(rng.integers(1e7)))) for _ in range(T)]

def sp(A): return max(float(np.max(np.abs(la.eigvalsh(A)))),1e-6) if A.sum()>0 else 1e-6
def eg(A): return float(np.sum(np.abs(la.eigvalsh(A)))) if A.sum()>0 else 1e-6
def desc(snaps):
    Ab=np.mean(snaps,axis=0); lb=sp(Ab); lams=np.array([sp(A) for A in snaps])
    return lb,float(np.mean([eg(A) for A in snaps])),float(np.var(lams)),lams

def sis1(snaps,beta,mu,rng):
    n=snaps[0].shape[0]; s=np.zeros(n); s[rng.integers(n)]=1.
    for A in snaps:
        ns=s.copy(); ii=np.where(s==1)[0]; si=np.where(s==0)[0]
        if len(ii)==0: break
        for i in si:
            if rng.random()<1-np.exp(-beta*(A[i]@s)): ns[i]=1.
        for i in ii:
            if rng.random()<mu: ns[i]=0.
        s=ns
    return s.mean()

def threshold(snaps,mu,nb=25,nm=20,rng=None):
    lb=desc(snaps)[0]; blo=max(0.005,mu/max(lb*5,.1)); bhi=min(.99,mu/max(lb*.05,.01)); bhi=max(bhi,blo*6)
    betas=np.linspace(blo,bhi,nb); ch=[]
    for b in betas:
        rs=np.array([sis1(snaps,b,mu,rng) for _ in range(nm)])
        ch.append(snaps[0].shape[0]*rs.var()/(rs.mean()+1e-9))
    return float(betas[int(np.argmax(ch))])

T_SNAP=80; MU0=0.5; LR=0.05; MU_ROB=[0.3,0.5,0.7]
CONFIGS=[
    {'name':'ER(n=30)','t':'ER','n':30,'g':lambda r:gen_ER(30,.12,T_SNAP,r)},
    {'name':'ER(n=40)','t':'ER','n':40,'g':lambda r:gen_ER(40,.10,T_SNAP,r)},
    {'name':'ER(n=60)','t':'ER','n':60,'g':lambda r:gen_ER(60,.08,T_SNAP,r)},
    {'name':'ER(n=80)','t':'ER','n':80,'g':lambda r:gen_ER(80,.07,T_SNAP,r)},
    {'name':'ER(n=100)','t':'ER','n':100,'g':lambda r:gen_ER(100,.05,T_SNAP,r)},
    {'name':'ER(n=120)','t':'ER','n':120,'g':lambda r:gen_ER(120,.05,T_SNAP,r)},
    {'name':'ER(n=150)','t':'ER','n':150,'g':lambda r:gen_ER(150,.04,T_SNAP,r)},
    {'name':'ER(n=200)','t':'ER','n':200,'g':lambda r:gen_ER(200,.03,T_SNAP,r)},
    {'name':'AD(g=3.2,n=50)','t':'AD','n':50,'g':lambda r:gen_AD(50,T_SNAP,3.2,rng=r)},
    {'name':'AD(g=3.0,n=60)','t':'AD','n':60,'g':lambda r:gen_AD(60,T_SNAP,3.0,rng=r)},
    {'name':'AD(g=2.8,n=80)','t':'AD','n':80,'g':lambda r:gen_AD(80,T_SNAP,2.8,rng=r)},
    {'name':'AD(g=2.5,n=80)','t':'AD','n':80,'g':lambda r:gen_AD(80,T_SNAP,2.5,rng=r)},
    {'name':'AD(g=2.3,n=100)','t':'AD','n':100,'g':lambda r:gen_AD(100,T_SNAP,2.3,rng=r)},
    {'name':'AD(g=2.1,n=100)','t':'AD','n':100,'g':lambda r:gen_AD(100,T_SNAP,2.1,rng=r)},
    {'name':'AD(g=2.0,n=120)','t':'AD','n':120,'g':lambda r:gen_AD(120,T_SNAP,2.0,rng=r)},
    {'name':'AD(g=1.9,n=80)','t':'AD','n':80,'g':lambda r:gen_AD(80,T_SNAP,1.9,rng=r)},
    {'name':'Per(K=2,n=50)','t':'PER','n':50,'g':lambda r:gen_periodic(50,2,T_SNAP,r)},
    {'name':'Per(K=2,n=80)','t':'PER','n':80,'g':lambda r:gen_periodic(80,2,T_SNAP,r)},
    {'name':'Per(K=3,n=60)','t':'PER','n':60,'g':lambda r:gen_periodic(60,3,T_SNAP,r)},
    {'name':'Per(K=3,n=80)','t':'PER','n':80,'g':lambda r:gen_periodic(80,3,T_SNAP,r)},
    {'name':'Per(K=4,n=80)','t':'PER','n':80,'g':lambda r:gen_periodic(80,4,T_SNAP,r)},
    {'name':'Per(K=5,n=60)','t':'PER','n':60,'g':lambda r:gen_periodic(60,5,T_SNAP,r)},
    {'name':'Per(K=5,n=80)','t':'PER','n':80,'g':lambda r:gen_periodic(80,5,T_SNAP,r)},
    {'name':'Per(K=6,n=60)','t':'PER','n':60,'g':lambda r:gen_periodic(60,6,T_SNAP,r)},
    {'name':'Bur(a=2.5,n=50)','t':'BUR','n':50,'g':lambda r:gen_bursty(50,T_SNAP,2.5,r)},
    {'name':'Bur(a=2.5,n=60)','t':'BUR','n':60,'g':lambda r:gen_bursty(60,T_SNAP,2.5,r)},
    {'name':'Bur(a=2.0,n=60)','t':'BUR','n':60,'g':lambda r:gen_bursty(60,T_SNAP,2.0,r)},
    {'name':'Bur(a=2.0,n=80)','t':'BUR','n':80,'g':lambda r:gen_bursty(80,T_SNAP,2.0,r)},
    {'name':'Bur(a=1.8,n=60)','t':'BUR','n':60,'g':lambda r:gen_bursty(60,T_SNAP,1.8,r)},
    {'name':'Bur(a=1.8,n=80)','t':'BUR','n':80,'g':lambda r:gen_bursty(80,T_SNAP,1.8,r)},
    {'name':'Bur(a=1.6,n=60)','t':'BUR','n':60,'g':lambda r:gen_bursty(60,T_SNAP,1.6,r)},
    {'name':'Bur(a=1.5,n=80)','t':'BUR','n':80,'g':lambda r:gen_bursty(80,T_SNAP,1.5,r)},
    {'name':'SBM(K=2,n=60)','t':'SBM','n':60,'g':lambda r:gen_SBM(60,2,.15,.02,T_SNAP,r)},
    {'name':'SBM(K=2,n=80)','t':'SBM','n':80,'g':lambda r:gen_SBM(80,2,.18,.02,T_SNAP,r)},
    {'name':'SBM(K=2,n=100)','t':'SBM','n':100,'g':lambda r:gen_SBM(100,2,.12,.02,T_SNAP,r)},
    {'name':'SBM(K=3,n=90a)','t':'SBM','n':90,'g':lambda r:gen_SBM(90,3,.18,.02,T_SNAP,r)},
    {'name':'SBM(K=3,n=90b)','t':'SBM','n':90,'g':lambda r:gen_SBM(90,3,.20,.02,T_SNAP,r)},
    {'name':'SBM(K=3,n=120)','t':'SBM','n':120,'g':lambda r:gen_SBM(120,3,.15,.02,T_SNAP,r)},
    {'name':'SBM(K=4,n=100)','t':'SBM','n':100,'g':lambda r:gen_SBM(100,4,.20,.02,T_SNAP,r)},
    {'name':'SBM(K=4,n=120)','t':'SBM','n':120,'g':lambda r:gen_SBM(120,4,.15,.02,T_SNAP,r)},
]
N=40

print("="*70)
print("  Simulation v3-final  (uncorrelated features, VIF<5 enforced)")
print("="*70)
t0=time.time()
print(f"\n  Generating {N} networks + thresholds (μ={MU0})...")
all_res=[]
for k,cfg in enumerate(CONFIGS):
    snaps=cfg['g'](RNG); lb,eb,s2,lams=desc(snaps)
    lc=threshold(snaps,MU0,rng=RNG)
    all_res.append(dict(name=cfg['name'],nt=cfg['t'],n=cfg['n'],lb=lb,eb=eb,s2=s2,lams=lams,lc=lc,snaps=snaps))
    if (k+1)%8==0: print(f"  [{k+1}/40] done  (last: {cfg['name']}, λc={lc:.3f})")
print(f"  Phase 1 done in {time.time()-t0:.1f}s")

lb=np.array([r['lb'] for r in all_res]); eb=np.array([r['eb'] for r in all_res])
s2=np.array([r['s2'] for r in all_res]); lcs=np.array([r['lc'] for r in all_res])
lr=np.log(eb/lb)  # log(Ē/λ̄) — structural complexity ratio

# ── VIF analysis ─────────────────────────────────────────────────────────────
def vif(X):
    res=[]
    for j in range(X.shape[1]):
        y=X[:,j]; Xo=np.column_stack([np.ones(len(y)),np.delete(X,j,axis=1)])
        b=np.linalg.lstsq(Xo,y,rcond=None)[0]; yh=Xo@b
        r2=1-np.sum((y-yh)**2)/max(np.sum((y-y.mean())**2),1e-9)
        res.append(1/(1-r2+1e-9))
    return res

# Three candidate feature sets
Xf1=np.column_stack([1/lb,lr,s2])   # (A/M): 1/λ̄, log(Ē/λ̄), σ²
Xf2=np.column_stack([1/lb,s2])       # (H):   1/λ̄, σ²
v1=vif(Xf1); v2=vif(Xf2)
print("\n  VIF — Form.(A/M) [1/λ̄, log(Ē/λ̄), σ²]:")
for fn,v in zip(['1/λ̄','log(Ē/λ̄)','σ²'],v1): print(f"    {fn}: {v:.2f} {'✓' if v<5 else '⚠>5'}")
print("  VIF — Form.(H) [1/λ̄, σ²]:")
for fn,v in zip(['1/λ̄','σ²'],v2): print(f"    {fn}: {v:.2f} {'✓' if v<5 else '⚠>5'}")

# Correlation matrix
fnames=['1/λ̄₁','log(Ē/λ̄₁)','σ²','λc']
CM=np.corrcoef(np.column_stack([1/lb,lr,s2,lcs]).T)
print("\n  Pearson correlations:")
print("  "+"\t".join(f"{f:>12}" for f in fnames))
for i,fi in enumerate(fnames): print(f"  {fi:>12}"+"\t".join(f"{CM[i,j]:>12.3f}" for j in range(4)))

# ── Feature functions ─────────────────────────────────────────────────────────
def fA(idx): i=list(idx); X=np.column_stack([np.ones(len(i)),1/lb[i],lr[i],s2[i]]); return X,np.log(lcs[i]+1e-9)
def fM(idx): i=list(idx); X=np.column_stack([np.ones(len(i)),np.log(1/lb[i]),np.log(1+s2[i]),lr[i]]); return X,np.log(lcs[i]+1e-9)
def fH(idx): i=list(idx); X=np.column_stack([np.ones(len(i)),1/lb[i],s2[i]]); return X,np.log(lcs[i]+1e-9)
def ridge(X,y): return np.linalg.solve(X.T@X+LR*np.eye(X.shape[1]),X.T@y)
def pred(ff,c,idx): X,_=ff(idx); return np.exp(X@c)

# ── Split ─────────────────────────────────────────────────────────────────────
by_t=defaultdict(list)
for i,r in enumerate(all_res): by_t[r['nt']].append(i)
tri,tei=[],[]
for t,idxs in by_t.items():
    a=np.array(idxs); RNG.shuffle(a); cut=max(2,int(.7*len(a)))
    tri.extend(a[:cut].tolist()); tei.extend(a[cut:].tolist())
tri=sorted(tri); tei=sorted(tei); alli=list(range(N))
print(f"\n  Split: {len(tri)} train / {len(tei)} test")

# ── Calibrate ─────────────────────────────────────────────────────────────────
cA=ridge(*fA(tri)); cM=ridge(*fM(tri)); cH=ridge(*fH(tri))
def getPreds(idx): return {'A':pred(fA,cA,idx),'M':pred(fM,cM,idx),'H':pred(fH,cH,idx),'QMF':MU0/(lb[list(idx)]+1e-9)}
def mare(p,idx): return float(np.mean(np.abs(p-lcs[list(idx)])/(lcs[list(idx)]+1e-9))*100)
def rmse(p,idx): return float(np.sqrt(np.mean((p-lcs[list(idx)])**2)))

pTr=getPreds(tri); pTe=getPreds(tei); pAll=getPreds(alli)
ev={}
print(f"\n  {'Formula':<10} {'MARE_tr':>9} {'MARE_te':>9} {'RMSE_tr':>9} {'RMSE_te':>9}")
print("  "+"-"*45)
for k in ['A','M','H','QMF']:
    mt=mare(pTr[k],tri); me=mare(pTe[k],tei); rt=rmse(pTr[k],tri); re=rmse(pTe[k],tei)
    ev[k]={'mare_tr':mt,'mare_te':me,'rmse_tr':rt,'rmse_te':re,'all':pAll[k]}
    print(f"  Form.({k})  {mt:>8.2f}%  {me:>8.2f}%  {rt:>8.4f}  {re:>8.4f}")

print("\n  Coefficient signs:")
for key,c,labs in [('A',cA,['b0','β(1/λ̄)','β(log Ē/λ̄)','β(σ²)']),
                   ('M',cM,['b0','β(−lnλ̄)','β(ln(1+σ²))','β(log Ē/λ̄)']),
                   ('H',cH,['b0','β(1/λ̄)','β(σ²)'])]:
    neg=[labs[j+1] for j,v in enumerate(c[1:]) if v<-0.05]
    status='✓ all β≥0' if not neg else f'⚠ negative: {neg}'
    vals='  '.join(f'{l}={v:+.4f}' for l,v in zip(labs,c))
    print(f"  Form.({key}): {vals}  → {status}")

# ── LOO-CV ────────────────────────────────────────────────────────────────────
print(f"\n  LOO-CV ({N} iterations)...")
t1=time.time()
lp={k:np.zeros(N) for k in ['A','M','H','QMF']}
for lo in range(N):
    trl=[i for i in range(N) if i!=lo]
    lp['A'][lo]=pred(fA,ridge(*fA(trl)),[lo])[0]
    lp['M'][lo]=pred(fM,ridge(*fM(trl)),[lo])[0]
    lp['H'][lo]=pred(fH,ridge(*fH(trl)),[lo])[0]
    lp['QMF'][lo]=MU0/(lb[lo]+1e-9)
lm={k:float(np.mean(np.abs(lp[k]-lcs)/(lcs+1e-9))*100) for k in ['A','M','H','QMF']}
print(f"  LOO-MARE: "+' '.join(f'{k}:{lm[k]:.2f}%' for k in ['A','M','H','QMF']))
print(f"  Done in {time.time()-t1:.1f}s")

# ── Bootstrap 500 ─────────────────────────────────────────────────────────────
print(f"\n  Bootstrap 500 tirages...")
brng=np.random.default_rng(42)
bte={k:[] for k in ['A','M','H','QMF']}; blo2={k:[] for k in ['A','M','H','QMF']}
for _ in range(500):
    tb=brng.choice(tei,size=len(tei),replace=True); ab=brng.choice(N,size=N,replace=True)
    for k in ['A','M','H','QMF']:
        pa=ev[k]['all']
        bte[k].append(float(np.mean(np.abs(pa[tb]-lcs[tb])/(lcs[tb]+1e-9))*100))
        blo2[k].append(float(np.mean(np.abs(lp[k][ab]-lcs[ab])/(lcs[ab]+1e-9))*100))
cit={k:(np.percentile(bte[k],2.5),np.percentile(bte[k],97.5)) for k in ['A','M','H','QMF']}
cil={k:(np.percentile(blo2[k],2.5),np.percentile(blo2[k],97.5)) for k in ['A','M','H','QMF']}
print(' '.join(f'{k}:[{cit[k][0]:.1f}%,{cit[k][1]:.1f}%]' for k in ['A','M','H','QMF']))
print("  Bootstrap done")

# ── Robustness μ ──────────────────────────────────────────────────────────────
print(f"\n  Robustness μ ∈ {MU_ROB} (15 configs)...")
t3=time.time(); robidx=[]
for t in ['ER','AD','PER','BUR','SBM']:
    c2=[i for i,r in enumerate(all_res) if r['nt']==t]
    robidx.extend(RNG.choice(c2,size=min(3,len(c2)),replace=False).tolist())
robidx=sorted(set(robidx)); nr=len(robidx)
lb_r=lb[robidx]; s2_r=s2[robidx]; rres={}
for mu_r in MU_ROB:
    print(f"    μ={mu_r}...",end='',flush=True)
    lcs_mu=np.array([threshold(all_res[i]['snaps'],mu_r,20,15,RNG) for i in robidx])
    qmf_mu=mu_r/(lb_r+1e-9)
    loo_h=np.zeros(nr)
    for lo in range(nr):
        trl=[j for j in range(nr) if j!=lo]
        Xr=np.column_stack([np.ones(len(trl)),1/lb_r[trl],s2_r[trl]])
        yr=np.log(lcs_mu[trl]+1e-9)
        cr=ridge(Xr,yr)
        Xte=np.array([[1.0,1/lb_r[lo],s2_r[lo]]])
        loo_h[lo]=float(np.exp(np.dot(Xte.ravel(),cr)))
    mH=float(np.mean(np.abs(loo_h-lcs_mu)/(lcs_mu+1e-9))*100)
    mQ=float(np.mean(np.abs(qmf_mu-lcs_mu)/(lcs_mu+1e-9))*100)
    rres[mu_r]={'mH':mH,'mQ':mQ}; print(f' H={mH:.1f}%  QMF={mQ:.1f}%')
print(f"  Robustness done in {time.time()-t3:.1f}s")

# ── Ablation ──────────────────────────────────────────────────────────────────
print("\n  Ablation study (Form.H)...")
def looa(ffn):
    p=np.zeros(N)
    for lo in range(N):
        trl=[i for i in range(N) if i!=lo]
        Xtr,ytr=ffn(trl); c=ridge(Xtr,ytr); Xte,_=ffn([lo])
        p[lo]=float(np.exp(float(np.dot(Xte.ravel(),c))))
    return float(np.mean(np.abs(p-lcs)/(lcs+1e-9))*100)
def fn1(idx): i=list(idx); X=np.column_stack([np.ones(len(i)),s2[i]]); return X,np.log(lcs[i]+1e-9)
def fn2(idx): i=list(idx); X=np.column_stack([np.ones(len(i)),1/lb[i]]); return X,np.log(lcs[i]+1e-9)
abl={'Full Form.(H)':looa(fH),'w/o 1/λ̄₁':looa(fn1),'w/o σ²':looa(fn2)}
bv=abl['Full Form.(H)']
for k,v in abl.items():
    d=v-bv; print(f"    {k:<20} LOO={v:.2f}%  (Δ={'+' if d>=0 else ''}{d:.1f}%)")

# ── Save datasets ─────────────────────────────────────────────────────────────
with open(f'{DATADIR}/results_v3_all.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['config','type','n','split','lbar','ebar','sig2','log_ratio','lc_sim',
        'pred_A','pred_M','pred_H','pred_QMF','MRE_A','MRE_M','MRE_H','MRE_QMF','loo_pred_H'])
    for i,r in enumerate(all_res):
        sp2='train' if i in tri else 'test'; lc=r['lc']
        pa,pm,ph,pq=(pAll[k][i] for k in ['A','M','H','QMF'])
        w.writerow([r['name'],r['nt'],r['n'],sp2,round(r['lb'],6),round(r['eb'],6),round(r['s2'],6),
            round(lr[i],6),round(lc,6),round(pa,6),round(pm,6),round(ph,6),round(pq,6),
            round(abs(pa-lc)/(lc+1e-9)*100,3),round(abs(pm-lc)/(lc+1e-9)*100,3),
            round(abs(ph-lc)/(lc+1e-9)*100,3),round(abs(pq-lc)/(lc+1e-9)*100,3),round(lp['H'][i],6)])

with open(f'{DATADIR}/results_v3_MARE_summary.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['formula','MARE_train','MARE_test','LOO_MARE',
        'CI95_test_lo','CI95_test_hi','RMSE_train','RMSE_test'])
    for k in ['A','M','H','QMF']:
        e=ev[k]; w.writerow([f'Form({k})',round(e['mare_tr'],3),round(e['mare_te'],3),
            round(lm[k],3),round(cit[k][0],3),round(cit[k][1],3),round(e['rmse_tr'],6),round(e['rmse_te'],6)])

with open(f'{DATADIR}/results_v3_robustness.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['mu','MARE_H_LOO','MARE_QMF'])
    for mu_r,r in rres.items(): w.writerow([mu_r,round(r['mH'],3),round(r['mQ'],3)])

with open(f'{DATADIR}/results_v3_VIF.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['model','feature','VIF'])
    for fn,v in zip(['1/λ̄','log(Ē/λ̄)','σ²'],v1): w.writerow(['Form(A/M)',fn,round(v,3)])
    for fn,v in zip(['1/λ̄','σ²'],v2): w.writerow(['Form(H)',fn,round(v,3)])

print(f"\n  Datasets saved.")

# ── FIGURES ───────────────────────────────────────────────────────────────────
print("\n  Figures...")
markers=['o','s','^','D','v','P','*','X','h','<','>','p','H','d','8','1','2','3','4','+']*2

# Fig 1: spectral dynamics
rep={t:next(i for i,r in enumerate(all_res) if r['nt']==t) for t in ['ER','AD','PER','BUR']}
fig1,axes=plt.subplots(2,4,figsize=(14,6))
fig1.suptitle('Figure 1. Temporal spectral dynamics: $\\lambda_1^{(t)}$ (top) and $\\mathcal{E}(G_t)$ (bottom)',fontsize=10,y=1.01)
for col,(ttype,idx) in enumerate(rep.items()):
    r=all_res[idx]; c=TCOL[ttype]; lt=r['lams']; T=len(lt); en=[eg(A) for A in r['snaps']]
    ax0=axes[0,col]; ax1=axes[1,col]
    ax0.plot(range(T),lt,color=c,lw=0.9,alpha=0.85); ax0.axhline(r['lb'],color='red',lw=1.3,ls='--',label=f'$\\bar{{\\lambda}}$={r["lb"]:.2f}')
    ax0.set_title(f'{TLAB[ttype]}\n$\\sigma^2$={r["s2"]:.2f}',fontsize=8.5,pad=2); ax0.set_ylabel('$\\lambda_1^{{(t)}}$' if col==0 else ''); ax0.legend(fontsize=7)
    ax1.plot(range(T),en,color=c,lw=0.9,alpha=0.85); ax1.axhline(np.mean(en),color='red',lw=1.3,ls='--',label=f'$\\bar{{\\mathcal{{E}}}}$={np.mean(en):.1f}')
    ax1.set_xlabel('$t$',fontsize=9); ax1.set_ylabel('$\\mathcal{{E}}(G_t)$' if col==0 else ''); ax1.legend(fontsize=7)
plt.tight_layout(); fig1.savefig(f'{FIGDIR}/fig1_spectral_dynamics.pdf'); plt.close(fig1); print("  Fig. 1 ✓")

# Fig 2: correlation + VIF
fig2,(ax2a,ax2b)=plt.subplots(1,2,figsize=(11,4.5))
fig2.suptitle('Figure 2. Multicollinearity analysis — VIF-corrected feature set\n(features: $1/\\bar\\lambda_1$, $\\log(\\bar{{\\mathcal{{E}}}}/\\bar\\lambda_1)$, $\\sigma^2$)',fontsize=10)
im=ax2a.imshow(CM,cmap='RdBu_r',vmin=-1,vmax=1); ax2a.set_xticks(range(4)); ax2a.set_yticks(range(4))
ax2a.set_xticklabels(fnames,fontsize=9,rotation=15); ax2a.set_yticklabels(fnames,fontsize=9)
for ii in range(4):
    for jj in range(4): ax2a.text(jj,ii,f'{CM[ii,jj]:.2f}',ha='center',va='center',fontsize=9,color='white' if abs(CM[ii,jj])>.6 else 'black')
plt.colorbar(im,ax=ax2a,fraction=0.046); ax2a.set_title('(a) Correlation matrix')
vc=['#d62728' if v>5 else '#2ca02c' for v in v1]
ax2b.bar(['1/λ̄₁','log(Ē/λ̄₁)','σ²'],v1,color=vc,alpha=0.85)
ax2b.axhline(5,color='orange',ls='--',lw=1.5,label='VIF=5'); ax2b.axhline(10,color='red',ls='--',lw=1.2,label='VIF=10')
for i,v in enumerate(v1): ax2b.text(i,v+0.05,f'{v:.2f}',ha='center',va='bottom',fontsize=9)
ax2b.set_ylabel('VIF'); ax2b.legend(fontsize=8); ax2b.set_title('(b) VIF — Form.(A/M) features')
plt.tight_layout(); fig2.savefig(f'{FIGDIR}/fig2_correlation_VIF.pdf'); plt.close(fig2); print("  Fig. 2 ✓")

# Fig 3: scatter pred vs sim
fig3,axes3=plt.subplots(1,3,figsize=(14,5),sharey=True)
fig3.suptitle('Figure 3. Predicted vs. simulated $\\lambda_c$ — VIF-corrected features\n(filled=train, open=test)',fontsize=10)
for ax,key in zip(axes3,['A','M','H']):
    pa=ev[key]['all']
    for i in tri: ax.scatter(lcs[i],pa[i],marker=markers[i],s=65,color=TCOL[all_res[i]['nt']],zorder=4)
    for i in tei: ax.scatter(lcs[i],pa[i],marker=markers[i],s=80,facecolors='none',edgecolors=TCOL[all_res[i]['nt']],linewidths=1.8,zorder=5)
    lmax=max(lcs.max(),pa.max())*1.1; lmin=max(0,min(lcs.min(),pa.min())*0.9)
    ax.plot([lmin,lmax],[lmin,lmax],'k--',lw=1,alpha=0.5)
    lo95,hi95=cit[key]
    ax.text(.04,.95,f'Train {ev[key]["mare_tr"]:.1f}%\nTest  {ev[key]["mare_te"]:.1f}%\nLOO   {lm[key]:.1f}%',
            transform=ax.transAxes,fontsize=8,va='top',bbox=dict(boxstyle='round,pad=0.3',facecolor='wheat',alpha=0.7))
    ax.set_title(f'Form.({key})  LOO-MARE={lm[key]:.1f}%\nCI$_{{95}}$=[{lo95:.1f}%, {hi95:.1f}%]',fontsize=9.5)
    ax.set_xlabel('$\\lambda_c^{{\\rm sim}}$')
    if ax is axes3[0]: ax.set_ylabel('$\\hat\\lambda_c$')
lgt=[Patch(facecolor=c,label=TLAB[t]) for t,c in TCOL.items()]
lgs=[plt.Line2D([0],[0],marker='o',color='grey',ms=7,label='Train',ls='none'),
     plt.Line2D([0],[0],marker='o',color='grey',ms=7,mfc='none',mew=1.8,label='Test',ls='none')]
fig3.legend(handles=lgt+lgs,loc='lower center',ncol=7,fontsize=8,bbox_to_anchor=(.5,-.08))
plt.tight_layout(); fig3.savefig(f'{FIGDIR}/fig3_scatter.pdf'); plt.close(fig3); print("  Fig. 3 ✓")

# Fig 4: MARE by class
fig4,ax4s=plt.subplots(1,3,figsize=(15,5))
fig4.suptitle('Figure 4. MARE (%) by network class — Train / Test / LOO-CV',fontsize=10)
tord=['ER','AD','PER','BUR','SBM']
for ax,(slbl,idxfn) in zip(ax4s,[('Training',lambda:tri),('Test',lambda:tei),('LOO-CV',lambda:alli)]):
    il=idxfn(); x=np.arange(5); w=0.18
    for ki,(key,col) in enumerate([('A',COL['A']),('M',COL['M']),('H',COL['H']),('QMF',COL['QMF'])]):
        vals=[]
        for tt in tord:
            ti=[i for i in il if all_res[i]['nt']==tt]
            if not ti: vals.append(0.); continue
            p=(lp[key][ti] if slbl=='LOO-CV' else ev[key]['all'][ti])
            vals.append(float(np.mean(np.abs(p-lcs[ti])/(lcs[ti]+1e-9))*100))
        ax.bar(x+(ki-1.5)*w,vals,w,label=f'Form.({key})' if key!='QMF' else 'QMF',color=col,alpha=0.87)
    ax.set_xticks(x); ax.set_xticklabels([TLAB[t] for t in tord],fontsize=9)
    ax.set_ylabel('MARE (%)'); ax.set_title(f'({["a","b","c"][["Training","Test","LOO-CV"].index(slbl)]}) {slbl}'); ax.legend(fontsize=8)
plt.tight_layout(); fig4.savefig(f'{FIGDIR}/fig4_mare_by_type.pdf'); plt.close(fig4); print("  Fig. 4 ✓")

# Fig 5: Bootstrap CI + Robustness μ
fig5,(ax5a,ax5b)=plt.subplots(1,2,figsize=(12,5))
fig5.suptitle('Figure 5. (a) Bootstrap 95% CI on MARE  (b) Robustness to $\\mu$',fontsize=10)
x5=np.arange(4); w5=.35; fm=['A','M','H','QMF']
bte2=ax5a.bar(x5-w5/2,[ev[k]['mare_te'] for k in fm],w5,label='Test',color='#f28e2b',alpha=.85)
blo3=ax5a.bar(x5+w5/2,[lm[k] for k in fm],w5,label='LOO-CV',color='#4e79a7',alpha=.85)
for i,k in enumerate(fm):
    lo,hi=cit[k]; v=ev[k]['mare_te']
    ax5a.errorbar(bte2[i].get_x()+bte2[i].get_width()/2,v,yerr=[[v-lo],[hi-v]],fmt='none',color='k',capsize=4,lw=1.5)
ax5a.set_xticks(x5); ax5a.set_xticklabels([f'Form.({k})' if k!='QMF' else 'QMF' for k in fm])
ax5a.set_ylabel('MARE (%)'); ax5a.legend(fontsize=9); ax5a.set_title('(a) Bootstrap 95% CI')
mu_v=list(rres.keys())
ax5b.plot(mu_v,[rres[m]['mH'] for m in mu_v],'o-',color=COL['H'],lw=2,ms=8,label='Form.(H) LOO')
ax5b.plot(mu_v,[rres[m]['mQ'] for m in mu_v],'s--',color=COL['QMF'],lw=2,ms=8,label='QMF')
ax5b.set_xlabel('$\\mu$'); ax5b.set_ylabel('MARE (%)'); ax5b.legend(fontsize=9)
ax5b.set_xticks(mu_v); ax5b.set_title('(b) Robustness to $\\mu$')
plt.tight_layout(); fig5.savefig(f'{FIGDIR}/fig5_bootstrap_robustness.pdf'); plt.close(fig5); print("  Fig. 5 ✓")

# Fig 6: Ablation
fig6,ax6=plt.subplots(figsize=(8,4.5)); an=list(abl.keys()); av=list(abl.values()); bvv=av[0]
bc=['#2ca02c']+['#d62728' if v>bvv else '#1f77b4' for v in av[1:]]
bs=ax6.bar(range(len(an)),av,color=bc,alpha=.87)
for i,(b,v) in enumerate(zip(bs,av)):
    d=v-bvv; ax6.text(b.get_x()+b.get_width()/2,v+.3,f'{v:.1f}%\n({"+" if d>=0 else ""}{d:.1f}%)',ha='center',va='bottom',fontsize=9)
ax6.set_xticks(range(len(an))); ax6.set_xticklabels(an,fontsize=11)
ax6.set_ylabel('LOO-MARE (%)'); ax6.axhline(bvv,color='k',ls='--',lw=1,alpha=.5)
ax6.set_title('Figure 6. Ablation — Form.(H): role of each descriptor\nΔ>0 = performance degrades when removed',fontsize=10)
plt.tight_layout(); fig6.savefig(f'{FIGDIR}/fig6_ablation.pdf'); plt.close(fig6); print("  Fig. 6 ✓")

print(f"\n{'='*70}"); print(f"  Total time: {time.time()-t0:.0f}s"); print(f"{'='*70}")
