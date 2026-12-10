"""Summary statistics of the Monte Carlo study: reads every mc_cv*.json in the
current folder (written by monte_carlo_kinetic_parameters.py)."""
import os, json, numpy as np, sys, glob
from scipy import stats
files = sorted(glob.glob('mc_cv*.json'))
if not files:
    sys.exit('No mc_cv*.json in %s - run monte_carlo_kinetic_parameters.py here first.' % os.getcwd())
for f in files:
    d=json.load(open(f)); n=len(d)
    pp=np.array([r['PP']['w'] for r in d]); mp=np.array([r['MPC']['w'] for r in d]); diff=pp-mp
    vpp=np.array([r['PP']['viol'] for r in d]); vmp=np.array([r['MPC']['viol'] for r in d])
    fpp=sum(r['PP']['nfail'] for r in d); fmp=sum(r['MPC']['nfail'] for r in d)
    mXd=np.array([r['PP']['mX']-r['MPC']['mX'] for r in d]); mPd=np.array([r['PP']['mP']/r['MPC']['mP']-1 for r in d])*100
    ci=stats.t.interval(0.95,n-1,loc=diff.mean(),scale=diff.std(ddof=1)/np.sqrt(n))
    w=stats.wilcoxon(diff)
    seeds=sorted({r['seed'] for r in d if 'seed' in r})
    print(os.path.basename(f),'n',n,'seed',', '.join(map(str,seeds)) if seeds else 'not recorded')
    print('  PP  mean %.2f sd %.2f p5 %.2f p50 %.2f p95 %.2f min %.2f'%(pp.mean(),pp.std(ddof=1),*np.percentile(pp,[5,50,95]),pp.min()))
    print('  MPC mean %.2f sd %.2f p5 %.2f p50 %.2f p95 %.2f min %.2f'%(mp.mean(),mp.std(ddof=1),*np.percentile(mp,[5,50,95]),mp.min()))
    print('  diff mean %.2f CI95 [%.2f, %.2f] median %.2f p5 %.2f p95 %.2f min %.2f max %.2f  PP>MPC %d/%d  PP< MPC-0.3: %d  wilcoxon p=%.2g'%(diff.mean(),*ci,np.median(diff),*np.percentile(diff,[5,95]),diff.min(),diff.max(),(diff>0).sum(),n,(diff<-0.3).sum(),w.pvalue))
    print('  >75%%: PP %d MPC %d ; viol mean PP %.1f MPC %.1f ; fails PP %d MPC %d ; dmX mean %.3f g ; dmP mean %.1f%%'%((pp>75).sum(),(mp>75).sum(),vpp.mean(),vmp.mean(),fpp,fmp,mXd.mean(),mPd.mean()))
