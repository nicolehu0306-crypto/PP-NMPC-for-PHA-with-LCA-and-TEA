import os
import sys
import json
import argparse
import warnings
import numpy as np

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                  # nmpc.py and model.py sit next to this script
from nmpc import Ctrl, run
from model import NAMES, TH_NOM, LB, UB, CSF, CNF

LEVELS = (0.05, 0.10, 0.20)               # coefficients of variation of the main text
UMAX = (0.5, 1e-4)                        # feed bounds (L/h): substrate, nitrogen (Table 4)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cv', nargs='?', type=float,
                   help='coefficient of variation as a fraction, e.g. 0.1 for 10%% (default: '
                        + ', '.join('%g' % c for c in LEVELS) + ' in turn)')
    p.add_argument('N', nargs='?', type=int, default=150,
                   help='parameter vectors per level (default 150)')
    p.add_argument('seed', nargs='?', type=int, default=1, help='random seed (default 1)')
    a = p.parse_args()
    if a.cv is not None and not 0 < a.cv < 1:
        p.error('cv = %g: give it as a fraction, e.g. 0.1 for 10 %%' % a.cv)
    if a.N < 1:
        p.error('N must be at least 1')
    return a


def save(fn, out):
    """Write via a temporary file, so an interrupted run never leaves a
    truncated JSON file behind."""
    with open(fn + '.tmp', 'w') as fh:
        json.dump(out, fh)
    os.replace(fn + '.tmp', fn)


def run_level(cv, N, seed):
    rng = np.random.default_rng(seed)
    sig = np.sqrt(np.log(1 + cv**2))      # log-normal: mean TH_NOM, coefficient of variation cv
    cP = Ctrl(pp=True, nsub=2, umax=UMAX)
    cM = Ctrl(pp=False, nsub=2, umax=UMAX)
    fn = os.path.abspath('mc_cv%g.json' % cv)
    out = []
    nclip = np.zeros(len(TH_NOM), int)
    for i in range(N):
        raw = TH_NOM * np.exp(rng.normal(-sig**2 / 2, sig, len(TH_NOM)))
        th = np.clip(raw, LB, UB)
        nclip += th != raw
        rec = {'i': i, 'cv': cv, 'seed': seed, 'theta': th.tolist()}
        for name, c, pp in (('PP', cP, True), ('MPC', cM, False)):
            r = run(pp=pp, ctrl=c, th_plant=th)
            x, u = r['x'], r['u']
            rec[name] = dict(w=float(r['w']), viol=int(r['viol']), nfail=int(r['nfail']),
                             mP=float(x[-1, 0] * x[-1, 4]), mX=float(x[-1, 1] * x[-1, 4]),
                             # feeds are held for one 1 h sampling period: L/h * 1 h * g/L
                             fedS_g=float(u[:, 0].sum() * CSF), fedN_g=float(u[:, 1].sum() * CNF))
        out.append(rec)
        if i % 10 == 9:
            save(fn, out)
            print('cv %g: %d/%d' % (cv, i + 1, N), flush=True)
    save(fn, out)
    clipped = ', '.join('%s %.0f%%' % (NAMES[j], 100 * nclip[j] / N) for j in np.flatnonzero(nclip))
    print('DONE cv %g: %d samples, seed %d -> %s' % (cv, N, seed, fn))
    print('  samples clipped to the bounds of Table S13: %s' % (clipped or 'none'), flush=True)


if __name__ == '__main__':
    args = parse_args()
    for cv in ([args.cv] if args.cv is not None else LEVELS):
        run_level(cv, args.N, args.seed)
