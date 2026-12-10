import os
import sys
import json
import warnings
import numpy as np

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                  # nmpc.py and model.py sit next to this script
from nmpc import Ctrl, run, X0
from model import rates, rhs, TH_NOM, CSF, CNF

th = TH_NOM
UMAX = (0.5, 1e-4)                        # feed bounds (L/h): substrate, nitrogen (Table 4)
NSUB = 20                                 # plant RK4 steps per 1 h interval, as in nmpc.run
YXS, YPS, YXN, YXP, ms = th[15:20]
KN, KIN, KPIN = th[5], th[6], th[10]
KS, KIS, KPS, KPIS = th[3], th[4], th[8], th[9]

# amounts integrated over the run (g)
FLUXES = ['S_growth', 'S_pha', 'S_maint', 'PHA_syn', 'PHA_deg', 'Xg_s', 'Xg_p', 'N_used']


def fluxes(x):
    """Rates (g/h) of the quantities in FLUXES at state x = [CP, CX, CS, CN, V]."""
    mxs, mxp, mps = rates(x, th)
    XV = x[1] * x[4]                      # residual biomass (g)
    return np.array([mxs / YXS * XV,      # substrate to growth
                     mps / YPS * XV,      # substrate to PHA
                     ms * XV,             # substrate to maintenance
                     mps * XV,            # PHA synthesised
                     mxp / YXP * XV,      # PHA consumed for growth
                     mxs * XV,            # residual biomass formed on substrate
                     mxp * XV,            # residual biomass formed on PHA
                     (mxs + mxp) / YXN * XV])  # nitrogen taken up


def resimulate(x0, u):
    """Plant of nmpc.run (RK4, NSUB steps per hour, states clipped at zero)
    driven by the recorded inputs u. Returns the states at every step and
    the amounts in FLUXES accumulated up to every step."""
    h = 1.0 / NSUB
    x = np.array(x0, float)
    acc = np.zeros(len(FLUXES))
    xs, accs = [x.copy()], [acc.copy()]
    for uk in u:
        for _ in range(NSUB):
            k1 = np.array(rhs(x, uk, th)); x2 = x + h / 2 * k1
            k2 = np.array(rhs(x2, uk, th)); x3 = x + h / 2 * k2
            k3 = np.array(rhs(x3, uk, th)); x4 = x + h * k3
            k4 = np.array(rhs(x4, uk, th))
            acc = acc + h / 6 * (fluxes(x) + 2 * fluxes(x2) + 2 * fluxes(x3) + fluxes(x4))
            x = np.maximum(x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 0)
            xs.append(x.copy()); accs.append(acc.copy())
    return np.array(xs), np.array(accs)


def tavg(y, t, a, b):
    """Time average of y(t) over [a, b] (trapezoidal rule on the RK4 grid)."""
    m = (t >= a - 1e-9) & (t <= b + 1e-9)
    yy, tt = y[m], t[m]
    return float(np.sum((yy[1:] + yy[:-1]) * np.diff(tt)) / 2 / (tt[-1] - tt[0]))


out = {}
for name, pp in (('PP', True), ('MPC', False)):
    c = Ctrl(pp=pp, nsub=2, umax=UMAX)
    r = run(pp=pp, ctrl=c, th_plant=th)
    x, u = r['x'], r['u']                 # hourly states 0..48 h, inputs of the 48 intervals
    xf, acc = resimulate(X0, u)
    if not np.allclose(xf[::NSUB], x, rtol=1e-10, atol=1e-12):
        raise RuntimeError('re-simulation does not reproduce the closed-loop run')
    tf = np.arange(len(xf)) / NSUB
    CP, CX, CS, CN, V = xf.T
    hSg = CS / (KS + CS + CS**2 / KIS)    # substrate factor of growth
    hSp = CS / (KPS + CS + CS**2 / KPIS)  # substrate factor of PHA synthesis
    inhP = KPIN / (CN + KPIN)             # nitrogen inhibition factor of PHA synthesis
    mxs, mxp, mps = rates(xf.T, th)
    tot = dict(zip(FLUXES, acc[-1]))
    fedS = float(u[:, 0].sum() * CSF)     # feeds held for one 1 h interval: L/h * 1 h * g/L
    fedN = float(u[:, 1].sum() * CNF)
    S0, N0, P0, Xr0 = x[0, 2] * x[0, 4], x[0, 3] * x[0, 4], x[0, 0] * x[0, 4], x[0, 1] * x[0, 4]
    out[name] = dict(
        w=float(r['w']), viol=int(r['viol']), final=x[-1].tolist(),
        mP=float(x[-1, 0] * x[-1, 4]), mX=float(x[-1, 1] * x[-1, 4]),
        **{k: float(v) for k, v in tot.items()},
        fedS=fedS, fedN=fedN, S0mass=float(S0), N0mass=float(N0),
        CS_8_28=tavg(CS, tf, 8, 28), CS_30_48=tavg(CS, tf, 30, 48),
        hSp_0_24=tavg(hSp, tf, 0, 24), hSp_24_48=tavg(hSp, tf, 24, 48),
        hSg_0_24=tavg(hSg, tf, 0, 24),
        mean_mps=tavg(mps, tf, 0, 48), mean_mxs=tavg(mxs, tf, 0, 48),
        inhP_mean=tavg(inhP, tf, 0, 48),
        CN_traj=x[:, 3].round(3).tolist(), CS_traj=x[:, 2].round(2).tolist(),
        CX_traj=x[:, 1].round(3).tolist(), CP_traj=x[:, 0].round(3).tolist(),
        V_traj=x[:, 4].round(3).tolist(),
        uS=u[:, 0].round(4).tolist(), uN=(u[:, 1] * 1e6).round(2).tolist())
    # balances: change in each amount = what the integrated rates say (closure check)
    o = out[name]
    out[name]['balance'] = dict(
        PHA=(o['mP'] - P0, o['PHA_syn'] - o['PHA_deg']),
        residual_biomass=(o['mX'] - Xr0, o['Xg_s'] + o['Xg_p']),
        nitrogen=(N0 + fedN - x[-1, 3] * x[-1, 4], o['N_used']),
        substrate=(S0 + fedS - x[-1, 2] * x[-1, 4], o['S_growth'] + o['S_pha'] + o['S_maint']))
    np.save('traj_%s.npy' % name, np.hstack([x[:-1], u]))

with open('mech.json', 'w') as fh:
    json.dump(out, fh)

for k in ('w', 'viol', 'final', 'mP', 'mX', 'S_growth', 'S_pha', 'S_maint', 'PHA_syn', 'PHA_deg',
          'Xg_s', 'Xg_p', 'N_used', 'fedS', 'fedN', 'S0mass', 'N0mass', 'CS_8_28', 'CS_30_48',
          'hSp_0_24', 'hSp_24_48', 'hSg_0_24', 'mean_mps', 'mean_mxs', 'inhP_mean'):
    print(k, *[np.round(out[n][k], 4) for n in ('PP', 'MPC')])
print('Balances (g): change in the amount vs integrated rates')
for n in ('PP', 'MPC'):
    print(' ', n, '; '.join('%s %.4f vs %.4f' % (b, *v) for b, v in out[n]['balance'].items()))
print('Haldane optima: growth S*=%.2f, PHA synthesis S*=%.2f' % (np.sqrt(KS * KIS), np.sqrt(KPS * KPIS)))
for n in ('PP', 'MPC'):
    for k in ('CN', 'CS', 'CX', 'CP'):
        print(n, k, out[n][k + '_traj'][::4])
    print(n, 'uS', out[n]['uS'][::4])
print('Results saved to', os.path.abspath('mech.json'))
