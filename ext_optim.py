"""Baum-Welch vs SQUAREM vs BFGS vs QNEM (Foulon et al. 2024) vs Bayesian optimisation for Gaussian HMMs.
Unconstrained coordinates: row logits of A (last column fixed at 0), regime means, log volatilities; pi0 fixed uniform."""
import numpy as np, json, time, sys
from scipy.optimize import minimize
from scipy.special import logsumexp
import hmm

class Problem:
    def __init__(self, r, K):
        self.r = r; self.K = K; self.d = K * (K - 1) + 2 * K; self.pi0 = np.full(K, 1.0 / K); self.nf = 0; self.ng = 0
        self.cmu = r.std() / np.sqrt(len(r))          # means in units of sd/sqrt(T) for a well-scaled Hessian
    def unpack(self, th):
        K = self.K; L = np.concatenate([th[:K * (K - 1)].reshape(K, K - 1), np.zeros((K, 1))], 1)
        A = np.exp(L - logsumexp(L, 1, keepdims=True)); mu = self.cmu * th[K * (K - 1):K * (K - 1) + K]; s = np.exp(th[K * (K - 1) + K:])
        return {'A': A, 'pi0': self.pi0, 'mu': mu, 's': s}
    def pack(self, P):
        K = self.K; A = np.maximum(P['A'], 1e-300); L = np.log(A) - np.log(A[:, -1:])
        return np.concatenate([L[:, :-1].ravel(), P['mu'] / self.cmu, np.log(P['s'])])
    def f(self, th):                        # negative log-likelihood (forward pass only)
        self.nf += 1; P = self.unpack(th); return -hmm.filter_only(hmm.log_emis('g1', P, {'r': self.r}), P['A'], P['pi0'])[0]
    def fg(self, th):                       # value and gradient by the Fisher identity (one forward-backward pass)
        self.ng += 1; P = self.unpack(th); K = self.K; r = self.r
        ll, _, g, xi = hmm.forward_backward(hmm.log_emis('g1', P, {'r': r}), P['A'], P['pi0'])
        n = xi.sum(1, keepdims=True); gA = (xi - P['A'] * n)[:, :-1].ravel()
        z = (r[:, None] - P['mu'][None]) / P['s'][None]
        gmu = self.cmu * (g * z / P['s'][None]).sum(0); gls = (g * (z ** 2 - 1)).sum(0)
        return -ll, -np.concatenate([gA, gmu, gls])
    def em(self, th):                       # one Baum-Welch update in unconstrained coordinates
        self.ng += 1; P = self.unpack(th); ll, _, g, xi = hmm.forward_backward(hmm.log_emis('g1', P, {'r': self.r}), P['A'], P['pi0'])
        Pn = hmm.m_step('g1', {'r': self.r}, g, xi, prior_A=1e-10); Pn['pi0'] = self.pi0; return self.pack(Pn), -ll

def run_bw(pb, th, tol=1e-9, maxit=5000):
    f_old = None; it = 0
    while it < maxit:
        th, f = pb.em(th); it += 1
        if f_old is not None and abs(f_old - f) < tol * abs(f): break
        f_old = f
    return th, pb.f(th), it

def run_squarem(pb, th, tol=1e-9, maxit=1000):
    f_old = pb.f(th); it = 0
    while it < maxit:
        t1, _ = pb.em(th); t2, _ = pb.em(t1); rr = t1 - th; v = t2 - t1 - rr; it += 1
        a = -np.sqrt((rr @ rr) / max(v @ v, 1e-300)); a = min(a, -1.0)
        tp = th - 2 * a * rr + a * a * v
        tn, _ = pb.em(tp); fn = pb.f(tn)
        if not np.isfinite(fn) or fn > f_old: tn = t2; fn = pb.f(tn)
        if abs(f_old - fn) < tol * abs(fn): th = tn; f_old = fn; break
        th, f_old = tn, fn
    return th, f_old, it

def run_bfgs(pb, th, tol=1e-9, maxit=2000):
    res = minimize(pb.fg, th, jac=True, method='BFGS', options={'maxiter': maxit, 'gtol': 1e-6})
    return res.x, res.fun, res.nit

def run_qnem(pb, th, tol=1e-9, maxit=2000, c=1e-4):
    """QNEM: Baum-Welch steps until the curvature condition s'y > 0 holds, then BFGS with Armijo backtracking;
    fall back to Baum-Welch whenever the curvature condition or the line search fails (Foulon et al. 2024)."""
    d = len(th); I = np.eye(d); H = I.copy(); f, g = pb.fg(th); mode = 'em'; it = 0; last_em = True
    while it < maxit:
        it += 1
        was_em = (mode == 'em')
        if mode == 'em':
            tn, _ = pb.em(th); fn, gn = pb.fg(tn)
            if not np.isfinite(fn): break
        else:
            p = -H @ g; slope = g @ p
            if slope >= 0: H = I.copy(); mode = 'em'; continue
            a = 1.0; ok = False
            while a > 1e-10:
                tn = th + a * p; fn, gn = pb.fg(tn)
                if np.isfinite(fn) and fn <= f + c * a * slope: ok = True; break
                a *= 0.5
            if not ok: H = I.copy(); mode = 'em'; continue
        s = tn - th; y = gn - g; sy = s @ y
        if sy > 1e-12:
            if mode == 'em': H = sy / (y @ y) * I
            rho = 1.0 / sy; H = (I - rho * np.outer(s, y)) @ H @ (I - rho * np.outer(y, s)) + rho * np.outer(s, s); mode = 'qn'
        else:
            H = I.copy(); mode = 'em'
        dec = f - fn; was = mode_before = ('em' if (s @ y <= 1e-12) else mode)
        th, f, g = tn, fn, gn
        if abs(dec) < tol * abs(f):
            if was_em: break                      # converged: an EM step no longer moves the likelihood
            H = I.copy(); mode = 'em'               # a tiny quasi-Newton step: check with an EM step before stopping
        last_em = (mode == 'em')
    return th, f, it

def run_em_bfgs(pb, th, n_em=10, maxit=2000):
    """Hybrid: a few Baum-Welch steps for the global phase, then BFGS (Wolfe line search) for the local phase."""
    for _ in range(n_em): th, _ = pb.em(th)
    res = minimize(pb.fg, th, jac=True, method='BFGS', options={'maxiter': maxit, 'gtol': 1e-6})
    return res.x, res.fun, res.nit + n_em

def run_bo(pb, th0, budget=200, seed=0, lo=None, hi=None):
    """Gaussian-process Bayesian optimisation (Matern-5/2, EI) on a box in the unconstrained coordinates."""
    rng = np.random.default_rng(seed); d = pb.d
    def to_x(u): return lo + (hi - lo) * u
    U = rng.random((10, d)); Y = np.array([pb.f(to_x(u)) for u in U]); best = [Y.min()]
    def matern(A, B, ell):
        D = np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), 0)) / ell; return (1 + np.sqrt(5) * D + 5 / 3 * D ** 2) * np.exp(-np.sqrt(5) * D)
    for n in range(10, budget):
        yz = (Y - Y.mean()) / (Y.std() + 1e-12); bestfit = None
        for ell in (0.1, 0.2, 0.4, 0.8, 1.6):
            Kmat = matern(U, U, ell) + 1e-6 * np.eye(len(U)); Lc = np.linalg.cholesky(Kmat); al = np.linalg.solve(Lc.T, np.linalg.solve(Lc, yz))
            ml = -0.5 * yz @ al - np.log(np.diag(Lc)).sum()
            if bestfit is None or ml > bestfit[0]: bestfit = (ml, ell, Lc, al)
        _, ell, Lc, al = bestfit
        C = np.vstack([rng.random((3000, d)), np.clip(U[np.argmin(Y)] + 0.05 * rng.standard_normal((1000, d)), 0, 1)])
        Ks = matern(C, U, ell); mu = Ks @ al; v = np.linalg.solve(Lc, Ks.T); sd = np.sqrt(np.maximum(1 - (v ** 2).sum(0), 1e-12))
        from scipy.special import ndtr
        zb = (yz.min() - mu) / sd; ei = sd * (zb * ndtr(zb) + np.exp(-0.5 * zb * zb) / np.sqrt(2 * np.pi))
        u = C[np.argmax(ei)]; U = np.vstack([U, u]); Y = np.append(Y, pb.f(to_x(u))); best.append(Y.min())
    return to_x(U[np.argmin(Y)]), Y.min(), budget, best

def random_start(K, rng, r):
    sd = r.std(); s = np.sort(np.exp(rng.uniform(np.log(sd / 4), np.log(sd * 3), K))); mu = rng.normal(0, sd / 20, K)
    A = np.array([rng.dirichlet(np.where(np.arange(K) == i, 20.0, 1.0)) for i in range(K)])
    return {'A': A, 'pi0': np.full(K, 1.0 / K), 'mu': mu, 's': s}

def compare(r, K, starts=20, seed=0, bo_budget=200, label=''):
    rng = np.random.default_rng(seed); pb0 = Problem(r, K); rows = {m: [] for m in ('Baum-Welch', 'SQUAREM', 'BFGS', 'QNEM', 'EM(10)+BFGS')}
    for s in range(starts):
        P0 = random_start(K, rng, r); th0 = pb0.pack(P0)
        for name, fn in (('Baum-Welch', run_bw), ('SQUAREM', run_squarem), ('BFGS', run_bfgs), ('QNEM', run_qnem), ('EM(10)+BFGS', run_em_bfgs)):
            pb = Problem(r, K); t0 = time.time()
            try: th, f, it = fn(pb, th0.copy())
            except Exception as e: th, f, it = th0, np.inf, -1
            rows[name].append({'nll': float(f), 'iters': it, 'fb': pb.ng, 'fwd': pb.nf, 'time': time.time() - t0})
    bestnll = min(min(x['nll'] for x in v) for v in rows.values())
    summ = {}
    for name, v in rows.items():
        gaps = np.array([x['nll'] - bestnll for x in v])
        summ[name] = {'median_iters': float(np.median([x['iters'] for x in v])), 'median_fb': float(np.median([x['fb'] for x in v])), 'median_time': float(np.median([x['time'] for x in v])),
                      'success': float(np.mean(gaps < 0.5)), 'median_gap': float(np.median(gaps)), 'failed': float(np.mean(~np.isfinite(gaps)))}
    # Bayesian optimisation on a box around plausible values (same start seed); budget counted in likelihood evaluations
    sd = r.std(); lo = np.concatenate([np.full(K * (K - 1), -8.0), np.full(K, -sd / 5 / pb0.cmu), np.full(K, np.log(sd / 4))])
    hi = np.concatenate([np.full(K * (K - 1), 8.0), np.full(K, sd / 5 / pb0.cmu), np.full(K, np.log(sd * 3))])
    pb = Problem(r, K); t0 = time.time(); thb, fb_, nb, curve = run_bo(pb, None, budget=bo_budget, seed=seed, lo=lo, hi=hi)
    summ['Bayesian optimisation'] = {'evaluations': nb, 'time': time.time() - t0, 'gap': float(fb_ - bestnll), 'curve_gap': [float(c - bestnll) for c in curve[::10]]}
    # EM gap after the same number of passes as BO evaluations, from the first random start
    pb = Problem(r, K); th = pb.pack(random_start(K, np.random.default_rng(seed), r)); em_curve = []
    for i in range(bo_budget):
        th, f = pb.em(th); em_curve.append(f - bestnll)
    summ['em_curve_gap'] = [float(c) for c in em_curve[::10]]
    print(label, 'best nll %.2f' % bestnll)
    for k, v in summ.items():
        if k.endswith('curve_gap'): continue
        print('  %-22s' % k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != 'curve_gap'}, flush=True)
    return {'summary': summ, 'best_nll': bestnll, 'dim': pb0.d}

if __name__ == '__main__':
    import exp_trade as X
    out = {}
    rng = np.random.default_rng(4); from exp_sim import P3
    sim = hmm.simulate('g1', P3, 5000, rng)
    out['sim_K3'] = compare(sim['r'], 3, starts=int(sys.argv[1]) if len(sys.argv) > 1 else 20, seed=1, label='simulated K=3')
    Ph = {'A': np.array([[0.99, 0.01], [0.01, 0.99]]), 'pi0': np.array([0.5, 0.5]), 'mu': np.array([0.0, 0.0]), 's': np.array([0.10, 0.13]) / np.sqrt(252)}
    simh = hmm.simulate('g1', Ph, 5000, np.random.default_rng(9))
    out['sim_hard_K2'] = compare(simh['r'], 2, starts=int(sys.argv[1]) if len(sys.argv) > 1 else 20, seed=5, label='simulated K=2, overlapping regimes')
    dates, r, vix, y, ylag = X.load()
    out['real_K3'] = compare(r, 3, starts=int(sys.argv[1]) if len(sys.argv) > 1 else 20, seed=2, label='S&P 500 K=3')
    out['real_K4'] = compare(r, 4, starts=int(sys.argv[1]) if len(sys.argv) > 1 else 20, seed=3, label='S&P 500 K=4')
    json.dump(out, open('res_ext_optim.json', 'w'))
