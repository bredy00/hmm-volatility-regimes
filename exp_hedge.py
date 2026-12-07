"""Hedging an option in a hidden-regime market: exact belief-based benchmark vs QLBS / hedged Monte Carlo regressions.

Market: K regimes, daily returns r = -0.5 s_k^2 dt + s_k sqrt(dt) eps (S is a P-martingale), Markov chain A.
Price with belief pi: C_t = pi_t^T c(n, S_t), c_k from the exact discrete-time CF (A Psi(u))^n 1 and COS.
Variance-optimal hedge (S martingale): delta_t = E_t[dC dS] / E_t[dS^2], by Gauss-Hermite over r_{t+1}.
"""
import numpy as np, json, sys, time
import rs_pricing as rp, sig
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import ndtr

def make_market(sig_ann=(0.10, 0.35), p_stay=(0.98, 0.94)):
    s = np.array(sig_ann); p1, p2 = p_stay; A = np.array([[p1, 1 - p1], [1 - p2, p2]])
    return {'s': s, 'A': A, 'dt': 1 / 252}

def stationary(A):
    w, v = np.linalg.eig(A.T); p = np.real(v[:, np.argmin(np.abs(w - 1))]); return p / p.sum()

def simulate(M, N, steps, burn, rng):
    A, s, dt = M['A'], M['s'], M['dt']; K = len(s); T = burn + steps
    z = np.empty((N, T), np.int64); u = rng.random((N, T)); p0 = stationary(A)
    z[:, 0] = (u[:, 0] > p0[0]).astype(int) if K == 2 else np.array([rng.choice(K, p=p0) for _ in range(N)])
    cum = np.cumsum(A, 1)
    for t in range(1, T): z[:, t] = (u[:, t][:, None] > cum[z[:, t - 1]]).sum(1)
    eps = rng.standard_normal((N, T)); sd = s[z] * np.sqrt(dt); r = -0.5 * sd ** 2 + sd * eps
    x = np.concatenate([np.zeros((N, 1)), np.cumsum(r, 1)], 1)       # log price, x[:, j] after j returns
    x = x - x[:, [burn]]                                              # S_0 = 1 at the option start (index burn)
    return {'z': z, 'r': r, 'x': x}

def filter_paths(M, r):
    """Forward filter for all paths; returns beliefs after each return (N, T, K) with prior = stationary law."""
    A, s, dt = M['A'], M['s'], M['dt']; N, T = r.shape; K = len(s); pi = np.tile(stationary(A), (N, 1)); out = np.empty((N, T, K))
    for t in range(T):
        pred = pi @ A; sd = s * np.sqrt(dt)
        lik = np.exp(-0.5 * ((r[:, t:t + 1] + 0.5 * sd ** 2) / sd) ** 2) / sd
        pi = pred * lik; pi /= pi.sum(1, keepdims=True); out[:, t] = pi
    return out

def price_tables(M, steps, grid):
    """c[n, k, g]: call (K=1) price with n days left, current regime k, log-spot grid g."""
    A, s, dt = M['A'], M['s'], M['dt']; K = len(s); S = np.exp(grid); tab = np.empty((steps + 1, K, len(grid)))
    tab[0] = np.maximum(S - 1, 0)[None, :]
    Ncos = 256
    for n in range(1, steps + 1):
        c2 = s.max() ** 2 * n * dt; a, b = -0.5 * c2 - 12 * np.sqrt(c2), 12 * np.sqrt(c2)
        u = np.arange(Ncos) * np.pi / (b - a); psi = np.exp(-0.5 * (s[None, :] ** 2) * dt * (1j * u[:, None] + u[:, None] ** 2))
        v = np.ones((Ncos, K), complex)
        for _ in range(n): v = np.einsum('ij,uj->ui', A, psi * v)      # v <- A Psi v
        Kp = 1 / S
        for k in range(K):
            put = rp.cos_put_prices(v[:, k], a, b, Kp); tab[n, k] = S * put + S - 1
    return tab

def interp_tab(tab_n, g, gq):
    """Interpolate regime price vectors at log-spots gq (any shape); returns (..., K)."""
    return np.stack([np.interp(gq, g, tab_n[k]) for k in range(tab_n.shape[0])], -1)

def exact_hedge(M, tab, grid, x, beliefs, burn, steps, ngh=24):
    A, s, dt = M['A'], M['s'], M['dt']; K = len(s); N = x.shape[0]; gx, gw = hermegauss(ngh); gw = gw / gw.sum()
    C = np.empty((N, steps + 1)); D = np.empty((N, steps)); sd = s * np.sqrt(dt)
    for t in range(steps + 1):
        n = steps - t; xt = x[:, burn + t]; pi = beliefs[:, burn + t - 1]
        C[:, t] = np.sum(pi * interp_tab(tab[n], grid, xt), 1)
        if t == steps: break
        pred = pi @ A; St = np.exp(xt); num = np.zeros(N); den = np.zeros(N)
        for k in range(K):
            rr = -0.5 * sd[k] ** 2 + sd[k] * gx[None, :]                 # (1, G) returns under regime k
            lik = np.exp(-0.5 * ((rr[..., None] + 0.5 * sd ** 2) / sd) ** 2) / sd    # (1, G, K)
            pn = pred[:, None, :] * lik; pn /= pn.sum(2, keepdims=True)              # next beliefs (N, G, K)
            xn = xt[:, None] + rr; Cn = np.sum(pn * interp_tab(tab[n - 1], grid, xn), 2)
            dS = np.exp(xn) - St[:, None]; dC = Cn - C[:, t][:, None]
            num += pred[:, k] * (gw[None, :] * dC * dS).sum(1); den += pred[:, k] * (gw[None, :] * dS * dS).sum(1)
        D[:, t] = num / den
    return C, D

def bs_delta(xt, n, dt, vol):
    tau = max(n * dt, 1e-12); sd = vol * np.sqrt(tau); return ndtr((xt + 0.5 * sd * sd) / sd)

def features(kind, M, data, beliefs, burn, t, steps, L=20, sig_level=3, vbar=None):
    x = data['x']; xt = x[:, burn + t]; n = steps - t
    d = bs_delta(xt, n, M['dt'], vbar); base = np.stack([np.ones_like(xt), xt, xt ** 2, d, d * xt], 1)
    if kind == 'markov': return base
    if kind == 'belief': ex = beliefs[:, burn + t - 1, 1:]
    elif kind == 'oracle': ex = (data['z'][:, burn + t - 1] == 1).astype(float)[:, None]
    elif kind.startswith('sigfull'):
        Lw = int(kind[7:]) if len(kind) > 7 else L
        W = x[:, burn + t - Lw:burn + t + 1] / (vbar * np.sqrt(M['dt']) * np.sqrt(Lw))
        ex = sig.leadlag_signature(W, level=sig_level)
    elif kind.startswith('sig'):
        # compact signature features: RV = <12-21>, time-weighted RV = <0(12-21)>, shuffle powers RV^2, RV^3 (= <(12-21)^{sh m}>), window return <1>
        Lw = int(kind[3:]) if len(kind) > 3 else L
        W = x[:, burn + t - Lw:burn + t + 1] / (vbar * np.sqrt(M['dt']) * np.sqrt(Lw))
        S3 = sig.leadlag_signature(W, level=3); w = sig.word
        rv = S3[:, w(1, 2)] - S3[:, w(2, 1)]; twrv = S3[:, w(0, 1, 2)] - S3[:, w(0, 2, 1)]
        ex = np.stack([rv, twrv, rv ** 2, rv ** 3, S3[:, w(1)]], 1)
    elif kind == 'beliefsig':
        W = x[:, burn + t - L:burn + t + 1] / (vbar * np.sqrt(M['dt']) * np.sqrt(L))
        ex = np.concatenate([beliefs[:, burn + t - 1, 1:], sig.leadlag_signature(W, level=sig_level)], 1)
    else: raise ValueError(kind)
    return base, ex

def build(kind, M, data, beliefs, burn, t, steps, stats=None, vbar=None, L=20):
    f = features(kind, M, data, beliefs, burn, t, steps, L=L, vbar=vbar)
    if kind == 'markov': return f, None
    base, ex = f
    if stats is None: stats = (ex.mean(0), ex.std(0) + 1e-12)
    exz = np.clip((ex - stats[0]) / stats[1], -5, 5)
    return np.concatenate([base] + [base * exz[:, j:j + 1] for j in range(exz.shape[1])], 1), stats

def hmc_fit(kind, M, tr, btr, burn, steps, vbar, ridge=1e-6, L=20):
    """Backward regressions (QLBS with lambda = 0 / hedged Monte Carlo) on training paths."""
    x = tr['x']; S = np.exp(x[:, burn:]); Pi = np.maximum(S[:, -1] - 1, 0); coefs = [None] * steps; stats = [None] * steps
    for t in range(steps - 1, -1, -1):
        F, st = build(kind, M, tr, btr, burn, t, steps, vbar=vbar, L=L); stats[t] = st
        dS = S[:, t + 1] - S[:, t]; X = np.concatenate([F, F * dS[:, None]], 1); p = F.shape[1]
        G = X.T @ X; G[np.diag_indices_from(G)] += ridge * np.trace(G) / len(G)
        beta = np.linalg.solve(G, X.T @ Pi); coefs[t] = beta
        a = F @ beta[p:]; Pi = Pi - a * dS
    return coefs, stats

def hmc_apply(kind, M, te, bte, burn, steps, coefs, stats, vbar, L=20):
    x = te['x']; S = np.exp(x[:, burn:]); N = len(S); D = np.empty((N, steps)); price0 = None
    for t in range(steps):
        F, _ = build(kind, M, te, bte, burn, t, steps, stats=stats[t], vbar=vbar, L=L); p = F.shape[1]
        D[:, t] = F @ coefs[t][p:]
        if t == 0: price0 = F @ coefs[t][:p]
    return D, price0

def run(sig_ann=(0.10, 0.35), p_stay=(0.98, 0.94), steps=42, burn=60, ntr=20000, nte=10000, seed=2026, kinds=('markov', 'belief', 'sig10', 'sig20', 'sig40', 'sigfull20', 'oracle'), verbose=True):
    t0 = time.time(); rng = np.random.default_rng(seed); M = make_market(sig_ann, p_stay)
    vbar = float(np.sqrt(stationary(M['A']) @ M['s'] ** 2))
    tr = simulate(M, ntr, steps, burn, rng); te = simulate(M, nte, steps, burn, rng)
    btr = filter_paths(M, tr['r']); bte = filter_paths(M, te['r'])
    grid = np.linspace(-1.2, 1.2, 961); tab = price_tables(M, steps, grid)
    C, Dex = exact_hedge(M, tab, grid, te['x'], bte, burn, steps)
    S = np.exp(te['x'][:, burn:]); dS = np.diff(S, axis=1); H = np.maximum(S[:, -1] - 1, 0); C0 = C[:, 0]
    err = lambda D, p0: p0 + np.sum(D * dS, 1) - H
    res = {'params': {'sig': list(sig_ann), 'p_stay': list(p_stay), 'steps': steps, 'ntr': ntr, 'nte': nte, 'vbar': vbar}}
    e_ex = err(Dex, C0); res['exact'] = {'rmse': float(np.sqrt(np.mean(e_ex ** 2))), 'mean': float(e_ex.mean())}
    Dbs = np.stack([bs_delta(te['x'][:, burn + t], steps - t, M['dt'], vbar) for t in range(steps)], 1)
    e_bs = err(Dbs, C0); res['bs'] = {'rmse': float(np.sqrt(np.mean(e_bs ** 2)))}
    for kind in kinds:
        coefs, stats = hmc_fit(kind, M, tr, btr, burn, steps, vbar)
        D, p0 = hmc_apply(kind, M, te, bte, burn, steps, coefs, stats, vbar)
        e1 = err(D, C0); e2 = err(D, p0)
        res[kind] = {'rmse': float(np.sqrt(np.mean(e1 ** 2))), 'rmse_own_price': float(np.sqrt(np.mean(e2 ** 2))), 'price_rmse': float(np.sqrt(np.mean((p0 - C0) ** 2))),
                     'delta_rmse': float(np.sqrt(np.mean((D - Dex) ** 2)))}
        if verbose: print(f"  {kind:10s} hedge RMSE {res[kind]['rmse']*1e4:7.2f} bp | price RMSE {res[kind]['price_rmse']*1e4:6.2f} bp | delta RMSE vs exact {res[kind]['delta_rmse']:.4f}", flush=True)
    res['time'] = time.time() - t0
    if verbose: print(f"  exact {res['exact']['rmse']*1e4:.2f} bp, BS {res['bs']['rmse']*1e4:.2f} bp, C0 mean {C0.mean():.5f} sd {C0.std():.5f}, {res['time']:.0f}s")
    return res

if __name__ == '__main__':
    out = run(ntr=int(sys.argv[1]) if len(sys.argv) > 1 else 20000, nte=int(sys.argv[2]) if len(sys.argv) > 2 else 10000)
    json.dump(out, open('res_hedge_base.json', 'w'), indent=1)
