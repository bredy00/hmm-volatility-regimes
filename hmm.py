"""Hidden Markov models for regime switching: forward-backward (scaled), Viterbi, Baum-Welch EM, online EM.

Emission families
  'g1' : r_t | Z_t=k ~ N(mu_k, s_k^2)                                    (returns only)
  'var': x_t=(r_t, y_t) | Z_t=k, y_{t-1} ~ N2(B_k^T [1, y_{t-1}], Sigma_k) (returns and log-VIX, MS-VAR(1))
Parameters are dicts: {'A': KxK, 'pi0': K, 'mu','s'} or {'A','pi0','B': Kx2x2, 'Sig': Kx2x2}.
"""
import numpy as np
from numba import njit

LOG2PI = np.log(2 * np.pi)

# ----------------------------------------------------------------------------- emissions
def log_emis(model, P, data):
    """T x K matrix of log emission densities. data: dict with 'r' (T,) and for 'var' 'y' (T,) and 'ylag' (T,)."""
    if model == 'g1':
        r = data['r'][:, None]; mu = P['mu'][None, :]; s = P['s'][None, :]
        return -0.5 * LOG2PI - np.log(s) - 0.5 * ((r - mu) / s) ** 2
    if model == 'var':
        T = len(data['r']); K = P['B'].shape[0]; out = np.empty((T, K))
        X = np.stack([np.ones(T), data['ylag']], 1); Y = np.stack([data['r'], data['y']], 1)
        for k in range(K):
            E = Y - X @ P['B'][k]; S = P['Sig'][k]; det = S[0, 0] * S[1, 1] - S[0, 1] ** 2
            iS = np.array([[S[1, 1], -S[0, 1]], [-S[0, 1], S[0, 0]]]) / det
            q = E[:, 0] ** 2 * iS[0, 0] + 2 * E[:, 0] * E[:, 1] * iS[0, 1] + E[:, 1] ** 2 * iS[1, 1]
            out[:, k] = -LOG2PI - 0.5 * np.log(det) - 0.5 * q
        return out
    raise ValueError(model)

# ----------------------------------------------------------------------------- forward-backward
@njit(cache=True)
def forward_backward(logB, A, pi0):
    """Scaled forward-backward. Returns loglik, filtered probs (T,K), smoothed probs (T,K), expected transition counts (K,K)."""
    T, K = logB.shape
    alpha = np.empty((T, K)); beta = np.empty((T, K)); c = np.empty(T); B = np.empty((T, K)); m = np.empty(T)
    for t in range(T):
        mx = logB[t, 0]
        for k in range(1, K):
            if logB[t, k] > mx: mx = logB[t, k]
        m[t] = mx
        for k in range(K): B[t, k] = np.exp(logB[t, k] - mx)
    s = 0.0
    for k in range(K):
        alpha[0, k] = pi0[k] * B[0, k]; s += alpha[0, k]
    c[0] = s
    for k in range(K): alpha[0, k] /= s
    for t in range(1, T):
        s = 0.0
        for j in range(K):
            acc = 0.0
            for i in range(K): acc += alpha[t - 1, i] * A[i, j]
            alpha[t, j] = acc * B[t, j]; s += alpha[t, j]
        c[t] = s
        for j in range(K): alpha[t, j] /= s
    ll = 0.0
    for t in range(T): ll += np.log(c[t]) + m[t]
    for k in range(K): beta[T - 1, k] = 1.0
    for t in range(T - 2, -1, -1):
        for i in range(K):
            acc = 0.0
            for j in range(K): acc += A[i, j] * B[t + 1, j] * beta[t + 1, j]
            beta[t, i] = acc / c[t + 1]
    gamma = alpha * beta
    for t in range(T):
        s = 0.0
        for k in range(K): s += gamma[t, k]
        for k in range(K): gamma[t, k] /= s
    xi = np.zeros((K, K))
    for t in range(T - 1):
        for i in range(K):
            for j in range(K):
                xi[i, j] += alpha[t, i] * A[i, j] * B[t + 1, j] * beta[t + 1, j] / c[t + 1]
    return ll, alpha, gamma, xi

@njit(cache=True)
def filter_only(logB, A, pi0):
    """Forward filter: P(Z_t | x_{1:t}) and the one-step predictive P(Z_t | x_{1:t-1})."""
    T, K = logB.shape
    filt = np.empty((T, K)); pred = np.empty((T, K)); ll = 0.0
    p = pi0.copy()
    for t in range(T):
        mx = logB[t, 0]
        for k in range(1, K):
            if logB[t, k] > mx: mx = logB[t, k]
        s = 0.0
        for k in range(K):
            pred[t, k] = p[k]; filt[t, k] = p[k] * np.exp(logB[t, k] - mx); s += filt[t, k]
        ll += np.log(s) + mx
        for k in range(K): filt[t, k] /= s
        for j in range(K):
            acc = 0.0
            for i in range(K): acc += filt[t, i] * A[i, j]
            p[j] = acc
    return ll, filt, pred

@njit(cache=True)
def viterbi(logB, logA, logpi0):
    T, K = logB.shape
    d = np.empty((T, K)); bp = np.zeros((T, K), dtype=np.int64)
    for k in range(K): d[0, k] = logpi0[k] + logB[0, k]
    for t in range(1, T):
        for j in range(K):
            best = -1e300; arg = 0
            for i in range(K):
                v = d[t - 1, i] + logA[i, j]
                if v > best: best = v; arg = i
            d[t, j] = best + logB[t, j]; bp[t, j] = arg
    path = np.empty(T, dtype=np.int64); best = -1e300
    for k in range(K):
        if d[T - 1, k] > best: best = d[T - 1, k]; path[T - 1] = k
    for t in range(T - 2, -1, -1): path[t] = bp[t + 1, path[t + 1]]
    return path, best

# ----------------------------------------------------------------------------- M-step
def m_step(model, data, gamma, xi, prior_A=1e-3, floor=1e-6):
    K = gamma.shape[1]; P = {}
    A = xi + prior_A; P['A'] = A / A.sum(1, keepdims=True); P['pi0'] = np.maximum(gamma[0], 1e-8); P['pi0'] /= P['pi0'].sum()
    w = gamma; n = w.sum(0) + 1e-12
    if model == 'g1':
        r = data['r']; mu = (w * r[:, None]).sum(0) / n
        P['mu'] = mu; P['s'] = np.sqrt(np.maximum((w * (r[:, None] - mu) ** 2).sum(0) / n, floor))
        return P
    T = len(data['r']); X = np.stack([np.ones(T), data['ylag']], 1); Y = np.stack([data['r'], data['y']], 1)
    B = np.empty((K, 2, 2)); Sig = np.empty((K, 2, 2))
    for k in range(K):
        Xw = X * w[:, k:k + 1]; XX = Xw.T @ X + 1e-10 * np.eye(2); XY = Xw.T @ Y
        B[k] = np.linalg.solve(XX, XY); E = Y - X @ B[k]
        S = (E * w[:, k:k + 1]).T @ E / n[k]; S[0, 0] = max(S[0, 0], floor); S[1, 1] = max(S[1, 1], floor)
        Sig[k] = S
    P['B'] = B; P['Sig'] = Sig
    return P

def stats_of(model, P):
    """Regime summary used for ordering and reporting: annualised return vol and long-run log-VIX level."""
    if model == 'g1': return {'vol': P['s'] * np.sqrt(252), 'mu': P['mu'] * 252}
    B, S = P['B'], P['Sig']; lr = B[:, 0, 1] / np.maximum(1 - B[:, 1, 1], 1e-6)
    return {'vol': np.sqrt(S[:, 0, 0] * 252), 'mu': (B[:, 0, 0] + B[:, 1, 0] * lr) * 252, 'ybar': lr, 'phi': B[:, 1, 1],
            'corr': S[:, 0, 1] / np.sqrt(S[:, 0, 0] * S[:, 1, 1])}

def reorder(model, P, key='vol'):
    o = np.argsort(stats_of(model, P)[key]); Q = {'A': P['A'][np.ix_(o, o)], 'pi0': P['pi0'][o]}
    for k in ('mu', 's', 'B', 'Sig'):
        if k in P: Q[k] = P[k][o]
    return Q, o

def n_params(model, K):
    return K * (K - 1) + (K - 1) + (2 * K if model == 'g1' else 7 * K)

def baum_welch(model, data, P0, iters=200, tol=1e-7, verbose=False):
    P = P0; hist = []
    for it in range(iters):
        ll, filt, gam, xi = forward_backward(log_emis(model, P, data), P['A'], P['pi0'])
        hist.append(ll)
        if it > 0 and abs(hist[-1] - hist[-2]) < tol * abs(hist[-2]): break
        P = m_step(model, data, gam, xi)
    P, _ = reorder(model, P)
    ll, filt, gam, xi = forward_backward(log_emis(model, P, data), P['A'], P['pi0'])
    return P, {'ll': ll, 'hist': hist, 'filt': filt, 'smooth': gam, 'iters': len(hist)}

# ----------------------------------------------------------------------------- initialisation
def init_from_labels(model, data, lab, K, stay=0.97):
    gam = np.zeros((len(data['r']), K)); gam[np.arange(len(lab)), lab] = 1.0; gam = 0.9 * gam + 0.1 / K
    xi = np.full((K, K), (1 - stay) / (K - 1)) * len(lab); np.fill_diagonal(xi, stay * len(lab))
    return m_step(model, data, gam, xi)

def init_random(model, data, K, rng):
    lab = rng.integers(0, K, len(data['r']))
    # random contiguous blocks give persistent initial regimes
    blocks = np.repeat(rng.integers(0, K, len(data['r']) // 50 + 1), 50)[:len(data['r'])]
    return init_from_labels(model, data, blocks if rng.random() < 0.7 else lab, K)

def init_vol_quantile(model, data, K, span=21):
    """Label days by quantiles of an EWMA volatility estimate (a simple k-means-like start)."""
    r = data['r']; v = np.empty(len(r)); a = 2 / (span + 1); acc = r[:span].var()
    for t in range(len(r)): acc = (1 - a) * acc + a * r[t] ** 2; v[t] = acc
    q = np.quantile(v, np.linspace(0, 1, K + 1)[1:-1]); lab = np.searchsorted(q, v)
    return init_from_labels(model, data, lab, K)

def fit_best(model, data, K, restarts=8, seed=0, extra_inits=(), iters=300):
    rng = np.random.default_rng(seed); best = None
    inits = [init_vol_quantile(model, data, K)] + list(extra_inits) + [init_random(model, data, K, rng) for _ in range(restarts)]
    for P0 in inits:
        try:
            P, info = baum_welch(model, data, P0, iters=iters)
        except np.linalg.LinAlgError:
            continue
        if best is None or info['ll'] > best[1]['ll']: best = (P, info)
    return best

# ----------------------------------------------------------------------------- online EM (Cappe 2011)
def suff_dim(model, K):
    return K * K + (3 * K if model == 'g1' else 10 * K)

def suff_stat(model, K, kp, k, x):
    """Complete-data sufficient statistic s(z_{t-1}=kp, z_t=k, x_t) flattened; x=(r) or (r, y, ylag)."""
    s = np.zeros(suff_dim(model, K)); s[kp * K + k] = 1.0; o = K * K
    if model == 'g1':
        r = x[0]; s[o + 3 * k:o + 3 * k + 3] = (1.0, r, r * r)
    else:
        r, y, yl = x; o += 10 * k
        s[o:o + 10] = (1.0, yl, yl * yl, r, yl * r, y, yl * y, r * r, r * y, y * y)
    return s

def lambda_map(model, K, S, floor=1e-6):
    """M-step from normalised expected sufficient statistics."""
    P = {}; Acnt = S[:K * K].reshape(K, K) + 1e-8; P['A'] = Acnt / Acnt.sum(1, keepdims=True); P['pi0'] = np.full(K, 1.0 / K); o = K * K
    if model == 'g1':
        z = S[o:].reshape(K, 3); n = np.maximum(z[:, 0], 1e-10); mu = z[:, 1] / n
        P['mu'] = mu; P['s'] = np.sqrt(np.maximum(z[:, 2] / n - mu ** 2, floor)); return P
    z = S[o:].reshape(K, 10); B = np.empty((K, 2, 2)); Sig = np.empty((K, 2, 2))
    for k in range(K):
        n, sy, syy, sr, syr, sY, syY, srr, srY, sYY = z[k]; n = max(n, 1e-10)
        XX = np.array([[n, sy], [sy, syy]]) + 1e-12 * np.eye(2); XY = np.array([[sr, sY], [syr, syY]]); YY = np.array([[srr, srY], [srY, sYY]])
        Bk = np.linalg.solve(XX, XY); S2 = (YY - Bk.T @ XX @ Bk) / n
        S2[0, 0] = max(S2[0, 0], floor); S2[1, 1] = max(S2[1, 1], floor); B[k] = Bk; Sig[k] = S2
    P['B'] = B; P['Sig'] = Sig; return P

def online_em(model, data, P0, alpha=0.6, t_min=200, record_every=21):
    """Cappe (2011) online EM. Returns final parameters, a parameter trace, and the online filter."""
    r = data['r']; T = len(r); K = P0['A'].shape[0]; D = suff_dim(model, K)
    P = P0; phi = np.full(K, 1.0 / K); rho = np.zeros((K, D)); trace = []; filt = np.empty((T, K))
    xs = (lambda t: (r[t],)) if model == 'g1' else (lambda t: (r[t], data['y'][t], data['ylag'][t]))
    for t in range(T):
        sub = {k: v[t:t + 1] for k, v in data.items()}
        lb = log_emis(model, P, sub)[0]; lb = np.exp(lb - lb.max())
        pred = phi @ P['A']; newphi = pred * lb; newphi /= newphi.sum()
        g = 1.0 / (t + 1) ** alpha if t > 0 else 1.0
        # backward kernel r(kp|k) = phi(kp) A(kp,k) / pred(k)
        R = (phi[:, None] * P['A']) / np.maximum(pred[None, :], 1e-300)
        x = xs(t); newrho = np.empty((K, D))
        for k in range(K):
            acc = np.zeros(D)
            for kp in range(K):
                acc += R[kp, k] * (g * suff_stat(model, K, kp, k, x) + (1 - g) * rho[kp])
            newrho[k] = acc
        rho = newrho; phi = newphi; filt[t] = phi
        if t >= t_min:
            S = phi @ rho
            try: P = lambda_map(model, K, S)
            except np.linalg.LinAlgError: pass
        if t % record_every == 0: trace.append((t, {k: v.copy() for k, v in P.items()}))
    return P, trace, filt

# ----------------------------------------------------------------------------- simulation
def simulate(model, P, T, rng, y0=None):
    K = P['A'].shape[0]; z = np.empty(T, dtype=np.int64); r = np.empty(T); y = np.empty(T); ylag = np.empty(T)
    z[0] = rng.choice(K, p=P['pi0']); yprev = y0 if y0 is not None else (stats_of(model, P)['ybar'][z[0]] if model == 'var' else 0.0)
    for t in range(T):
        if t > 0: z[t] = rng.choice(K, p=P['A'][z[t - 1]])
        k = z[t]
        if model == 'g1':
            r[t] = P['mu'][k] + P['s'][k] * rng.standard_normal()
        else:
            m = P['B'][k].T @ np.array([1.0, yprev]); L = np.linalg.cholesky(P['Sig'][k]); e = L @ rng.standard_normal(2)
            r[t], y[t] = m + e; ylag[t] = yprev; yprev = y[t]
    out = {'r': r, 'z': z}
    if model == 'var': out.update({'y': y, 'ylag': ylag})
    return out
