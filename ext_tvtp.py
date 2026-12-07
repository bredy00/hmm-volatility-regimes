"""Time-varying transition probabilities driven by a streaming indicator u_t (input-output HMM):
    A_t(i, j) = softmax_j(b_ij + w_ij u_t),  b_iK = w_iK = 0.
E-step: forward-backward with A_t; M-step: closed form for emissions, a few Newton steps of a soft-label multinomial
logistic regression for each row (generalised EM)."""
import numpy as np, json, time
from numba import njit
import hmm

@njit(cache=True)
def fb_tv(logB, At, pi0):
    T, K = logB.shape; alpha = np.empty((T, K)); beta = np.empty((T, K)); c = np.empty(T); B = np.empty((T, K)); m = np.empty(T)
    for t in range(T):
        mx = logB[t].max(); m[t] = mx
        for k in range(K): B[t, k] = np.exp(logB[t, k] - mx)
    s = 0.0
    for k in range(K): alpha[0, k] = pi0[k] * B[0, k]; s += alpha[0, k]
    c[0] = s; alpha[0] /= s
    for t in range(1, T):
        s = 0.0
        for j in range(K):
            acc = 0.0
            for i in range(K): acc += alpha[t - 1, i] * At[t, i, j]
            alpha[t, j] = acc * B[t, j]; s += alpha[t, j]
        c[t] = s
        for j in range(K): alpha[t, j] /= s
    ll = 0.0
    for t in range(T): ll += np.log(c[t]) + m[t]
    beta[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        for i in range(K):
            acc = 0.0
            for j in range(K): acc += At[t + 1, i, j] * B[t + 1, j] * beta[t + 1, j]
            beta[t, i] = acc / c[t + 1]
    gamma = alpha * beta
    for t in range(T): gamma[t] /= gamma[t].sum()
    xi = np.zeros((T, K, K))
    for t in range(1, T):
        for i in range(K):
            for j in range(K): xi[t, i, j] = alpha[t - 1, i] * At[t, i, j] * B[t, j] * beta[t, j] / c[t]
    return ll, alpha, gamma, xi

def trans(theta, u):
    """theta: (K, K-1, 2) coefficients (intercept, slope) for the first K-1 columns of each row; u: (T,)."""
    K = theta.shape[0]; X = np.stack([np.ones_like(u), u], 1)
    L = np.concatenate([np.einsum('ijd,td->tij', theta, X), np.zeros((len(u), K, 1))], 2)
    L -= L.max(2, keepdims=True); E = np.exp(L); return E / E.sum(2, keepdims=True)

def newton_rows(theta, xi, u, steps=8, ridge=1e-4):
    K = theta.shape[0]; X = np.stack([np.ones_like(u), u], 1); th = theta.copy()
    for i in range(K):
        Y = xi[1:, i, :]; Xt = X[1:]; n = Y.sum(1)
        for _ in range(steps):
            L = np.concatenate([Xt @ th[i].T, np.zeros((len(Xt), 1))], 1); L -= L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True)
            g = ((Y[:, :-1] - n[:, None] * P[:, :-1])[:, :, None] * Xt[:, None, :]).sum(0).ravel() - ridge * th[i].ravel()
            Pm = P[:, :-1]; Hm = np.zeros(((K - 1) * 2, (K - 1) * 2))
            for a in range(K - 1):
                for b in range(K - 1):
                    w = n * (Pm[:, a] * ((a == b) - Pm[:, b]))
                    Hm[a * 2:(a + 1) * 2, b * 2:(b + 1) * 2] = (Xt * w[:, None]).T @ Xt
            Hm += ridge * np.eye(len(Hm))
            th[i] = th[i] + np.linalg.solve(Hm, g).reshape(K - 1, 2)
    return th

def fit_tvtp(model, data, u, P0, iters=200, tol=1e-8, theta0=None):
    K = P0['A'].shape[0]; P = {k: v.copy() for k, v in P0.items()}
    if theta0 is None:
        A = np.maximum(P0['A'], 1e-6); theta = np.zeros((K, K - 1, 2)); theta[:, :, 0] = np.log(A[:, :-1] / A[:, -1:])
    else: theta = theta0.copy()
    hist = []
    for it in range(iters):
        At = trans(theta, u); ll, f, g, xi = fb_tv(hmm.log_emis(model, P, data), At, P['pi0']); hist.append(ll)
        if it > 0 and abs(hist[-1] - hist[-2]) < tol * abs(hist[-2]): break
        Pn = hmm.m_step(model, data, g, xi.sum(0)); Pn['A'] = P['A']; P = Pn; theta = newton_rows(theta, xi, u)
    At = trans(theta, u); ll, f, g, xi = fb_tv(hmm.log_emis(model, P, data), At, P['pi0'])
    return P, theta, {'ll': ll, 'filt': f, 'smooth': g, 'iters': len(hist)}

def predictive_ll(model, P, At, data, t0):
    """Sum of one-step predictive log densities from t0 on (filter run from the start)."""
    ll_all = 0.0; lb = hmm.log_emis(model, P, data); _, f, _, _ = fb_tv(lb, At, P['pi0'])
    pred = np.einsum('ti,tij->tj', np.vstack([P['pi0'][None], f[:-1]]), At); mx = lb.max(1, keepdims=True)
    return float(np.sum(np.log(np.sum(pred[t0:] * np.exp(lb[t0:] - mx[t0:]), 1)) + mx[t0:, 0]))

def sim_study(seed=2, T=6000):
    rng = np.random.default_rng(seed); u = np.zeros(T)
    for t in range(1, T): u[t] = 0.97 * u[t - 1] + 0.25 * rng.standard_normal()       # observed stress indicator
    theta = np.zeros((2, 1, 2)); theta[0, 0] = [np.log(0.985 / 0.015), -2.0]; theta[1, 0] = [np.log(0.08 / 0.92), -2.0]   # stress raises entry into / persistence of regime 2
    At = trans(theta, u); z = np.zeros(T, int); s = np.array([0.006, 0.02])
    for t in range(1, T): z[t] = rng.choice(2, p=At[t, z[t - 1]])
    r = s[z] * rng.standard_normal(T); d = {'r': r}; tr = slice(0, T // 2); te0 = T // 2
    Pc, ic = hmm.fit_best('g1', {'r': r[:te0]}, 2, restarts=3, seed=1)
    Pt, th, it = fit_tvtp('g1', {'r': r[:te0]}, u[:te0], Pc)
    Atc = np.tile(Pc['A'], (T, 1, 1)); Att = trans(th, u)
    out = {'true_theta': theta.tolist(), 'fit_theta': th.tolist()}
    for name, P, A in (('constant transitions', Pc, Atc), ('indicator-driven transitions', Pt, Att)):
        _, f, g, _ = fb_tv(hmm.log_emis('g1', P, d), A, P['pi0'])
        acc = float(np.mean(f[te0:].argmax(1) == z[te0:])); pl = predictive_ll('g1', P, A, d, te0) / (T - te0)
        sw = np.where((np.diff(z) == 1))[0] + 1; dl = []
        for t in sw[sw > te0]:
            e = t
            while e < T and z[e] == 1 and f[e, 1] <= 0.5: e += 1
            if e < T and z[e] == 1: dl.append(e - t)
        out[name] = {'filter_acc': acc, 'pred_ll_per_day': pl, 'entry_delay': float(np.mean(dl)) if dl else None}
        print('sim %-30s filter acc %.3f predictive ll/day %.5f entry delay %.2f d' % (name, acc, pl, out[name]['entry_delay'] or -1), flush=True)
    print('   fitted slopes', np.round(th[:, 0, 1], 2), 'true', [-2.0, -2.0])
    return out

def real_study():
    import exp_trade as X
    dates, r, vix, y, ylag = X.load(); T = len(r)
    u5 = np.zeros(T); lv = np.log(vix); u5[5:] = lv[5:] - lv[:-5]; u = u5 / u5[:int(np.searchsorted(dates, '2008-01-01'))].std()   # 5-day log-VIX change, standardised
    d = {'r': r}; out = {}
    for split in ('2008-01-01', '2020-01-01'):
        t0 = int(np.searchsorted(dates, split)); sub = {'r': r[:t0]}
        Pc, ic = hmm.fit_best('g1', sub, 3, restarts=4, seed=3)
        Pt, th, it = fit_tvtp('g1', sub, u[:t0], Pc)
        Atc = np.tile(Pc['A'], (T, 1, 1)); Att = trans(th, u)
        res = {}
        for name, P, A in (('constant', Pc, Atc), ('indicator-driven', Pt, Att)):
            _, f, g, _ = fb_tv(hmm.log_emis('g1', P, d), A, P['pi0'])
            res[name] = {'pred_ll': predictive_ll('g1', P, A, d, t0), 'in_sample_ll': ic['ll'] if name == 'constant' else it['ll']}
            if split == '2020-01-01':
                m = (dates >= '2020-02-01') & (dates <= '2020-04-30'); first = np.where(m & (f[:, 2] > 0.5))[0]
                res[name]['first_turbulent_2020'] = str(dates[first[0]]) if len(first) else None
                res[name]['p_turb_series_2020'] = {str(dates[i]): round(float(f[i, 2]), 3) for i in np.where(m)[0][::2]}
        res['theta_slopes'] = th[:, :, 1].tolist(); res['n_test'] = int(T - t0)
        out[split] = res
        print('real split %s: predictive ll constant %.1f, indicator-driven %.1f (diff %.1f over %d days); in-sample %.1f vs %.1f' % (
            split, res['constant']['pred_ll'], res['indicator-driven']['pred_ll'], res['indicator-driven']['pred_ll'] - res['constant']['pred_ll'], T - t0, res['constant']['in_sample_ll'], res['indicator-driven']['in_sample_ll']), flush=True)
        if split == '2020-01-01': print('   first day with P(turbulent) > 0.5 in Feb-Apr 2020: constant', res['constant']['first_turbulent_2020'], '| indicator-driven', res['indicator-driven']['first_turbulent_2020'])
        print('   slopes (rows calm, normal, turbulent; columns to calm, to normal):', np.round(th[:, :, 1], 2).tolist())
    return out

if __name__ == '__main__':
    t0 = time.time(); o = {'sim': sim_study(), 'real': real_study()}; o['time'] = time.time() - t0
    json.dump(o, open('res_ext_tvtp.json', 'w')); print('total %.0fs' % o['time'])
