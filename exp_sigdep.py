"""When does the hedge or the value depend on the path?  Grid over regime persistence and volatility separation,
signature regressions of the filter, and the forgetting rate of the filter."""
import numpy as np, json, sys, os, time
import exp_hedge as E, sig

def config_grid():
    out = []
    for p1 in (0.75, 0.95, 0.98, 0.995):                    # p2 = 1 - 3 (1 - p1): stationary law (0.75, 0.25); p1 = 0.75 gives i.i.d. regimes
        for s2 in (0.10, 0.20, 0.35):
            out.append({'p_stay': (p1, 1 - 3 * (1 - p1)), 'sig': (0.10, s2)})
    return out

def run_grid(path='res_sigdep_grid.jsonl', ntr=10000, nte=5000):
    done = set()
    if os.path.exists(path):
        for line in open(path): d = json.loads(line); done.add((d['params']['p_stay'][0], d['params']['sig'][1]))
    for c in config_grid():
        key = (c['p_stay'][0], c['sig'][1])
        if key in done: continue
        r = E.run(sig_ann=c['sig'], p_stay=c['p_stay'], ntr=ntr, nte=nte, kinds=('markov', 'belief', 'sig10'), verbose=False)
        with open(path, 'a') as f: f.write(json.dumps(r) + '\n')
        print('config', key, 'exact %.1f markov %.1f belief %.1f sig10 %.1f | price: markov %.1f belief %.1f sig10 %.1f (%.0fs)' % (
            r['exact']['rmse'] * 1e4, r['markov']['rmse'] * 1e4, r['belief']['rmse'] * 1e4, r['sig10']['rmse'] * 1e4,
            r['markov']['price_rmse'] * 1e4, r['belief']['price_rmse'] * 1e4, r['sig10']['price_rmse'] * 1e4, r['time']), flush=True)

def birkhoff(A):
    K = len(A); phi = np.inf
    for i in range(K):
        for j in range(K):
            for k in range(K):
                for l in range(K):
                    if A[j, k] * A[i, l] > 0: phi = min(phi, A[i, k] * A[j, l] / (A[j, k] * A[i, l]))
    return (1 - np.sqrt(phi)) / (1 + np.sqrt(phi))

def filter_study(p1=0.98, s2=0.35, N=20000, T=240, seed=11, Ls=(5, 10, 20, 40, 80)):
    rng = np.random.default_rng(seed); M = E.make_market((0.10, s2), (p1, 1 - 3 * (1 - p1)))
    d = E.simulate(M, N, 1, T - 1, rng); r = d['r']; b = E.filter_paths(M, r)
    lo = np.log(b[:, -1, 1] / b[:, -1, 0]); vbar = float(np.sqrt(E.stationary(M['A']) @ M['s'] ** 2))
    tr, te = slice(0, N // 2), slice(N // 2, N); res = {'p1': p1, 's2': s2, 'tau': birkhoff(M['A'])}
    def r2(F):
        F = np.concatenate([np.ones((N, 1)), F], 1); beta = np.linalg.lstsq(F[tr], lo[tr], rcond=None)[0]
        e = lo[te] - F[te] @ beta; return 1 - e.var() / lo[te].var()
    for L in Ls:
        x = np.concatenate([np.zeros((N, 1)), np.cumsum(r[:, -L:], 1)], 1) / (vbar * np.sqrt(M['dt']) * np.sqrt(L))
        S = sig.leadlag_signature(x, level=3); w = sig.word; dt = 1.0 / L
        rv = S[:, w(1, 2)] - S[:, w(2, 1)]; twrv = S[:, w(0, 1, 2)] - S[:, w(0, 2, 1)] + 0.5 * dt * S[:, w(2, 1)]   # exact sum_j tbar_j dx_j^2
        res[f'L{L}'] = {'rv': r2(rv[:, None]), 'rv_tw': r2(np.stack([rv, twrv], 1)),
                        'shuffle': r2(np.stack([rv, twrv, rv ** 2, twrv ** 2, rv * twrv, rv ** 3], 1)),
                        'full3': r2(S)}
    # EWMA of squared returns, best decay, as a reference one-feature proxy
    best = -1
    for hl in (2, 3, 5, 8, 12, 20, 30):
        lamb = 0.5 ** (1 / hl); wts = lamb ** np.arange(T)[::-1]; ew = (r ** 2 * wts).sum(1)
        best = max(best, r2(np.stack([np.log(ew), np.log(ew) ** 2], 1)))
    res['ewma_best'] = best
    # empirical forgetting: run the filter from the two extreme priors on the same observations
    A, s, dtt = M['A'], M['s'], M['dt']; K = 2; pa = np.tile([1.0, 0.0], (N, 1)); pb = np.tile([0.0, 1.0], (N, 1)); gap = []
    sd = s * np.sqrt(dtt)
    for t in range(T):
        lik = np.exp(-0.5 * ((r[:, t:t + 1] + 0.5 * sd ** 2) / sd) ** 2) / sd
        pa = (pa @ A) * lik; pa /= pa.sum(1, keepdims=True); pb = (pb @ A) * lik; pb /= pb.sum(1, keepdims=True)
        gap.append(float(np.median(np.abs(pa[:, 1] - pb[:, 1]))))
    res['gap'] = gap
    g = np.array(gap); k = np.argmax(g < 1e-3) if np.any(g < 1e-3) else T
    res['forget_days_1e-3'] = int(k); res['birkhoff_days_1e-3'] = float(np.log(1e-3) / np.log(res['tau']))
    return res

if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'grid'
    if what == 'grid': run_grid()
    else:
        out = [filter_study(p1=p) for p in (0.95, 0.98, 0.995)]
        json.dump(out, open('res_sigdep_filter.json', 'w'))
        for o in out:
            print('p1', o['p1'], 'tau %.4f' % o['tau'], 'forget(1e-3) %d d, Birkhoff bound %.0f d' % (o['forget_days_1e-3'], o['birkhoff_days_1e-3']), 'EWMA R2 %.3f' % o['ewma_best'])
            for L in (5, 10, 20, 40, 80): print('   L=%d R2 rv %.3f rv+tw %.3f shuffle %.3f full-level-3 %.3f' % ((L,) + tuple(o[f'L{L}'][k] for k in ('rv', 'rv_tw', 'shuffle', 'full3'))))
