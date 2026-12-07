"""Simulation studies: (A) estimation vs sample size, (B) initialisation, (C) re-learning after a break, (E) trading."""
import numpy as np, json, sys, time
import hmm, wasserstein as W, rs_pricing as rp

P3 = {'A': np.array([[0.985, 0.012, 0.003], [0.02, 0.97, 0.01], [0.01, 0.04, 0.95]]), 'pi0': np.array([0.5, 0.3, 0.2]),
      'mu': np.array([0.0006, 0.0, -0.0015]), 's': np.array([0.006, 0.012, 0.028])}

def part_A(reps=20, sizes=(1000, 2500, 5000, 10000), seed=1):
    rng = np.random.default_rng(seed); out = {}
    for T in sizes:
        rows = []
        for rep in range(reps):
            sim = hmm.simulate('g1', P3, T, rng); d = {'r': sim['r']}
            P, info = hmm.fit_best('g1', d, 3, restarts=3, seed=rep)
            path, _ = hmm.viterbi(hmm.log_emis('g1', P, d), np.log(P['A']), np.log(P['pi0']))
            rows.append({'vol_err': float(np.sqrt(np.mean((P['s'] / P3['s'] - 1) ** 2))), 'stay_err': float(np.sqrt(np.mean((np.diag(P['A']) - np.diag(P3['A'])) ** 2))),
                         'acc_filter': float(np.mean(info['filt'].argmax(1) == sim['z'])), 'acc_smooth': float(np.mean(info['smooth'].argmax(1) == sim['z'])),
                         'acc_viterbi': float(np.mean(path == sim['z']))})
        out[T] = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
        print('A', T, out[T], flush=True)
    return out

def part_B(T=5000, starts=40, seed=2):
    rng = np.random.default_rng(seed); sim = hmm.simulate('g1', P3, T, rng); d = {'r': sim['r']}; res = {}
    ll = lambda P0: hmm.baum_welch('g1', d, P0, iters=400)[1]['ll']
    lab, _ = W.wk_means(d['r'], 20, 3, seed=0); labs = np.concatenate([np.full(19, lab[0]), lab])
    cand = {'vol-quantile': [hmm.init_vol_quantile('g1', d, 3)], 'WK-means': [], 'random': []}
    for s in range(starts):
        cand['random'].append(hmm.init_random('g1', d, 3, np.random.default_rng(100 + s)))
        lb, _ = W.wk_means(d['r'], 20, 3, seed=s); lb = np.concatenate([np.full(19, lb[0]), lb]); cand['WK-means'].append(hmm.init_from_labels('g1', d, lb, 3))
    lls = {k: [ll(P0) for P0 in v] for k, v in cand.items()}; best = max(max(v) for v in lls.values())
    for k, v in lls.items(): res[k] = {'n': len(v), 'success': float(np.mean(np.array(v) > best - 0.5)), 'median_gap': float(np.median(best - np.array(v)))}
    print('B', res, flush=True); return res

def predictive_ll(P, r, t0, t1):
    """Average one-step predictive log density over days t0..t1-1 with parameters P (filter run from the start)."""
    ll_all, f, pred = hmm.filter_only(hmm.log_emis('g1', P, {'r': r[:t1]}), P['A'], P['pi0'])
    lb = hmm.log_emis('g1', P, {'r': r[t0:t1]}); m = lb.max(1, keepdims=True)
    return np.log(np.sum(pred[t0:t1] * np.exp(lb - m), 1)) + m[:, 0]

def online_em_tracking(r, P0, alpha=0.6, gfloor=0.0, t_min=200):
    """Online EM with step max(t^-alpha, gfloor); returns the one-step predictive log densities (made before each update)."""
    K = 3; D = hmm.suff_dim('g1', K); P = P0; phi = np.full(K, 1 / K); rho = np.zeros((K, D)); out = np.empty(len(r))
    for t in range(len(r)):
        lbv = hmm.log_emis('g1', P, {'r': r[t:t + 1]})[0]; pred = phi @ P['A']; mx = lbv.max()
        out[t] = np.log(np.sum(pred * np.exp(lbv - mx))) + mx
        lb = np.exp(lbv - mx); newphi = pred * lb; newphi /= newphi.sum()
        g = max(1.0 / (t + 1) ** alpha, gfloor) if t > 0 else 1.0; R = (phi[:, None] * P['A']) / np.maximum(pred[None, :], 1e-300); newrho = np.empty((K, D))
        for k in range(K):
            acc = np.zeros(D)
            for kp in range(K): acc += R[kp, k] * (g * hmm.suff_stat('g1', K, kp, k, (r[t],)) + (1 - g) * rho[kp])
            newrho[k] = acc
        rho = newrho; phi = newphi
        if t >= t_min:
            try: P = hmm.lambda_map('g1', K, phi @ rho)
            except np.linalg.LinAlgError: pass
    return out

def part_C(seed=3, T1=6000, T2=4000, refit=63):
    """Structural break at T1: regime volatilities scale by 1.5 and the turbulent regime becomes twice as frequent.
    Compare re-learning schemes by their out-of-sample one-step predictive log score after the break, and by cost."""
    rng = np.random.default_rng(seed); Pb = {k: v.copy() for k, v in P3.items()}; Pb['s'] = P3['s'] * 1.5
    Ab = P3['A'].copy(); Ab[0] = [0.98, 0.014, 0.006]; Ab[1] = [0.02, 0.96, 0.02]; Pb['A'] = Ab
    s1 = hmm.simulate('g1', P3, T1, rng); s2 = hmm.simulate('g1', Pb, T2, rng); r = np.concatenate([s1['r'], s2['r']]); T = len(r)
    w0, w1 = T1 + 250, T                                   # evaluation window: from one year after the break
    out = {'T1': T1, 'T': T}
    # oracle: true post-break parameters
    out['oracle (true parameters)'] = {'score': float(np.mean(predictive_ll(Pb, r, w0, w1))), 'time': 0.0}
    P0 = hmm.init_vol_quantile('g1', {'r': r[:500]}, 3)
    for name, kw in (('online EM, step t^-0.6', dict(alpha=0.6)), ('online EM, step max(t^-0.6, 0.005)', dict(alpha=0.6, gfloor=0.005)),
                     ('online EM, step max(t^-0.6, 0.02)', dict(alpha=0.6, gfloor=0.02))):
        t0 = time.time(); ll = online_em_tracking(r, P0, **kw); out[name] = {'score': float(np.mean(ll[w0:w1])), 'time': time.time() - t0, 'per_update_ms': (time.time() - t0) / T * 1e3}
    for name, win in (('batch EM, expanding window', None), ('batch EM, 4-year window', 1008), ('batch EM, 2-year window', 504)):
        t0 = time.time(); P = None; sc = []; nfit = 0
        for t in range(1000, T, refit):
            lo = 0 if win is None else max(0, t - win); sub = {'r': r[lo:t]}
            P = hmm.fit_best('g1', sub, 3, restarts=2, seed=t)[0] if P is None else hmm.baum_welch('g1', sub, P, iters=80)[0]; nfit += 1
            if t + refit > w0: sc.append(predictive_ll(P, r, max(t, w0), min(t + refit, w1)))
        out[name] = {'score': float(np.mean(np.concatenate(sc))), 'time': time.time() - t0, 'refits': nfit}
    base = out['oracle (true parameters)']['score']
    for k, v in out.items():
        if isinstance(v, dict): v['gap_to_oracle'] = base - v['score']; print('C %-40s score %.5f gap %.5f time %.2fs' % (k, v['score'], v['gap_to_oracle'], v['time']), flush=True)
    return out

def part_E(seed=5, years=40, train_years=15):
    """Simulated variance-swap market with a known regime-dependent variance risk premium."""
    rng = np.random.default_rng(seed); T = 252 * years; A = P3['A']; sP = P3['s'] * np.sqrt(252); ratio = np.array([1.30, 1.15, 0.92])
    sQ = sP * ratio; G = rp.generator_from_A(A); v_by_regime = np.array([rp.model_vix2(np.eye(3)[k], G, sQ)[0] for k in range(3)])
    z = np.empty(T, int); z[0] = 0
    for t in range(1, T): z[t] = rng.choice(3, p=A[z[t - 1]])
    r = P3['mu'][z] + P3['s'][z] * rng.standard_normal(T)
    vix = 100 * np.sqrt(v_by_regime[z]) * np.exp(0.04 * rng.standard_normal(T)); y = np.log(vix / 100)
    import exp_trade as X
    rv = X.fwd_rv(r); iv2 = (vix / 100) ** 2; test = 252 * train_years; ok = np.isfinite(rv); oos = ok & (np.arange(T) >= test)
    d = {'r': r[1:], 'y': y[1:], 'ylag': y[:-1]}
    Pv, _ = hmm.fit_best('var', {k: v[:test] for k, v in d.items()}, 3, restarts=4, seed=1)
    _, fv, _ = hmm.filter_only(hmm.log_emis('var', Pv, d), Pv['A'], Pv['pi0']); fv = np.vstack([fv[:1], fv])
    acc = float(np.mean(fv[test:].argmax(1) == z[test:]))
    strat = {'always short': -np.ones(T)}
    # oracle: knows the regime and the true expected payoff per regime
    m2 = P3['s'] ** 2 + P3['mu'] ** 2; erv = np.array([rp.expected_rv(np.eye(3)[k], A, m2)[0] for k in range(3)])
    cost = 2 * vix * 0.5 / 1e4; strat['oracle'] = np.where(iv2 - erv[z] > cost, -1.0, 0.0)
    strat['HMM regime filter'] = np.where(fv[:, -1] < 0.5, -1.0, 0.0)
    ex = fv @ erv; strat['HMM regime-fair spread'] = np.where(iv2 - ex > cost, -1.0, 0.0)
    har = X.har_forecasts(r, 252); strat['HAR spread'] = np.where(iv2 - har > cost, -1.0, 0.0)
    rg = fv.argmax(1); sh = (iv2 - har) * 1e4; h1, h2 = np.nanquantile(sh[252:test], [1 / 3, 2 / 3]); st = np.digitize(np.nan_to_num(sh), [h1, h2]) * 3 + rg
    pay = np.stack([X.strategy_pnl(np.full(T, a), rv, vix) * X.H for a in (-1.0, 0.0)], 1)
    strat['Q-learner (risk-averse)'], _ = X.q_learner_mv(st, pay, 9, test, 1e-4)
    perf = {k: X.perf(X.strategy_pnl(a, rv, vix), None, oos) for k, a in strat.items()}
    for k, v in perf.items(): print('E %-24s mean %7.1f vol %7.1f Sharpe %5.2f maxDD %8.1f' % (k, v['mean_ann'], v['vol_ann'], v['sharpe'], v['maxdd']), flush=True)
    return {'perf': perf, 'filter_acc': acc, 'vix_by_regime': (100 * np.sqrt(v_by_regime)).tolist(), 'sP': sP.tolist(), 'sQ': sQ.tolist(), 'erv': (100 * np.sqrt(erv)).tolist()}

if __name__ == '__main__':
    part = sys.argv[1]
    f = {'A': part_A, 'B': part_B, 'C': part_C, 'E': part_E}[part]
    t0 = time.time(); o = f(); json.dump({'part': part, 'res': o, 'time': time.time() - t0}, open(f'res_sim_{part}.json', 'w'))
    print('done', part, '%.0fs' % (time.time() - t0))
