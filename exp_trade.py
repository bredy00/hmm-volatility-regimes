"""Trading the market VIX against regime-fair volatility with laddered 21-day variance swaps.

Swap opened at t pays a_t (RV_{t,t+21} - VIX_t^2) in annualised variance units (x 1e4 = vol points squared);
a laddered book opens 1/21 of a unit every day. Costs: half-spread of 0.5 vol points per new swap, i.e. about
VIX_t (in %^2) per unit. With per-swap costs the optimal policy is myopic, so the Q-function of an action is
a * E[RV - VIX^2 | state] - cost |a| (a contextual bandit); the tabular learner estimates it online with delayed
rewards (each reward arrives 21 days after the decision).
"""
import numpy as np, json, time, sys
import hmm, rs_pricing as rp

H = 21

def load():
    D = np.load('data/spx_vix.npz', allow_pickle=True); r = D['r']; vix = D['vix'][1:]; dates = D['dates'][1:]
    ylog = np.log(D['vix'] / 100); return dates, r, vix, ylog[1:], ylog[:-1]

def fwd_rv(r):
    c = np.concatenate([[0], np.cumsum(r ** 2)]); T = len(r); out = np.full(T, np.nan)
    out[:T - H] = (c[H + 1:T + 1] - c[1:T - H + 1]) * 252 / H     # RV over days t+1..t+H, known at t+H
    return out

def har_forecasts(r, start, refit=21):
    """HAR-RV (Corsi 2009) on daily squared returns, expanding window, refit monthly; forecast of next-21-day RV."""
    T = len(r); rv1 = r ** 2 * 252
    def avg(w): c = np.concatenate([[0], np.cumsum(rv1)]); o = np.full(T, np.nan); o[w - 1:] = (c[w:] - c[:-w]) / w; return o
    d, wk, mo = avg(1), avg(5), avg(22); y = fwd_rv(r); f = np.full(T, np.nan); beta = None
    for t in range(start, T):
        if beta is None or (t - start) % refit == 0:
            idx = np.arange(22, t - H); X = np.stack([np.ones(len(idx)), d[idx], wk[idx], mo[idx]], 1); beta = np.linalg.lstsq(X, y[idx], rcond=None)[0]
        f[t] = beta @ np.array([1, d[t], wk[t], mo[t]])
    return np.maximum(f, 1e-4)

def ewma_forecast(r, lam=0.94):
    v = np.empty(len(r)); a = r[:21].var()
    for t in range(len(r)): a = lam * a + (1 - lam) * r[t] ** 2; v[t] = a
    return v * 252

def rolling_hmm(model, data, K, start, refit=21, iters=40, seed=0):
    """Expanding-window Baum-Welch every `refit` days (warm start); between refits the filter runs forward with the
    latest parameters, so pi_t and the forecasts use information up to t only."""
    T = len(data['r']); filt = np.full((T, K), np.nan); fc = np.full(T, np.nan); P = None; t0 = time.time(); params = []
    for t in range(start, T, refit):
        sub = {k: v[:t] for k, v in data.items()}
        if P is None: P, _ = hmm.fit_best(model, sub, K, restarts=4, seed=seed)
        else: P, _ = hmm.baum_welch(model, sub, P, iters=iters)
        params.append((t, P))
        hi = min(t + refit, T); seg = {k: v[:hi] for k, v in data.items()}
        _, f, _ = hmm.filter_only(hmm.log_emis(model, P, seg), P['A'], P['pi0'])
        filt[t:hi] = f[t:hi]
        st = hmm.stats_of(model, P); m2 = (st['vol'] ** 2 / 252) + (st['mu'] / 252) ** 2
        fc[t:hi] = rp.expected_rv(f[t:hi], P['A'], m2, h=H)
    return filt, fc, params, time.time() - t0

def regime_vrp_forecast(filt, iv2, rv, start, refit=21, ridge=1e-8):
    """Regime-fair variance: E[RV | F_t] = sum_k pi_t(k) (a_k + b_k VIX_t^2), with (a_k, b_k) fitted by weighted least
    squares (weights = filtered regime probabilities) on pairs whose RV is already known at the refit date."""
    T, K = filt.shape; f = np.full(T, np.nan); coef = None
    for t in range(start, T):
        if coef is None or (t - start) % refit == 0:
            idx = np.arange(start, max(start + 1, t - H)); idx = idx[np.isfinite(rv[idx]) & np.isfinite(filt[idx, 0])]
            if len(idx) > 200:
                coef = []
                for k in range(K):
                    w = filt[idx, k]; X = np.stack([np.ones(len(idx)), iv2[idx]], 1); G = (X * w[:, None]).T @ X + ridge * np.eye(2)
                    coef.append(np.linalg.solve(G, (X * w[:, None]).T @ rv[idx]))
                coef = np.array(coef)
        if coef is not None and np.isfinite(filt[t, 0]): f[t] = float(filt[t] @ (coef[:, 0] + coef[:, 1] * iv2[t]))
    return np.maximum(f, 1e-4)

def har_iv_forecasts(r, iv2, start, refit=21):
    T = len(r); rv1 = r ** 2 * 252
    def avg(w): c = np.concatenate([[0], np.cumsum(rv1)]); o = np.full(T, np.nan); o[w - 1:] = (c[w:] - c[:-w]) / w; return o
    d, wk, mo = avg(1), avg(5), avg(22); y = fwd_rv(r); f = np.full(T, np.nan); beta = None
    for t in range(start, T):
        if beta is None or (t - start) % refit == 0:
            idx = np.arange(22, t - H); X = np.stack([np.ones(len(idx)), d[idx], wk[idx], mo[idx], iv2[idx]], 1); beta = np.linalg.lstsq(X, y[idx], rcond=None)[0]
        f[t] = beta @ np.array([1, d[t], wk[t], mo[t], iv2[t]])
    return np.maximum(f, 1e-4)

def linear_q(phi, y, cost, start, lam=1.0):
    """Q-learning with linear function approximation for a laddered book (myopic, gamma = 0): Q(s,a) = a w.phi(s) - cost|a|,
    w from ridge regression of realised payoffs y = RV - VIX^2 on phi, updated when each payoff is realised (t + H)."""
    T, p = phi.shape; A = lam * np.eye(p); b = np.zeros(p); acts = np.zeros(T); pend = []
    for t in range(T):
        while pend and pend[0][0] <= t:
            _, x, yy = pend.pop(0); A += np.outer(x, x); b += x * yy
        if t >= start:
            w = np.linalg.solve(A, b); m = phi[t] @ w
            acts[t] = -1.0 if -m > cost[t] else (1.0 if m > cost[t] else 0.0)
        if np.isfinite(y[t]) and np.all(np.isfinite(phi[t])): pend.append((t + H, phi[t], y[t]))
    return acts

def losses(y, f, mask):
    e = y[mask] - f[mask]; q = y[mask] / f[mask] - np.log(y[mask] / f[mask]) - 1
    return {'rmse': float(np.sqrt(np.mean(e ** 2))), 'mae': float(np.mean(np.abs(e))), 'qlike': float(np.mean(q)), 'bias': float(np.mean(f[mask] - y[mask]))}

def strategy_pnl(a, rv, vix, cost_volpts=0.5):
    """Daily P&L of the laddered book in vol-points^2 (x1e4 variance). a: (T,) position for the swap opened at t."""
    iv2 = (vix / 100) ** 2; pay = a * (rv - iv2) * 1e4 - np.abs(a) * (2 * vix * cost_volpts)   # per unit swap
    return pay / H   # allocate per swap of size 1/21; summing over a window gives the book P&L

def perf(p, dates, mask):
    x = p[mask]; ann = 252; mu = x.mean() * ann; sd = x.std() * np.sqrt(ann); cum = np.cumsum(x); dd = np.max(np.maximum.accumulate(cum) - cum)
    return {'mean_ann': float(mu), 'vol_ann': float(sd), 'sharpe': float(mu / sd) if sd > 0 else 0.0, 'maxdd': float(dd), 'worst_21d': float(np.min(np.convolve(x, np.ones(21), 'valid'))), 'active': float(np.mean(x != 0))}

def q_learner(states, rewards, n_states, start, lr=None):
    """Tabular Q-learning for actions (-1, 0, +1) with delayed rewards: the decision at t is rewarded at t+H.
    Rewards of all three actions are observed (full information, as RV and VIX are observed whatever the
    position), so Q[s, a] is the running mean of realised rewards; greedy policy from the test start."""
    Q = np.zeros((n_states, 3)); N = np.zeros(n_states); T = len(states); acts = np.ones(T, int); pend = []
    for t in range(T):
        while pend and pend[0][0] <= t:
            _, s, rw = pend.pop(0); N[s] += 1; g = lr if lr else 1 / N[s]; Q[s] += g * (rw - Q[s])
        s = states[t]
        acts[t] = int(np.argmax(Q[s])) if (t >= start and N[s] > 0) else 1
        if np.all(np.isfinite(rewards[t])): pend.append((t + H, s, rewards[t]))
    return acts - 1, Q

def q_learner_mv(states, pay, n_states, start, kappa, actions=(-1.0, 0.0)):
    """Risk-averse tabular Q-learning (gamma = 0, delayed rewards, full information): Q[s,a] = mean of
    u = a*pay - cost - kappa (a*pay - cost)^2 over realised outcomes in state s; greedy from `start`."""
    nA = len(actions); Q = np.zeros((n_states, nA)); N = np.zeros(n_states); T = len(states); acts = np.zeros(T); pend = []
    for t in range(T):
        while pend and pend[0][0] <= t:
            _, s, u = pend.pop(0); N[s] += 1; Q[s] += (u - Q[s]) / N[s]
        s = states[t]
        acts[t] = actions[int(np.argmax(Q[s]))] if (t >= start and N[s] > 0) else 0.0
        if np.all(np.isfinite(pay[t])): pend.append((t + H, s, pay[t] - kappa * pay[t] ** 2))
    return acts, Q

def real_experiment(K=3, start_year='1995-01-01', test_year='2000-01-01'):
    dates, r, vix, y, ylag = load(); T = len(r); rv = fwd_rv(r)
    start = int(np.searchsorted(dates, start_year)); test = int(np.searchsorted(dates, test_year)); ok = np.isfinite(rv); oos = ok & (np.arange(T) >= test)
    out = {'K': K, 'dates': [str(dates[0]), str(dates[-1])], 'start': str(dates[start]), 'test': str(dates[test])}
    fg, fcg, pg, tg = rolling_hmm('g1', {'r': r}, K, start)
    fv, fcv, pv, tv = rolling_hmm('var', {'r': r, 'y': y, 'ylag': ylag}, K, start)
    har = har_forecasts(r, start); ew = ewma_forecast(r); iv2 = (vix / 100) ** 2
    hariv = har_iv_forecasts(r, iv2, start); rvf = regime_vrp_forecast(fv, iv2, rv, start)
    F = {'VIX^2': iv2, 'EWMA': ew, 'HAR': har, 'HAR-IV': hariv, 'HMM returns': fcg, 'HMM returns+VIX': fcv, 'HMM regime-fair (VIX)': rvf}
    out['forecast'] = {k: losses(rv, f, oos & np.isfinite(f)) for k, f in F.items()}
    out['rolling_time'] = {'g1': tg, 'var': tv}
    # online EM over the whole sample (one pass) for comparison of re-learning cost
    t0 = time.time(); Po, trace, fo = hmm.online_em('var', {'r': r, 'y': y, 'ylag': ylag}, pv[0][1]); out['online_em_time'] = time.time() - t0
    out['online_em_final'] = {k: np.asarray(v).tolist() for k, v in hmm.reorder('var', Po)[0].items()}
    # strategies on the out-of-sample span
    strat = {}
    strat['always short'] = -np.ones(T)
    for name, fc in (('HMM spread', fcv), ('HAR spread', har), ('HAR-IV spread', hariv), ('regime-fair spread', rvf)):
        spread = (iv2 - fc) * 1e4                                         # VIX^2 - forecast, vol points^2
        cut = np.nanquantile(spread[start:test], 0.5)                     # threshold fixed on the pre-test span
        strat[name] = np.where(spread > cut, -1.0, 0.0)
    pturb = fv[:, -1]; strat['HMM regime filter'] = np.where(np.nan_to_num(pturb) < 0.5, -1.0, 0.0)
    # Q-learner: state = (spread tercile from HMM forecast, most likely regime)
    spread = (iv2 - fcv) * 1e4; q1, q2 = np.nanquantile(spread[start:test], [1 / 3, 2 / 3])
    sb = np.digitize(np.nan_to_num(spread), [q1, q2]); rg = np.nan_to_num(fv).argmax(1); states = sb * K + rg
    rew = np.stack([strategy_pnl(np.full(T, a), rv, vix) * H for a in (-1.0, 0.0, 1.0)], 1)   # per-unit swap reward
    acts, Q = q_learner(states, rew, 3 * K, test); strat['Q-learner (tabular)'] = acts.astype(float)
    out['Q_table'] = Q.tolist()
    # risk-averse Q-learner on (HAR-spread tercile x most likely regime), actions {short, flat}; kappa chosen on the
    # pre-test span (1995-1999) by in-sample Sharpe, then frozen
    sh = (iv2 - har) * 1e4; h1, h2 = np.nanquantile(sh[start:test], [1 / 3, 2 / 3]); st2 = np.digitize(np.nan_to_num(sh), [h1, h2]) * K + rg
    pay2 = np.stack([strategy_pnl(np.full(T, a), rv, vix) * H for a in (-1.0, 0.0)], 1)
    best = None
    for kappa in (0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3):
        a_in, _ = q_learner_mv(st2, pay2, 3 * K, start + 252, kappa)
        pin = strategy_pnl(a_in, rv, vix); m = (np.arange(T) >= start + 252) & (np.arange(T) < test) & ok
        shp = pin[m].mean() / (pin[m].std() + 1e-12)
        if best is None or shp > best[0]: best = (shp, kappa)
    a_mv, Qmv = q_learner_mv(st2, pay2, 3 * K, test, best[1]); strat['Q-learner (risk-averse)'] = a_mv
    out['q_mv_kappa'] = best[1]; out['Q_table_mv'] = Qmv.tolist()
    pt = np.nan_to_num(fv); phi = np.stack([np.ones(T), (iv2 - har) * 10, pt[:, -1], pt[:, -1] * (iv2 - har) * 10, iv2 * 10], 1)
    cost = 2 * vix * 0.5 / 1e4                                            # per-unit cost in variance units
    strat['Q-learner (linear)'] = linear_q(phi, rv - iv2, cost, test)
    out['perf'] = {k: perf(strategy_pnl(a, rv, vix), dates, oos) for k, a in strat.items()}
    # crisis windows
    for lab, (a0, a1) in {'2008': ('2008-09-01', '2009-03-31'), '2020': ('2020-02-15', '2020-04-30')}.items():
        w = (dates >= a0) & (dates <= a1) & ok
        out['perf_' + lab] = {k: float(strategy_pnl(a, rv, vix)[w].sum()) for k, a in strat.items()}
    out['series'] = {'dates': [str(d) for d in dates[::5]], 'pturb': np.nan_to_num(pturb[::5]).round(4).tolist(), 'spread': np.nan_to_num(spread[::5]).round(2).tolist(),
                     'cum': {k: np.cumsum(np.where(oos, strategy_pnl(a, rv, vix), 0))[::5].round(2).tolist() for k, a in strat.items()},
                     'rv': np.nan_to_num(rv[::5]).round(5).tolist(), 'vix2': iv2[::5].round(5).tolist(), 'fc_var': np.nan_to_num(fcv[::5]).round(5).tolist(), 'fc_har': np.nan_to_num(har[::5]).round(5).tolist()}
    out['final_params_var'] = {k: np.asarray(v).tolist() for k, v in pv[-1][1].items()}
    out['final_params_g1'] = {k: np.asarray(v).tolist() for k, v in pg[-1][1].items()}
    return out

if __name__ == '__main__':
    t0 = time.time(); o = real_experiment(); o['time'] = time.time() - t0
    json.dump(o, open('res_trade_real.json', 'w'))
    for k, v in o['forecast'].items(): print('forecast %-22s RMSE %.4f QLIKE %.4f bias %+.4f' % (k, v['rmse'], v['qlike'], v['bias']))
    for k, v in o['perf'].items(): print('strategy %-20s mean %8.1f vol %8.1f Sharpe %5.2f maxDD %8.1f worst21d %8.1f | 2008 %8.1f 2020 %8.1f' % (k, v['mean_ann'], v['vol_ann'], v['sharpe'], v['maxdd'], v['worst_21d'], o['perf_2008'][k], o['perf_2020'][k]))
    print('rolling EM time', o['rolling_time'], 'online EM %.1fs' % o['online_em_time'], 'total %.0fs' % o['time'])
