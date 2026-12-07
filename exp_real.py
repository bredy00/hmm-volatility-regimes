"""Real data (S&P 500 and VIX, 1990-2022): model selection, three-regime fit, risk-neutral regime volatilities,
and an out-of-sample forward Wasserstein evaluation of predictive return distributions."""
import numpy as np, json, time
import hmm, wasserstein as W, rs_pricing as rp, exp_trade as X

def main():
    dates, r, vix, y, ylag = X.load(); T = len(r); dv = {'r': r, 'y': y, 'ylag': ylag}; dg = {'r': r}; out = {}
    # model selection and initialisation (all inits for each K)
    sel = {}
    for model, dd in (('g1', dg), ('var', dv)):
        for K in (2, 3, 4, 5):
            lab, _ = W.wk_means(r, 20, K, seed=0); lab = np.concatenate([np.full(19, lab[0]), lab])
            inits = {'vol-quantile': hmm.init_vol_quantile(model, dd, K), 'WK-means': hmm.init_from_labels(model, dd, lab, K)}
            rng = np.random.default_rng(K)
            for s in range(6): inits[f'random{s}'] = hmm.init_random(model, dd, K, rng)
            lls = {}
            for k, P0 in inits.items():
                try: lls[k] = hmm.baum_welch(model, dd, P0, iters=400)[1]['ll']
                except np.linalg.LinAlgError: lls[k] = -np.inf
            best = max(lls.values()); n = hmm.n_params(model, K)
            sel[f'{model}_K{K}'] = {'ll': best, 'bic': -2 * best + n * np.log(T), 'aic': -2 * best + 2 * n, 'n_params': n,
                                    'gap_volq': best - lls['vol-quantile'], 'gap_wk': best - lls['WK-means'],
                                    'random_success': float(np.mean([best - lls[f'random{s}'] < 0.5 for s in range(6)]))}
            print(model, K, {k: round(v, 2) if isinstance(v, float) else v for k, v in sel[f'{model}_K{K}'].items()}, flush=True)
    out['selection'] = sel
    # main model: three regimes, returns + log VIX
    P, info = hmm.fit_best('var', dv, 3, restarts=8, seed=3); st = hmm.stats_of('var', P)
    path, _ = hmm.viterbi(hmm.log_emis('var', P, dv), np.log(P['A']), np.log(P['pi0']))
    vixlvl = np.exp(st['ybar']); G = rp.generator_from_A(P['A']); sQ2 = rp.q_variances_from_vix(vixlvl, G)
    out['main'] = {k: np.asarray(v).tolist() for k, v in P.items()}
    out['main_stats'] = {k: np.asarray(v).tolist() for k, v in st.items()}
    out['main_stats'].update({'duration_days': (1 / (1 - np.diag(P['A']))).tolist(), 'occupancy_viterbi': (np.bincount(path, minlength=3) / T).tolist(),
                              'vix_level': (vixlvl * 100).tolist(), 'sigma_Q': np.sqrt(np.maximum(sQ2, 0)).tolist(), 'vrp_ratio': (np.sqrt(np.maximum(sQ2, 0)) / st['vol']).tolist(),
                              'll': info['ll']})
    # mean realised forward RV and VIX^2 per Viterbi regime (empirical regime VRP)
    rv = X.fwd_rv(r); iv2 = (vix / 100) ** 2; ok = np.isfinite(rv)
    out['regime_vrp'] = [{'regime': k, 'mean_vix2': float(iv2[(path == k) & ok].mean()), 'mean_rv': float(rv[(path == k) & ok].mean()),
                          'share_vix2_gt_rv': float(np.mean(iv2[(path == k) & ok] > rv[(path == k) & ok]))} for k in range(3)]
    out['series'] = {'dates': [str(d) for d in dates[::3]], 'logS': np.log(np.load('data/spx_vix.npz')['S'][1:][::3]).round(4).tolist(), 'vix': vix[::3].round(2).tolist(),
                     'viterbi': path[::3].tolist(), 'p_turb': info['smooth'][::3, 2].round(4).tolist(), 'p_calm': info['smooth'][::3, 0].round(4).tolist()}
    # episodes: dates of the turbulent regime spells longer than 20 days
    ep = []; t = 0
    while t < T:
        if path[t] == 2:
            e = t
            while e < T and path[e] == 2: e += 1
            if e - t >= 10: ep.append((str(dates[t]), str(dates[e - 1]), int(e - t)))
            t = e
        else: t += 1
    out['turbulent_spells'] = ep
    # forward-looking evaluation: W2^2 between h-day predictive law and realised next-h returns, out of sample from 2000
    h = 10; start = int(np.searchsorted(dates, '1995-01-01')); test = int(np.searchsorted(dates, '2000-01-01'))
    fg, fcg, pg, _ = X.rolling_hmm('g1', dg, 3, start); fv, fcv, pv, _ = X.rolling_hmm('var', dv, 3, start)
    u = (np.arange(h) + 0.5) / h; from scipy.special import ndtri; zq = ndtri(u)
    def loss_gauss(sd):
        L = []
        for t in range(test, T - h): fut = np.sort(r[t + 1:t + h + 1]); L.append(np.mean((fut - sd[t] * zq) ** 2))
        return np.array(L)
    def loss_hmm(filt, plist, model):
        L = []; ts = [p[0] for p in plist]
        for t in range(test, T - h):
            P = plist[np.searchsorted(ts, t, side='right') - 1][1]; s = hmm.stats_of(model, P)
            m, sd = s['mu'] / 252, s['vol'] / np.sqrt(252); A = P['A']; w = np.zeros(3); p = filt[t]
            for _ in range(h): p = p @ A; w += p / h
            q = W.mixture_quantiles(w, m, sd, u)[0]; fut = np.sort(r[t + 1:t + h + 1]); L.append(np.mean((fut - q) ** 2))
        return np.array(L)
    ew = np.sqrt(X.ewma_forecast(r) / 252); hv = np.sqrt(X.har_forecasts(r, start) / 252); iv = vix / 100 / np.sqrt(252)
    t0 = time.time()
    fw = {'Gaussian, EWMA vol': loss_gauss(ew), 'Gaussian, HAR vol': loss_gauss(hv), 'Gaussian, VIX-implied vol': loss_gauss(iv),
          'HMM returns (mixture)': loss_hmm(fg, pg, 'g1'), 'HMM returns+VIX (mixture)': loss_hmm(fv, pv, 'var')}
    out['forward_w2'] = {k: {'mean': float(v.mean() * 1e4), 'median': float(np.median(v) * 1e4)} for k, v in fw.items()}
    for k, v in out['forward_w2'].items(): print('forward W2 (x1e4) %-26s mean %.3f median %.3f' % (k, v['mean'], v['median']))
    print('forward eval %.0fs' % (time.time() - t0))
    return out

if __name__ == '__main__':
    t0 = time.time(); o = main(); o['time'] = time.time() - t0; json.dump(o, open('res_real.json', 'w'))
    s = o['main_stats']; print('vol', np.round(s['vol'], 3), 'VIX', np.round(s['vix_level'], 1), 'sigma_Q', np.round(s['sigma_Q'], 3), 'VRP ratio', np.round(s['vrp_ratio'], 2), 'dur', np.round(s['duration_days'], 1))
    print('regime VRP', o['regime_vrp']); print('spells', o['turbulent_spells'][:12]); print('time %.0fs' % o['time'])
