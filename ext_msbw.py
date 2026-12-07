"""Multiple-sequence Baum-Welch (Cabrera-Bean et al. 2025) versus one long sequence and naive concatenation."""
import numpy as np, json, time, sys
import hmm

def msbw(model, seqs, P0, iters=300, tol=1e-8):
    """E-step per independent sequence; M-step pools expected counts and weighted moments; pi0 from sequence starts."""
    P = P0; hist = []
    for it in range(iters):
        gams, xis, ll = [], np.zeros_like(P['A']), 0.0; starts = np.zeros(len(P['pi0']))
        for d in seqs:
            l, f, g, x = hmm.forward_backward(hmm.log_emis(model, P, d), P['A'], P['pi0'])
            ll += l; gams.append(g); xis += x; starts += g[0]
        hist.append(ll)
        if it > 0 and abs(hist[-1] - hist[-2]) < tol * abs(hist[-2]): break
        cat = {k: np.concatenate([d[k] for d in seqs]) for k in seqs[0]}
        Pn = hmm.m_step(model, cat, np.vstack(gams), xis)
        Pn['pi0'] = np.maximum(starts / starts.sum(), 1e-8); Pn['pi0'] /= Pn['pi0'].sum()
        P = Pn
    P, o = hmm.reorder(model, P)
    return P, {'ll': hist[-1], 'iters': len(hist)}

def decode_acc(model, P, seqs, zs):
    acc = []
    for d, z in zip(seqs, zs):
        _, _, g, _ = hmm.forward_backward(hmm.log_emis(model, P, d), P['A'], P['pi0']); acc.append(g.argmax(1) == z)
    return float(np.mean(np.concatenate(acc)))

def simulate_seqs(P, N, T, rng):
    seqs, zs = [], []
    for _ in range(N):
        s = hmm.simulate('g1', P, T, rng); seqs.append({'r': s['r']}); zs.append(s['z'])
    return seqs, zs

def study(total=20000, Ts=(20000, 2000, 500, 100, 50, 20), reps=8, seed=1):
    P = {'A': np.array([[0.985, 0.012, 0.003], [0.02, 0.97, 0.01], [0.01, 0.04, 0.95]]), 'pi0': np.array([0.80, 0.15, 0.05]),
         'mu': np.array([0.0006, 0.0, -0.0015]), 's': np.array([0.006, 0.012, 0.028])}
    rng = np.random.default_rng(seed); out = {}
    for T in Ts:
        N = total // T; rows = {'msbw': [], 'concat': []}
        for rep in range(reps):
            seqs, zs = simulate_seqs(P, N, T, rng)
            cat = {'r': np.concatenate([d['r'] for d in seqs])}; zc = np.concatenate(zs)
            P0 = hmm.init_vol_quantile('g1', cat, 3)
            Pm, im = msbw('g1', seqs, P0)
            Pc, ic = hmm.baum_welch('g1', cat, P0, iters=300)
            for name, Pf in (('msbw', Pm), ('concat', Pc)):
                rows[name].append({'vol_err': float(np.sqrt(np.mean((Pf['s'] / P['s'] - 1) ** 2))), 'stay_err': float(np.sqrt(np.mean((np.diag(Pf['A']) - np.diag(P['A'])) ** 2))),
                                   'pi0_err': float(np.abs(Pf['pi0'] - P['pi0']).sum() / 2), 'acc': decode_acc('g1', Pf, seqs, zs),
                                   'occ_rare': float(np.mean(zc == 2))})
        out[T] = {name: {k: float(np.median([r[k] for r in v])) for k in v[0]} for name, v in rows.items()}; out[T]['N'] = N
        print('T=%5d N=%4d | MSBW vol %.3f stay %.4f pi0(TV) %.3f acc %.3f | concat vol %.3f stay %.4f pi0(TV) %.3f acc %.3f' % (
            T, N, out[T]['msbw']['vol_err'], out[T]['msbw']['stay_err'], out[T]['msbw']['pi0_err'], out[T]['msbw']['acc'],
            out[T]['concat']['vol_err'], out[T]['concat']['stay_err'], out[T]['concat']['pi0_err'], out[T]['concat']['acc']), flush=True)
    return out

def real_years():
    """Treat each calendar year 1990-2022 as an independent sequence (33 sequences) and compare with one long sequence."""
    import exp_trade as X
    dates, r, vix, y, ylag = X.load(); years = np.array([d[:4] for d in dates]); seqs = []
    for yr in sorted(set(years)):
        m = years == yr; seqs.append({'r': r[m], 'y': y[m], 'ylag': ylag[m]})
    dv = {'r': r, 'y': y, 'ylag': ylag}
    Pl, il = hmm.fit_best('var', dv, 3, restarts=6, seed=3)
    best = None
    for P0 in [Pl, hmm.init_vol_quantile('var', dv, 3)]:
        Pm, im = msbw('var', seqs, P0)
        if best is None or im['ll'] > best[1]['ll']: best = (Pm, im)
    Pm, im = best; sl, sm = hmm.stats_of('var', Pl), hmm.stats_of('var', Pm)
    res = {'n_seq': len(seqs), 'long': {'vol': sl['vol'].tolist(), 'vix': (np.exp(sl['ybar']) * 100).tolist(), 'dur': (1 / (1 - np.diag(Pl['A']))).tolist(), 'll': il['ll']},
           'msbw': {'vol': sm['vol'].tolist(), 'vix': (np.exp(sm['ybar']) * 100).tolist(), 'dur': (1 / (1 - np.diag(Pm['A']))).tolist(), 'll': im['ll'], 'pi0': Pm['pi0'].tolist()}}
    print('real data, 33 yearly sequences:', json.dumps({k: {kk: np.round(vv, 3).tolist() if isinstance(vv, list) else round(vv, 1) for kk, vv in v.items()} if isinstance(v, dict) else v for k, v in res.items()}))
    return res

if __name__ == '__main__':
    t0 = time.time(); o = {'sim': study(), 'real': real_years()}; o['time'] = time.time() - t0
    json.dump(o, open('res_ext_msbw.json', 'w')); print('time %.0fs' % o['time'])
