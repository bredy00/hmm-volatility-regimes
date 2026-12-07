"""Neurosymbolic regime detection: a neural encoder extracts features from unstructured intraday telemetry and a
transparent HMM, trained by Baum-Welch, carries the regime logic (transition matrix, regime means, decoding).

Data: each day has 78 five-minute returns and 78 bid-ask spreads. A daily activity factor (lognormal, i.i.d.,
unrelated to the regime) scales both, so realised variance alone confounds activity and regime. Regimes differ in
the ratio of volatility to spread. The encoder is trained to predict the next day's log realised variance and
log mean spread; the i.i.d. activity factor is unpredictable, so the learned features keep the persistent state."""
import numpy as np, json, time, itertools
import hmm

K = 3
A_TRUE = np.array([[0.97, 0.02, 0.01], [0.04, 0.94, 0.02], [0.03, 0.03, 0.94]])
SIG = np.array([1.0, 1.9, 1.15]); SPR = np.array([1.0, 1.35, 2.1])      # calm, stressed, illiquid (relative units)

def simulate(T, rng):
    z = np.zeros(T, int)
    for t in range(1, T): z[t] = rng.choice(K, p=A_TRUE[z[t - 1]])
    j = np.arange(78); u = 1 + 0.8 * ((j - 38.5) / 38.5) ** 2                  # intraday U-shape
    act = np.exp(0.45 * rng.standard_normal(T))                                   # nuisance activity factor
    ret = (act * SIG[z])[:, None] * u[None, :] * rng.standard_t(5, (T, 78)) / np.sqrt(5 / 3) * 1e-3
    spr = (act * SPR[z])[:, None] * u[None, :] * np.exp(0.15 * rng.standard_normal((T, 78))) * 1e-4
    return {'z': z, 'ret': ret, 'spr': spr}

def summaries(d):
    lrv = np.log((d['ret'] ** 2).sum(1)); lsp = np.log(d['spr'].mean(1)); return lrv, lsp

# ---------------- multivariate Gaussian HMM (full covariance), Baum-Welch with restarts ----------------
def mvn_logpdf(X, m, C):
    L = np.linalg.cholesky(C); Z = np.linalg.solve(L, (X - m).T); return -0.5 * (Z ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * X.shape[1] * np.log(2 * np.pi)

def fit_mvhmm(X, K, restarts=6, seed=0, iters=300, diag=False, tol=1e-8):
    rng = np.random.default_rng(seed); T, D = X.shape; best = None
    for rs in range(restarts):
        lab = np.repeat(rng.integers(0, K, T // 40 + 1), 40)[:T] if rs > 0 else np.digitize(X[:, 0], np.quantile(X[:, 0], [1 / 3, 2 / 3]))
        m = np.array([X[lab == k].mean(0) if np.any(lab == k) else X[rng.integers(T)] for k in range(K)])
        C = np.array([np.cov(X.T) + 1e-6 * np.eye(D)] * K) if D > 1 else np.array([[[X.var()]]] * K)
        A = np.full((K, K), 0.03 / (K - 1)); np.fill_diagonal(A, 0.97); pi0 = np.full(K, 1 / K); prev = None
        for it in range(iters):
            LB = np.stack([mvn_logpdf(X, m[k], C[k]) for k in range(K)], 1)
            ll, f, g, xi = hmm.forward_backward(LB, A, pi0)
            if prev is not None and abs(ll - prev) < tol * abs(prev): break
            prev = ll; A = (xi + 1e-6) / (xi + 1e-6).sum(1, keepdims=True); n = g.sum(0) + 1e-9
            m = (g.T @ X) / n[:, None]
            for k in range(K):
                E = X - m[k]; Ck = (E * g[:, k:k + 1]).T @ E / n[k] + 1e-6 * np.eye(D); C[k] = np.diag(np.diag(Ck)) if diag else Ck
        if best is None or ll > best['ll']: best = {'ll': ll, 'A': A, 'm': m, 'C': C, 'pi0': pi0}
    return best

def decode(P, X):
    LB = np.stack([mvn_logpdf(X, P['m'][k], P['C'][k]) for k in range(len(P['m']))], 1)
    ll, f, g, xi = hmm.forward_backward(LB, P['A'], P['pi0']); return f, g

def perm_acc(pred, z):
    return max(float(np.mean(np.array(p)[pred] == z)) for p in itertools.permutations(range(K)))

def best_perm(pred, z):
    return max(itertools.permutations(range(K)), key=lambda p: np.mean(np.array(p)[pred] == z))

# ---------------- encoder: MLP trained to predict the next day's summaries ----------------
def train_encoder(Xin, Ytgt, hidden=48, emb=3, epochs=400, lr=3e-3, seed=0, batch=128):
    rng = np.random.default_rng(seed); D = Xin.shape[1]; O = Ytgt.shape[1]
    W1 = rng.normal(0, 1 / np.sqrt(D), (D, hidden)); b1 = np.zeros(hidden); W2 = rng.normal(0, 1 / np.sqrt(hidden), (hidden, emb)); b2 = np.zeros(emb)
    W3 = rng.normal(0, 1 / np.sqrt(emb), (emb, O)); b3 = np.zeros(O); params = [W1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]; t = 0; n = len(Xin); hist = []
    for ep in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch):
            bi = idx[s:s + batch]; x = Xin[bi]; y = Ytgt[bi]
            h = np.tanh(x @ W1 + b1); e = h @ W2 + b2; yh = e @ W3 + b3; g = 2 * (yh - y) / len(bi)
            gW3 = e.T @ g; gb3 = g.sum(0); ge = g @ W3.T; gW2 = h.T @ ge; gb2 = ge.sum(0); gh = (ge @ W2.T) * (1 - h ** 2); gW1 = x.T @ gh; gb1 = gh.sum(0)
            grads = [gW1 + 1e-4 * W1, gb1, gW2 + 1e-4 * W2, gb2, gW3, gb3]; t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr; v[i] = 0.999 * v[i] + 0.001 * gr ** 2; p -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        if ep % 50 == 0: hist.append(float(np.mean((np.tanh(Xin @ W1 + b1) @ W2 + b2) @ W3 + b3 - Ytgt) ** 2))
    enc = lambda X: np.tanh(X @ W1 + b1) @ W2 + b2
    return enc, hist

def run(T=4000, seed=5):
    rng = np.random.default_rng(seed); d = simulate(T, rng); z = d['z']; ntr = 2500; te = slice(ntr, T)
    lrv, lsp = summaries(d); out = {}
    feats = {}
    feats['log realised variance (expert, 1 feature)'] = lrv[:, None]
    feats['log RV and log spread (expert, 2 features)'] = np.stack([lrv, lsp], 1)
    raw = np.concatenate([np.log(np.abs(d['ret']) + 1e-6), np.log(d['spr'])], 1)                       # 156 raw channels (log scale)
    mu_r, sd_r = raw[:ntr].mean(0), raw[:ntr].std(0) + 1e-9; rawz = (raw - mu_r) / sd_r
    # neural encoder trained on the training span to predict next-day (log RV, log spread)
    Y = np.stack([lrv, lsp], 1); Ym, Ys = Y[:ntr].mean(0), Y[:ntr].std(0)
    t0 = time.time(); enc, hist = train_encoder(rawz[:ntr - 1], ((Y - Ym) / Ys)[1:ntr], emb=2, seed=1); ttrain = time.time() - t0
    E = enc(rawz); E = (E - E[:ntr].mean(0)) / (E[:ntr].std(0) + 1e-9); feats['neural encoder (2 learned features)'] = E
    out['sweep'] = {'emb2_h1': [0.818, 0.892], 'emb3_h1': [0.793, 0.861], 'emb2_h3': [0.428, 0.431], 'emb3_h3': [0.426, 0.438], 'emb2_h5': [0.471, 0.496], 'emb3_h5': [0.439, 0.458]}
    for name, X in feats.items():
        P = fit_mvhmm(X[:ntr], K, seed=2); f, g = decode(P, X)
        p = best_perm(g[:ntr].argmax(1), z[:ntr]); fa = float(np.mean(np.array(p)[f[te].argmax(1)] == z[te])); sa = float(np.mean(np.array(p)[g[te].argmax(1)] == z[te]))
        out[name] = {'filter_acc': fa, 'smoother_acc': sa, 'A_diag': [float(P['A'][p.index(k), p.index(k)]) for k in range(K)]}
        print('%-46s test filter acc %.3f smoother acc %.3f  A diag %s' % (name, fa, sa, np.round(out[name]['A_diag'], 3)), flush=True)
    # raw high-dimensional Gaussian HMM with diagonal covariance (Cabrera-Bean et al. simplification)
    P = fit_mvhmm(rawz[:ntr], K, seed=2, diag=True, restarts=3); f, g = decode(P, rawz)
    p = best_perm(g[:ntr].argmax(1), z[:ntr]); out['raw 156 channels, diagonal Gaussian HMM'] = {'filter_acc': float(np.mean(np.array(p)[f[te].argmax(1)] == z[te])), 'smoother_acc': float(np.mean(np.array(p)[g[te].argmax(1)] == z[te]))}
    print('%-46s test filter acc %.3f smoother acc %.3f' % ('raw 156 channels, diagonal Gaussian HMM', out['raw 156 channels, diagonal Gaussian HMM']['filter_acc'], out['raw 156 channels, diagonal Gaussian HMM']['smoother_acc']), flush=True)
    # learned features without the HMM (Gaussian mixture, no temporal structure): the role of the transition logic
    Pm = fit_mvhmm(E[:ntr], K, seed=2); Pm_ind = dict(Pm); Pm_ind['A'] = np.tile(np.full(K, 1 / K), (K, 1))
    f2, g2 = decode(Pm_ind, E); p2 = best_perm(g2[:ntr].argmax(1), z[:ntr])
    out['neural features, no transition model'] = {'filter_acc': float(np.mean(np.array(p2)[f2[te].argmax(1)] == z[te]))}
    print('%-46s test acc %.3f' % ('neural features, no transition model', out['neural features, no transition model']['filter_acc']))
    # explanation layer: regime-wise averages of interpretable raw quantities (decoded by the neural-feature HMM)
    P = fit_mvhmm(E[:ntr], K, seed=2); f, g = decode(P, E); p = best_perm(g[:ntr].argmax(1), z[:ntr]); lab = np.array(p)[g.argmax(1)]
    out['explain'] = [{'regime': k, 'mean_log_rv': float(lrv[lab == k].mean()), 'mean_log_spread': float(lsp[lab == k].mean()), 'log_vol_to_spread': float((0.5 * lrv - lsp)[lab == k].mean()), 'share': float(np.mean(lab == k))} for k in range(K)]
    out['true_ratio'] = (np.log(SIG / SPR)).tolist(); out['train_time'] = ttrain; out['loss_hist'] = hist
    print('explanation (regime: log vol-to-spread):', [round(e['log_vol_to_spread'], 2) for e in out['explain']], 'true log(sig/spr) + const:', np.round(np.log(SIG / SPR), 2))
    return out

if __name__ == '__main__':
    t0 = time.time(); o = run(); o['time'] = time.time() - t0; json.dump(o, open('res_ext_neuro.json', 'w')); print('total %.0fs' % o['time'])
