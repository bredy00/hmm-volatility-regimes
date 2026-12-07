"""Forward-looking (option-implied) Wasserstein filter vs backward-looking return filters, in a simulated market where
option prices reveal the market's regime through the 21-day risk-neutral distribution of the log-return."""
import numpy as np, json, time
import hmm, wasserstein as W
from exp_sim import P3

def implied_templates(sQ_daily, A, n=21, N=200000, seed=0, u=None):
    rng = np.random.default_rng(seed); K = len(sQ_daily); out = np.empty((K, len(u)))
    for k in range(K):
        z = np.full(N, k); x = np.zeros(N); cum = np.cumsum(A, 1)
        for _ in range(n):
            z = (rng.random(N)[:, None] > cum[z]).sum(1); s = sQ_daily[z]; x += -0.5 * s ** 2 + s * rng.standard_normal(N)
        out[k] = np.quantile(x, u)
    return out

def gibbs_forward(score, A, pi0):
    return W._gibbs_filter(score, A, pi0)

def detection_delay(post, z):
    """Mean number of days after a regime switch until the filter puts more than 1/2 on the new regime."""
    sw = np.where(np.diff(z) != 0)[0] + 1; d = []
    for s in sw:
        new = z[s]; e = s
        while e < len(z) and z[e] == new and post[e, new] <= 0.5: e += 1
        if e < len(z) and z[e] == new: d.append(e - s)
    return float(np.mean(d)) if d else np.nan, len(d)

def run(T=12000, seed=7, ratio=(1.30, 1.15, 0.92), scale_noise=0.05, q_noise=0.02):
    rng = np.random.default_rng(seed); A = P3['A']; u = np.linspace(0.05, 0.95, 19)
    sQ = P3['s'] * np.array(ratio); Tm = implied_templates(sQ, A, u=u)
    z = np.empty(T, int); z[0] = 0
    for t in range(1, T): z[t] = rng.choice(3, p=A[z[t - 1]])
    r = P3['mu'][z] + P3['s'][z] * rng.standard_normal(T)
    q_obs = Tm[z] * np.exp(scale_noise * rng.standard_normal(T))[:, None] + q_noise * np.abs(Tm[z]) * rng.standard_normal((T, len(u)))
    tr = slice(0, T // 2); te = slice(T // 2, T); out = {'T': T, 'ratio': list(ratio)}
    # backward-looking: Gaussian HMM on returns (fitted on the first half)
    Pg, _ = hmm.fit_best('g1', {'r': r[tr]}, 3, restarts=4, seed=1)
    _, fg, _ = hmm.filter_only(hmm.log_emis('g1', Pg, {'r': r}), Pg['A'], Pg['pi0'])
    # forward-looking: W2 between observed implied quantiles and regime templates (quantile matching), temperature tuned on train half
    W2 = np.stack([np.mean((q_obs - Tm[k]) ** 2, 1) for k in range(3)], 1)
    best = None
    for lam in np.geomspace(0.1, 1e4, 30) / np.median(W2):
        f = gibbs_forward(-lam * W2[tr], A, np.full(3, 1 / 3)); a = np.mean(f.argmax(1) == z[tr])
        if best is None or a > best[0]: best = (a, lam)
    fw = gibbs_forward(-best[1] * W2, A, np.full(3, 1 / 3))
    # implied-vol-only kernel: W2 between centred Gaussians N(0, v) is (sqrt v - sqrt w)^2 -> kernel on the implied sd
    sd_obs = (q_obs[:, -1] - q_obs[:, 0]) / (2 * 1.6449); sd_k = (Tm[:, -1] - Tm[:, 0]) / (2 * 1.6449)
    W2v = (sd_obs[:, None] - sd_k[None, :]) ** 2; bestv = None
    for lam in np.geomspace(0.1, 1e4, 30) / np.median(W2v):
        f = gibbs_forward(-lam * W2v[tr], A, np.full(3, 1 / 3)); a = np.mean(f.argmax(1) == z[tr])
        if bestv is None or a > bestv[0]: bestv = (a, lam)
    fv = gibbs_forward(-bestv[1] * W2v, A, np.full(3, 1 / 3))
    # combined: Gaussian return likelihood + forward Wasserstein score
    comb = hmm.log_emis('g1', Pg, {'r': r}) - best[1] * W2; fc = gibbs_forward(comb, A, np.full(3, 1 / 3))
    for name, post in (('returns (Gaussian HMM)', fg), ('implied distribution (W2)', fw), ('implied vol only', fv), ('returns + implied (W2)', fc)):
        dl, n = detection_delay(post[te], z[te])
        out[name] = {'acc': float(np.mean(post[te].argmax(1) == z[te])), 'delay': dl, 'switches': n}
        print('%-28s acc %.3f, mean detection delay %.2f days (%d switches)' % (name, out[name]['acc'], dl, n))
    out['templates_sd'] = sd_k.tolist(); out['lam'] = float(best[1])
    out['series'] = {'z': z[te][:600].tolist(), 'pg': fg[te][:600, 2].round(3).tolist(), 'pw': fw[te][:600, 2].round(3).tolist(), 'pc': fc[te][:600, 2].round(3).tolist()}
    return out

if __name__ == '__main__':
    t0 = time.time(); o = run(); o['time'] = time.time() - t0; json.dump(o, open('res_fwd.json', 'w')); print('time %.0fs' % o['time'])
