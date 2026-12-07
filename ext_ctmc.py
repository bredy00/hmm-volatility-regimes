"""Baum-Welch on irregular ticks: a continuous-time regime chain with generator G, regime tick intensities nu and
regime volatilities sigma (per unit time). Between ticks the latent chain evolves without arrivals, so
    p(next tick after Delta, regime b | regime a) = [exp((G - diag nu) Delta)]_{ab} nu_b   (a marked MMPP),
and the tick return is N(-sigma_b^2 Delta / 2, sigma_b^2 Delta). The E-step uses end-point conditioned occupation
times and jump counts from Van Loan integrals computed in the eigenbasis; the M-step is closed form:
    G_kl = E[jumps k->l] / E[time in k],  nu_k = E[ticks in k] / E[time in k],  sigma_k^2 = E[sum r^2/Delta | k] / E[ticks in k].
Multiple sessions (days) are independent sequences (multiple-sequence Baum-Welch)."""
import numpy as np, json, time
from scipy.linalg import expm
import hmm

def simulate_sessions(G, nu, sig, n_sess, length, rng):
    K = len(nu); out = []
    for _ in range(n_sess):
        t = 0.0; z = rng.choice(K, p=np.full(K, 1 / K)); ticks = []; t_switch = t + rng.exponential(1 / -G[z, z]); iv = 0.0; last = 0.0
        while True:
            dt = rng.exponential(1 / nu[z])
            if t + dt < t_switch:
                t += dt; iv += sig[z] ** 2 * dt
                if t > length: break
                ticks.append((t, t - last, -0.5 * iv + np.sqrt(iv) * rng.standard_normal(), z)); last = t; iv = 0.0
            else:
                iv += sig[z] ** 2 * (t_switch - t); t = t_switch
                p = np.maximum(G[z], 0); p[z] = 0; z = rng.choice(K, p=p / p.sum()); t_switch = t + rng.exponential(1 / -G[z, z])
                if t > length: break
        a = np.array(ticks); out.append({'t': a[:, 0], 'dt': a[:, 1], 'r': a[:, 2], 'z': a[:, 3].astype(int)})
    return out

def eig_parts(Q):
    d, V = np.linalg.eig(Q); W = np.linalg.inv(V); return d, V, W

def J_matrix(d, Delta):
    """J[i, m, n] = int_0^Delta exp(d_m s) exp(d_n (Delta - s)) ds for each interval i."""
    D = Delta[:, None, None]; dm = d[None, :, None]; dn = d[None, None, :]; diff = dm - dn
    with np.errstate(divide='ignore', invalid='ignore'):
        J = (np.exp(dm * D) - np.exp(dn * D)) / diff
    same = np.abs(diff) < 1e-10
    return np.where(same, D * np.exp(dm * D), J)

def fit_mmpp(sessions, K, G0, nu0, sig0, iters=60, use_arrivals=True, tol=1e-7, verbose=False):
    G, nu, sig = G0.copy(), nu0.copy(), sig0.copy(); hist = []
    for it in range(iters):
        Q = G - np.diag(nu) if use_arrivals else G.copy()
        d, V, W = eig_parts(Q); R = np.zeros(K); Ncnt = np.zeros((K, K)); arr = np.zeros(K); s2 = np.zeros(K); ll = 0.0; gam_all = []
        for S in sessions:
            dt, r = S['dt'], S['r']; n = len(r)
            E = np.real(np.einsum('am,im,mb->iab', V, np.exp(d[None, :] * dt[:, None]), W))        # exp(Q dt_i)
            sd = sig[None, :] * np.sqrt(dt[:, None])
            em = np.exp(-0.5 * ((r[:, None] + 0.5 * sd ** 2) / sd) ** 2) / sd * (nu[None, :] if use_arrivals else 1.0)
            alpha = np.empty((n, K)); c = np.empty(n); prev = np.full(K, 1 / K)
            for i in range(n):
                a = (prev @ E[i]) * em[i]; c[i] = a.sum(); alpha[i] = a / c[i]; prev = alpha[i]
            ll += np.log(c).sum(); beta = np.empty((n, K)); beta[-1] = 1.0
            for i in range(n - 2, -1, -1): beta[i] = (E[i + 1] @ (em[i + 1] * beta[i + 1])) / c[i + 1]
            gam = alpha * beta; gam_all.append(gam)
            # interval statistics: start law alpha_{i-1} (prior for i = 0), end weights w = em_i beta_i / c_i
            start = np.vstack([np.full(K, 1 / K), alpha[:-1]]); w = em * beta / c[:, None]
            u = np.real(start @ V).astype(complex); u = start @ V; v = (W @ w.T).T                # (n, K) in the eigenbasis
            Jm = J_matrix(d, dt)
            Amk = u[:, :, None] * W[None, :, :]; Bln = V[None, :, :] * v[:, None, :]           # (n, m, k), (n, l, n')
            Sk = np.real(np.einsum('imk,imn,iln->kl', Amk, Jm, Bln))                            # summed over intervals
            R += np.diag(Sk); Ncnt += Sk * G * (1 - np.eye(K)); arr += gam.sum(0); s2 += (gam * (r[:, None] ** 2 / dt[:, None])).sum(0)
        hist.append(ll)
        Gn = Ncnt / np.maximum(R[:, None], 1e-12); np.fill_diagonal(Gn, 0); np.fill_diagonal(Gn, -Gn.sum(1)); G = Gn
        if use_arrivals: nu = arr / np.maximum(R, 1e-12)
        sig = np.sqrt(np.maximum(s2 / np.maximum(arr, 1e-12), 1e-14))
        if it > 2 and abs(hist[-1] - hist[-2]) < tol * abs(hist[-2]): break
        if verbose: print(it, ll, np.round(-1 / np.diag(G), 2), np.round(nu, 3), np.round(sig, 5))
    o = np.argsort(sig); G = G[np.ix_(o, o)]; nu = nu[o]; sig = sig[o]
    return {'G': G, 'nu': nu, 'sig': sig, 'll': hist[-1], 'iters': len(hist), 'gam': [g[:, o] for g in gam_all]}

def run(seed=3, n_sess=20, length=390.0):
    rng = np.random.default_rng(seed)
    G = np.array([[-1 / 30, 1 / 30], [1 / 10, -1 / 10]]); nu = np.array([2.0, 8.0]); sig = np.array([0.0005, 0.0012])   # minutes
    S = simulate_sessions(G, nu, sig, n_sess, length, rng); z = np.concatenate([s['z'] for s in S]); out = {'n_ticks': int(len(z)), 'true': {'dur': (-1 / np.diag(G)).tolist(), 'nu': nu.tolist(), 'sig': sig.tolist()}}
    G0 = np.array([[-1 / 15, 1 / 15], [1 / 15, -1 / 15]]); nu0 = np.array([3.0, 6.0]); sig0 = np.array([0.0004, 0.0015])
    for name, ua in (('marked MMPP (time stamps, arrivals, returns)', True), ('CT-HMM (time stamps, returns)', False)):
        t0 = time.time(); f = fit_mmpp(S, 2, G0, nu0, sig0, use_arrivals=ua); acc = float(np.mean(np.concatenate(f['gam']).argmax(1) == z))
        out[name] = {'dur': (-1 / np.diag(f['G'])).tolist(), 'nu': f['nu'].tolist() if ua else None, 'sig': f['sig'].tolist(), 'acc': acc, 'iters': f['iters'], 'time': time.time() - t0}
        print('%-46s durations %s nu %s sig %s acc %.3f (%d it, %.1fs)' % (name, np.round(out[name]['dur'], 1), np.round(f['nu'], 2) if ua else '-', np.round(f['sig'], 5), acc, f['iters'], time.time() - t0), flush=True)
    # discrete-time HMM on tick returns, ignoring the time stamps (multiple sequences)
    import ext_msbw as MS
    sdt = np.concatenate([s['r'] for s in S]).std(); seqs = [{'r': s['r'] / sdt} for s in S]      # standardised (variance floor)
    best = None
    for P0 in [hmm.init_vol_quantile('g1', {'r': np.concatenate([q['r'] for q in seqs])}, 2)] + [hmm.init_random('g1', {'r': np.concatenate([q['r'] for q in seqs])}, 2, np.random.default_rng(k)) for k in range(3)]:
        Pq, iq = MS.msbw('g1', seqs, P0)
        if best is None or iq['ll'] > best[1]['ll']: best = (Pq, iq)
    Pd = best[0]; accd = MS.decode_acc('g1', Pd, seqs, [s['z'] for s in S])
    mean_dt = np.mean(np.concatenate([s['dt'] for s in S]))
    out['discrete HMM on ticks (no time stamps)'] = {'dur_minutes': (mean_dt / (1 - np.diag(Pd['A']))).tolist(), 'acc': accd}
    print('%-46s durations(min, at mean spacing) %s acc %.3f' % ('discrete HMM on ticks (no time stamps)', np.round(out['discrete HMM on ticks (no time stamps)']['dur_minutes'], 1), accd))
    # discrete-time HMM on one-minute bars (sum of tick returns per minute), decoded regime mapped back to ticks
    bars, zb = [], []
    for s in S:
        m = np.floor(s['t']).astype(int); nb = int(length); rb = np.bincount(m, weights=s['r'], minlength=nb + 1)[:nb]; bars.append({'r': rb})
    sdb = np.concatenate([b['r'] for b in bars]).std(); bars = [{'r': b['r'] / sdb} for b in bars]; best = None
    for P0 in [hmm.init_vol_quantile('g1', {'r': np.concatenate([b['r'] for b in bars])}, 2)] + [hmm.init_random('g1', {'r': np.concatenate([b['r'] for b in bars])}, 2, np.random.default_rng(k)) for k in range(3)]:
        Pq, iq = MS.msbw('g1', bars, P0)
        if best is None or iq['ll'] > best[1]['ll']: best = (Pq, iq)
    Pb = best[0]
    acc_b = []
    for s, b in zip(S, bars):
        _, _, g, _ = hmm.forward_backward(hmm.log_emis('g1', Pb, b), Pb['A'], Pb['pi0']); m = np.minimum(np.floor(s['t']).astype(int), len(b['r']) - 1); acc_b.append(g.argmax(1)[m] == s['z'])
    out['discrete HMM on 1-minute bars'] = {'dur_minutes': (1 / (1 - np.diag(Pb['A']))).tolist(), 'acc': float(np.mean(np.concatenate(acc_b)))}
    print('%-46s durations(min) %s acc %.3f' % ('discrete HMM on 1-minute bars', np.round(out['discrete HMM on 1-minute bars']['dur_minutes'], 1), out['discrete HMM on 1-minute bars']['acc']))
    return out

if __name__ == '__main__':
    t0 = time.time(); o = run(); o['time'] = time.time() - t0; json.dump(o, open('res_ext_ctmc.json', 'w')); print('total %.0fs' % o['time'])
