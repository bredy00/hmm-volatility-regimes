"""Markov-modulated Black-Scholes / Merton model under the pricing measure.

Regime generator G (KxK), regime volatilities sig (K,), optional regime jump intensities lam (K,) with
Gaussian log-jumps N(mJ, sJ^2). Interest rate and dividends are zero; prices are per unit forward.
Conditionally on the regime path the log-price has independent increments, so
    E[exp(iu X_T) | Z_0 ~ pi] = pi^T exp(T (G + diag(kappa(u)))) 1,
kappa_k(u) = -0.5 sig_k^2 (iu + u^2) + lam_k (exp(iu mJ - 0.5 u^2 sJ^2) - 1 - iu mbar).
"""
import numpy as np
from scipy.linalg import expm
from scipy.special import ndtr

def kappa(u, sig, lam=None, mJ=0.0, sJ=0.0):
    u = np.asarray(u, dtype=complex)[:, None]; s2 = (np.asarray(sig) ** 2)[None, :]
    k = -0.5 * s2 * (1j * u + u * u)
    if lam is not None:
        mbar = np.exp(mJ + 0.5 * sJ ** 2) - 1
        k = k + np.asarray(lam)[None, :] * (np.exp(1j * u * mJ - 0.5 * u * u * sJ ** 2) - 1 - 1j * u * mbar)
    return k  # (len(u), K)

def cf_matrix(u, T, G, sig, lam=None, mJ=0.0, sJ=0.0):
    """Regime-conditional characteristic functions: (len(u), K) matrix with entry [n, i] = E_i[exp(i u_n X_T)]."""
    kap = kappa(u, sig, lam, mJ, sJ); K = len(sig); out = np.empty((len(kap), K), dtype=complex); one = np.ones(K)
    for n in range(len(kap)):
        out[n] = expm(T * (G + np.diag(kap[n]))) @ one
    return out

def cumulants(T, G, sig, lam=None, mJ=0.0, sJ=0.0, pi=None):
    """Mean and variance of X_T (for the COS truncation range), from the stationary-ish average of regime variances."""
    K = len(sig); pi = np.full(K, 1.0 / K) if pi is None else pi
    v = np.asarray(sig) ** 2 + (0 if lam is None else np.asarray(lam) * (mJ ** 2 + sJ ** 2))
    vmax = v.max(); c2 = vmax * T; c1 = -0.5 * float(pi @ v) * T
    return c1, c2

def cos_put_prices(cfvals, a, b, K_strikes, w=None):
    """COS prices of puts with strikes K (forward = 1) from CF values phi(u_k), u_k = k pi/(b-a), range [a,b] for X_T."""
    N = len(cfvals); k = np.arange(N); u = k * np.pi / (b - a)
    base = (cfvals * np.exp(-1j * u * a)).real; base[0] *= 0.5
    out = np.empty(len(K_strikes))
    for j, Kj in enumerate(K_strikes):
        x = -np.log(Kj); lo = x + a; hi = min(0.0, x + b)     # payoff region y=log(S_T/K) in [x+a, 0]
        if hi <= lo: out[j] = 0.0; continue
        c, d = lo - (x + a), hi - (x + a)                       # relative to the interval start
        uk = u
        with np.errstate(divide='ignore', invalid='ignore'):
            chi = (np.cos(uk * d) * np.exp(hi) - np.cos(uk * c) * np.exp(lo) + uk * np.sin(uk * d) * np.exp(hi) - uk * np.sin(uk * c) * np.exp(lo)) / (1 + uk ** 2)
            psi = np.where(k == 0, d - c, (np.sin(uk * d) - np.sin(uk * c)) / np.where(k == 0, 1, uk))
        Vk = 2.0 / (b - a) * Kj * (psi - chi)
        out[j] = float(base @ Vk)
    return np.maximum(out, 0.0)

def bs_call(F, K, T, sig):
    sd = sig * np.sqrt(T); d1 = (np.log(F / K) + 0.5 * sd ** 2) / sd; return F * ndtr(d1) - K * ndtr(d1 - sd)

def implied_vol(price_call, K, T, F=1.0):
    """Vectorised bisection for Black-Scholes implied volatility of calls (forward F, zero rates)."""
    K = np.asarray(K, float); p = np.asarray(price_call, float); lo = np.full_like(K, 1e-4); hi = np.full_like(K, 4.0)
    intrinsic = np.maximum(F - K, 0)
    for _ in range(80):
        mid = 0.5 * (lo + hi); up = bs_call(F, K, T, mid) > p; hi = np.where(up, mid, hi); lo = np.where(up, lo, mid)
    iv = 0.5 * (lo + hi); iv[p <= intrinsic + 1e-12] = np.nan
    return iv

def smile(pi, T, G, sig, Ks, lam=None, mJ=0.0, sJ=0.0, N=256, L=12.0):
    """Implied-vol smile for a regime belief pi (state condition vector) and strikes Ks; also returns regime price vectors."""
    c1, c2 = cumulants(T, G, sig, lam, mJ, sJ, pi); a = c1 - L * np.sqrt(c2); b = c1 + L * np.sqrt(c2)
    u = np.arange(N) * np.pi / (b - a); CF = cf_matrix(u, T, G, sig, lam, mJ, sJ)          # (N, K)
    K_reg = len(sig); puts_reg = np.stack([cos_put_prices(CF[:, i], a, b, Ks) for i in range(K_reg)], 1)  # (nK, K)
    puts = puts_reg @ pi; calls = puts + 1.0 - np.asarray(Ks)                                   # put-call parity, F = 1
    return implied_vol(calls, Ks, T), calls, puts_reg

def int_expm(G, tau):
    """int_0^tau exp(G s) ds via the augmented matrix exponential."""
    K = G.shape[0]; M = np.zeros((2 * K, 2 * K)); M[:K, :K] = G * tau; M[:K, K:] = np.eye(K) * tau
    return expm(M)[:K, K:]

def model_vix2(pi, G, sig, lam=None, mJ=0.0, sJ=0.0, tau=30 / 365):
    """Risk-neutral 30-day variance (VIX^2) for regime belief pi."""
    v = np.asarray(sig) ** 2
    if lam is not None: v = v + 2 * np.asarray(lam) * (np.exp(mJ + 0.5 * sJ ** 2) - 1 - mJ)
    return (np.atleast_2d(pi) @ int_expm(G, tau) @ v) / tau

def q_variances_from_vix(vix_levels, G, tau=30 / 365):
    """Regime implied variances sigma_Q^2 such that the model VIX in a known regime k equals vix_levels[k] (decimal)."""
    M = int_expm(G, tau); return np.linalg.solve(M, tau * np.asarray(vix_levels) ** 2)

def expected_rv(pi, A, m2, h=21, ann=252):
    """E[ sum_{j=1..h} r_{t+j}^2 | pi_t ] * ann/h for a discrete-time HMM with regime second moments m2."""
    pi = np.atleast_2d(pi); acc = np.zeros(pi.shape[0]); p = pi.copy()
    for _ in range(h):
        p = p @ A; acc += p @ m2
    return acc * ann / h

def generator_from_A(A, dt=1 / 252):
    return (A - np.eye(A.shape[0])) / dt
