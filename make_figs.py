import json, os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.ticker import NullFormatter
os.makedirs('tex/figures', exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 6.8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'lines.linewidth': 1.1, 'axes.linewidth': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'legend.framealpha': 0.9, 'legend.edgecolor': '0.8', 'legend.fancybox': False, 'axes.grid': True, 'grid.color': '0.88', 'grid.linewidth': 0.5,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
C = ['#1f5fa8', '#c0392b', '#2e7d4f', '#7d3c98', '#b9770e', '#138496', '#6e5a2f']; REG = ['#c7dcef', '#fde2b7', '#f4b6b0']
J = lambda f: json.load(open(f)); W = 6.3
def save(fig, n): fig.savefig(f'tex/figures/{n}.pdf'); plt.close(fig); print('wrote', n)
import datetime as dt
def todate(s): return np.array([dt.date.fromisoformat(x) for x in s])

# ---------- Figure 1: real-data regimes
R = J('res_real.json'); S = R['series']; d = todate(S['dates']); vit = np.array(S['viterbi'])
fig, ax = plt.subplots(3, 1, figsize=(W, 4.3), sharex=True, gridspec_kw={'height_ratios': [1.2, 1, 0.7]})
def shade(a):
    for k in range(3):
        m = vit == k; a.fill_between(d, 0, 1, where=m, transform=a.get_xaxis_transform(), color=REG[k], lw=0, step='mid')
for a in ax: shade(a); a.grid(False)
ax[0].plot(d, S['logS'], color='k', lw=0.7); ax[0].set_ylabel('log S&P 500'); ax[0].set_title('(a) S&P 500 with the most likely regime path (Viterbi): calm, normal, turbulent')
ax[1].plot(d, S['vix'], color='k', lw=0.6); ax[1].set_ylabel('VIX'); ax[1].set_title('(b) VIX')
ax[2].plot(d, S['p_turb'], color=C[1], lw=0.6); ax[2].set_ylim(0, 1); ax[2].set_ylabel('$P$(turbulent)'); ax[2].set_title('(c) smoothed probability of the turbulent regime')
ax[2].xaxis.set_major_locator(mdates.YearLocator(4)); ax[2].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
from matplotlib.patches import Patch
ax[0].legend(handles=[Patch(color=REG[k], label=l) for k, l in enumerate(['calm', 'normal', 'turbulent'])], loc='upper left', ncol=3)
fig.tight_layout(h_pad=0.4); save(fig, 'fig_real_regimes')

# ---------- Figure 2: signature dependency
rows = [json.loads(l) for l in open('res_sigdep_grid.jsonl')]; FS = J('res_sigdep_filter.json')
fig, ax = plt.subplots(1, 3, figsize=(W, 2.15))
ps = [0.75, 0.95, 0.98, 0.995]; xlab = ['i.i.d.', '0.95', '0.98', '0.995']
for j, (s2, c) in enumerate([(0.20, C[0]), (0.35, C[1])]):
    sub = {r['params']['p_stay'][0]: r for r in rows if abs(r['params']['sig'][1] - s2) < 1e-9}
    for kind, ls, mk in (('markov', '-', 'o'), ('sig10', ':', 's'), ('belief', '--', '^')):
        ax[0].semilogy(range(4), [sub[p][kind]['price_rmse'] * 1e4 for p in ps], color=c, ls=ls, marker=mk, ms=3, label=f"{ {'markov':'price only','sig10':'signature (10 d)','belief':'belief'}[kind]}, $\\sigma_2/\\sigma_1={s2/0.10:.1f}$")
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(xlab); ax[0].set(xlabel='calm-regime stay probability', ylabel='value error (bp)', title='(a) error in the state-dependent value'); ax[0].legend(fontsize=5.4, loc='upper left')
o = [f for f in FS if f['p1'] == 0.98][0]; Ls = [5, 10, 20, 40, 80]
for key, lab, c, ls in (('rv', 'RV only (level 2)', C[0], ':'), ('rv_tw', 'RV + time-weighted RV (level 3)', C[2], '--'), ('shuffle', '+ shuffle powers', C[1], '-')):
    ax[1].plot(Ls, [o[f'L{L}'][key] for L in Ls], color=c, ls=ls, marker='o', ms=3, label=lab)
ax[1].axhline(o['ewma_best'], color='k', lw=0.6, ls=':'); ax[1].text(42, o['ewma_best'] + 0.02, 'best EWMA of $r^2$', fontsize=6)
ax[1].set_xscale('log'); ax[1].set_xticks(Ls); ax[1].set_xticklabels([str(L) for L in Ls]); ax[1].xaxis.set_minor_formatter(NullFormatter())
ax[1].set(xlabel='signature window $L$ (days)', ylabel='out-of-sample $R^2$', title='(b) signatures recover the filter'); ax[1].set_ylim(0, 1); ax[1].legend(fontsize=5.6, loc='lower left')
for f, c in zip(FS, [C[0], C[2], C[1]]):
    g = np.array(f['gap']); ax[2].semilogy(np.arange(1, len(g) + 1), np.maximum(g, 1e-12), color=c, label=f"stay {f['p1']}: forgets in {f['forget_days_1e-3']} d")
    ax[2].semilogy(np.arange(1, 241), f['tau'] ** np.arange(1, 241), color=c, ls=':', lw=0.8)
ax[2].set_xlim(0, 60); ax[2].set_ylim(1e-8, 1.5); ax[2].set(xlabel='days', ylabel='median $|\\pi_t-\\pi_t^\\prime|$', title='(c) filter forgetting vs Birkhoff bound (dotted)'); ax[2].legend(fontsize=5.6, loc='upper right')
fig.tight_layout(w_pad=1.0); save(fig, 'fig_sigdep')

# ---------- Figure 3: forward-looking filter
FN = J('res_fwd_noise.json'); sr = FN['series']; z = np.array(sr['z']); tt = np.arange(len(z))
fig, ax = plt.subplots(1, 2, figsize=(W, 2.1), gridspec_kw={'width_ratios': [1.6, 1]})
ax[0].fill_between(tt, 0, 1, where=z == 2, color=REG[2], lw=0, step='mid', label='true turbulent regime')
ax[0].plot(tt, sr['pg'], color=C[0], lw=0.8, label='returns only'); ax[0].plot(tt, sr['pw'], color=C[2], lw=0.8, ls='--', label='implied distribution ($W_2$)')
ax[0].plot(tt, sr['pc'], color=C[1], lw=0.9, label='returns + implied'); ax[0].set_ylim(0, 1); ax[0].set_xlim(0, 600)
ax[0].set(xlabel='trading day (test sample)', ylabel='$P$(turbulent)', title='(a) filters at implied-noise level 0.30'); ax[0].legend(fontsize=5.8, loc='upper right', ncol=2)
noise = ['0.05', '0.15', '0.3', '0.5']
for name, c, mk in (('returns (Gaussian HMM)', C[0], 'o'), ('implied distribution (W2)', C[2], 's'), ('returns + implied (W2)', C[1], '^')):
    ax[1].plot([float(n) for n in noise], [FN[n][name]['delay'] for n in noise], color=c, marker=mk, ms=3.5, label=name.replace('W2', '$W_2$'))
ax[1].set(xlabel='noise in implied distributions', ylabel='mean detection delay (days)', title='(b) speed of regime detection'); ax[1].legend(fontsize=5.8, loc='upper left')
fig.tight_layout(w_pad=1.0); save(fig, 'fig_forward')

# ---------- Figure 4: trading
TR = J('res_trade_real.json'); s = TR['series']; d = todate(s['dates']); cum = s['cum']
fig, ax = plt.subplots(1, 2, figsize=(W, 2.2))
for k, c, ls in (('always short', 'k', '-'), ('HMM regime filter', C[1], '-'), ('HAR spread', C[0], '--'), ('Q-learner (risk-averse)', C[2], ':')):
    ax[0].plot(d, np.array(cum[k]) / 1e3, color=c, ls=ls, lw=0.9, label=k)
ax[0].set_xlim(dt.date(2000, 1, 1), dt.date(2022, 12, 31)); ax[0].xaxis.set_major_locator(mdates.YearLocator(4)); ax[0].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax[0].set(ylabel='cumulative P&L ($10^3$ vol pts$^2$)', title='(a) laddered variance swaps, out of sample'); ax[0].legend(fontsize=6, loc='upper left')
m = (d >= dt.date(2007, 1, 1)) & (d <= dt.date(2010, 12, 31))
ax[1].plot(d[m], np.sqrt(np.array(s['vix2'])[m]) * 100, color='k', lw=0.8, label='VIX')
ax[1].plot(d[m], np.sqrt(np.array(s['fc_har'])[m]) * 100, color=C[0], lw=0.8, ls='--', label='HAR forecast of 21-day RV')
ax[1].plot(d[m], np.sqrt(np.maximum(np.array(s['rv'])[m], 1e-8)) * 100, color='0.6', lw=0.6, label='realised 21-day vol')
a2 = ax[1].twinx(); a2.fill_between(d[m], 0, np.array(s['pturb'])[m], color=REG[2], alpha=0.8, lw=0, step='mid'); a2.set_ylim(0, 4); a2.set_yticks([]); a2.grid(False)
ax[1].set_zorder(a2.get_zorder() + 1); ax[1].patch.set_visible(False)
ax[1].xaxis.set_major_locator(mdates.YearLocator(1)); ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax[1].set(ylabel='volatility (%)', title='(b) 2007-2010: VIX, forecasts and $P$(turbulent) (shaded)'); ax[1].legend(fontsize=5.8, loc='upper right')
fig.tight_layout(w_pad=1.0); save(fig, 'fig_trading')
