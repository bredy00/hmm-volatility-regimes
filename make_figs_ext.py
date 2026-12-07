import json, numpy as np, matplotlib, datetime as dt
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 6.8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'lines.linewidth': 1.1, 'axes.linewidth': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'legend.framealpha': 0.9, 'legend.edgecolor': '0.8', 'legend.fancybox': False, 'axes.grid': True, 'grid.color': '0.88', 'grid.linewidth': 0.5,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
C = ['#1f5fa8', '#c0392b', '#2e7d4f', '#7d3c98', '#b9770e']
M = json.load(open('res_ext_msbw.json'))['sim']; O = json.load(open('res_ext_optim.json')); TV = json.load(open('res_ext_tvtp.json'))['real']['2020-01-01']
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.1))
Ts = sorted(int(k) for k in M); a = ax[0]
a.loglog(Ts, [M[str(T)]['msbw']['stay_err'] for T in Ts], color=C[0], marker='o', ms=3, label='multiple-sequence BW')
a.loglog(Ts, [M[str(T)]['concat']['stay_err'] for T in Ts], color=C[1], marker='s', ms=3, ls='--', label='concatenated sequences')
a.set(xlabel='sequence length $T$ (total $2\\times10^4$)', ylabel='stay-probability RMSE', title='(a) many short sequences'); a.legend(loc='upper right')
a = ax[1]
for key, lab, c in (('sim_K3', 'simulated, $K=3$', C[0]), ('real_K3', 'S&P 500, $K=3$', C[1])):
    s = O[key]['summary']; ev = np.arange(len(s['Bayesian optimisation']['curve_gap'])) * 10 + 10
    a.semilogy(ev, np.maximum(s['Bayesian optimisation']['curve_gap'], 1e-3), color=c, label='Bayesian opt., ' + lab)
    a.semilogy(np.arange(len(s['em_curve_gap'])) * 10 + 1, np.maximum(s['em_curve_gap'], 1e-3), color=c, ls=':', label='Baum-Welch, ' + lab)
a.set(xlabel='likelihood evaluations / EM passes', ylabel='log-likelihood gap to optimum', title='(b) Bayesian optimisation vs EM'); a.legend(fontsize=5.6, loc='upper right'); a.set_ylim(1e-3, 3e4)
a = ax[2]
for name, c, ls in (('constant', C[0], '-'), ('indicator-driven', C[1], '--')):
    ser = TV[name]['p_turb_series_2020']; d = [dt.date.fromisoformat(k) for k in ser]; a.plot(d, list(ser.values()), color=c, ls=ls, label=name + ' transitions')
a.axhline(0.5, color='k', lw=0.5, ls=':'); a.set_ylim(0, 1); a.xaxis.set_major_locator(mdates.MonthLocator()); a.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
a.set(xlabel='2020', ylabel='$P$(turbulent)', title='(c) VIX-driven transitions, 2020'); a.legend(fontsize=6, loc='lower right')
fig.tight_layout(w_pad=1.0); fig.savefig('tex/figures/fig_ext.pdf'); print('wrote fig_ext')
