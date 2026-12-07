"""Merge S&P 500 closes (fHMM package data, Yahoo Finance) with CBOE VIX closes (datasets/finance-vix)."""
import numpy as np, rdata, csv
spx = rdata.read_rda('data/fhmm_spx.rda')['spx']
spx_map = {str(d)[:10]: float(c) for d, c in zip(spx['Date'], spx['Close'])}
vix_map = {}
with open('data/vix-daily.csv') as f:
    for row in csv.DictReader(f):
        vix_map[row['DATE'].strip()] = float(row['CLOSE'])
dates = sorted(d for d in spx_map if d in vix_map and d >= '1990-01-02')
S = np.array([spx_map[d] for d in dates]); V = np.array([vix_map[d] for d in dates])
r = np.diff(np.log(S))                       # daily log return from day t-1 to t (index aligned to dates[1:])
np.savez('data/spx_vix.npz', dates=np.array(dates), S=S, vix=V, r=r)
print(len(dates), dates[0], dates[-1], 'missing spx-only days', sum(1 for d in spx_map if d >= '1990-01-02' and d not in vix_map), 'vix-only days', sum(1 for d in vix_map if d <= '2022-12-30' and d not in spx_map))
print('ann. vol %.3f, mean VIX %.2f, corr(r, dlogVIX) %.3f' % (r.std() * np.sqrt(252), V.mean(), np.corrcoef(r, np.diff(np.log(V)))[0, 1]))
# variance risk premium proxy: VIX^2 vs forward 21-day realized variance
h = 21; rv = np.array([np.sum(r[t:t + h] ** 2) * 252 / h for t in range(len(r) - h)])
iv2 = (V[:len(rv)] / 100) ** 2
print('mean VIX^2 %.4f, mean fwd RV %.4f, share VIX^2 > RV %.3f' % (iv2.mean(), rv.mean(), np.mean(iv2 > rv)))
