# Hidden Markov Volatility Regimes

Code for

> Akın Akandere, *Hidden Markov Volatility Regimes: Baum–Welch Learning, Forward-Looking Wasserstein Filters, Q-Learning, and When Signatures Matter* (2026). Preprint: [SSRN 7754138](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7754138).

## Requirements

Python 3 with NumPy, SciPy, Numba and Matplotlib, plus `rdata` to read the fHMM data file:

```
pip install -r requirements.txt
```

## Data

The data are not redistributed. Download them into `data/`:

- `data/fhmm_spx.rda` from https://raw.githubusercontent.com/loelschlaeger/fHMM/master/data/spx.rda
- `data/vix-daily.csv` from https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-daily.csv

Then run `python3 data_prep.py`, which writes `data/spx_vix.npz` (8,311 aligned days, 1990-01-02 to 2022-12-30).

## Library

- `hmm.py`: forward–backward, Viterbi, Baum–Welch for Gaussian and MS-VAR emissions, online EM
- `rs_pricing.py`: Markov-modulated Black–Scholes/Merton pricing, COS method, VIX
- `wasserstein.py`: exact W2 to a Gaussian, Wasserstein k-means, Gibbs filter, Wasserstein Baum–Welch
- `sig.py`: lead–lag signatures

## Experiments (Sections 2–8)

Results are included as `res_*.json`.

| Command | What it does |
|---|---|
| `python3 exp_sim.py A\|B\|C\|E` | estimation, initialisation, re-learning, simulated trading |
| `python3 exp_fwd.py` | forward-looking filter (`res_fwd.json`; noise sweep in `res_fwd_noise.json`) |
| `python3 exp_hedge.py` | QLBS hedging, base case |
| `python3 exp_sigdep.py grid` | conditions for signature dependence (`res_sigdep_grid.jsonl`) |
| `python3 exp_sigdep.py filter` | signature regressions of the filter, forgetting (`res_sigdep_filter.json`) |
| `python3 exp_real.py` | real-data model selection, regimes, forward W2 evaluation (`res_real.json`) |
| `python3 exp_trade.py` | forecasts and variance-swap strategies (`res_trade_real.json`) |
| `python3 make_figs.py` | figures 1–4 (`tex/figures/*.pdf`) |

## Section 9: beyond one long stationary sequence

| Command | What it does |
|---|---|
| `python3 ext_msbw.py` | multiple-sequence Baum–Welch vs concatenation; yearly split of the real data |
| `python3 ext_optim.py` | Baum–Welch, SQUAREM, BFGS, QNEM, EM+BFGS and Bayesian optimisation |
| `python3 ext_ctmc.py` | continuous-time Baum–Welch for irregular ticks (marked MMPP) |
| `python3 ext_tvtp.py` | transitions driven by a streaming indicator, simulation and S&P 500 |
| `python3 ext_neuro.py` | neural encoder + transparent HMM on simulated intraday telemetry |
| `python3 make_figs_ext.py` | figure 5 (`tex/figures/fig_ext.pdf`) |

All runs use fixed seeds; the full set takes a few minutes on one CPU core.

## Citation

If you use this code, please cite the paper above.

## License

MIT. See `LICENSE`.
