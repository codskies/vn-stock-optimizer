import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm

TRADING_DAYS = 252
N_PORTFOLIOS = 5_000
DATA_PATH = 'data/vn30_prices.csv'

# ── Load & compute returns ────────────────────────────────────────────────────
prices = pd.read_csv(DATA_PATH, index_col='Date', parse_dates=True)
daily_returns = prices.pct_change().dropna()

ann_returns = daily_returns.mean() * TRADING_DAYS
ann_cov = daily_returns.cov() * TRADING_DAYS

tickers = prices.columns.tolist()
n = len(tickers)

print("Annualised Expected Returns:")
for t, r in ann_returns.items():
    print(f"  {t:<10} {r*100:+.2f}%")

# ── Monte Carlo simulation ────────────────────────────────────────────────────
rng = np.random.default_rng(42)

port_returns = np.empty(N_PORTFOLIOS)
port_vols    = np.empty(N_PORTFOLIOS)
port_sharpes = np.empty(N_PORTFOLIOS)
port_weights = np.empty((N_PORTFOLIOS, n))

cov_matrix = ann_cov.values
ret_vector = ann_returns.values

for i in range(N_PORTFOLIOS):
    w = rng.random(n)
    w /= w.sum()

    ret  = w @ ret_vector
    vol  = np.sqrt(w @ cov_matrix @ w)

    port_weights[i] = w
    port_returns[i] = ret
    port_vols[i]    = vol
    port_sharpes[i] = ret / vol          # risk-free ≈ 0 for simplicity

# ── Identify key portfolios ───────────────────────────────────────────────────
max_sharpe_idx = port_sharpes.argmax()
min_vol_idx    = port_vols.argmin()

max_sharpe = {
    'return': port_returns[max_sharpe_idx],
    'vol':    port_vols[max_sharpe_idx],
    'sharpe': port_sharpes[max_sharpe_idx],
    'weights': dict(zip(tickers, port_weights[max_sharpe_idx])),
}
min_vol = {
    'return': port_returns[min_vol_idx],
    'vol':    port_vols[min_vol_idx],
    'sharpe': port_sharpes[min_vol_idx],
    'weights': dict(zip(tickers, port_weights[min_vol_idx])),
}

print(f"\nMax Sharpe Portfolio  (Sharpe={max_sharpe['sharpe']:.3f})")
print(f"  Return: {max_sharpe['return']*100:.2f}%  |  Vol: {max_sharpe['vol']*100:.2f}%")
print("  Weights:")
for t, w in max_sharpe['weights'].items():
    print(f"    {t:<10} {w*100:.1f}%")

print(f"\nMin Volatility Portfolio  (Sharpe={min_vol['sharpe']:.3f})")
print(f"  Return: {min_vol['return']*100:.2f}%  |  Vol: {min_vol['vol']*100:.2f}%")
print("  Weights:")
for t, w in min_vol['weights'].items():
    print(f"    {t:<10} {w*100:.1f}%")

# ── Plot Efficient Frontier ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 7))
fig.patch.set_facecolor('#0f1117')
ax.set_facecolor('#0f1117')

scatter = ax.scatter(
    port_vols * 100,
    port_returns * 100,
    c=port_sharpes,
    cmap='plasma',
    alpha=0.6,
    s=8,
    linewidths=0,
)
cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
cbar.set_label('Sharpe Ratio', color='white', fontsize=11)
cbar.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')

# Max Sharpe
ax.scatter(
    max_sharpe['vol'] * 100, max_sharpe['return'] * 100,
    marker='*', s=350, color='#00e5ff', zorder=5, label='Max Sharpe'
)
# Min Vol
ax.scatter(
    min_vol['vol'] * 100, min_vol['return'] * 100,
    marker='D', s=120, color='#ff6b6b', zorder=5, label='Min Volatility'
)

ax.set_xlabel('Annualised Volatility (%)', color='white', fontsize=12)
ax.set_ylabel('Annualised Return (%)',     color='white', fontsize=12)
ax.set_title('VN30 Efficient Frontier — 5,000 Random Portfolios', color='white', fontsize=14, pad=14)
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_edgecolor('#333344')
ax.legend(fontsize=11, facecolor='#1a1a2e', labelcolor='white', edgecolor='#333344')
ax.grid(True, linestyle='--', linewidth=0.4, color='#333344')

plt.tight_layout()
out = 'data/efficient_frontier.png'
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
print(f"\nChart saved -> {out}")
plt.show()
