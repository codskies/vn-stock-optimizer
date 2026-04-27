import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Vietnam VN30 Portfolio Optimizer",
    page_icon="📈",
    layout="wide",
)

TRADING_DAYS = 252
N_PORTFOLIOS = 5_000
DATA_PATH    = "data/vn30_prices.csv"

# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_data
def load_prices():
    return pd.read_csv(DATA_PATH, index_col="Date", parse_dates=True)

@st.cache_data
def run_simulation(selected: tuple):
    prices       = load_prices()[list(selected)]
    daily        = prices.pct_change().dropna()
    ann_ret      = daily.mean() * TRADING_DAYS
    ann_cov      = daily.cov()  * TRADING_DAYS

    n            = len(selected)
    rng          = np.random.default_rng(42)
    p_ret        = np.empty(N_PORTFOLIOS)
    p_vol        = np.empty(N_PORTFOLIOS)
    p_sharpe     = np.empty(N_PORTFOLIOS)
    p_weights    = np.empty((N_PORTFOLIOS, n))

    ret_vec      = ann_ret.values
    cov_mat      = ann_cov.values

    for i in range(N_PORTFOLIOS):
        w         = rng.random(n)
        w        /= w.sum()
        ret       = w @ ret_vec
        vol       = np.sqrt(w @ cov_mat @ w)
        p_ret[i]  = ret
        p_vol[i]  = vol
        p_sharpe[i] = ret / vol
        p_weights[i] = w

    return ann_ret, p_ret, p_vol, p_sharpe, p_weights

def build_figure(tickers, p_ret, p_vol, p_sharpe, ms_idx, mv_idx):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")

    sc = ax.scatter(
        p_vol * 100, p_ret * 100,
        c=p_sharpe, cmap="plasma",
        alpha=0.55, s=7, linewidths=0,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Sharpe Ratio", color="white", fontsize=10)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    ax.scatter(p_vol[ms_idx] * 100, p_ret[ms_idx] * 100,
               marker="*", s=320, color="#00e5ff", zorder=6, label="Max Sharpe")
    ax.scatter(p_vol[mv_idx] * 100, p_ret[mv_idx] * 100,
               marker="D", s=110, color="#ff6b6b", zorder=6, label="Min Volatility")

    ax.set_xlabel("Annualised Volatility (%)", color="white", fontsize=11)
    ax.set_ylabel("Annualised Return (%)",     color="white", fontsize=11)
    ax.set_title(
        f"Efficient Frontier — {N_PORTFOLIOS:,} Random Portfolios ({len(tickers)} stocks)",
        color="white", fontsize=13, pad=12,
    )
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333344")
    ax.legend(fontsize=10, facecolor="#1a1a2e", labelcolor="white", edgecolor="#333344")
    ax.grid(True, linestyle="--", linewidth=0.35, color="#333344")
    plt.tight_layout()
    return fig

# ── Load base data for sidebar ────────────────────────────────────────────────
all_prices = load_prices()
all_tickers = all_prices.columns.tolist()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Portfolio Settings")
    st.caption("Select at least 2 stocks to include in the simulation.")

    selected = st.multiselect(
        "Stocks",
        options=all_tickers,
        default=all_tickers,
        format_func=lambda x: x.replace(".VN", ""),
    )

    st.divider()
    st.markdown("**Data range**")
    st.caption(f"{all_prices.index[0].date()} to {all_prices.index[-1].date()}")
    st.caption(f"{len(all_prices):,} trading days loaded")

# ── Main ──────────────────────────────────────────────────────────────────────
st.title("Vietnam VN30 Portfolio Optimizer")
st.caption(
    "Monte Carlo simulation across {:,} random portfolios. "
    "Risk-free rate assumed 0%.".format(N_PORTFOLIOS)
)

if len(selected) < 2:
    st.warning("Please select at least 2 stocks in the sidebar.")
    st.stop()

with st.spinner("Running simulation..."):
    ann_ret, p_ret, p_vol, p_sharpe, p_weights = run_simulation(tuple(selected))

ms_idx = int(p_sharpe.argmax())
mv_idx = int(p_vol.argmin())

# ── Metrics row ───────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Best Sharpe Ratio",   f"{p_sharpe[ms_idx]:.3f}")
col2.metric("Max Sharpe Return",   f"{p_ret[ms_idx]*100:.2f}%")
col3.metric("Max Sharpe Vol",      f"{p_vol[ms_idx]*100:.2f}%")
col4.metric("Min Volatility",      f"{p_vol[mv_idx]*100:.2f}%")

st.divider()

# ── Chart ─────────────────────────────────────────────────────────────────────
st.subheader("Efficient Frontier")
fig = build_figure(selected, p_ret, p_vol, p_sharpe, ms_idx, mv_idx)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.divider()

# ── Recommended portfolios ────────────────────────────────────────────────────
st.subheader("Recommended Portfolios")

left, right = st.columns(2)

with left:
    st.markdown("#### Max Sharpe Ratio")
    st.caption(
        f"Return **{p_ret[ms_idx]*100:.2f}%** | "
        f"Volatility **{p_vol[ms_idx]*100:.2f}%** | "
        f"Sharpe **{p_sharpe[ms_idx]:.3f}**"
    )
    ms_df = (
        pd.DataFrame({"Ticker": selected, "Weight": p_weights[ms_idx]})
        .sort_values("Weight", ascending=False)
        .assign(Weight=lambda d: (d["Weight"] * 100).round(2).astype(str) + "%")
        .reset_index(drop=True)
    )
    st.dataframe(ms_df, use_container_width=True, hide_index=True)

with right:
    st.markdown("#### Min Volatility")
    st.caption(
        f"Return **{p_ret[mv_idx]*100:.2f}%** | "
        f"Volatility **{p_vol[mv_idx]*100:.2f}%** | "
        f"Sharpe **{p_sharpe[mv_idx]:.3f}**"
    )
    mv_df = (
        pd.DataFrame({"Ticker": selected, "Weight": p_weights[mv_idx]})
        .sort_values("Weight", ascending=False)
        .assign(Weight=lambda d: (d["Weight"] * 100).round(2).astype(str) + "%")
        .reset_index(drop=True)
    )
    st.dataframe(mv_df, use_container_width=True, hide_index=True)

st.divider()

# ── Individual stock stats ─────────────────────────────────────────────────────
st.subheader("Individual Stock Stats")
daily = all_prices[selected].pct_change().dropna()
stats_df = pd.DataFrame({
    "Ann. Return":     (daily.mean() * TRADING_DAYS * 100).round(2).astype(str) + "%",
    "Ann. Volatility": (daily.std()  * TRADING_DAYS**0.5 * 100).round(2).astype(str) + "%",
    "Sharpe":          ((daily.mean() * TRADING_DAYS) /
                        (daily.std()  * TRADING_DAYS**0.5)).round(3),
})
st.dataframe(stats_df, use_container_width=True)
