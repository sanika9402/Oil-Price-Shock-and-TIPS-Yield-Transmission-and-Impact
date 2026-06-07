#Crack spread and VAR Decomposition.py

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import matplotlib.pyplot as plt

# -----------------------------
# Helper 1: IRF with 95% bands
# -----------------------------
def plot_irf_with_bands(var_res,
                        impulse: str,
                        responses: list,
                        steps: int = 24,
                        orth: bool = True,
                        signif: float = 0.05,
                        repl: int = 2000,
                        seed: int = 42,
                        title: str = None,
                        outfile: str = None):
    """
    Plot orthogonalized IRFs with Monte Carlo confidence bands.
    - var_res: fitted VARResults (statsmodels)
    - impulse: variable name for shock
    - responses: list of response variable names
    - signif=0.05 => 95% CI
    - repl: Monte Carlo replications
    """
    np.random.seed(seed)

    irf_obj = var_res.irf(steps)

    # Monte Carlo confidence bands
    lower, upper = irf_obj.errband_mc(orth=orth, signif=signif, repl=repl)

    # Point IRFs
    irf_vals = irf_obj.orth_irfs if orth else irf_obj.irfs

    var_names = list(var_res.names)
    imp_i = var_names.index(impulse)
    horizons = np.arange(steps + 1)

    fig, axes = plt.subplots(len(responses), 1, figsize=(9, 3.2 * len(responses)), sharex=True)
    if len(responses) == 1:
        axes = [axes]

    for ax, resp in zip(axes, responses):
        r_i = var_names.index(resp)

        y = irf_vals[:, r_i, imp_i]
        lo = lower[:, r_i, imp_i]
        hi = upper[:, r_i, imp_i]

        ax.plot(horizons, y, linewidth=2)
        ax.fill_between(horizons, lo, hi, alpha=0.25)
        ax.axhline(0, linewidth=1)
        ax.set_ylabel(resp)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Horizon (months)")

    ci = int((1 - signif) * 100)
    if title is None:
        title = f"IRF ({ci}% CI) | Impulse: {impulse} | {'Orth' if orth else 'Non-orth'}"
    fig.suptitle(title, y=1.02, fontsize=12)
    fig.tight_layout()

    if outfile:
        fig.savefig(outfile, dpi=200, bbox_inches="tight")

    return fig, axes

# -------------------------------------------
# Helper 2: TIPS strategy backtest (proxy)
# -------------------------------------------
def tips_yield_duration_proxy_backtest(df,
                                       tips_yield_col: str,
                                       signal_col: str,
                                       duration: float = 7.5,
                                       strategy_mode: str = "long_or_flat",
                                       outfile: str = None):
    """
    Duration proxy: proxy_return ≈ -Duration * Δy
    where y is yield in DECIMAL (e.g., 0.02 for 2%) or percent (e.g., 2.0).

    strategy_mode:
      - "long_or_flat": long when signal==+1, else 0
      - "long_short": long when +1, short when -1, else 0
    """
    bt = df[[tips_yield_col, signal_col]].dropna().copy()

    y = bt[tips_yield_col].astype(float)

    # If yield looks like percent, convert to decimal
    if y.abs().median() > 0.2:
        y = y / 100.0

    dy = y.diff()
    bt["proxy_ret_bh"] = -duration * dy

    sig = bt[signal_col].astype(float)

    if strategy_mode == "long_or_flat":
        bt["pos"] = np.where(sig == 1, 1.0, 0.0)
    elif strategy_mode == "long_short":
        bt["pos"] = np.where(sig == 1, 1.0, np.where(sig == -1, -1.0, 0.0))
    else:
        raise ValueError("strategy_mode must be 'long_or_flat' or 'long_short'")

    # Lag position to avoid look-ahead
    bt["proxy_ret_strat"] = bt["pos"].shift(1) * bt["proxy_ret_bh"]

    bt = bt.dropna(subset=["proxy_ret_bh", "proxy_ret_strat"])
    bt["cum_bh"] = (1.0 + bt["proxy_ret_bh"]).cumprod()
    bt["cum_strat"] = (1.0 + bt["proxy_ret_strat"]).cumprod()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(bt.index, bt["cum_bh"], linewidth=2, label="TIPS (Duration Proxy) Buy & Hold")
    ax.plot(bt.index, bt["cum_strat"], linewidth=2, label="Shock Strategy (Duration Proxy)")
    ax.set_title(f"TIPS Strategy Backtest (Duration Proxy, D={duration})")
    ax.set_ylabel("Cumulative Growth ($1 = 1.0)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if outfile:
        fig.savefig(outfile, dpi=200, bbox_inches="tight")

    return bt, fig, ax

# ======================
# 1) Load Price Data
# ======================
price_data_df = pd.read_excel("Price Data.xlsx")
df = price_data_df.copy()

df = df.rename(columns={
    "observation_date": "Date",
    "MCOILWTICO": "WTI",
    "MCOILBRENTEU": "Brent",
    "BBL MHOILNYH": "HOil",
    "BBL MRGASLA": "Gasoline",
    "CPIAUCSL": "CPI",
    "FII10": "TIPS"
})

df["Date"] = pd.to_datetime(df["Date"])
df = df.set_index("Date").sort_index()

# ======================
# 2) Compute Returns / Diffs (RAW)
# ======================
df["Brent_ret"] = np.log(df["Brent"]).diff()
df["Gas_ret"] = np.log(df["Gasoline"]).diff()
df["HOil_ret"] = np.log(df["HOil"]).diff()

# Crack Spread (Demand Indicator)
df["Crack"] = 2 * df["Gasoline"] + df["HOil"] - 3 * df["Brent"]

# IMPORTANT: Crack can be negative in some samples; log would break.
# If this ever throws warnings/NaN, we can shift it positive before taking logs.
df["Crack_ret"] = np.log(df["Crack"]).diff()

# Inflation + Real Yield Change
df["CPI_diff"] = np.log(df["CPI"]).diff()
df["TIPS_diff"] = df["TIPS"].diff()

# ======================
# 3) Final VAR dataset
# ======================
X_raw = df[["Crack_ret", "Brent_ret", "CPI_diff", "TIPS_diff"]].dropna()

# Standardize for stable IRFs (your original approach)
X = (X_raw - X_raw.mean()) / X_raw.std()

# ======================
# 4) Estimate VAR
# ======================
model = VAR(X)
sel = model.select_order(maxlags=6)
lag_order = int(max(sel.bic, 1))

results = model.fit(lag_order)
print(f"\nSelected VAR Lag Length: {lag_order}")
print(results.summary())

# ======================
# 5) ORIGINAL IRF plots (KEEP these)
# ======================
irf = results.irf(24)

# Demand Shock = Crack Spread
irf.plot(impulse="Crack_ret", orth=True)
plt.suptitle("Impulse Responses to Demand Shock (Crack Spread Shock)")
plt.show()

# Supply Shock = Brent
irf.plot(impulse="Brent_ret", orth=True)
plt.suptitle("Impulse Responses to Supply Shock (Brent Shock)")
plt.show()

# ======================
# 6) NEW IRF plots WITH 95% confidence bands 
# ======================
plot_irf_with_bands(
    var_res=results,
    impulse="Crack_ret",
    responses=["CPI_diff", "TIPS_diff"],
    steps=24,
    orth=True,
    signif=0.05,
    repl=2000,
    title="IRF with 95% CI: Demand Shock (Crack_ret) → CPI & TIPS",
    outfile="IRF_demand_Crack_to_CPI_TIPS_95CI.png"
)

plot_irf_with_bands(
    var_res=results,
    impulse="Brent_ret",
    responses=["CPI_diff", "TIPS_diff"],
    steps=24,
    orth=True,
    signif=0.05,
    repl=2000,
    title="IRF with 95% CI: Supply Shock (Brent_ret) → CPI & TIPS",
    outfile="IRF_supply_Brent_to_CPI_TIPS_95CI.png"
)

plt.show()

# ======================
# 7) Strategy backtest figure (duration proxy)
# ======================
# Signal: +1 when Crack_ret > 0 (demand regime), -1 when Crack_ret < 0 (supply regime)
df["shock_signal"] = np.where(df["Crack_ret"] > 0, 1,
                       np.where(df["Crack_ret"] < 0, -1, 0))

bt, fig, ax = tips_yield_duration_proxy_backtest(
    df=df,
    tips_yield_col="TIPS",          # your renamed yield series (FII10 -> TIPS)
    signal_col="shock_signal",
    duration=7.5,
    strategy_mode="long_or_flat",   # conservative; use "long_short" if you want
    outfile="TIPS_strategy_backtest_proxy.png"
)

plt.show()

print("\nBacktest last rows:")
print(bt.tail())
