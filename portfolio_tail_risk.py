"""
Multi-Asset Portfolio Optimization & Tail-Risk Engine
=====================================================
Implements:
1. Sample vs. Ledoit-Wolf shrinkage covariance conditioning audit.
2. Long-only Global Minimum Variance (GMV) walk-forward out-of-sample backtest
   (252-day rolling estimation window, 21-day rebalancing, 10 bps transaction costs).
3. 1-day 99% VaR and Expected Shortfall (CVaR) under Parametric Gaussian,
   Historical Simulation, and 100,000-path Cholesky Multivariate Student-t Monte Carlo.
"""

import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import norm, t as student_t
from sklearn.covariance import LedoitWolf
from tabulate import tabulate

warnings.filterwarnings("ignore")

TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "LT.NS",
    "KOTAKBANK.NS", "AXISBANK.NS", "SUNPHARMA.NS", "MARUTI.NS", "TITAN.NS",
]
START_DATE = "2016-01-01"
END_DATE = "2026-12-01"
WINDOW = 252
REBAL_FREQ = 21
TC_BPS = 0.0010  # 10 bps proportional transaction cost per unit of turnover
ALPHA = 0.99
N_SIMS = 100_000
SEED = 42


def fetch_returns(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted daily close prices from Yahoo Finance and return simple returns."""
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    prices = prices.dropna(axis=1, how="all").dropna()
    return prices.pct_change().dropna()


def solve_gmv(cov_matrix: np.ndarray) -> np.ndarray:
    """Solve the long-only Global Minimum Variance (GMV) quadratic program via SLSQP."""
    n = cov_matrix.shape[0]
    w0 = np.ones(n) / n
    bounds = [(0.0, 1.0)] * n
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    def objective(w: np.ndarray) -> float:
        return float(w @ cov_matrix @ w)

    def gradient(w: np.ndarray) -> np.ndarray:
        return 2.0 * (cov_matrix @ w)

    res = minimize(
        objective,
        w0,
        method="SLSQP",
        jac=gradient,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    return res.x if res.success else w0


def run_walk_forward(
    returns: pd.DataFrame,
    window: int = WINDOW,
    rebal_freq: int = REBAL_FREQ,
    tc: float = TC_BPS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run rolling out-of-sample backtest comparing 1/N, Sample GMV, and Ledoit-Wolf GMV."""
    n_days, n_assets = returns.shape
    strategies = ["Equal Weight (1/N)", "Sample GMV", "Ledoit-Wolf GMV"]
    port_rets = {s: [] for s in strategies}
    turnovers = {s: [] for s in strategies}
    dates = []

    prev_w = {s: np.ones(n_assets) / n_assets for s in strategies}
    curr_w = {s: np.ones(n_assets) / n_assets for s in strategies}

    for i in range(window, n_days):
        if (i - window) % rebal_freq == 0:
            win_data = returns.iloc[i - window : i].values
            sample_cov = np.cov(win_data, rowvar=False)
            lw_cov = LedoitWolf().fit(win_data).covariance_

            new_w = {
                "Equal Weight (1/N)": np.ones(n_assets) / n_assets,
                "Sample GMV": solve_gmv(sample_cov),
                "Ledoit-Wolf GMV": solve_gmv(lw_cov),
            }

            for s in strategies:
                to = float(np.sum(np.abs(new_w[s] - prev_w[s])))
                turnovers[s].append(to)
                curr_w[s] = new_w[s]
        else:
            for s in strategies:
                turnovers[s].append(0.0)

        day_ret = returns.iloc[i].values
        dates.append(returns.index[i])

        for s in strategies:
            gross_r = float(curr_w[s] @ day_ret)
            net_r = gross_r - tc * turnovers[s][-1]
            port_rets[s].append(net_r)

            drifted = curr_w[s] * (1.0 + day_ret)
            prev_w[s] = drifted / np.sum(drifted)
            curr_w[s] = prev_w[s]

    return pd.DataFrame(port_rets, index=dates), pd.DataFrame(turnovers, index=dates)


def compute_perf_metrics(ret_df: pd.DataFrame, to_df: pd.DataFrame) -> pd.DataFrame:
    """Compute annualized return, volatility, Sharpe, Sortino, max drawdown, and turnover."""
    rows = []
    for col in ret_df.columns:
        r = ret_df[col]
        ann_ret = (1.0 + r).prod() ** (252.0 / len(r)) - 1.0
        ann_vol = r.std() * np.sqrt(252.0)
        sharpe = ann_ret / ann_vol
        downside_vol = r[r < 0].std() * np.sqrt(252.0)
        sortino = ann_ret / downside_vol
        cum = (1.0 + r).cumprod()
        max_dd = (cum / cum.cummax() - 1.0).min()
        ann_to = to_df[col].mean() * 252.0
        rows.append([
            col,
            f"{ann_ret:.2%}",
            f"{ann_vol:.2%}",
            f"{sharpe:.2f}",
            f"{sortino:.2f}",
            f"{max_dd:.2%}",
            f"{ann_to:.2f}x",
        ])
    headers = [
        "Strategy",
        "Ann. Return",
        "Ann. Vol",
        "Sharpe",
        "Sortino",
        "Max Drawdown",
        "Ann. Turnover",
    ]
    return pd.DataFrame(rows, columns=headers)


def compute_tail_risk(
    returns: pd.DataFrame,
    alpha: float = ALPHA,
    n_sims: int = N_SIMS,
    seed: int = SEED,
):
    """Estimate 1-day VaR and CVaR via Gaussian, Historical, and Cholesky Student-t MC."""
    rng = np.random.default_rng(seed)
    mu = returns.mean().values
    cov_lw = LedoitWolf().fit(returns.values).covariance_
    w_lw = solve_gmv(cov_lw)

    hist_port_ret = returns.values @ w_lw
    hist_losses = -hist_port_ret

    # 1. Parametric Gaussian
    port_mu = float(w_lw @ mu)
    port_sig = float(np.sqrt(w_lw @ cov_lw @ w_lw))
    z_a = norm.ppf(alpha)
    var_gauss = -(port_mu - z_a * port_sig)
    cvar_gauss = -(port_mu - port_sig * norm.pdf(z_a) / (1.0 - alpha))

    # 2. Historical Simulation
    var_hist = float(np.quantile(hist_losses, alpha))
    cvar_hist = float(hist_losses[hist_losses >= var_hist].mean())

    # 3. Cholesky Multivariate Student-t Monte Carlo
    df_fit, _, _ = student_t.fit(hist_port_ret)
    nu = max(float(df_fit), 2.5)
    scale_cov = ((nu - 2.0) / nu) * cov_lw
    L = np.linalg.cholesky(scale_cov)
    Z = rng.standard_normal((n_sims, len(mu)))
    chi2_draws = rng.chisquare(nu, size=(n_sims, 1))
    t_shocks = Z / np.sqrt(chi2_draws / nu)
    sim_asset_rets = mu + t_shocks @ L.T
    sim_losses = -(sim_asset_rets @ w_lw)

    var_t = float(np.quantile(sim_losses, alpha))
    cvar_t = float(sim_losses[sim_losses >= var_t].mean())

    rows = [
        ["Parametric Gaussian", f"{var_gauss:.2%}", f"{cvar_gauss:.2%}", "Closed-form"],
        ["Historical Simulation", f"{var_hist:.2%}", f"{cvar_hist:.2%}", "Empirical"],
        [
            f"Cholesky Student-t MC (nu={nu:.2f})",
            f"{var_t:.2%}",
            f"{cvar_t:.2%}",
            f"{n_sims:,} paths",
        ],
    ]
    risk_df = pd.DataFrame(
        rows,
        columns=["Model", f"1-Day {int(alpha * 100)}% VaR", f"1-Day {int(alpha * 100)}% CVaR", "Notes"],
    )
    return (
        risk_df,
        hist_port_ret,
        -sim_losses,
        (var_gauss, var_hist, var_t),
        (cvar_gauss, cvar_hist, cvar_t),
    )


def plot_diagnostics(
    returns: pd.DataFrame,
    ret_df: pd.DataFrame,
    to_df: pd.DataFrame,
    hist_port_ret: np.ndarray,
    sim_port_ret: np.ndarray,
    vars_tuple: tuple[float, float, float],
    cvars_tuple: tuple[float, float, float],
) -> None:
    """Generate and save a 4-panel diagnostic figure."""
    sample_cov = np.cov(returns.values, rowvar=False)
    lw_fit = LedoitWolf().fit(returns.values)
    lw_cov = lw_fit.covariance_

    eig_sample = np.sort(np.linalg.eigvalsh(sample_cov))[::-1]
    eig_lw = np.sort(np.linalg.eigvalsh(lw_cov))[::-1]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: Cumulative Out-of-Sample Wealth
    cum_wealth = (1.0 + ret_df).cumprod()
    for col in cum_wealth.columns:
        axes[0, 0].plot(cum_wealth.index, cum_wealth[col], label=col, linewidth=1.8)
    axes[0, 0].set_title("Walk-Forward Cumulative Wealth (Net of 10 bps TC)", fontsize=11, fontweight="bold")
    axes[0, 0].set_ylabel("Growth of INR 1")
    axes[0, 0].legend()

    # Panel 2: Eigenvalue Spectrum
    idx = np.arange(1, len(eig_sample) + 1)
    axes[0, 1].plot(idx, eig_sample, "o-", label=f"Sample Cov (k = {eig_sample[0] / eig_sample[-1]:.1f})")
    axes[0, 1].plot(
        idx,
        eig_lw,
        "s--",
        label=f"Ledoit-Wolf (k = {eig_lw[0] / eig_lw[-1]:.1f}, delta = {lw_fit.shrinkage_:.2f})",
    )
    axes[0, 1].set_title("Covariance Eigenvalue Spectrum & Shrinkage", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("Eigenvalue Rank")
    axes[0, 1].set_ylabel("Eigenvalue Magnitude")
    axes[0, 1].legend()

    # Panel 3: Tail-Risk Distribution
    axes[1, 0].hist(hist_port_ret, bins=60, density=True, alpha=0.55, label="Empirical GMV Returns")
    axes[1, 0].hist(sim_port_ret, bins=100, density=True, histtype="step", linewidth=1.5, label="Cholesky Student-t MC")
    axes[1, 0].axvline(-vars_tuple[0], color="green", linestyle="--", label=f"Gaussian VaR: {vars_tuple[0]:.2%}")
    axes[1, 0].axvline(-vars_tuple[2], color="red", linestyle="--", label=f"Student-t VaR: {vars_tuple[2]:.2%}")
    axes[1, 0].axvline(-cvars_tuple[2], color="darkred", linestyle=":", linewidth=2, label=f"Student-t CVaR: {cvars_tuple[2]:.2%}")
    axes[1, 0].set_xlim(-0.08, 0.06)
    axes[1, 0].set_title("1-Day 99% Tail-Risk Comparison (Ledoit-Wolf GMV)", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("Daily Portfolio Return")
    axes[1, 0].legend(fontsize=8)

    # Panel 4: Rolling Rebalance Turnover
    rebal_to = to_df[to_df["Sample GMV"] > 0]
    axes[1, 1].plot(rebal_to.index, rebal_to["Sample GMV"], alpha=0.75, label="Sample GMV")
    axes[1, 1].plot(rebal_to.index, rebal_to["Ledoit-Wolf GMV"], alpha=0.85, label="Ledoit-Wolf GMV")
    axes[1, 1].set_title("21-Day Rebalancing Turnover: Sample vs. Ledoit-Wolf", fontsize=11, fontweight="bold")
    axes[1, 1].set_ylabel("One-Way Turnover")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig("portfolio_diagnostics.png", dpi=300)
    plt.show()
    plt.close()


if __name__ == "__main__":
    returns = fetch_returns(TICKERS, START_DATE, END_DATE)
    ret_df, to_df = run_walk_forward(returns)
    perf_df = compute_perf_metrics(ret_df, to_df)
    risk_df, hist_r, sim_r, vars_t, cvars_t = compute_tail_risk(returns)
    plot_diagnostics(returns, ret_df, to_df, hist_r, sim_r, vars_t, cvars_t)

    print("\n### Walk-Forward Out-of-Sample Performance (2017-2026, Net of 10 bps TC)\n")
    print(tabulate(perf_df, headers="keys", tablefmt="github", showindex=False))
    print("\n### 1-Day 99% Tail-Risk Estimates (Ledoit-Wolf GMV Portfolio)\n")
    print(tabulate(risk_df, headers="keys", tablefmt="github", showindex=False))
