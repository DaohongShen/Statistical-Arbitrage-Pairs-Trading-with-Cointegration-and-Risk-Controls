"""Part B — Black–Scholes call prices and basic static-arbitrage checks.

Place this file alongside implied_volatility_surface.py from Part A.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

from implied_volatility_surface import implied_volatility

S0 = 100.0
R = 0.03
Q = 0.0
STRIKES = np.arange(60.0, 141.0, 10.0)
MATURITIES = np.array([1 / 12, 3 / 12, 6 / 12, 1.0, 2.0])
OUTPUT_DIR = Path(__file__).resolve().parent / "option_prices_results"
TOL = 1e-8


def black_scholes_call(spot, strike, maturity, rate, dividend_yield, volatility):
    """European call price, supporting NumPy arrays through broadcasting."""
    spot = np.asarray(spot, dtype=float)
    strike = np.asarray(strike, dtype=float)
    maturity = np.asarray(maturity, dtype=float)
    volatility = np.asarray(volatility, dtype=float)
    if np.any(spot <= 0) or np.any(strike <= 0):
        raise ValueError("Spot and strike must be positive.")
    if np.any(maturity <= 0) or np.any(volatility <= 0):
        raise ValueError("Maturity and implied volatility must be positive.")

    d1 = (np.log(spot / strike)
          + (rate - dividend_yield + 0.5 * volatility**2) * maturity) / (
              volatility * np.sqrt(maturity))
    d2 = d1 - volatility * np.sqrt(maturity)
    return (spot * np.exp(-dividend_yield * maturity) * norm.cdf(d1)
            - strike * np.exp(-rate * maturity) * norm.cdf(d2))


def check_no_arbitrage(prices, strikes, maturities, spot, rate, dividend_yield, tol=TOL):
    """Return a readable per-condition check table and detailed violations."""
    issues = []
    counts = {}

    def record(check, condition, detail):
        if not condition:
            issues.append({"check": check, **detail})

    # Across strikes: shape (n_maturities, n_strikes).
    for i, T in enumerate(maturities):
        row = prices[i]
        for j in range(len(strikes) - 1):
            slope = (row[j + 1] - row[j]) / (strikes[j + 1] - strikes[j])
            record("Decreasing in strike", slope <= tol,
                   {"maturity": T, "strike": strikes[j], "strike_next": strikes[j + 1], "value": slope})

        # Use differences of slopes, not raw second differences: correct on nonuniform grids too.
        slopes = np.diff(row) / np.diff(strikes)
        for j, slope_change in enumerate(np.diff(slopes)):
            record("Convex in strike", slope_change >= -tol,
                   {"maturity": T, "strike": strikes[j + 1], "strike_next": np.nan, "value": slope_change})

        lower = np.maximum(spot * np.exp(-dividend_yield * T)
                           - strikes * np.exp(-rate * T), 0.0)
        upper = spot * np.exp(-dividend_yield * T)
        for j, K in enumerate(strikes):
            record("Lower price bound", row[j] >= lower[j] - tol,
                   {"maturity": T, "strike": K, "strike_next": np.nan, "value": row[j] - lower[j]})
            record("Upper price bound", row[j] <= upper + tol,
                   {"maturity": T, "strike": K, "strike_next": np.nan, "value": upper - row[j]})

    # Calendar monotonicity is a required no-arbitrage check here because q=0 and r>=0.
    # It is not universally true in this simple form for arbitrary dividend assumptions.
    if dividend_yield == 0 and rate >= 0:
        for j, K in enumerate(strikes):
            for i in range(len(maturities) - 1):
                increment = prices[i + 1, j] - prices[i, j]
                record("Increasing in maturity", increment >= -tol,
                       {"maturity": maturities[i], "strike": K,
                        "strike_next": np.nan, "value": increment})
    else:
        print("Calendar monotonicity skipped: this simple rule requires q=0 and r>=0.")

    names = ["Decreasing in strike", "Convex in strike", "Lower price bound", "Upper price bound"]
    if dividend_yield == 0 and rate >= 0:
        names.append("Increasing in maturity")
    counts = {name: sum(issue["check"] == name for issue in issues) for name in names}
    summary = pd.DataFrame({
        "check": names,
        "status": ["PASS" if counts[name] == 0 else "FAIL" for name in names],
        "violations": [counts[name] for name in names],
    })
    return summary, pd.DataFrame(issues,
                                  columns=["check", "maturity", "strike", "strike_next", "value"])


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    K_grid, T_grid = np.meshgrid(STRIKES, MATURITIES)
    # Reuse Part A exactly, ensuring the same formula and coefficients.
    vols = np.array([[float(implied_volatility(K, T)) for K in STRIKES]
                     for T in MATURITIES])
    prices = black_scholes_call(S0, K_grid, T_grid, R, Q, vols)

    price_surface = pd.DataFrame(prices, index=MATURITIES, columns=STRIKES)
    price_surface.index.name = "maturity_years"
    price_surface.columns.name = "strike"
    price_surface.to_csv(OUTPUT_DIR / "call_price_surface.csv")
    pd.DataFrame({"maturity_years": T_grid.ravel(), "strike": K_grid.ravel(),
                  "implied_volatility": vols.ravel(), "call_price": prices.ravel()}
                 ).to_csv(OUTPUT_DIR / "call_price_points.csv", index=False)

    summary, violations = check_no_arbitrage(prices, STRIKES, MATURITIES, S0, R, Q)
    summary.to_csv(OUTPUT_DIR / "no_arbitrage_summary.csv", index=False)
    violations.to_csv(OUTPUT_DIR / "no_arbitrage_violations.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, T in enumerate(MATURITIES):
        ax.plot(STRIKES, prices[i], marker="o", label=f"T = {T:.2f} yr")
    ax.set(xlabel="Strike K", ylabel="European call price",
           title="Call Prices from the Synthetic Implied Volatility Surface")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "call_prices_by_strike.png", dpi=180)
    plt.close(fig)

    print("European call price surface (rows: maturity, columns: strike):")
    print(price_surface.round(4).to_string())
    print("\nNo-arbitrage checks:")
    print(summary.to_string(index=False))
    if not violations.empty:
        print("\nFirst 10 violations:")
        print(violations.head(10).to_string(index=False))
    print(f"\nFiles saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
