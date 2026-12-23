"""Part A — Synthetic implied volatility surface.

Construct a self-contained illustrative implied volatility surface using the
parameterisation supplied in the internship task.  No market data are needed.

Run:
    python implied_volatility_surface.py

Dependencies: numpy, pandas, matplotlib
Outputs are saved in an ``implied_volatility_results`` folder beside this file.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# 1. Inputs suggested in the task
S0 = 100.0
R = 0.03
Q = 0.00
MATURITIES = np.array([1 / 12, 3 / 12, 6 / 12, 1.0, 2.0], dtype=float)
STRIKES = np.arange(60.0, 141.0, 10.0)

# 2. Illustrative coefficients: the task specifies the formula, not these values.
# All volatilities are annualised and expressed as decimals (0.20 = 20%).
BASE_VOL = 0.20
SKEW = -0.08
CURVATURE = 0.12
TERM_AMPLITUDE = 0.02
TERM_DECAY = 1.0

OUTPUT_DIR = Path(__file__).resolve().parent / "implied_volatility_results"


def term_structure_adjustment(T):           #We use this formula as it decays exponentially and is smooth and slightly upward sloping, which is what we want for the term structure adjustment.
    """Smooth, slightly upward-sloping maturity adjustment."""
    T = np.asarray(T, dtype=float)
    return TERM_AMPLITUDE * (1.0 - np.exp(-TERM_DECAY * T))


def implied_volatility(K, T):
    """Task example: base_vol + skew*log(K/S0) + curvature*log(K/S0)^2 + term(T).

    K and T can be scalars or broadcast-compatible NumPy arrays.
    """
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    if np.any(K <= 0):
        raise ValueError("All strikes K must be strictly positive.")
    if np.any(T <= 0):
        raise ValueError("All maturities T must be strictly positive.")
    log_moneyness = np.log(K / S0)
    return (
        BASE_VOL
        + SKEW * log_moneyness
        + CURVATURE * log_moneyness**2
        + term_structure_adjustment(T)
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 3. Construct 5 x 9 grid: rows = maturities, columns = strikes.
    K_grid, T_grid = np.meshgrid(STRIKES, MATURITIES)
    vol_grid = implied_volatility(K_grid, T_grid)

    # 4. Basic Part A validation.
    if not np.all(np.isfinite(vol_grid)):
        raise ValueError("Volatility surface contains non-finite values.")
    if np.any(vol_grid <= 0):
        raise ValueError("Volatility surface contains non-positive values.")

    maturity_labels = ["1M", "3M", "6M", "1Y", "2Y"]
    surface_df = pd.DataFrame(vol_grid, index=maturity_labels, columns=STRIKES.astype(int))
    surface_df.index.name = "Maturity"
    surface_df.columns.name = "Strike"
    surface_df.to_csv(OUTPUT_DIR / "implied_volatility_surface.csv")

    # Long-form data are convenient for the next pricing step.
    long_df = pd.DataFrame({
        "maturity_years": T_grid.ravel(),
        "strike": K_grid.ravel(),
        "implied_volatility": vol_grid.ravel(),
    })
    long_df.to_csv(OUTPUT_DIR / "implied_volatility_points.csv", index=False)

    # 5. Smile/skew curves (one for each maturity).
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, row in zip(maturity_labels, vol_grid):
        ax.plot(STRIKES, 100 * row, marker="o", label=label)
    ax.set(xlabel="Strike K", ylabel="Implied volatility (%)",
           title="Synthetic implied volatility smile / skew")
    ax.grid(alpha=0.3)
    ax.legend(title="Maturity")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "volatility_smile.png", dpi=180)
    plt.close(fig)

    # 6. 3D implied volatility surface.
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(K_grid, T_grid, 100 * vol_grid, cmap="viridis",
                           edgecolor="none", antialiased=True)
    ax.set(xlabel="Strike K", ylabel="Maturity T (years)",
           zlabel="Implied volatility (%)",
           title="Synthetic implied volatility surface")
    fig.colorbar(surf, ax=ax, shrink=0.65, pad=0.12, label="Volatility (%)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "implied_volatility_surface_3d.png", dpi=180)
    plt.close(fig)

    print("Part A — Synthetic implied volatility surface")
    print(f"S0={S0:g}, r={R:.1%}, q={Q:.1%}")
    print(f"Parameters: base={BASE_VOL}, skew={SKEW}, curvature={CURVATURE}, "
          f"term_amplitude={TERM_AMPLITUDE}, term_decay={TERM_DECAY}")
    print("\nImplied volatility grid (%):")
    print((100 * surface_df).round(2).to_string())
    print(f"\nGrid points: {vol_grid.size}")
    print(f"Minimum volatility: {vol_grid.min():.2%}")
    print(f"Maximum volatility: {vol_grid.max():.2%}")
    print("All implied volatilities are finite and strictly positive: PASS")
    print("Note: positivity alone does not establish an arbitrage-free option surface.")
    print(f"Files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
