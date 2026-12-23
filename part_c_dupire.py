"""Part C — Dupire local volatility on a strike/maturity grid.

Input convention:
    strikes: (n_strikes,) strictly increasing
    maturities: (n_maturities,) strictly increasing, > 0
    call_prices: (n_strikes, n_maturities), rows = strikes, columns = maturities

The example in main() re-creates the synthetic implied volatility and Black–Scholes
prices used in Parts A/B. To use your Part B output, replace these arrays with
its strike grid, maturity grid and call-price matrix.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass
class DupireResult:
    local_vol: np.ndarray
    local_variance: np.ndarray
    raw_variance: np.ndarray
    numerator: np.ndarray
    denominator: np.ndarray
    dC_dT: np.ndarray
    dC_dK: np.ndarray
    d2C_dK2: np.ndarray
    flags: np.ndarray  # Boolean: numerically suspect / protected points
    reasons: np.ndarray  # String reason(s) for each point


def dupire_local_volatility(
    strikes: np.ndarray,
    maturities: np.ndarray,
    call_prices: np.ndarray,
    r: float = 0.03,
    q: float = 0.0,
    denominator_floor: float = 1e-8,
    variance_floor: float = 1e-6,
    volatility_cap: float = 3.0,
    flag_boundary_points: bool = True,
) -> DupireResult:
    """Estimate local volatility with second-order finite differences.

    Safeguards prevent division by small/nonpositive denominators and enforce
    variance floors/volatility caps; flags preserve the distinction between a
    numerically protected estimate and a reliable one.
    """
    k = np.asarray(strikes, dtype=float)
    t = np.asarray(maturities, dtype=float)
    c = np.asarray(call_prices, dtype=float)

    if k.ndim != 1 or t.ndim != 1 or len(k) < 3 or len(t) < 3:
        raise ValueError("Provide 1D strike and maturity grids with at least three values each.")
    if np.any(~np.isfinite(k)) or np.any(~np.isfinite(t)) or np.any(k <= 0) or np.any(t <= 0):
        raise ValueError("Strikes and maturities must be finite and strictly positive.")
    if np.any(np.diff(k) <= 0) or np.any(np.diff(t) <= 0):
        raise ValueError("Strikes and maturities must be strictly increasing.")
    if c.shape != (len(k), len(t)) or np.any(~np.isfinite(c)):
        raise ValueError("call_prices must be finite and have shape (n_strikes, n_maturities).")
    if denominator_floor <= 0 or variance_floor <= 0 or volatility_cap <= 0:
        raise ValueError("Safety parameters must all be positive.")
    if variance_floor > volatility_cap**2:
        raise ValueError("variance_floor cannot exceed volatility_cap squared.")

    # axis=0 is strike K; axis=1 is maturity T; allows non-uniform grids.
    dC_dT = np.gradient(c, t, axis=1, edge_order=2)
    dC_dK = np.gradient(c, k, axis=0, edge_order=2)
    d2C_dK2 = np.gradient(dC_dK, k, axis=0, edge_order=2)

    K = k[:, None]
    numerator = dC_dT + q * c + (r - q) * K * dC_dK
    denominator = 0.5 * K**2 * d2C_dK2

    reasons = np.full(c.shape, "", dtype=object)

    def add_reason(mask: np.ndarray, label: str) -> None:
        reasons[mask] = np.where(reasons[mask] == "", label, reasons[mask] + "; " + label)

    small_or_nonpositive_denominator = denominator <= denominator_floor
    add_reason(small_or_nonpositive_denominator, "denominator <= floor")
    add_reason(numerator < 0, "negative numerator")

    # Preserve raw results for diagnostics instead of hiding divisions.
    raw_variance = np.full(c.shape, np.nan)
    eligible = denominator > denominator_floor
    np.divide(numerator, denominator, out=raw_variance, where=eligible)
    add_reason(eligible & (raw_variance < variance_floor), "variance below floor")
    add_reason(eligible & (raw_variance > volatility_cap**2), "volatility above cap")

    if flag_boundary_points:
        boundary = np.zeros_like(c, dtype=bool)
        boundary[[0, -1], :] = True
        boundary[:, [0, -1]] = True
        add_reason(boundary, "boundary finite differences")

    # Stabilised output for numerical use, *not* an assertion of calibration quality.
    safe_denominator = np.maximum(denominator, denominator_floor)
    safe_variance = numerator / safe_denominator
    local_variance = np.clip(safe_variance, variance_floor, volatility_cap**2)
    local_vol = np.sqrt(local_variance)
    flags = reasons != ""

    return DupireResult(local_vol, local_variance, raw_variance, numerator,
                        denominator, dC_dT, dC_dK, d2C_dK2, flags, reasons)


def sample_call_surface() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recreate the example synthetic implied vol and corresponding BS call prices."""
    S0, r, q = 100.0, 0.03, 0.0
    strikes = np.arange(60.0, 141.0, 10.0)
    maturities = np.array([1 / 12, 0.25, 0.5, 1.0, 2.0])
    K, T = np.meshgrid(strikes, maturities, indexing="ij")
    log_moneyness = np.log(K / S0)
    implied_vol = (0.20 - 0.08 * log_moneyness + 0.12 * log_moneyness**2
                   + 0.02 * (1 - np.exp(-T)))
    d1 = (np.log(S0 / K) + (r - q + 0.5 * implied_vol**2) * T) / (implied_vol * np.sqrt(T))
    d2 = d1 - implied_vol * np.sqrt(T)
    call_prices = S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return strikes, maturities, implied_vol, call_prices


def save_outputs(
    out_dir: Path, strikes: np.ndarray, maturities: np.ndarray,
    implied_vol: np.ndarray, call_prices: np.ndarray, result: DupireResult,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    K, T = np.meshgrid(strikes, maturities, indexing="ij")
    table = pd.DataFrame({
        "strike": K.ravel(), "maturity": T.ravel(),
        "implied_vol": implied_vol.ravel(), "call_price": call_prices.ravel(),
        "dC_dT": result.dC_dT.ravel(), "dC_dK": result.dC_dK.ravel(),
        "d2C_dK2": result.d2C_dK2.ravel(),
        "numerator": result.numerator.ravel(),
        "denominator": result.denominator.ravel(),
        "raw_local_variance": result.raw_variance.ravel(),
        "protected_local_variance": result.local_variance.ravel(),
        "protected_local_vol": result.local_vol.ravel(),
        "unstable": result.flags.ravel(), "reason": result.reasons.ravel(),
    })
    table.to_csv(out_dir / "dupire_grid_results.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, surface, title in [
        (axes[0], result.local_vol, "Protected Dupire local volatility"),
        (axes[1], result.flags.astype(int), "Flagged grid points (1 = flagged)"),
    ]:
        im = ax.pcolormesh(maturities, strikes, surface, shading="nearest", cmap="viridis")
        ax.set_xlabel("Maturity T (years)")
        ax.set_ylabel("Strike K")
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
    fig.savefig(out_dir / "dupire_diagnostics.png", dpi=180)
    plt.close(fig)


def main() -> None:
    strikes, maturities, implied_vol, call_prices = sample_call_surface()
    result = dupire_local_volatility(strikes, maturities, call_prices)
    output_dir = Path(__file__).resolve().parent / "part_c_results"
    save_outputs(output_dir, strikes, maturities, implied_vol, call_prices, result)

    n = result.flags.size
    flagged = np.count_nonzero(result.flags)
    print(f"Grid: {len(strikes)} strikes x {len(maturities)} maturities = {n} points")
    print(f"Protected local vol range: {result.local_vol.min():.6f} to {result.local_vol.max():.6f}")
    print(f"Flagged points (including boundaries): {flagged}/{n}")
    interior = result.flags[1:-1, 1:-1]
    print(f"Flagged interior points: {interior.sum()}/{interior.size}")
    print("Flag reasons:")
    for reason in ["denominator <= floor", "negative numerator", "variance below floor",
                   "volatility above cap", "boundary finite differences"]:
        count = sum(reason in s for s in result.reasons.ravel())
        print(f"  {reason}: {count}")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
