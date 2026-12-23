"""Simulate local-volatility stock paths using Part C's saved Dupire grid.

Run Part C first. Its part_c_results/dupire_grid_results.csv file contains
strike, maturity and protected_local_vol columns.

Run this file directly from VS Code, or from a terminal:
    python local_volatility_path_simulation.py

Optionally override the surface file:
    python local_volatility_path_simulation.py --surface path/to/dupire_grid_results.csv
"""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator



def load_part_c_surface(csv_path):
    """Read Part C CSV and return (maturities, strikes, local vol[T, K])."""
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Part C output not found: {csv_path}\n"
            "Run part_c_dupire.py first, and put both scripts in the same folder."
        )

    df = pd.read_csv(csv_path)
    required = {"strike", "maturity", "protected_local_vol"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Part C CSV is missing columns: {sorted(missing)}")

    grid = df.pivot(index="maturity", columns="strike", values="protected_local_vol")
    maturities = grid.index.to_numpy(dtype=float)
    strikes = grid.columns.to_numpy(dtype=float)
    sigma_local = grid.to_numpy(dtype=float)
    if np.isnan(sigma_local).any():
        raise ValueError("Part C CSV does not contain a complete maturity-strike grid")
    return maturities, strikes, sigma_local


def build_local_vol_interpolator(maturities, strikes, sigma_local):
    """Return sigma_local(t, spot) using linear interpolation in two dimensions.

    Queries beyond the supplied grid use the nearest boundary value.
    """
    maturities = np.asarray(maturities, dtype=float)
    strikes = np.asarray(strikes, dtype=float)
    sigma_local = np.asarray(sigma_local, dtype=float)

    if maturities.ndim != 1 or strikes.ndim != 1:
        raise ValueError("maturities and strikes must be 1D arrays")
    if len(maturities) < 2 or len(strikes) < 2:
        raise ValueError("Both grids must contain at least two points")
    if np.any(np.diff(maturities) <= 0) or np.any(np.diff(strikes) <= 0):
        raise ValueError("Grid coordinates must be strictly increasing")
    if not np.all(np.isfinite(maturities)) or not np.all(np.isfinite(strikes)):
        raise ValueError("Grid coordinates must be finite")
    if sigma_local.shape != (len(maturities), len(strikes)):
        raise ValueError("sigma_local must have shape (len(maturities), len(strikes))")
    if not np.all(np.isfinite(sigma_local)) or np.any(sigma_local <= 0):
        raise ValueError("Local-volatility surface must contain finite positive values")

    interpolator = RegularGridInterpolator(
        (maturities, strikes), sigma_local, method="linear",
        bounds_error=False, fill_value=None,
    )

    def local_vol(t, spot):
        t, spot = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(spot, dtype=float))
        points = np.column_stack((
            np.clip(t, maturities[0], maturities[-1]).ravel(),
            np.clip(spot, strikes[0], strikes[-1]).ravel(),
        ))
        return interpolator(points).reshape(t.shape)

    return local_vol


def simulate_local_volatility_paths(local_vol, s0, r, q, maturity, n_paths=10000,
                                    n_steps=252, seed=42):
    """Simulate dS=(r-q)S dt + sigma_local(t,S) S dW by log-Euler."""
    if s0 <= 0 or maturity <= 0 or n_paths < 1 or n_steps < 1:
        raise ValueError("s0, maturity, n_paths and n_steps must be positive")

    rng = np.random.default_rng(seed)
    times = np.linspace(0.0, maturity, n_steps + 1)
    dt = maturity / n_steps
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = s0

    for j in range(n_steps):
        current = paths[:, j]
        sigma = np.asarray(local_vol(times[j], current))
        if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
            raise ValueError(f"Invalid interpolated volatility at step {j}")
        z = rng.standard_normal(n_paths)
        paths[:, j + 1] = current * np.exp(
            (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
        )
        if not np.all(np.isfinite(paths[:, j + 1])) or np.any(paths[:, j + 1] <= 0):
            raise FloatingPointError("A simulated price is nonpositive or nonfinite")

    return times, paths


def plot_stock_paths(times, paths, output_file, n_show=30):
    """Save a sample of simulated stock paths."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(times, paths[:n_show].T, linewidth=0.8, alpha=0.7)
    ax.set(xlabel="Time (years)", ylabel="Stock price",
           title="Simulated local-volatility stock paths")
    fig.tight_layout()
    fig.savefig(output_file, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Simulate local-volatility stock paths")
    parser.add_argument(
        "--surface", type=Path,
        default=Path(__file__).resolve().parent / "part_c_results" / "dupire_grid_results.csv",
        help="Path to Part C dupire_grid_results.csv",
    )
    parser.add_argument("--s0", type=float, default=100.0)
    parser.add_argument("--r", type=float, default=0.03)
    parser.add_argument("--q", type=float, default=0.0)
    parser.add_argument("--maturity", type=float, default=1.0)
    parser.add_argument("--n-paths", type=int, default=10000)
    parser.add_argument("--n-steps", type=int, default=252)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path,
                        default=Path(__file__).resolve().parent / "local_volatility_results")
    args = parser.parse_args()

    maturities, strikes, sigma_local = load_part_c_surface(args.surface)
    local_vol = build_local_vol_interpolator(maturities, strikes, sigma_local)
    times, paths = simulate_local_volatility_paths(
        local_vol, args.s0, args.r, args.q, args.maturity,
        args.n_paths, args.n_steps, args.seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "simulated_stock_paths.npz", times=times, paths=paths)
    plot_stock_paths(times, paths, args.out_dir / "simulated_stock_paths.png")
    print(f"Simulated {args.n_paths} paths with {args.n_steps} time steps.")
    print(f"Results saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
