"""Stress tests for the Part A-E synthetic local-volatility calibration pipeline.

Run directly in VS Code or at the command line:
    python local_volatility_stress_tests.py
For a smoke test:
    python local_volatility_stress_tests.py --quick

Requirements: numpy, pandas, scipy, matplotlib.
Outputs are saved next to this script in local_volatility_stress_test_results/.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import norm

S0, R, Q = 100.0, 0.03, 0.0
EVAL_STRIKES = np.arange(60.0, 141.0, 10.0)
EVAL_MATURITIES = np.array([1 / 12, 0.25, 0.5, 1.0, 2.0])


@dataclass(frozen=True)
class VolParams:
    base: float = 0.20
    skew: float = -0.08
    curvature: float = 0.12
    term: float = 0.02


def implied_vol(K, T, p: VolParams):
    x = np.log(np.asarray(K, dtype=float) / S0)
    return p.base + p.skew * x + p.curvature * x**2 + p.term * (1 - np.exp(-np.asarray(T)))


def bs_call(K, T, sigma):
    K, T, sigma = np.broadcast_arrays(np.asarray(K, float), np.asarray(T, float), np.asarray(sigma, float))
    if np.any(sigma <= 0) or np.any(T <= 0):
        raise ValueError('Volatility and maturity must be strictly positive.')
    d1 = (np.log(S0 / K) + (R - Q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * np.exp(-Q*T) * norm.cdf(d1) - K * np.exp(-R*T) * norm.cdf(d2)


def input_surface(strikes, maturities, params):
    K, T = np.meshgrid(strikes, maturities, indexing='ij')
    iv = implied_vol(K, T, params)
    if np.any(iv <= 0):
        raise ValueError('An experimental implied volatility is not positive.')
    return iv, bs_call(K, T, iv)


def dupire_calibration(strikes, maturities, calls, denominator_floor=1e-8,
                       variance_floor=1e-6, volatility_cap=3.0):
    """Same finite-difference structure/safeguards as Part C, arrays [strike, maturity]."""
    # np.gradient accommodates non-equally spaced maturity coordinates.
    c_t = np.gradient(calls, maturities, axis=1, edge_order=2)
    c_k = np.gradient(calls, strikes, axis=0, edge_order=2)
    c_kk = np.gradient(c_k, strikes, axis=0, edge_order=2)
    K = np.asarray(strikes)[:, None]
    numerator = c_t + Q*calls + (R-Q)*K*c_k
    denominator = 0.5*K**2*c_kk
    safe_denom = np.maximum(denominator, denominator_floor)
    raw_var = numerator / safe_denom
    protected_var = np.clip(raw_var, variance_floor, volatility_cap**2)
    local_vol = np.sqrt(protected_var)

    # Boundary flags are diagnostic; distinguish them from genuine protection triggers.
    boundary = np.zeros(calls.shape, dtype=bool)
    boundary[[0, -1], :] = True
    boundary[:, [0, -1]] = True
    unstable = ((denominator <= denominator_floor) | (numerator < 0)
                | (raw_var < variance_floor) | (raw_var > volatility_cap**2)
                | ~np.isfinite(raw_var))
    return local_vol, boundary, unstable, denominator


def make_interpolator(strikes, maturities, local_vol):
    # Matches Part D: bilinear interpolation and nearest boundary extension.
    interpolator = RegularGridInterpolator(
        (maturities, strikes), local_vol.T,
        method='linear', bounds_error=False, fill_value=None,
    )
    def sigma(t, spot):
        spot = np.asarray(spot, float)
        pts = np.column_stack((
            np.full(spot.size, np.clip(t, maturities[0], maturities[-1])),
            np.clip(spot, strikes[0], strikes[-1]),
        ))
        return interpolator(pts)
    return sigma


def simulate_at_maturities(local_vol, maturity_grid, n_paths, steps_per_year, seed):
    """Simulate log-Euler with bounded memory; retain only requested maturity states.

    Use integer time steps (multiples of 12 per year) so 1M, 3M, 6M, 1Y, 2Y
    are all represented exactly and not silently rounded.
    """
    max_T = float(max(maturity_grid))
    n_steps = round(max_T * steps_per_year)
    dt = max_T / n_steps
    maturity_step = {float(T): round(float(T)/dt) for T in maturity_grid}
    for T, j in maturity_step.items():
        if not np.isclose(j*dt, T, rtol=0, atol=1e-12):
            raise ValueError(f'Maturity {T} is not on the simulation grid; use a multiple of 12 steps/year.')
    target_by_step = {j: T for T, j in maturity_step.items()}
    rng = np.random.default_rng(seed)
    S = np.full(n_paths, S0, dtype=float)
    saved = {}
    for step in range(n_steps):
        t = step * dt
        sigma = local_vol(t, S)
        if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
            raise ValueError(f'Invalid interpolated local vol at time step {step}.')
        Z = rng.standard_normal(n_paths)
        S *= np.exp((R-Q-0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)
        if not np.all(np.isfinite(S)) or np.any(S <= 0):
            raise FloatingPointError('Log-Euler paths contain invalid stock prices.')
        if step+1 in target_by_step:
            saved[target_by_step[step+1]] = S.copy()
    return saved


def evaluate_prices(snapshots, params):
    rows = []
    for T in EVAL_MATURITIES:
        S = snapshots[float(T)]
        iv = implied_vol(EVAL_STRIKES, T, params)
        benchmark = bs_call(EVAL_STRIKES, T, iv)
        payoff = np.exp(-R*T)*np.maximum(S[:, None]-EVAL_STRIKES[None, :], 0)
        prices = payoff.mean(axis=0)
        se = payoff.std(axis=0, ddof=1)/np.sqrt(len(S))
        for K, b, v, s in zip(EVAL_STRIKES, benchmark, prices, se):
            rows.append(dict(strike=K, maturity=T, input_bs_price=b, mc_price=v,
                             absolute_error=abs(v-b), relative_error_pct=100*abs(v-b)/max(b, 1e-10),
                             mc_standard_error=s, input_inside_mc_ci95=(abs(v-b) <= 1.96*s)))
    return pd.DataFrame(rows)


def check_no_arbitrage(strikes, maturities, prices):
    # Finite-grid checks (necessary diagnostics, not a proof of full static arbitrage freedom).
    dec = int(np.count_nonzero(np.diff(prices, axis=0) > 1e-9))
    slopes = np.diff(prices, axis=0)/np.diff(strikes)[:, None]
    convex = int(np.count_nonzero(np.diff(slopes, axis=0) < -1e-9))
    K, T = np.meshgrid(strikes, maturities, indexing='ij')
    intrinsic = np.maximum(S0*np.exp(-Q*T)-K*np.exp(-R*T), 0)
    lower = int(np.count_nonzero(prices < intrinsic-1e-9))
    upper = int(np.count_nonzero(prices > S0*np.exp(-Q*T)+1e-9))
    term = int(np.count_nonzero(np.diff(prices, axis=1) < -1e-9)) if Q == 0 and R >= 0 else np.nan
    return dict(strike_monotonicity_violations=dec, strike_convexity_violations=convex,
                lower_bound_violations=lower, upper_bound_violations=upper,
                maturity_monotonicity_violations=term)


def run_case(name, group, params, strikes, maturities, n_paths, steps_per_year, seed):
    start = perf_counter()
    iv, calls = input_surface(strikes, maturities, params)
    local, boundary, unstable, denom = dupire_calibration(strikes, maturities, calls)
    sigma = make_interpolator(strikes, maturities, local)
    paths = simulate_at_maturities(sigma, EVAL_MATURITIES, n_paths, steps_per_year, seed)
    comparison = evaluate_prices(paths, params)
    elapsed = perf_counter()-start
    n = unstable.size
    interior = ~boundary
    actual_protected = unstable & interior
    summary = dict(scenario=name, group=group, n_strikes=len(strikes),
                   n_maturities=len(maturities), n_grid_points=n,
                   n_paths=n_paths, steps_per_year=steps_per_year,
                   flagged_boundary_points=int(boundary.sum()),
                   flagged_interior_points=int(actual_protected.sum()),
                   protected_all_points=int(unstable.sum()),
                   negative_dupire_denominator_points=int((denom <= 0).sum()),
                   mean_absolute_error=comparison.absolute_error.mean(),
                   max_absolute_error=comparison.absolute_error.max(),
                   mean_mc_standard_error=comparison.mc_standard_error.mean(),
                   input_inside_mc_ci95=int(comparison.input_inside_mc_ci95.sum()),
                   n_evaluated_options=len(comparison), runtime_seconds=elapsed)
    return summary, comparison, check_no_arbitrage(strikes, maturities, calls)


def plot_sensitivity(summary, out_dir):
    groups = [g for g in summary.group.unique() if g != 'market_surface']
    fig, axes = plt.subplots(1, len(groups), figsize=(5*len(groups), 4.3), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, group in zip(axes, groups):
        sub = summary[summary.group == group]
        ax.plot(range(len(sub)), sub.mean_absolute_error, 'o-', label='Mean abs pricing error')
        ax.set_xticks(range(len(sub)), sub.scenario, rotation=35, ha='right', fontsize=8)
        ax.set_title(group.replace('_',' ').title())
        ax.set_ylabel('MAE (price units)')
        ax.grid(alpha=0.3)
    fig.savefig(out_dir/'sensitivity_pricing_error.png', dpi=170)
    plt.close(fig)


def main():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Part F local-volatility stress tests')
    parser.add_argument('--quick', action='store_true', help='Fast smoke test with fewer paths.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out-dir', type=Path,
                        default=folder/'local_volatility_stress_test_results')
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    params_base = VolParams()
    baseK, baseT = EVAL_STRIKES, EVAL_MATURITIES
    n_base = 1000 if args.quick else 10000
    path_counts = [500, 1000, 2000] if args.quick else [2000, 5000, 10000, 20000]
    step_counts = [24, 60, 120] if args.quick else [60, 120, 252, 504]
    base_steps = 24 if args.quick else 252

    # Each market-shape or grid scenario RECALIBRATES Dupire from new BS prices.
    cases = [
        ('Baseline', 'market_surface', params_base, baseK, baseT, n_base, base_steps),
        ('Flat volatility', 'market_surface', VolParams(.20, 0, 0, 0), baseK, baseT, n_base, base_steps),
        ('Strong skew', 'market_surface', VolParams(.20, -.20, .12, .02), baseK, baseT, n_base, base_steps),
        ('High curvature', 'market_surface', VolParams(.20, -.08, .35, .02), baseK, baseT, n_base, base_steps),
        ('Coarse 5x3', 'grid_resolution', params_base, np.linspace(60,140,5), np.array([1/12,1,2]), n_base, base_steps),
        ('Base 9x5', 'grid_resolution', params_base, baseK, baseT, n_base, base_steps),
        ('Fine 17x9', 'grid_resolution', params_base, np.linspace(60,140,17),
         np.array([1/12,1/6,.25,.375,.5,.75,1,1.5,2]), n_base, base_steps),
    ]
    for n in path_counts:
        cases.append((f'{n:,} paths', 'mc_paths', params_base, baseK, baseT, n, base_steps))
    for n in step_counts:
        cases.append((f'{n} steps/year', 'time_steps', params_base, baseK, baseT, n_base, n))

    summaries, price_tables, arb_rows = [], [], []
    for name, group, p, strikes, maturities, n_paths, steps in cases:
        print(f'Running {name} ...', flush=True)
        s, prices, checks = run_case(name, group, p, strikes, maturities, n_paths, steps, args.seed)
        summaries.append(s)
        prices.insert(0, 'scenario', name)
        prices.insert(1, 'group', group)
        price_tables.append(prices)
        arb_rows.append(dict(scenario=name, group=group, **checks))
        print(f"  MAE={s['mean_absolute_error']:.5f}, interior flags={s['flagged_interior_points']}, "
              f"runtime={s['runtime_seconds']:.2f}s", flush=True)
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(args.out_dir/'sensitivity_analysis.csv', index=False)
    pd.concat(price_tables, ignore_index=True).to_csv(args.out_dir/'pricing_comparison_by_scenario.csv', index=False)
    pd.DataFrame(arb_rows).to_csv(args.out_dir/'no_arbitrage_checks_by_scenario.csv', index=False)
    plot_sensitivity(summary_df, args.out_dir)
    print('\nCompleted. Main sensitivity table:\n')
    print(summary_df[['scenario','mean_absolute_error','mean_mc_standard_error',
                      'flagged_interior_points','runtime_seconds']].to_string(index=False))
    print(f'\nResults saved to: {args.out_dir}')


if __name__ == '__main__':
    main()
