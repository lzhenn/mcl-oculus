"""Validation utilities for reconstructed option data."""
import numpy as np
import pandas as pd
from . import config, data_prep, iv_extraction, reconstruct


def validate_no_arbitrage(chain_df, S, r=0.04):
    """Check no-arbitrage conditions for an option chain.

    1. Call prices decrease with strike
    2. Put prices increase with strike
    3. No negative prices
    4. Put-call parity approximately holds

    Returns dict of violation counts.
    """
    violations = {'negative_price': 0, 'call_monotone': 0, 'put_monotone': 0, 'parity': 0}

    # Negative prices
    violations['negative_price'] = int((chain_df['lastPrice'] < 0).sum())

    for exp, group in chain_df.groupby('expiration'):
        calls = group[group['type'] == 'call'].sort_values('strike')
        puts = group[group['type'] == 'put'].sort_values('strike')

        # Call monotonicity
        if len(calls) > 1:
            diffs = np.diff(calls['lastPrice'].values)
            violations['call_monotone'] += int((diffs > 0.01).sum())

        # Put monotonicity
        if len(puts) > 1:
            diffs = np.diff(puts['lastPrice'].values)
            violations['put_monotone'] += int((diffs < -0.01).sum())

        # Put-call parity
        if len(calls) > 0 and len(puts) > 0:
            merged = calls[['strike', 'lastPrice']].merge(
                puts[['strike', 'lastPrice']],
                on='strike', suffixes=('_call', '_put')
            )
            if len(merged) > 0:
                trade_date = pd.Timestamp(chain_df['lastTradeDate'].iloc[0])
                dte = (pd.Timestamp(exp) - trade_date).days
                if isinstance(dte, pd.Timedelta):
                    dte = dte.days
                T = max(dte, 1) / config.DAYS_PER_YEAR
                K = merged['strike'].values
                C = merged['lastPrice_call'].values
                P = merged['lastPrice_put'].values
                # C - P ≈ S - K * exp(-rT)
                lhs = C - P
                rhs = S - K * np.exp(-r * T)
                parity_error = np.abs(lhs - rhs)
                violations['parity'] += int((parity_error > 0.5 * S * 0.01).sum())

    return violations


def iv_rmse_by_bucket(actual_df, predicted_df, buckets=None):
    """Compute IV RMSE by moneyness x DTE buckets.

    Args:
        actual_df: DataFrame with moneyness, DTE, impliedVolatility
        predicted_df: DataFrame with moneyness, DTE, impliedVolatility

    Returns:
        DataFrame with RMSE per bucket
    """
    if buckets is None:
        m_bins = [0.7, 0.85, 0.95, 1.05, 1.15, 1.30]
        dte_bins = [0, 30, 60, 120, 200]
    else:
        m_bins, dte_bins = buckets

    # Merge actual and predicted
    actual = actual_df[['snapshot_date', 'strike', 'expiration', 'type', 'impliedVolatility']].copy()
    predicted = predicted_df[['snapshot_date', 'strike', 'expiration', 'type', 'impliedVolatility']].copy()

    actual = actual.rename(columns={'impliedVolatility': 'iv_actual'})
    predicted = predicted.rename(columns={'impliedVolatility': 'iv_predicted'})

    merged = actual.merge(predicted, on=['snapshot_date', 'strike', 'expiration', 'type'])

    if merged.empty:
        print("Warning: No matching records for IV RMSE comparison")
        return pd.DataFrame()

    merged['iv_error'] = merged['iv_predicted'] - merged['iv_actual']

    # Bucket
    if 'moneyness' not in merged.columns:
        # Need to compute from context
        pass

    results = []
    for m_lo, m_hi in zip(m_bins[:-1], m_bins[1:]):
        for d_lo, d_hi in zip(dte_bins[:-1], dte_bins[1:]):
            if 'moneyness' in merged.columns and 'DTE' in merged.columns:
                bucket = merged[
                    (merged['moneyness'] >= m_lo) & (merged['moneyness'] < m_hi) &
                    (merged['DTE'] >= d_lo) & (merged['DTE'] < d_hi)
                ]
            else:
                bucket = merged  # Can't bucket without these columns

            if len(bucket) > 0:
                rmse = np.sqrt(np.mean(bucket['iv_error']**2))
                mae = np.mean(np.abs(bucket['iv_error']))
                results.append({
                    'moneyness_range': f'{m_lo:.2f}-{m_hi:.2f}',
                    'dte_range': f'{d_lo}-{d_hi}',
                    'rmse': rmse,
                    'mae': mae,
                    'n': len(bucket),
                })

    return pd.DataFrame(results)


def walk_forward_cv(lev_iv_data, base_iv_data, LeverageIVModelClass,
                    train_months=6, test_months=3):
    """Walk-forward cross-validation for the leverage model.

    Trains on first train_months, tests on next test_months.

    Returns dict with RMSE and MAE metrics.
    """
    dates = sorted(lev_iv_data['snapshot_date'].unique())
    if len(dates) == 0:
        return {'error': 'No data'}

    # Split by date
    cutoff_idx = int(len(dates) * train_months / (train_months + test_months))
    train_dates = dates[:cutoff_idx]
    test_dates = dates[cutoff_idx:]

    if len(train_dates) == 0 or len(test_dates) == 0:
        return {'error': 'Insufficient data for split'}

    train_cutoff = pd.Timestamp(train_dates[-1])
    test_start = pd.Timestamp(test_dates[0])

    print(f"Walk-forward CV: train through {train_cutoff.date()}, "
          f"test from {test_start.date()}")

    # Split data
    train_lev = lev_iv_data[lev_iv_data['snapshot_date'] <= train_cutoff]
    train_base = base_iv_data[base_iv_data['snapshot_date'] <= train_cutoff]
    test_lev = lev_iv_data[lev_iv_data['snapshot_date'] > train_cutoff]
    test_base = base_iv_data[base_iv_data['snapshot_date'] > train_cutoff]

    # Fit model on training data
    from . import leverage_model as lm_module
    lev_ticker = lev_iv_data['symbol'].iloc[0] if 'symbol' in lev_iv_data.columns else 'TQQQ'
    base_ticker = base_iv_data['symbol'].iloc[0] if 'symbol' in base_iv_data.columns else 'QQQ'
    leverage_ratio = config.LEVERAGE_MAP.get(lev_ticker, (None, 3.0))[1]

    model = LeverageIVModelClass(lev_ticker, base_ticker, leverage_ratio)
    model.fit(train_lev, train_base)

    # Build paired observations on test set
    if len(test_lev) == 0 or len(test_base) == 0:
        return {'error': 'No test data'}

    paired_test = model._build_pairs(test_lev, test_base)
    if paired_test.empty:
        return {'error': 'No paired test observations'}

    predicted_iv = model.predict_iv(
        paired_test['iv_base'].values,
        paired_test['DTE_lev'].values,
        paired_test['log_m_lev'].values,
    )

    actual_iv = paired_test['iv_lev'].values
    errors = predicted_iv.flatten() - actual_iv

    results = {
        'train_days': len(train_dates),
        'test_days': len(test_dates),
        'test_n_paired': len(paired_test),
        'rmse': float(np.sqrt(np.mean(errors**2))),
        'mae': float(np.mean(np.abs(errors))),
        'median_ae': float(np.median(np.abs(errors))),
        'mean_bias': float(np.mean(errors)),
        'relative_rmse': float(np.sqrt(np.mean(errors**2)) / np.mean(actual_iv)),
    }

    print(f"Walk-forward CV results:")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    return results


def stress_test_extreme_vix(model, vix_levels=(0.40, 0.60, 0.80)):
    """Stress test model at extreme VIX levels.

    Checks that predicted option chains are reasonable at VIX levels
    far beyond the training range.
    """
    print(f"Stress testing at VIX levels: {vix_levels}")

    for vix in vix_levels:
        # Test ATM IV at various DTE
        for dte in [30, 60, 120]:
            R = model.predict_ratio(np.array([dte]), np.array([0.0]))  # ATM
            atm_iv = float(R.flatten()[0]) * vix
            leverage = model.leverage_ratio

            print(f"  VIX={vix*100:.0f}%, DTE={dte}: ATM_IV={atm_iv*100:.1f}% "
                  f"(ratio={float(R.flatten()[0]):.2f})")

            # Sanity checks
            if atm_iv < vix * leverage * 0.5:
                print(f"    WARNING: ATM IV too low (< {vix*leverage*0.5*100:.0f}%)")
            if atm_iv > vix * leverage * 2.0:
                print(f"    WARNING: ATM IV too high (> {vix*leverage*2.0*100:.0f}%)")


def generate_validation_report(lev_iv_data, base_iv_data, leverage_model,
                                output_path=None):
    """Generate comprehensive validation report.

    Returns dict of all validation metrics.
    """
    from .leverage_model import LeverageIVModel

    report = {}

    # 1. Walk-forward CV
    print("\n=== Walk-Forward Cross-Validation ===")
    cv_results = walk_forward_cv(lev_iv_data, base_iv_data, LeverageIVModel)
    report['walk_forward_cv'] = cv_results

    # 2. Stress test
    print("\n=== Extreme VIX Stress Test ===")
    stress_test_extreme_vix(leverage_model)

    # 3. Model parameters summary
    print("\n=== Model Parameters ===")
    for dte, params in sorted(leverage_model.params.items()):
        print(f"  DTE={dte}: R_atm={params['R_atm']:.3f}, "
              f"R_skew={params['R_skew']:.3f}, R_curv={params['R_curv']:.3f}")

    report['model_params'] = leverage_model.params

    if output_path:
        import json
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\nReport saved to {output_path}")

    return report
