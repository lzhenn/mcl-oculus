#!/usr/bin/env python3
"""Run validation and generate report.

Usage:
    conda run -n mcl_test python scripts/run_validation.py [--ticker TQQQ]
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcl_oculus import config, data_prep, iv_extraction, validate
from mcl_oculus.leverage_model import LeverageIVModel


def validate_leverage_model(lev_ticker):
    """Run full validation for a leveraged ETF model."""
    base_ticker, leverage_ratio = config.LEVERAGE_MAP[lev_ticker]

    print(f"\n{'='*60}")
    print(f"Validating {lev_ticker}/{base_ticker} leverage model")
    print(f"{'='*60}")

    # Load IV data
    print("\nLoading option data...")
    lev_options = data_prep.load_all_local_options(lev_ticker)
    lev_features = data_prep.build_market_features(lev_ticker)
    lev_iv = iv_extraction.prepare_iv_surface_data(lev_options, lev_features, lev_ticker)

    base_options = data_prep.load_all_local_options(base_ticker)
    if base_options.empty:
        github_df = data_prep.load_github_parquet(base_ticker)
        base_options = data_prep.github_to_local_format(github_df, base_ticker)
        lev_dates = lev_iv['snapshot_date'].unique()
        if len(lev_dates) > 0:
            base_options = base_options[
                base_options['snapshot_date'].between(lev_dates.min(), lev_dates.max())
            ]

    base_features = data_prep.build_market_features(base_ticker)
    base_iv = iv_extraction.prepare_iv_surface_data(base_options, base_features, base_ticker)

    print(f"  {lev_ticker} IV records: {len(lev_iv)}")
    print(f"  {base_ticker} IV records: {len(base_iv)}")

    # Load fitted model
    model_path = os.path.join(config.DATA_DIR, 'models', f'{lev_ticker}_{base_ticker}_leverage.json')
    if os.path.exists(model_path):
        model = LeverageIVModel.load(model_path)
        print(f"\nLoaded model from {model_path}")
    else:
        print(f"\nNo saved model found. Fitting fresh model...")
        model = LeverageIVModel(lev_ticker, base_ticker, leverage_ratio)
        model.fit(lev_iv, base_iv)

    # Generate validation report
    report_path = os.path.join(config.DATA_DIR, 'reports', f'{lev_ticker}_validation.json')
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    report = validate.generate_validation_report(
        lev_iv, base_iv, model, output_path=report_path
    )

    return report


def validate_github_vs_local(ticker):
    """Cross-validate GitHub data vs local data for overlap period."""
    print(f"\n{'='*60}")
    print(f"Cross-validating {ticker} GitHub vs Local data")
    print(f"{'='*60}")

    # Load local data
    local_options = data_prep.load_all_local_options(ticker)
    if local_options.empty:
        print(f"  No local option data for {ticker}")
        return

    # Load GitHub data
    try:
        github_df = data_prep.load_github_parquet(ticker)
        github_local = data_prep.github_to_local_format(github_df, ticker)
    except FileNotFoundError:
        print(f"  No GitHub data for {ticker}")
        return

    # Find overlap period
    local_dates = pd.to_datetime(local_options['snapshot_date']).dt.normalize().unique()
    github_dates = pd.to_datetime(github_local['snapshot_date']).dt.normalize().unique()
    overlap_dates = set(local_dates) & set(github_dates)

    import pandas as pd

    if not overlap_dates:
        print(f"  No overlapping dates between GitHub and local data")
        return

    print(f"  Overlap period: {min(overlap_dates).date()} to {max(overlap_dates).date()}")
    print(f"  {len(overlap_dates)} overlapping dates")

    # Compare IVs on overlapping dates
    local_overlap = local_options[
        pd.to_datetime(local_options['snapshot_date']).dt.normalize().isin(overlap_dates)
    ]
    github_overlap = github_local[
        pd.to_datetime(github_local['snapshot_date']).dt.normalize().isin(overlap_dates)
    ]

    # Merge on date, strike, expiration, type
    local_sub = local_overlap[['snapshot_date', 'strike', 'expiration', 'type', 'impliedVolatility']].copy()
    github_sub = github_overlap[['snapshot_date', 'strike', 'expiration', 'type', 'impliedVolatility']].copy()

    local_sub['snapshot_date'] = pd.to_datetime(local_sub['snapshot_date']).dt.normalize()
    github_sub['snapshot_date'] = pd.to_datetime(github_sub['snapshot_date']).dt.normalize()
    local_sub['expiration'] = pd.to_datetime(local_sub['expiration']).dt.normalize()
    github_sub['expiration'] = pd.to_datetime(github_sub['expiration']).dt.normalize()

    merged = local_sub.merge(github_sub, on=['snapshot_date', 'strike', 'expiration', 'type'],
                             suffixes=('_local', '_github'))

    if merged.empty:
        print(f"  No matching records for comparison")
        return

    iv_diff = merged['impliedVolatility_local'] - merged['impliedVolatility_github']
    print(f"  Matched records: {len(merged)}")
    print(f"  IV difference (local - github):")
    print(f"    Mean:   {iv_diff.mean():.4f}")
    print(f"    Median: {iv_diff.median():.4f}")
    print(f"    Std:    {iv_diff.std():.4f}")
    print(f"    MAE:    {iv_diff.abs().mean():.4f}")


def main():
    parser = argparse.ArgumentParser(description='Validate reconstructed option data')
    parser.add_argument('--ticker', type=str, default=None,
                        help='Specific ticker to validate')
    args = parser.parse_args()

    tickers = [args.ticker.upper()] if args.ticker else list(config.LEVERAGE_MAP.keys())

    for ticker in tickers:
        if ticker in config.LEVERAGE_MAP:
            validate_leverage_model(ticker)

    # Cross-validate GitHub vs local for base ETFs
    for base in config.GITHUB_TICKERS:
        validate_github_vs_local(base)


if __name__ == '__main__':
    main()
