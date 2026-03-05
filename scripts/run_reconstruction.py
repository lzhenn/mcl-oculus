#!/usr/bin/env python3
"""Main entry point: fit models and reconstruct historical option chains.

Usage:
    conda run -n mcl_test python scripts/run_reconstruction.py [--ticker TQQQ] [--skip-download]
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcl_oculus import config, data_prep, iv_extraction
from mcl_oculus.leverage_model import LeverageIVModel, FallbackIVModel
from mcl_oculus.spread_model import SpreadModel, VolumeOIModel
from mcl_oculus import output


def fit_models_for_pair(lev_ticker, base_ticker):
    """Fit leverage model, spread model, and volume/OI model for a ticker pair.

    Uses the overlap period where both leveraged and base ETF have local option data.
    """
    leverage_ratio = config.LEVERAGE_MAP[lev_ticker][1]
    print(f"\n{'='*60}")
    print(f"Fitting models: {lev_ticker} (leveraged) / {base_ticker} (base)")
    print(f"Leverage ratio: {leverage_ratio}x")
    print(f"{'='*60}")

    # --- Load and prepare leveraged ETF option data ---
    print(f"\nLoading {lev_ticker} local option data...")
    lev_options = data_prep.load_all_local_options(lev_ticker)
    if lev_options.empty:
        raise ValueError(f"No local option data found for {lev_ticker}")
    print(f"  Loaded {len(lev_options)} records")

    lev_features = data_prep.build_market_features(lev_ticker)
    lev_iv = iv_extraction.prepare_iv_surface_data(lev_options, lev_features, lev_ticker)
    print(f"  After filtering: {len(lev_iv)} liquid IV records")

    # --- Load and prepare base ETF option data ---
    print(f"\nLoading {base_ticker} local option data...")
    base_options = data_prep.load_all_local_options(base_ticker)
    if base_options.empty:
        print(f"  No local option data for {base_ticker}, trying GitHub data...")
        # Use GitHub data for the overlap period
        github_df = data_prep.load_github_parquet(base_ticker)
        base_options = data_prep.github_to_local_format(github_df, base_ticker)
        # Filter to overlap period
        lev_dates = lev_iv['snapshot_date'].unique()
        if len(lev_dates) > 0:
            base_options = base_options[
                base_options['snapshot_date'].between(
                    lev_dates.min(), lev_dates.max()
                )
            ]

    print(f"  Loaded {len(base_options)} records")

    base_features = data_prep.build_market_features(base_ticker)
    base_iv = iv_extraction.prepare_iv_surface_data(base_options, base_features, base_ticker)
    print(f"  After filtering: {len(base_iv)} liquid IV records")

    # --- Fit leverage IV model ---
    print(f"\nFitting leverage IV model...")
    lev_model = LeverageIVModel(lev_ticker, base_ticker, leverage_ratio)
    lev_model.fit(lev_iv, base_iv)

    # Save model
    model_path = os.path.join(config.DATA_DIR, 'models', f'{lev_ticker}_{base_ticker}_leverage.json')
    lev_model.save(model_path)

    # --- Fit spread model ---
    print(f"\nFitting spread model from {lev_ticker} data...")
    spread_model = SpreadModel()
    iv_with_spread = lev_iv.copy()
    iv_with_spread = iv_extraction.add_mid_price(iv_with_spread)
    spread_model.fit(iv_with_spread)

    # --- Fit volume/OI model ---
    print(f"\nFitting volume/OI model...")
    vol_oi_model = VolumeOIModel()
    vol_oi_model.fit(lev_iv)

    # --- Fit fallback model (VIX-based) ---
    print(f"\nFitting fallback VIX-based model for {lev_ticker}...")
    fallback = FallbackIVModel(lev_ticker, leverage_ratio)
    fallback.fit(lev_iv)

    return lev_model, spread_model, vol_oi_model, fallback


def run_reconstruction(lev_ticker, start_date=None, end_date=None):
    """Run full reconstruction for a leveraged ETF."""
    base_ticker, leverage_ratio = config.LEVERAGE_MAP[lev_ticker]

    if start_date is None:
        # TQQQ/SPXL launched ~2010
        start_date = '2010-02-11'
    if end_date is None:
        end_date = '2025-06-15'

    # Fit models
    lev_model, spread_model, vol_oi_model, fallback = fit_models_for_pair(
        lev_ticker, base_ticker
    )

    # Run reconstruction
    print(f"\n{'='*60}")
    print(f"Reconstructing {lev_ticker} historical options")
    print(f"Period: {start_date} to {end_date}")
    print(f"{'='*60}")

    output.reconstruct_leveraged_etf(
        lev_ticker=lev_ticker,
        base_ticker=base_ticker,
        leverage_model=lev_model,
        spread_model=spread_model,
        vol_oi_model=vol_oi_model,
        start_date=start_date,
        end_date=end_date,
        fallback_model=fallback,
    )


def run_base_etf_conversion(ticker, start_date='2008-01-02', end_date='2025-06-15'):
    """Convert GitHub parquet data for base ETFs to local CSV format."""
    print(f"\n{'='*60}")
    print(f"Converting {ticker} GitHub data to CSV")
    print(f"Period: {start_date} to {end_date}")
    print(f"{'='*60}")

    output.reconstruct_base_etf_from_github(ticker, start_date, end_date)


def main():
    parser = argparse.ArgumentParser(description='Reconstruct historical option chains')
    parser.add_argument('--ticker', type=str, default=None,
                        help='Specific ticker to reconstruct (e.g., TQQQ). Default: all')
    parser.add_argument('--start', type=str, default=None, help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default=None, help='End date (YYYY-MM-DD)')
    parser.add_argument('--skip-download', action='store_true',
                        help='Skip GitHub data download step')
    parser.add_argument('--skip-base', action='store_true',
                        help='Skip base ETF (SPY/QQQ) conversion')
    args = parser.parse_args()

    # Step 0: Download GitHub data if needed
    if not args.skip_download:
        from scripts.download_github_data import main as download_main
        download_main()

    # Determine which tickers to process
    if args.ticker:
        tickers = [args.ticker.upper()]
    else:
        tickers = list(config.LEVERAGE_MAP.keys())  # TQQQ, SPXL

    # Step 1: Convert base ETF data (SPY, QQQ)
    if not args.skip_base:
        for base in config.GITHUB_TICKERS:
            run_base_etf_conversion(base, args.start or '2008-01-02', args.end or '2025-06-15')

    # Step 2: Reconstruct leveraged ETFs
    for ticker in tickers:
        if ticker in config.LEVERAGE_MAP:
            run_reconstruction(ticker, args.start, args.end)
        elif ticker in config.GITHUB_TICKERS:
            run_base_etf_conversion(ticker, args.start or '2008-01-02', args.end or '2025-06-15')
        else:
            print(f"Unknown ticker: {ticker}. Supported: {list(config.LEVERAGE_MAP.keys()) + config.GITHUB_TICKERS}")


if __name__ == '__main__':
    main()
