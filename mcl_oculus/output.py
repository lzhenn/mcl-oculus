"""Batch generation and CSV output for reconstructed option chains."""
import os
import numpy as np
import pandas as pd
from datetime import datetime
from . import config, data_prep, reconstruct


def get_trading_days(ticker, start_date, end_date):
    """Get trading days for a ticker between start_date and end_date.

    Uses the actual OHLCV data to determine trading days.
    """
    ohlcv = data_prep.load_ohlcv(ticker)
    mask = (ohlcv.index >= pd.Timestamp(start_date)) & (ohlcv.index <= pd.Timestamp(end_date))
    return ohlcv.index[mask]


def save_chain_csv(df, ticker, option_type, snapshot_date, output_dir=None):
    """Save option chain DataFrame to CSV in standard directory structure.

    Path: output_dir/{option_type}/{ticker}/{YYYY}/{ticker}_{calls|puts}_{YYYYMMDD}.csv
    """
    if output_dir is None:
        output_dir = config.OUTPUT_DIR

    date = pd.Timestamp(snapshot_date)
    type_plural = 'calls' if option_type == 'call' else 'puts'
    subdir = os.path.join(output_dir, option_type, ticker, str(date.year))
    os.makedirs(subdir, exist_ok=True)

    fname = f"{ticker}_{type_plural}_{date.strftime('%Y%m%d')}.csv"
    fpath = os.path.join(subdir, fname)

    df.to_csv(fpath, index=False)
    return fpath


def reconstruct_leveraged_etf(
    lev_ticker, base_ticker, leverage_model, spread_model, vol_oi_model,
    start_date='2010-02-11', end_date='2025-06-15',
    base_iv_source='github', output_dir=None, fallback_model=None,
):
    """Reconstruct full historical option chains for a leveraged ETF.

    Args:
        lev_ticker: e.g., 'TQQQ'
        base_ticker: e.g., 'QQQ'
        leverage_model: fitted LeverageIVModel
        spread_model: fitted SpreadModel
        vol_oi_model: fitted VolumeOIModel
        start_date: reconstruction start
        end_date: reconstruction end
        base_iv_source: 'github' to use GitHub parquet data
        output_dir: output directory (default: config.OUTPUT_DIR)
        fallback_model: FallbackIVModel for dates without base IV data
    """
    if output_dir is None:
        output_dir = config.OUTPUT_DIR

    # Load leveraged ETF features
    lev_features = data_prep.build_market_features(lev_ticker)

    # Load base ETF IV data
    if base_iv_source == 'github':
        base_options = data_prep.load_github_parquet(base_ticker)
        base_options['date'] = pd.to_datetime(base_options['date'])
        # Pre-group by date for fast lookup
        base_by_date = {
            d: grp for d, grp in base_options.groupby(base_options['date'].dt.normalize())
        }
    else:
        base_by_date = {}

    # Load risk-free rate
    rate_df = data_prep.load_risk_free_rate()

    # Get trading days
    trading_days = get_trading_days(lev_ticker, start_date, end_date)
    total_days = len(trading_days)
    print(f"Reconstructing {lev_ticker} options: {total_days} trading days "
          f"from {start_date} to {end_date}")

    files_written = 0
    for idx, date in enumerate(trading_days):
        if (idx + 1) % 100 == 0 or idx == 0:
            print(f"  Processing {idx + 1}/{total_days}: {date.strftime('%Y-%m-%d')}")

        # Get spot price (unadjusted)
        if date not in lev_features.index:
            continue
        S_adj = lev_features.loc[date, 'Close']
        if pd.isna(S_adj) or S_adj <= 0:
            continue

        S_unadj = S_adj * data_prep.cumulative_split_factor(lev_ticker, date)

        # Get risk-free rate
        r = 0.04  # default
        if date in rate_df.index:
            r = rate_df.loc[date, 'rate']
        elif date.normalize() in rate_df.index:
            r = rate_df.loc[date.normalize(), 'rate']
        else:
            # Forward-fill
            prev_dates = rate_df.index[rate_df.index <= date]
            if len(prev_dates) > 0:
                r = rate_df.loc[prev_dates[-1], 'rate']
        if pd.isna(r):
            r = 0.04

        # Build IV predictor
        date_norm = date.normalize()
        base_daily = base_by_date.get(date_norm)

        if base_daily is not None and len(base_daily) > 10:
            # Use leverage model with base ETF real IV
            def make_iv_predictor(base_data, lev_model, base_spot):
                # Pre-compute base IV lookup: store (dte, log_moneyness) -> iv
                # Filter to liquid options with valid IV
                base_iv_records = []
                for _, row in base_data.iterrows():
                    exp = pd.Timestamp(row['expiration'])
                    dte = (exp - date_norm).days
                    if dte < 5:
                        continue
                    iv = row.get('implied_volatility', row.get('impliedVolatility'))
                    if iv is None or not (0.02 < iv < 5.0):
                        continue
                    strike = row['strike']
                    if base_spot > 0:
                        log_m = np.log(strike / base_spot)
                    else:
                        continue
                    # Only keep options in reasonable moneyness range (0.7 to 1.3)
                    if abs(log_m) > 0.36:  # ~exp(0.36) = 1.43
                        continue
                    base_iv_records.append((dte, log_m, iv))

                def predictor(dte_arr, log_m_arr):
                    dte_arr = np.atleast_1d(dte_arr)
                    log_m_arr = np.atleast_1d(log_m_arr)
                    result = np.zeros(len(dte_arr))

                    for i, (d, lm) in enumerate(zip(dte_arr, log_m_arr)):
                        # Find base IV near this DTE, preferring near-ATM
                        dte_tol = max(5, d * 0.3)
                        nearby_ivs = [
                            iv for (bdte, blm, iv) in base_iv_records
                            if abs(bdte - d) <= dte_tol
                        ]
                        if nearby_ivs:
                            # Use median of near-ATM base IVs
                            avg_base_iv = np.median(nearby_ivs)
                        else:
                            # Fallback: use VIX as proxy
                            vix = lev_features.loc[date, 'VIX'] if date in lev_features.index else 0.20
                            avg_base_iv = max(vix, 0.10)

                        # Scale by leverage model
                        R = lev_model.predict_ratio(np.array([d]), np.array([lm]))
                        result[i] = float(R.flatten()[0]) * avg_base_iv

                    return np.clip(result, 0.01, 5.0)

                return predictor

            # Get base ETF spot price for moneyness calculation
            base_feat = data_prep.build_market_features(base_ticker)
            base_spot = base_feat.loc[date, 'Close'] if date in base_feat.index else 0
            iv_predictor = make_iv_predictor(base_daily, leverage_model, base_spot)
        elif fallback_model is not None:
            # Use VIX-based fallback
            vix = lev_features.loc[date, 'VIX'] if 'VIX' in lev_features.columns else 0.20
            rv30 = lev_features.loc[date, 'RV30'] if 'RV30' in lev_features.columns else None

            def make_fallback_predictor(fb_model, v, rv):
                def predictor(dte_arr, log_m_arr):
                    return fb_model.predict_iv(v, rv, dte_arr, log_m_arr)
                return predictor

            iv_predictor = make_fallback_predictor(fallback_model, vix, rv30)
        else:
            # Simple 3x VIX fallback
            vix = lev_features.loc[date, 'VIX'] if 'VIX' in lev_features.columns else 0.20
            base_iv = max(vix, 0.10)

            def make_simple_predictor(biv, lev_ratio=3.0):
                def predictor(dte_arr, log_m_arr):
                    dte_arr = np.atleast_1d(dte_arr)
                    log_m_arr = np.atleast_1d(log_m_arr)
                    # Simple model: IV = leverage * base_iv + skew * ln(m)
                    iv = lev_ratio * biv - 0.5 * lev_ratio * log_m_arr
                    return np.clip(iv, 0.01, 5.0)
                return predictor

            iv_predictor = make_simple_predictor(base_iv)

        # Generate chains for both calls and puts
        for opt_type in ['call', 'put']:
            chain = reconstruct.reconstruct_chain_for_date(
                snapshot_date=date,
                ticker=lev_ticker,
                S_unadj=S_unadj,
                iv_predictor=iv_predictor,
                r=r,
                spread_model=spread_model,
                vol_oi_model=vol_oi_model,
                option_type=opt_type,
            )

            if not chain.empty:
                save_chain_csv(chain, lev_ticker, opt_type, date, output_dir)
                files_written += 1

    print(f"Done! Wrote {files_written} CSV files to {output_dir}")


def reconstruct_base_etf_from_github(ticker, start_date='2008-01-02', end_date='2025-06-15',
                                      output_dir=None):
    """Convert GitHub parquet data for base ETFs (SPY/QQQ) to local CSV format.

    Args:
        ticker: 'SPY' or 'QQQ'
        start_date: start date
        end_date: end date
        output_dir: output directory
    """
    if output_dir is None:
        output_dir = config.OUTPUT_DIR

    print(f"Converting {ticker} GitHub parquet to CSV format...")

    github_df = data_prep.load_github_parquet(ticker)
    local_df = data_prep.github_to_local_format(github_df, ticker)

    # Filter date range
    local_df['snapshot_date'] = pd.to_datetime(local_df['snapshot_date'])
    mask = (local_df['snapshot_date'] >= pd.Timestamp(start_date)) & \
           (local_df['snapshot_date'] <= pd.Timestamp(end_date))
    local_df = local_df[mask]

    # Group by date and type, write CSVs
    files_written = 0
    for (date, opt_type), group in local_df.groupby([local_df['snapshot_date'].dt.normalize(), 'type']):
        chain = group[config.OUTPUT_COLUMNS].copy()
        save_chain_csv(chain, ticker, opt_type, date, output_dir)
        files_written += 1

    print(f"Done! Wrote {files_written} CSV files for {ticker}")
