"""Data preparation: load local data, split adjustment, feature engineering."""
import os
import glob
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from . import config


def load_ohlcv(ticker):
    """Load daily OHLCV data for a ticker from mercuriuslite archive."""
    # Handle tickers with special characters in filename
    fname = ticker.replace('^', '^') + '.csv'
    fpath = os.path.join(config.ARCHIVE_DIR, fname)
    df = pd.read_csv(fpath, parse_dates=['Date'], index_col='Date')
    # Ensure numeric columns
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def get_split_history(ticker):
    """Extract split history from OHLCV CSV's 'Stock Splits' column.

    Returns list of (date, split_ratio) sorted by date ascending.
    """
    df = load_ohlcv(ticker)
    if 'Stock Splits' not in df.columns:
        return []
    splits = df['Stock Splits'].dropna()
    splits = splits[splits != 0]
    splits = splits[splits != '']
    splits = pd.to_numeric(splits, errors='coerce').dropna()
    splits = splits[splits > 0]
    return [(d, r) for d, r in splits.items()]


def cumulative_split_factor(ticker, target_date=None):
    """Compute cumulative split factor from target_date to present.

    The factor converts split-adjusted CSV price to unadjusted trading price:
        unadjusted_price = adjusted_price * cumulative_split_factor(date)

    For a date before all splits, the factor equals the product of all split ratios.
    """
    splits = get_split_history(ticker)
    if not splits:
        return 1.0

    if target_date is None:
        target_date = datetime.now()
    if isinstance(target_date, str):
        target_date = pd.Timestamp(target_date)

    # Multiply all splits that happen AFTER target_date
    factor = 1.0
    for split_date, ratio in splits:
        if pd.Timestamp(split_date) > pd.Timestamp(target_date):
            factor *= ratio
    return factor


def adjusted_to_unadjusted(ticker, dates, adj_prices):
    """Convert split-adjusted prices to unadjusted prices for an array of dates.

    Args:
        ticker: stock ticker
        dates: array-like of dates
        adj_prices: array-like of split-adjusted prices

    Returns:
        numpy array of unadjusted prices
    """
    splits = get_split_history(ticker)
    if not splits:
        return np.array(adj_prices, dtype=float)

    dates = pd.DatetimeIndex(dates)
    unadj = np.array(adj_prices, dtype=float)

    for split_date, ratio in splits:
        split_ts = pd.Timestamp(split_date)
        mask = dates < split_ts
        unadj[mask] *= ratio

    return unadj


def load_risk_free_rate():
    """Load 13-week T-bill yield (^IRX) as risk-free rate.

    Returns DataFrame with Date index and 'rate' column (as decimal, e.g., 0.04 for 4%).
    """
    df = load_ohlcv('^IRX')
    rate = df['Close'].dropna() / 100.0  # Convert percentage to decimal
    rate = rate.rename('rate')
    return rate.to_frame()


def load_vix():
    """Load VIX daily data.

    Returns DataFrame with Date index and 'VIX' column (as decimal, e.g., 0.20 for VIX=20).
    """
    df = load_ohlcv('^VIX')
    vix = df['Close'].dropna() / 100.0
    vix = vix.rename('VIX')
    return vix.to_frame()


def compute_realized_volatility(close_series, windows=(10, 30, 60)):
    """Compute rolling annualized realized volatility.

    Args:
        close_series: pandas Series of close prices with DatetimeIndex
        windows: tuple of rolling window sizes in trading days

    Returns:
        DataFrame with columns like 'RV10', 'RV30', 'RV60'
    """
    log_returns = np.log(close_series / close_series.shift(1))
    result = pd.DataFrame(index=close_series.index)
    for w in windows:
        rv = log_returns.rolling(window=w).std() * np.sqrt(config.TRAD_DAYS_PER_YEAR)
        result[f'RV{w}'] = rv
    return result


def build_market_features(ticker):
    """Build aligned market features DataFrame for a ticker.

    Returns DataFrame with columns: Close, RV10, RV30, RV60, VIX, rate
    """
    ohlcv = load_ohlcv(ticker)
    close = ohlcv['Close'].dropna()

    # Realized volatility
    rv = compute_realized_volatility(close)

    # VIX
    vix = load_vix()

    # Risk-free rate
    rate = load_risk_free_rate()

    # Merge all
    features = pd.DataFrame({'Close': close})
    features = features.join(rv)
    features = features.join(vix)
    features = features.join(rate)

    # Forward fill rate and VIX for missing days
    features['VIX'] = features['VIX'].ffill()
    features['rate'] = features['rate'].ffill()

    return features.dropna(subset=['Close'])


def load_local_option_files(ticker, option_type='call'):
    """Load all local option CSV files for a ticker.

    Args:
        ticker: e.g., 'TQQQ'
        option_type: 'call' or 'put'

    Returns:
        DataFrame with all option records, plus 'snapshot_date' column
    """
    base = os.path.join(config.OPTION_DIR, option_type, ticker)
    if not os.path.exists(base):
        return pd.DataFrame()

    pattern = os.path.join(base, '**', f'{ticker}_*_{option_type}s_*.csv')
    # Try both naming conventions
    files = glob.glob(os.path.join(base, '**', '*.csv'), recursive=True)

    if not files:
        return pd.DataFrame()

    dfs = []
    for f in sorted(files):
        fname = os.path.basename(f)
        # Extract date from filename: TQQQ_calls_20250616.csv
        parts = fname.replace('.csv', '').split('_')
        date_str = parts[-1]
        try:
            snapshot_date = pd.Timestamp(datetime.strptime(date_str, '%Y%m%d'))
        except ValueError:
            continue

        df = pd.read_csv(f)
        df['snapshot_date'] = snapshot_date
        dfs.append(df)

    if not dfs:
        return pd.DataFrame()

    return pd.concat(dfs, ignore_index=True)


def load_all_local_options(ticker):
    """Load and merge call + put local option data for a ticker.

    Returns DataFrame with snapshot_date, and all option columns.
    """
    calls = load_local_option_files(ticker, 'call')
    puts = load_local_option_files(ticker, 'put')

    if calls.empty and puts.empty:
        return pd.DataFrame()

    return pd.concat([calls, puts], ignore_index=True)


def load_github_parquet(ticker):
    """Load GitHub historical option data (parquet format).

    Args:
        ticker: 'SPY' or 'QQQ'

    Returns:
        DataFrame with columns matching GitHub schema
    """
    parquet_dir = os.path.join(config.GITHUB_DATA_DIR, ticker.lower())
    options_path = os.path.join(parquet_dir, 'options.parquet')

    if not os.path.exists(options_path):
        raise FileNotFoundError(
            f"GitHub options parquet not found: {options_path}. "
            f"Run scripts/download_github_data.py first."
        )

    df = pd.read_parquet(options_path)
    return df


def github_to_local_format(github_df, ticker):
    """Convert GitHub parquet DataFrame to local 17-column CSV format.

    GitHub columns: contract_id, symbol, expiration, strike, type, last, mark,
                    bid, bid_size, ask, ask_size, volume, open_interest, date,
                    implied_volatility, delta, gamma, theta, vega, rho, in_the_money

    Local columns: contractSymbol, lastTradeDate, strike, lastPrice, bid, ask,
                   change, percentChange, volume, openInterest, impliedVolatility,
                   inTheMoney, contractSize, currency, symbol, type, expiration
    """
    out = pd.DataFrame()
    out['contractSymbol'] = github_df['contract_id']
    out['lastTradeDate'] = github_df['date']
    out['strike'] = github_df['strike']
    out['lastPrice'] = github_df['mark']  # mark = mid price
    out['bid'] = github_df['bid']
    out['ask'] = github_df['ask']
    out['change'] = 0.0
    out['percentChange'] = 0.0
    out['volume'] = github_df['volume']
    out['openInterest'] = github_df['open_interest']
    out['impliedVolatility'] = github_df['implied_volatility']
    out['inTheMoney'] = github_df['in_the_money']
    out['contractSize'] = 'REGULAR'
    out['currency'] = 'USD'
    out['symbol'] = ticker
    out['type'] = github_df['type']
    out['expiration'] = github_df['expiration']
    out['snapshot_date'] = pd.to_datetime(github_df['date'])

    # Also preserve Greeks for potential use
    for col in ['delta', 'gamma', 'theta', 'vega', 'rho']:
        if col in github_df.columns:
            out[col] = github_df[col]

    return out
