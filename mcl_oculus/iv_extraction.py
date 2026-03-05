"""IV extraction, quality filtering, and put-call parity checks."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from . import config


def bs_price(S, K, T, r, sigma, option_type='call'):
    """Black-Scholes European option price."""
    T = max(1.0 / 365, T)
    sigma = max(0.001, sigma)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == 'call':
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def implied_vol_from_price(S, K, T, r, market_price, option_type='call',
                           vol_bounds=(0.01, 5.0)):
    """Compute implied volatility by inverting Black-Scholes.

    Returns IV or np.nan if solver fails.
    """
    if market_price <= 0 or T <= 0 or S <= 0 or K <= 0:
        return np.nan

    # Check intrinsic value bounds
    if option_type == 'call':
        intrinsic = max(0, S - K * np.exp(-r * T))
        upper_bound = S
    else:
        intrinsic = max(0, K * np.exp(-r * T) - S)
        upper_bound = K * np.exp(-r * T)

    if market_price < intrinsic * 0.99 or market_price > upper_bound * 1.01:
        return np.nan

    def objective(sigma):
        return bs_price(S, K, T, r, sigma, option_type) - market_price

    try:
        iv = brentq(objective, vol_bounds[0], vol_bounds[1], xtol=1e-6)
        return iv
    except (ValueError, RuntimeError):
        return np.nan


def compute_moneyness_dte(df, spot_col='S_unadj'):
    """Add moneyness and DTE columns to option DataFrame.

    Args:
        df: DataFrame with 'strike', 'expiration', 'snapshot_date', and spot_col
    """
    df = df.copy()
    df['expiration'] = pd.to_datetime(df['expiration'])
    df['snapshot_date'] = pd.to_datetime(df['snapshot_date'])
    df['DTE'] = (df['expiration'] - df['snapshot_date']).dt.days
    df['moneyness'] = df['strike'] / df[spot_col]
    df['log_moneyness'] = np.log(df['moneyness'])
    return df


def filter_liquid_options(df, min_bid=None, min_oi=None, iv_range=None):
    """Filter for liquid, well-priced options.

    Default thresholds from config if not provided.
    """
    if min_bid is None:
        min_bid = config.MIN_BID
    if min_oi is None:
        min_oi = config.MIN_OI
    if iv_range is None:
        iv_range = config.IV_RANGE

    mask = pd.Series(True, index=df.index)

    if 'bid' in df.columns:
        mask &= df['bid'] > min_bid
    if 'ask' in df.columns:
        mask &= df['ask'] > 0
    if 'openInterest' in df.columns:
        mask &= df['openInterest'] >= min_oi
    if 'impliedVolatility' in df.columns:
        mask &= df['impliedVolatility'] >= iv_range[0]
        mask &= df['impliedVolatility'] <= iv_range[1]
    if 'DTE' in df.columns:
        mask &= df['DTE'] >= 5  # exclude near-expiry noise

    # Check for sentinel IV values (e.g., 0.500005 or ~0.0)
    if 'impliedVolatility' in df.columns:
        sentinel_mask = np.abs(df['impliedVolatility'] - 0.500005) < 0.0001
        mask &= ~sentinel_mask

    return df[mask].copy()


def add_mid_price(df):
    """Add mid price column from bid/ask."""
    df = df.copy()
    has_bidask = (df['bid'] > 0) & (df['ask'] > 0)
    df['mid_price'] = np.where(
        has_bidask,
        (df['bid'] + df['ask']) / 2,
        df['lastPrice']
    )
    return df


def putcall_parity_check(df, spot_col='S_unadj', rate_col='rate', max_iv_diff=0.05):
    """Cross-check call vs put IV for same (date, strike, expiration).

    Flags pairs where |call_IV - put_IV| > max_iv_diff.
    Returns DataFrame with 'canonical_iv' column using the more liquid side.
    """
    calls = df[df['type'] == 'call'][['snapshot_date', 'strike', 'expiration',
                                       'impliedVolatility', 'volume', 'openInterest']]
    puts = df[df['type'] == 'put'][['snapshot_date', 'strike', 'expiration',
                                     'impliedVolatility', 'volume', 'openInterest']]

    calls = calls.rename(columns={
        'impliedVolatility': 'call_iv', 'volume': 'call_vol', 'openInterest': 'call_oi'
    })
    puts = puts.rename(columns={
        'impliedVolatility': 'put_iv', 'volume': 'put_vol', 'openInterest': 'put_oi'
    })

    merged = calls.merge(puts, on=['snapshot_date', 'strike', 'expiration'], how='inner')
    merged['iv_diff'] = np.abs(merged['call_iv'] - merged['put_iv'])

    # Use more liquid side as canonical
    call_liquidity = merged['call_vol'].fillna(0) + merged['call_oi'].fillna(0)
    put_liquidity = merged['put_vol'].fillna(0) + merged['put_oi'].fillna(0)
    merged['canonical_iv'] = np.where(
        call_liquidity >= put_liquidity,
        merged['call_iv'],
        merged['put_iv']
    )

    flagged = merged[merged['iv_diff'] > max_iv_diff]
    n_flagged = len(flagged)
    n_total = len(merged)
    if n_total > 0:
        pct = 100 * n_flagged / n_total
        print(f"Put-call parity: {n_flagged}/{n_total} pairs ({pct:.1f}%) "
              f"with IV diff > {max_iv_diff:.0%}")

    return merged


def prepare_iv_surface_data(option_df, features_df, ticker):
    """Prepare clean IV surface data for model fitting.

    Args:
        option_df: raw option data with snapshot_date, strike, expiration, etc.
        features_df: market features with Close, VIX, rate, RV columns
        ticker: the ticker symbol

    Returns:
        DataFrame with: snapshot_date, strike, DTE, moneyness, log_moneyness,
                       impliedVolatility, VIX, RV30, rate, S_unadj, type
    """
    from . import data_prep

    df = option_df.copy()
    df['snapshot_date'] = pd.to_datetime(df['snapshot_date'])

    # Add unadjusted spot price
    dates = df['snapshot_date'].values
    adj_prices = features_df.reindex(df['snapshot_date'])['Close'].values
    unadj_prices = data_prep.adjusted_to_unadjusted(ticker, dates, adj_prices)
    df['S_unadj'] = unadj_prices

    # Compute moneyness and DTE
    df = compute_moneyness_dte(df, spot_col='S_unadj')

    # Filter liquid options
    df = filter_liquid_options(df)

    # Add mid price
    df = add_mid_price(df)

    # Add market features
    feat = features_df[['VIX', 'rate', 'RV10', 'RV30', 'RV60']].copy()
    feat.index = feat.index.normalize()
    df = df.merge(feat, left_on=df['snapshot_date'].dt.normalize(),
                  right_index=True, how='left')
    df = df.drop(columns=['key_0'], errors='ignore')

    # Filter DTE range relevant for reconstruction
    df = df[(df['DTE'] >= 5) & (df['DTE'] <= 400)]

    # Filter moneyness range
    df = df[(df['moneyness'] >= 0.50) & (df['moneyness'] <= 1.60)]

    return df
