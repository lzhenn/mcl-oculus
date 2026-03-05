"""Option chain reconstruction for a single date."""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from scipy.stats import norm
from . import config


def bs_call_price(S, K, T, r, sigma):
    """Vectorized Black-Scholes call price."""
    T = np.maximum(T, 1.0 / 365)
    sigma = np.maximum(sigma, 0.001)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put_price(S, K, T, r, sigma):
    """Vectorized Black-Scholes put price."""
    T = np.maximum(T, 1.0 / 365)
    sigma = np.maximum(sigma, 0.001)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def baw_american_put(S, K, T, r, sigma):
    """Barone-Adesi Whaley approximation for American put option.

    Adds early exercise premium to European put price.
    """
    T = max(T, 1.0 / 365)
    sigma = max(sigma, 0.001)

    euro_put = bs_put_price(S, K, T, r, sigma)

    # For very short-dated or deep OTM, American ≈ European
    if T < 1.0 / 365 or S / K > 1.5:
        return euro_put

    # BAW quadratic approximation
    M = 2 * r / (sigma**2)
    n = 2 * (r - 0.0) / (sigma**2)  # 0.0 = dividend yield
    q2 = (-(n - 1) - np.sqrt((n - 1)**2 + 4 * M / (1 - np.exp(-r * T)))) / 2

    if q2 >= 0:
        return euro_put  # No early exercise premium

    # Critical price (approximate)
    S_star = K  # Starting guess
    for _ in range(20):
        euro_at_star = bs_put_price(S_star, K, T, r, sigma)
        d1_star = (np.log(S_star / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        delta_star = norm.cdf(d1_star) - 1  # Put delta

        A2 = -(S_star / q2) * (1 - delta_star)
        # Early exercise condition
        resid = euro_at_star + A2 - (K - S_star)
        if abs(resid) < 1e-6:
            break
        # Newton step (simplified)
        S_star = S_star - resid * 0.5
        S_star = max(S_star, K * 0.01)

    if S >= S_star:
        d1_star = (np.log(S_star / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        delta_star = norm.cdf(d1_star) - 1
        A2 = -(S_star / q2) * (1 - delta_star)
        return euro_put + A2 * (S / S_star)**q2
    else:
        return max(K - S, euro_put)


def generate_strike_grid(S, moneyness_range=None, step=None):
    """Generate strike price grid around spot price.

    Args:
        S: spot price (unadjusted)
        moneyness_range: (low, high) as fraction of S
        step: dollar step between strikes

    Returns:
        numpy array of strike prices
    """
    if moneyness_range is None:
        moneyness_range = config.MONEYNESS_RANGE
    if step is None:
        step = config.STRIKE_STEP

    # Adjust step for very low-priced stocks
    if S < 10:
        step = 0.5
    elif S < 50:
        step = 1.0
    elif S < 200:
        step = 2.0
    else:
        step = 5.0

    low = max(step, np.floor(S * moneyness_range[0] / step) * step)
    high = np.ceil(S * moneyness_range[1] / step) * step

    return np.arange(low, high + step, step)


def generate_expiration_dates(snapshot_date, dte_range=(10, 200)):
    """Generate standard option expiration dates for given DTE range.

    Uses monthly (3rd Friday) and common weekly expirations.

    Args:
        snapshot_date: the trading date
        dte_range: (min_dte, max_dte)

    Returns:
        list of expiration dates
    """
    if isinstance(snapshot_date, str):
        snapshot_date = pd.Timestamp(snapshot_date)

    expirations = []

    # Generate monthly expirations (3rd Friday of each month)
    for month_offset in range(0, 12):
        year = snapshot_date.year + (snapshot_date.month + month_offset - 1) // 12
        month = (snapshot_date.month + month_offset - 1) % 12 + 1

        # Find 3rd Friday
        first_day = datetime(year, month, 1)
        # Friday = 4
        days_until_friday = (4 - first_day.weekday()) % 7
        first_friday = first_day + timedelta(days=days_until_friday)
        third_friday = first_friday + timedelta(weeks=2)

        dte = (third_friday - snapshot_date.to_pydatetime()).days
        if dte_range[0] <= dte <= dte_range[1]:
            expirations.append(pd.Timestamp(third_friday))

    # Also add some intermediate weekly expirations (Fridays) for finer DTE coverage
    for dte in range(dte_range[0], min(90, dte_range[1] + 1), 7):
        exp_date = snapshot_date + timedelta(days=dte)
        # Snap to nearest Friday
        days_to_friday = (4 - exp_date.weekday()) % 7
        if days_to_friday > 3:
            days_to_friday -= 7
        exp_friday = exp_date + timedelta(days=days_to_friday)
        actual_dte = (exp_friday - snapshot_date).days
        if dte_range[0] <= actual_dte <= dte_range[1]:
            expirations.append(pd.Timestamp(exp_friday))

    # Deduplicate and sort
    expirations = sorted(set(expirations))
    return expirations


def build_contract_symbol(ticker, expiration, option_type, strike):
    """Build OCC-format contract symbol.

    Format: TQQQ250620C00085000
    """
    exp_str = pd.Timestamp(expiration).strftime('%y%m%d')
    type_char = 'C' if option_type == 'call' else 'P'
    # Strike in 1/1000 format, 8 digits
    strike_int = int(round(strike * 1000))
    return f"{ticker}{exp_str}{type_char}{strike_int:08d}"


def reconstruct_chain_for_date(
    snapshot_date, ticker, S_unadj, iv_predictor, r, spread_model, vol_oi_model,
    option_type='call', dte_range=(10, 200)
):
    """Reconstruct a full option chain for one date and one option type.

    Args:
        snapshot_date: trading date
        ticker: e.g., 'TQQQ'
        S_unadj: unadjusted spot price
        iv_predictor: callable(dte, log_moneyness) -> IV array
        r: risk-free rate (annualized decimal)
        spread_model: SpreadModel instance
        vol_oi_model: VolumeOIModel instance
        option_type: 'call' or 'put'
        dte_range: (min, max) DTE

    Returns:
        DataFrame in 17-column output format
    """
    snapshot_date = pd.Timestamp(snapshot_date)
    strikes = generate_strike_grid(S_unadj)
    expirations = generate_expiration_dates(snapshot_date, dte_range)

    rows = []
    for exp_date in expirations:
        dte = (exp_date - snapshot_date).days
        if dte < dte_range[0] or dte > dte_range[1]:
            continue
        T = dte / config.DAYS_PER_YEAR

        log_m = np.log(strikes / S_unadj)
        moneyness = strikes / S_unadj

        # Filter to desired moneyness range
        mask = (moneyness >= config.MONEYNESS_RANGE[0]) & (moneyness <= config.MONEYNESS_RANGE[1])
        valid_strikes = strikes[mask]
        valid_log_m = log_m[mask]

        if len(valid_strikes) == 0:
            continue

        # Predict IV
        dte_arr = np.full(len(valid_strikes), float(dte))
        iv = iv_predictor(dte_arr, valid_log_m)
        if iv.ndim > 1:
            iv = iv.flatten()

        # Price options
        if option_type == 'call':
            prices = bs_call_price(S_unadj, valid_strikes, T, r, iv)
        else:
            # Use BAW for deep ITM puts
            prices = np.array([
                baw_american_put(S_unadj, K, T, r, s)
                if K / S_unadj > 1.15 else bs_put_price(S_unadj, K, T, r, s)
                for K, s in zip(valid_strikes, iv)
            ])

        prices = np.maximum(prices, 0.01)

        # Generate bid/ask spread
        half_spread = spread_model.predict(valid_log_m, dte_arr, iv)
        if np.isscalar(half_spread):
            half_spread = np.full(len(valid_strikes), half_spread)
        bid = prices * (1 - half_spread)
        ask = prices * (1 + half_spread)
        bid = np.maximum(bid, 0.0)

        # Generate volume and OI
        oi = vol_oi_model.predict_oi(valid_log_m)
        volume = vol_oi_model.predict_volume(valid_log_m)

        for i, K in enumerate(valid_strikes):
            itm = (option_type == 'call' and K < S_unadj) or \
                  (option_type == 'put' and K > S_unadj)

            rows.append({
                'contractSymbol': build_contract_symbol(ticker, exp_date, option_type, K),
                'lastTradeDate': snapshot_date.isoformat(),
                'strike': float(K),
                'lastPrice': float(prices[i]),
                'bid': float(bid[i]),
                'ask': float(ask[i]),
                'change': 0.0,
                'percentChange': 0.0,
                'volume': int(volume[i]) if np.isscalar(volume) is False else int(volume),
                'openInterest': int(oi[i]) if np.isscalar(oi) is False else int(oi),
                'impliedVolatility': float(iv[i]),
                'inTheMoney': itm,
                'contractSize': 'REGULAR',
                'currency': 'USD',
                'symbol': ticker,
                'type': option_type,
                'expiration': exp_date.strftime('%Y-%m-%d'),
            })

    return pd.DataFrame(rows, columns=config.OUTPUT_COLUMNS)
