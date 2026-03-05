#!/usr/bin/env python3
"""Reconstruct historical TQQQ/SPXL option data and write to mercuriuslite archive."""
import sys
import os
import time
import warnings
import argparse

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcl_oculus import config, data_prep, reconstruct
from mcl_oculus.leverage_model import LeverageIVModel
from mcl_oculus.spread_model import SpreadModel, VolumeOIModel
import pandas as pd
import numpy as np

ARCHIVE = os.path.join(
    os.path.dirname(config.PROJECT_ROOT), 'mercuriuslite-dev', 'data', 'archive', 'option'
)


def build_fast_iv_predictor(base_daily, base_spot, model, date_norm):
    """Build IV predictor from base ETF daily options."""
    dtes, ivs = [], []
    for _, row in base_daily.iterrows():
        exp = pd.Timestamp(row['expiration'])
        dte = (exp - date_norm).days
        if dte < 5:
            continue
        iv = row.get('implied_volatility')
        if iv is None or not (0.02 < iv < 5.0):
            continue
        strike = row['strike']
        if base_spot <= 0:
            continue
        log_m = np.log(strike / base_spot)
        if abs(log_m) > 0.36:
            continue
        dtes.append(dte)
        ivs.append(iv)

    if not dtes:
        return None

    b_dtes = np.array(dtes)
    b_ivs = np.array(ivs)

    def predictor(dte_arr, log_m_arr):
        dte_arr = np.atleast_1d(dte_arr)
        log_m_arr = np.atleast_1d(log_m_arr)
        result = np.zeros(len(dte_arr))
        for i, (d, lm) in enumerate(zip(dte_arr, log_m_arr)):
            dte_tol = max(5, d * 0.3)
            mask = np.abs(b_dtes - d) <= dte_tol
            if mask.any():
                avg_base_iv = np.median(b_ivs[mask])
            else:
                avg_base_iv = np.median(b_ivs)
            R = model.predict_ratio(np.array([d]), np.array([lm]))
            result[i] = float(R.flatten()[0]) * avg_base_iv
        return np.clip(result, 0.01, 5.0)

    return predictor


def reconstruct_ticker(lev_ticker, base_ticker, start_date, end_date):
    """Reconstruct and write option CSVs for a leveraged ETF."""
    model_path = os.path.join(config.DATA_DIR, 'models',
                              f'{lev_ticker}_{base_ticker}_leverage.json')
    model = LeverageIVModel.load(model_path)

    lev_features = data_prep.build_market_features(lev_ticker)

    print(f'  Loading {base_ticker} parquet...')
    base_options = data_prep.load_github_parquet(base_ticker)
    base_options['date'] = pd.to_datetime(base_options['date'])
    base_by_date = {
        d: grp for d, grp in base_options.groupby(base_options['date'].dt.normalize())
    }
    base_features = data_prep.build_market_features(base_ticker)

    rate_df = data_prep.load_risk_free_rate()
    spread_model = SpreadModel()
    vol_oi_model = VolumeOIModel()

    trading_days = lev_features.index[
        (lev_features.index >= start_date) & (lev_features.index <= end_date)
    ]
    print(f'  Trading days: {len(trading_days)} ({start_date} to {end_date})')

    t0 = time.time()
    files_written = 0
    skipped = 0

    for idx, date in enumerate(trading_days):
        if (idx + 1) % 200 == 0 or idx == 0:
            elapsed = time.time() - t0
            rate = (idx + 1) / elapsed if elapsed > 0 else 0
            eta = (len(trading_days) - idx - 1) / rate if rate > 0 else 0
            print(f'  [{idx+1}/{len(trading_days)}] {date.strftime("%Y-%m-%d")} '
                  f'({rate:.1f} days/s, ETA {eta/60:.0f}min)', flush=True)

        S_adj = lev_features.loc[date, 'Close']
        if pd.isna(S_adj) or S_adj <= 0:
            skipped += 1
            continue
        S_unadj = S_adj * data_prep.cumulative_split_factor(lev_ticker, date)

        # Risk-free rate
        r = 0.04
        if date in rate_df.index:
            r = rate_df.loc[date, 'rate']
        elif date.normalize() in rate_df.index:
            r = rate_df.loc[date.normalize(), 'rate']
        else:
            prev = rate_df.index[rate_df.index <= date]
            if len(prev) > 0:
                r = rate_df.loc[prev[-1], 'rate']
        if pd.isna(r):
            r = 0.04

        date_norm = date.normalize()
        base_daily = base_by_date.get(date_norm)

        if base_daily is not None and len(base_daily) > 10:
            base_spot = base_features.loc[date, 'Close'] if date in base_features.index else 0
            iv_predictor = build_fast_iv_predictor(
                base_daily, base_spot, model, date_norm
            )
            if iv_predictor is None:
                skipped += 1
                continue
        else:
            vix = lev_features.loc[date, 'VIX'] if 'VIX' in lev_features.columns else 0.20
            base_iv = max(vix, 0.10)

            def make_fallback(m, biv):
                def predictor(dte_arr, log_m_arr):
                    R = m.predict_ratio(
                        np.atleast_1d(dte_arr), np.atleast_1d(log_m_arr)
                    )
                    return np.clip(R.flatten() * biv, 0.01, 5.0)
                return predictor

            iv_predictor = make_fallback(model, base_iv)

        for opt_type in ['call', 'put']:
            chain = reconstruct.reconstruct_chain_for_date(
                snapshot_date=date, ticker=lev_ticker, S_unadj=S_unadj,
                iv_predictor=iv_predictor, r=r,
                spread_model=spread_model, vol_oi_model=vol_oi_model,
                option_type=opt_type,
            )
            if not chain.empty:
                chain['lastPrice'] = chain['lastPrice'].round(2)
                chain['bid'] = chain['bid'].round(2)
                chain['ask'] = chain['ask'].round(2)
                chain['impliedVolatility'] = chain['impliedVolatility'].round(6)

                type_plural = 'calls' if opt_type == 'call' else 'puts'
                subdir = os.path.join(ARCHIVE, opt_type, lev_ticker, str(date.year))
                os.makedirs(subdir, exist_ok=True)
                fname = f'{lev_ticker}_{type_plural}_{date.strftime("%Y%m%d")}.csv'
                chain.to_csv(os.path.join(subdir, fname), index=False)
                files_written += 1

    elapsed = time.time() - t0
    print(f'  Done! {files_written} files, {skipped} skipped, {elapsed/60:.1f} min')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ticker', type=str, required=True, help='TQQQ or SPXL')
    parser.add_argument('--start', type=str, required=True)
    parser.add_argument('--end', type=str, required=True)
    args = parser.parse_args()

    lev_ticker = args.ticker.upper()
    base_ticker, _ = config.LEVERAGE_MAP[lev_ticker]

    print(f'{"="*60}')
    print(f'Reconstructing {lev_ticker} ({args.start} to {args.end})')
    print(f'{"="*60}')

    reconstruct_ticker(lev_ticker, base_ticker, args.start, args.end)


if __name__ == '__main__':
    main()
