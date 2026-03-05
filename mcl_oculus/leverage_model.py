"""Leverage IV scaling model: TQQQ_IV = R(moneyness, DTE) * QQQ_IV.

This is the core model for reconstructing leveraged ETF option prices
from their base ETF's real historical IV surface.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from sklearn.linear_model import Ridge
import json
import os
from . import config


class LeverageIVModel:
    """Parametric model for IV scaling between leveraged and base ETF.

    Model:
        leveraged_IV(m, DTE) = R(m, DTE) * base_IV(m_base, DTE)

    where R(m, DTE) = R_atm(DTE) + R_skew(DTE) * ln(m) + R_curv(DTE) * [ln(m)]^2

    The parameters R_atm, R_skew, R_curv are fit per DTE bucket and
    interpolated with cubic splines.
    """

    def __init__(self, lev_ticker, base_ticker, leverage_ratio=3.0):
        self.lev_ticker = lev_ticker
        self.base_ticker = base_ticker
        self.leverage_ratio = leverage_ratio
        self.dte_grid = config.DTE_GRID
        self.params = {}  # {dte: {'R_atm': float, 'R_skew': float, 'R_curv': float}}
        self.splines = {}  # interpolation splines for each param
        self._is_fitted = False

    def fit(self, lev_iv_data, base_iv_data):
        """Fit the leverage scaling model from paired IV data.

        Args:
            lev_iv_data: DataFrame with columns:
                snapshot_date, DTE, moneyness, log_moneyness, impliedVolatility
            base_iv_data: DataFrame with same columns for base ETF

        Both DataFrames should cover the same date range (overlap period).
        """
        # Build paired observations by matching on (snapshot_date, DTE_bucket, moneyness_bucket)
        paired = self._build_pairs(lev_iv_data, base_iv_data)

        if paired.empty:
            raise ValueError("No paired IV observations found between leveraged and base ETF")

        print(f"Built {len(paired)} paired IV observations for {self.lev_ticker}/{self.base_ticker}")

        # Fit per DTE bucket
        for dte in self.dte_grid:
            dte_lo = dte * 0.6
            dte_hi = dte * 1.4 if dte < 180 else dte * 1.8
            bucket = paired[(paired['DTE_lev'] >= dte_lo) & (paired['DTE_lev'] < dte_hi)]

            if len(bucket) < 20:
                # Fallback: use theoretical leverage ratio
                self.params[dte] = {
                    'R_atm': self.leverage_ratio,
                    'R_skew': 0.0,
                    'R_curv': 0.0,
                }
                print(f"  DTE={dte}: insufficient data ({len(bucket)}), using theoretical ratio")
                continue

            # Compute IV ratio
            bucket = bucket.copy()
            bucket['iv_ratio'] = bucket['iv_lev'] / bucket['iv_base'].clip(lower=0.01)

            # Fit: iv_ratio = R_atm + R_skew * ln(m) + R_curv * [ln(m)]^2
            X = np.column_stack([
                np.ones(len(bucket)),
                bucket['log_m_lev'].values,
                bucket['log_m_lev'].values ** 2,
            ])
            y = bucket['iv_ratio'].values

            # Ridge regression for stability
            ridge = Ridge(alpha=0.1, fit_intercept=False)
            ridge.fit(X, y)

            R_atm, R_skew, R_curv = ridge.coef_

            # Apply constraints
            R_atm = np.clip(R_atm, self.leverage_ratio * 0.7, self.leverage_ratio * 1.5)
            R_curv = max(0, R_curv)  # curvature should be non-negative

            self.params[dte] = {
                'R_atm': float(R_atm),
                'R_skew': float(R_skew),
                'R_curv': float(R_curv),
            }

            residuals = y - X @ np.array([R_atm, R_skew, R_curv])
            rmse = np.sqrt(np.mean(residuals**2))
            print(f"  DTE={dte}: R_atm={R_atm:.3f}, R_skew={R_skew:.3f}, "
                  f"R_curv={R_curv:.3f}, RMSE={rmse:.3f}, n={len(bucket)}")

        # Build interpolation splines
        self._build_splines()
        self._is_fitted = True

    def _build_pairs(self, lev_data, base_data):
        """Build paired observations between leveraged and base ETF IVs.

        Match on (snapshot_date, DTE_bucket, moneyness_bucket).
        """
        # Bucket DTE into 5-day bins
        lev = lev_data.copy()
        base = base_data.copy()

        lev['dte_bucket'] = (lev['DTE'] / 5).round() * 5
        base['dte_bucket'] = (base['DTE'] / 5).round() * 5

        # Bucket moneyness into 0.02 bins
        lev['m_bucket'] = (lev['moneyness'] / 0.02).round() * 0.02
        base['m_bucket'] = (base['moneyness'] / 0.02).round() * 0.02

        lev['snapshot_date'] = pd.to_datetime(lev['snapshot_date']).dt.normalize()
        base['snapshot_date'] = pd.to_datetime(base['snapshot_date']).dt.normalize()

        # Aggregate to daily DTE-moneyness buckets (volume-weighted IV)
        def agg_iv(group):
            if 'volume' in group.columns and group['volume'].sum() > 0:
                return np.average(group['impliedVolatility'],
                                  weights=group['volume'].clip(lower=1))
            return group['impliedVolatility'].median()

        lev_agg = lev.groupby(['snapshot_date', 'dte_bucket', 'm_bucket']).agg(
            iv_lev=('impliedVolatility', 'median'),
            DTE_lev=('DTE', 'median'),
            log_m_lev=('log_moneyness', 'median'),
        ).reset_index()

        base_agg = base.groupby(['snapshot_date', 'dte_bucket', 'm_bucket']).agg(
            iv_base=('impliedVolatility', 'median'),
        ).reset_index()

        # Merge on (date, dte_bucket, moneyness_bucket)
        paired = lev_agg.merge(base_agg,
                               on=['snapshot_date', 'dte_bucket', 'm_bucket'],
                               how='inner')

        # Filter valid ratios
        paired = paired[(paired['iv_base'] > 0.01) & (paired['iv_lev'] > 0.01)]

        return paired

    def _build_splines(self):
        """Build cubic spline interpolation for DTE-dependent parameters."""
        dte_vals = sorted(self.params.keys())
        if len(dte_vals) < 2:
            # Can't build spline with < 2 points, use constants
            self.splines = None
            return

        for param_name in ['R_atm', 'R_skew', 'R_curv']:
            y_vals = [self.params[d][param_name] for d in dte_vals]
            self.splines[param_name] = CubicSpline(
                dte_vals, y_vals, bc_type='natural', extrapolate=True
            )

    def predict_ratio(self, dte, log_moneyness):
        """Predict IV ratio R for given DTE and log-moneyness.

        Args:
            dte: scalar or array of DTE values
            log_moneyness: scalar or array of ln(K/S) values

        Returns:
            R values (same shape as inputs after broadcasting)
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        dte = np.atleast_1d(np.asarray(dte, dtype=float))
        log_m = np.atleast_1d(np.asarray(log_moneyness, dtype=float))

        if self.splines is not None and len(self.splines) > 0:
            R_atm = self.splines['R_atm'](dte)
            R_skew = self.splines['R_skew'](dte)
            R_curv = self.splines['R_curv'](dte)
        else:
            # Fallback to single DTE params
            d = list(self.params.keys())[0]
            R_atm = np.full_like(dte, self.params[d]['R_atm'])
            R_skew = np.full_like(dte, self.params[d]['R_skew'])
            R_curv = np.full_like(dte, self.params[d]['R_curv'])

        # Broadcast for 2D output if needed
        if dte.ndim == 1 and log_m.ndim == 1 and len(dte) != len(log_m):
            R_atm = R_atm[:, np.newaxis]
            R_skew = R_skew[:, np.newaxis]
            R_curv = R_curv[:, np.newaxis]
            log_m = log_m[np.newaxis, :]

        R = R_atm + R_skew * log_m + R_curv * log_m**2

        # Clamp to reasonable range
        R = np.clip(R, self.leverage_ratio * 0.5, self.leverage_ratio * 2.0)

        return R

    def predict_iv(self, base_iv, dte, log_moneyness):
        """Predict leveraged ETF IV from base ETF IV.

        Args:
            base_iv: base ETF implied volatility (scalar or array)
            dte: DTE value(s)
            log_moneyness: ln(K/S) value(s)

        Returns:
            Predicted leveraged ETF IV
        """
        R = self.predict_ratio(dte, log_moneyness)
        lev_iv = R * np.atleast_1d(np.asarray(base_iv, dtype=float))
        # Clamp IV to reasonable range
        lev_iv = np.clip(lev_iv, 0.01, 5.0)
        return lev_iv

    def save(self, filepath):
        """Save fitted model parameters to JSON."""
        state = {
            'lev_ticker': self.lev_ticker,
            'base_ticker': self.base_ticker,
            'leverage_ratio': self.leverage_ratio,
            'dte_grid': self.dte_grid,
            'params': self.params,
        }
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2, default=str)
        print(f"Model saved to {filepath}")

    @classmethod
    def load(cls, filepath):
        """Load model from JSON."""
        with open(filepath) as f:
            state = json.load(f)

        model = cls(state['lev_ticker'], state['base_ticker'], state['leverage_ratio'])
        model.dte_grid = state['dte_grid']
        # Convert string keys back to int
        model.params = {int(k): v for k, v in state['params'].items()}
        model._build_splines()
        model._is_fitted = True
        return model


class FallbackIVModel:
    """Fallback IV model using VIX scaling when base ETF IV is unavailable.

    Used for dates where the GitHub parquet data has gaps.

    Model: ATM_IV(DTE) = alpha(DTE) * VIX + beta(DTE) * RV30 + delta(DTE)
    Smile: IV(m, DTE) = ATM_IV + skew(DTE) * ln(m) + curv(DTE) * [ln(m)]^2
    """

    def __init__(self, ticker, leverage_ratio=1.0):
        self.ticker = ticker
        self.leverage_ratio = leverage_ratio
        self.atm_params = {}  # {dte: (alpha, beta, delta)}
        self.smile_params = {}  # {dte: (skew, curv)}
        self.splines = {}
        self._is_fitted = False

    def fit(self, iv_surface_data):
        """Fit from IV surface data with market features.

        iv_surface_data: DataFrame with DTE, log_moneyness, impliedVolatility,
                        VIX, RV30, rate, moneyness, snapshot_date
        """
        for dte in config.DTE_GRID:
            dte_lo = dte * 0.6
            dte_hi = dte * 1.4 if dte < 180 else dte * 1.8
            bucket = iv_surface_data[
                (iv_surface_data['DTE'] >= dte_lo) &
                (iv_surface_data['DTE'] < dte_hi)
            ]

            if len(bucket) < 30:
                # Fallback defaults
                self.atm_params[dte] = (self.leverage_ratio * 3.2, 0.0, 0.0)
                self.smile_params[dte] = (-0.5 * self.leverage_ratio, 0.5 * self.leverage_ratio)
                continue

            # Step 1: Fit ATM IV (moneyness 0.95-1.05)
            atm = bucket[(bucket['moneyness'] >= 0.95) & (bucket['moneyness'] <= 1.05)]
            if len(atm) < 10:
                atm = bucket[(bucket['moneyness'] >= 0.90) & (bucket['moneyness'] <= 1.10)]

            if len(atm) >= 5:
                daily_atm = atm.groupby(atm['snapshot_date'].dt.normalize()).agg(
                    atm_iv=('impliedVolatility', 'median'),
                    VIX=('VIX', 'first'),
                    RV30=('RV30', 'first'),
                ).dropna()

                if len(daily_atm) >= 5:
                    X = np.column_stack([
                        daily_atm['VIX'].values,
                        daily_atm['RV30'].values,
                        np.ones(len(daily_atm)),
                    ])
                    y = daily_atm['atm_iv'].values
                    ridge = Ridge(alpha=0.01, fit_intercept=False)
                    ridge.fit(X, y)
                    self.atm_params[dte] = tuple(ridge.coef_)
                else:
                    self.atm_params[dte] = (self.leverage_ratio * 3.2, 0.0, 0.0)
            else:
                self.atm_params[dte] = (self.leverage_ratio * 3.2, 0.0, 0.0)

            # Step 2: Fit smile (skew + curvature)
            X_smile = np.column_stack([
                bucket['log_moneyness'].values,
                bucket['log_moneyness'].values ** 2,
            ])
            # Predict ATM IV for each row to get residual
            alpha, beta, delta = self.atm_params[dte]
            predicted_atm = alpha * bucket['VIX'].values + beta * bucket['RV30'].fillna(0).values + delta
            y_residual = bucket['impliedVolatility'].values - predicted_atm

            if len(X_smile) >= 10:
                ridge = Ridge(alpha=0.01, fit_intercept=False)
                ridge.fit(X_smile, y_residual)
                skew, curv = ridge.coef_
                curv = max(0, curv)
                self.smile_params[dte] = (float(skew), float(curv))
            else:
                self.smile_params[dte] = (-0.5, 0.5)

        # Build splines
        dte_vals = sorted(self.atm_params.keys())
        if len(dte_vals) >= 2:
            for i, name in enumerate(['alpha', 'beta', 'delta']):
                y = [self.atm_params[d][i] for d in dte_vals]
                self.splines[f'atm_{name}'] = CubicSpline(dte_vals, y, bc_type='natural', extrapolate=True)
            for i, name in enumerate(['skew', 'curv']):
                y = [self.smile_params[d][i] for d in dte_vals]
                self.splines[f'smile_{name}'] = CubicSpline(dte_vals, y, bc_type='natural', extrapolate=True)

        self._is_fitted = True

    def predict_iv(self, vix, rv30, dte, log_moneyness):
        """Predict IV from VIX and realized vol."""
        dte = np.atleast_1d(np.asarray(dte, dtype=float))
        log_m = np.atleast_1d(np.asarray(log_moneyness, dtype=float))

        if self.splines:
            alpha = self.splines['atm_alpha'](dte)
            beta = self.splines['atm_beta'](dte)
            delta = self.splines['atm_delta'](dte)
            skew = self.splines['smile_skew'](dte)
            curv = self.splines['smile_curv'](dte)
        else:
            d = list(self.atm_params.keys())[0]
            alpha, beta, delta = self.atm_params[d]
            skew, curv = self.smile_params[d]
            alpha = np.full_like(dte, alpha)
            beta = np.full_like(dte, beta)
            delta = np.full_like(dte, delta)
            skew = np.full_like(dte, skew)
            curv = np.full_like(dte, curv)

        rv30 = rv30 if rv30 is not None and not np.isnan(rv30) else 0.0
        atm_iv = alpha * vix + beta * rv30 + delta

        if dte.ndim == 1 and log_m.ndim == 1 and len(dte) != len(log_m):
            atm_iv = atm_iv[:, np.newaxis]
            skew = skew[:, np.newaxis]
            curv = curv[:, np.newaxis]
            log_m = log_m[np.newaxis, :]

        iv = atm_iv + skew * log_m + curv * log_m**2
        return np.clip(iv, 0.01, 5.0)
