"""Bid/ask spread and volume/OI modeling for realistic option chain generation."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from . import config


class SpreadModel:
    """Model bid/ask spread as function of moneyness, DTE, and IV.

    half_spread = alpha + beta * |ln(K/S)| + gamma / sqrt(DTE) + delta * IV

    Where half_spread = (ask - bid) / (2 * mid_price)
    """

    def __init__(self):
        self.coef_ = None
        self.intercept_ = 0.0
        self._is_fitted = False

    def fit(self, option_data):
        """Fit from real option data with bid, ask, mid_price columns.

        Args:
            option_data: DataFrame with bid, ask, mid_price/lastPrice,
                        log_moneyness, DTE, impliedVolatility
        """
        df = option_data.copy()

        # Compute half spread ratio
        mid = df.get('mid_price', (df['bid'] + df['ask']) / 2)
        df['half_spread'] = (df['ask'] - df['bid']) / (2 * mid.clip(lower=0.01))

        # Filter reasonable values
        mask = (
            (df['half_spread'] > 0) &
            (df['half_spread'] < 1.0) &  # Max 100% half-spread
            (df['DTE'] > 0) &
            (mid > 0.05)  # Exclude near-zero priced options
        )
        df = df[mask]

        if len(df) < 50:
            # Default fallback
            self.coef_ = np.array([0.02, 0.15, 0.5, 0.05])
            self._is_fitted = True
            return

        X = np.column_stack([
            np.ones(len(df)),
            np.abs(df['log_moneyness'].values),
            1.0 / np.sqrt(df['DTE'].values.clip(min=1)),
            df['impliedVolatility'].values,
        ])
        y = df['half_spread'].values

        ridge = Ridge(alpha=0.01, fit_intercept=False)
        ridge.fit(X, y)
        self.coef_ = ridge.coef_
        self._is_fitted = True

        y_pred = X @ self.coef_
        rmse = np.sqrt(np.mean((y - y_pred) ** 2))
        print(f"SpreadModel fitted: coef={self.coef_.round(4)}, RMSE={rmse:.4f}")

    def predict(self, log_moneyness, dte, iv):
        """Predict half-spread ratio.

        Returns half_spread such that: bid = mid * (1 - half_spread), ask = mid * (1 + half_spread)
        """
        if not self._is_fitted:
            # Default
            dte_safe = np.maximum(np.atleast_1d(np.asarray(dte, dtype=float)), 1.0)
            return np.clip(0.03 + 0.10 * np.abs(log_moneyness) + 0.3 / np.sqrt(dte_safe), 0.005, 0.50)

        log_m = np.atleast_1d(np.asarray(log_moneyness, dtype=float))
        dte_arr = np.atleast_1d(np.asarray(dte, dtype=float))
        iv_arr = np.atleast_1d(np.asarray(iv, dtype=float))

        X = np.column_stack([
            np.ones(len(log_m)),
            np.abs(log_m),
            1.0 / np.sqrt(dte_arr.clip(min=1)),
            iv_arr,
        ])

        half_spread = X @ self.coef_
        return np.clip(half_spread, 0.005, 0.50)


class VolumeOIModel:
    """Model volume and open interest distribution across strikes.

    Generates bell-shaped distributions centered at ATM.
    """

    def __init__(self):
        self.atm_oi_median = 500.0
        self.atm_vol_median = 100.0
        self.oi_decay = 2.0  # controls how fast OI drops from ATM
        self.vol_decay = 3.0

    def fit(self, option_data):
        """Learn OI/volume distribution from real data.

        Args:
            option_data: DataFrame with moneyness, openInterest, volume
        """
        df = option_data.copy()
        if 'openInterest' not in df.columns or 'moneyness' not in df.columns:
            return

        # ATM stats
        atm = df[(df['moneyness'] >= 0.95) & (df['moneyness'] <= 1.05)]
        if len(atm) > 0:
            self.atm_oi_median = max(10.0, float(atm['openInterest'].median()))
            self.atm_vol_median = max(1.0, float(atm['volume'].fillna(0).median()))

        # Estimate decay rate
        # Fit: log(OI/ATM_OI) = -decay * |ln(m)|^2
        df_valid = df[(df['openInterest'] > 0) & (df['moneyness'] > 0)]
        if len(df_valid) > 50:
            oi_ratio = (df_valid['openInterest'] / self.atm_oi_median).clip(lower=1e-6)
            log_ratio = np.log(oi_ratio.values)
            lm_sq = df_valid['log_moneyness'].values ** 2

            # Simple least-squares for decay parameter
            valid = np.isfinite(log_ratio) & (lm_sq > 0)
            if valid.sum() > 10:
                self.oi_decay = float(-np.mean(log_ratio[valid]) / np.mean(lm_sq[valid]))
                self.oi_decay = np.clip(self.oi_decay, 0.5, 20.0)

    def predict_oi(self, log_moneyness, dte=None):
        """Predict open interest for given moneyness values."""
        log_m = np.atleast_1d(np.asarray(log_moneyness, dtype=float))
        oi = self.atm_oi_median * np.exp(-self.oi_decay * log_m**2)
        return np.maximum(1, np.round(oi)).astype(int)

    def predict_volume(self, log_moneyness, dte=None):
        """Predict daily volume for given moneyness values."""
        log_m = np.atleast_1d(np.asarray(log_moneyness, dtype=float))
        vol = self.atm_vol_median * np.exp(-self.vol_decay * log_m**2)
        return np.maximum(0, np.round(vol)).astype(int)
