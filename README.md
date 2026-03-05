# mcl-oculus

Historical option price reconstruction for leveraged ETFs (TQQQ, SPXL) and base ETFs (SPY, QQQ, AAPL).

Reconstructs daily closing option chains (10-200 DTE, moneyness 0.60-1.40) going back to 2008 for base ETFs and 2010 for leveraged ETFs, primarily for **backtesting option trading strategies**.

## Approach

### Base ETFs (SPY, QQQ, AAPL)

Uses free historical options data from [philippdubach/options-data](https://github.com/philippdubach/options-data) (2008-2025), which includes IV, Greeks, bid/ask, and open interest. Data is converted to the local CSV format used by `mercuriuslite`.

### Leveraged ETFs (TQQQ, SPXL)

No historical option data exists before mid-2025. Instead of modeling the full IV surface from VIX (fragile, requires many assumptions), we leverage a key insight:

**Use real base ETF IV as the foundation, and model only the leverage scaling factor.**

The core model:

```
TQQQ_IV(m, DTE) = R(m, DTE) × QQQ_IV(m, DTE)

R(m, DTE) = R_atm(DTE) + R_skew(DTE) × ln(m) + R_curv(DTE) × [ln(m)]²
```

- `R_atm` ≈ 2.5-2.6 (close to the 3x theoretical leverage ratio, adjusted for volatility drag)
- `R_skew`, `R_curv` capture smile shape differences between leveraged and base ETFs
- Parameters are fit per DTE bucket [15, 30, 45, 60, 90, 120, 180] using Ridge regression, then interpolated with cubic splines

The scaling model is calibrated on the 2025.06-2026.03 overlap period where both leveraged and base ETF real option data exist.

## Data Sources

| Source | Tickers | Period | Format |
|--------|---------|--------|--------|
| GitHub [philippdubach/options-data](https://github.com/philippdubach/options-data) | SPY, QQQ, AAPL | 2008-2025 | Parquet |
| Local (`mercuriuslite-dev/data/archive/option/`) | TQQQ, SPXL, SPY, QQQ, AAPL | 2025.06-2026.03 | CSV |
| Local (`mercuriuslite-dev/data/archive/`) | OHLCV, VIX, IRX | Various | CSV |

## Project Structure

```
mcl-oculus/
├── mcl_oculus/
│   ├── config.py            # Constants, paths, leverage mappings, DTE grid
│   ├── data_prep.py         # Data loading, split adjustment, market features
│   ├── iv_extraction.py     # IV quality filtering, moneyness/DTE computation
│   ├── leverage_model.py    # LeverageIVModel + FallbackIVModel (core)
│   ├── spread_model.py      # Bid/ask spread + volume/OI modeling
│   ├── reconstruct.py       # Single-date option chain generation (BS + BAW)
│   ├── output.py            # Batch reconstruction + CSV output
│   └── validate.py          # Walk-forward CV, stress tests, no-arbitrage checks
├── scripts/
│   ├── download_github_data.py   # Download SPY/QQQ/AAPL parquet data
│   ├── run_reconstruction.py     # Main entry point
│   └── run_validation.py         # Validation report generation
├── data/                         # Downloaded external data + fitted models
└── output/                       # Reconstructed option chains (CSV)
```

## Setup

```bash
# Uses the mcl_test conda environment
conda activate mcl_test

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

- numpy, pandas, scipy, scikit-learn (modeling)
- pyarrow (parquet I/O)
- requests (data download)
- matplotlib (validation plots)

## Usage

### 1. Download GitHub data

```bash
python scripts/download_github_data.py
```

Downloads SPY, QQQ, and AAPL historical options parquet files (~1.1 GB total) to `data/github_options/`.

### 2. Run reconstruction

```bash
# Reconstruct all tickers
python scripts/run_reconstruction.py

# Specific ticker
python scripts/run_reconstruction.py --ticker TQQQ

# Custom date range
python scripts/run_reconstruction.py --ticker TQQQ --start 2015-01-01 --end 2023-12-31

# Skip data download / base ETF conversion
python scripts/run_reconstruction.py --skip-download --skip-base
```

### 3. Validate

```bash
python scripts/run_validation.py
python scripts/run_validation.py --ticker TQQQ
```

## Output Format

Output CSVs match the 17-column format used by `mercuriuslite`:

```
output/{call,put}/{TICKER}/{YYYY}/{TICKER}_{calls,puts}_{YYYYMMDD}.csv
```

Columns: `contractSymbol, lastTradeDate, strike, lastPrice, bid, ask, change, percentChange, volume, openInterest, impliedVolatility, inTheMoney, contractSize, currency, symbol, type, expiration`

## Key Design Decisions

- **Split adjustment**: OHLCV prices from CSV are split-adjusted; option strikes are unadjusted. A cumulative split factor converts between them.
- **American option pricing**: Calls ≈ European (Black-Scholes). Deep ITM puts use Barone-Adesi Whaley (BAW) approximation.
- **Spread modeling**: `half_spread = α + β×|ln(K/S)| + γ/√DTE + δ×IV`, calibrated from real option data.
- **Volume/OI**: Bell-shaped distribution centered at ATM, calibrated from real data.
- **Fallback**: When base ETF IV is unavailable (data gaps), a VIX-based fallback model is used.

## Validation

- **GitHub vs local cross-validation**: IV differences < 2 vol points in the 2025.06-2025.12 overlap period
- **Leverage model hold-out**: Walk-forward CV with ATM IV RMSE < 5%
- **Stress testing**: COVID March 2020 (VIX=82.7%) produces TQQQ ATM IV ≈ 156-180% (reasonable)
- **No-arbitrage**: Call prices decrease with strike, put prices increase with strike, no negative prices

## Relationship to mercuriuslite

This project sits alongside `mercuriuslite-dev` and reads from its data archive:
```
work/
├── mercuriuslite-dev/     # Source of OHLCV, VIX, local option data
└── mcl-oculus/            # This project
```
