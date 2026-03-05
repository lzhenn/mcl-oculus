"""Configuration constants and paths for mcl-oculus."""
import os

# --- Paths ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MERCURIUS_ROOT = os.path.join(os.path.dirname(PROJECT_ROOT), 'mercuriuslite-dev')
ARCHIVE_DIR = os.path.join(MERCURIUS_ROOT, 'data', 'archive')
OPTION_DIR = os.path.join(ARCHIVE_DIR, 'option')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')

# GitHub external data
GITHUB_DATA_DIR = os.path.join(DATA_DIR, 'github_options')

# --- Trading constants ---
TRAD_DAYS_PER_YEAR = 252
DAYS_PER_YEAR = 365
OPTION_MULTIPLIER = 100

# --- Leverage mappings ---
# leveraged_ticker -> (base_ticker, leverage_ratio)
LEVERAGE_MAP = {
    'TQQQ': ('QQQ', 3.0),
    'SPXL': ('SPY', 3.0),
}

# Tickers with direct historical option data from GitHub (2008-2025)
GITHUB_TICKERS = ['SPY', 'QQQ', 'AAPL']

# All tickers to reconstruct
ALL_TICKERS = ['SPY', 'QQQ', 'AAPL', 'TQQQ', 'SPXL']

# --- IV Surface Model Parameters ---
DTE_GRID = [15, 30, 45, 60, 90, 120, 180]
MONEYNESS_RANGE = (0.60, 1.40)
STRIKE_STEP = 1.0  # dollar increment for strike grid

# --- Data quality filters ---
MIN_BID = 0.0       # minimum bid for liquid option
MIN_OI = 10         # minimum open interest
IV_RANGE = (0.05, 3.0)  # valid IV range

# --- GitHub data source ---
GITHUB_REPO_BASE = "https://github.com/philippdubach/options-data"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/philippdubach/options-data/main"

# --- Output CSV columns (match local option data format) ---
OUTPUT_COLUMNS = [
    'contractSymbol', 'lastTradeDate', 'strike', 'lastPrice',
    'bid', 'ask', 'change', 'percentChange', 'volume',
    'openInterest', 'impliedVolatility', 'inTheMoney',
    'contractSize', 'currency', 'symbol', 'type', 'expiration'
]
