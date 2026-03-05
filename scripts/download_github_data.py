#!/usr/bin/env python3
"""Download SPY/QQQ/AAPL historical options data from GitHub philippdubach/options-data.

Data is stored as parquet files:
  data/github_options/{ticker}/options.parquet
  data/github_options/{ticker}/underlying.parquet
"""
import os
import sys
import requests

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mcl_oculus import config

# Cloudflare R2 base URL from the GitHub repo README
# The repo uses Cloudflare R2 for hosting, with direct download links
R2_BASE = "https://static.philippdubach.com/data/options"

TICKERS = ['spy', 'qqq', 'aapl']
FILES = ['options.parquet', 'underlying.parquet']


def download_file(url, dest_path):
    """Download a file with progress indication."""
    print(f"  Downloading: {url}")
    print(f"  -> {dest_path}")

    resp = requests.get(url, stream=True, timeout=60)
    if resp.status_code == 404:
        # Try alternative URL patterns
        return False

    resp.raise_for_status()

    total = int(resp.headers.get('content-length', 0))
    downloaded = 0

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    with open(dest_path, 'wb') as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = 100 * downloaded / total
                mb = downloaded / 1024 / 1024
                print(f"\r  {mb:.1f} MB ({pct:.0f}%)", end='', flush=True)

    print(f"\n  Done: {downloaded / 1024 / 1024:.1f} MB")
    return True


def try_download(ticker, filename):
    """Try multiple URL patterns to download a file."""
    dest = os.path.join(config.GITHUB_DATA_DIR, ticker, filename)

    if os.path.exists(dest):
        size_mb = os.path.getsize(dest) / 1024 / 1024
        print(f"  Already exists: {dest} ({size_mb:.1f} MB)")
        return True

    # Try patterns
    urls = [
        f"{R2_BASE}/{ticker}/{filename}",
        f"https://raw.githubusercontent.com/philippdubach/options-data/main/{ticker}/{filename}",
    ]

    for url in urls:
        try:
            if download_file(url, dest):
                return True
        except Exception as e:
            print(f"  Failed with {url}: {e}")
            continue

    return False


def main():
    print("=== Downloading SPY/QQQ/AAPL Historical Options Data ===")
    print(f"Source: {config.GITHUB_REPO_BASE}")
    print(f"Destination: {config.GITHUB_DATA_DIR}")
    print()

    for ticker in TICKERS:
        print(f"\n--- {ticker.upper()} ---")
        for filename in FILES:
            success = try_download(ticker, filename)
            if not success:
                print(f"  WARNING: Could not download {ticker}/{filename}")
                print(f"  You may need to manually download from:")
                print(f"  {config.GITHUB_REPO_BASE}")

    # Verify downloads
    print("\n=== Verification ===")
    for ticker in TICKERS:
        opts = os.path.join(config.GITHUB_DATA_DIR, ticker, 'options.parquet')
        if os.path.exists(opts):
            import pyarrow.parquet as pq
            pf = pq.read_metadata(opts)
            print(f"  {ticker.upper()}/options.parquet: {pf.num_rows:,} rows, "
                  f"{pf.num_columns} columns")
        else:
            print(f"  {ticker.upper()}/options.parquet: MISSING")

    print("\nDone!")


if __name__ == '__main__':
    main()
