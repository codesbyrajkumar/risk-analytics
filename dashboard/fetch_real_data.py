from pathlib import Path
import pandas as pd
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_CSV = REPO_ROOT / "data" / "real_historical_prices.csv"
TICKERS = ["SPY", "QQQ", "EFA", "TLT", "GLD"]


def main() -> None:
    raw = yf.download(
        TICKERS,
        period="3y",
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if raw.empty:
        raise RuntimeError("No historical data returned from Yahoo Finance")

    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    closes = closes[TICKERS].dropna()
    closes = closes[(closes > 0).all(axis=1)].sort_index()
    closes = closes[~closes.index.duplicated(keep="last")]

    closes.index = pd.to_datetime(closes.index).strftime("%Y-%m-%d")
    closes.index.name = "Date"

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    closes.to_csv(OUTPUT_CSV, float_format="%.4f")
    print(f"Saved {len(closes)} trading days for {TICKERS} to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()