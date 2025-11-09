import datetime as dt
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None


def fetch_eod(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetches daily OHLCV data for symbol between start_date and end_date (YYYY-MM-DD).
    Returns a dataframe with DatetimeIndex and columns: ['Open','High','Low','Close','Adj Close','Volume']
    """
    # Normalize inputs
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    if yf is None:
        raise RuntimeError("yfinance not installed. Install requirements or add another data source.")

    # yfinance uses tickers like 'RELIANCE.NS' for NSE stocks
    ticker = symbol if symbol.upper().endswith('.NS') else symbol + '.NS'
    df = yf.download(ticker, start=start, end=end, progress=False)
    
    if df.empty:
        raise ValueError(f"No data returned for {ticker} from {start_date} to {end_date}")

    # Ensure index is timezone-naive date
    df.index = pd.to_datetime(df.index).date
    df.index = pd.to_datetime(df.index)
    return df


def fetch_multiple_stocks(symbols: list, start_date: str, end_date: str) -> dict:
    """Fetch data for multiple stocks"""
    all_data = {}
    for symbol in symbols:
        try:
            all_data[symbol] = fetch_eod(symbol, start_date, end_date)
            print(f"✓ {symbol}")
        except Exception as e:
            print(f"✗ {symbol}: {str(e)[:50]}")
    return all_data


if __name__ == '__main__':
    # quick local test
    df = fetch_eod('TCS', 
                   (dt.date.today() - dt.timedelta(days=120)).isoformat(), 
                   dt.date.today().isoformat())
    print(df.tail())