import matplotlib.pyplot as plt
import pandas as pd


def plot_price_with_signals(df: pd.DataFrame, title: str = 'Price with Signals'):
    """Plot price with buy/sell signals and moving averages"""
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Plot close price
    ax.plot(df.index, df['Close'], label='Close Price', linewidth=2, color='black', zorder=1)
    
    # Plot MAs if they exist
    if 'sma_short' in df.columns:
        ax.plot(df.index, df['sma_short'], label='Short MA', alpha=0.7, linewidth=1.5)
    if 'sma_long' in df.columns:
        ax.plot(df.index, df['sma_long'], label='Long MA', alpha=0.7, linewidth=1.5)
    if 'ema_short' in df.columns:
        ax.plot(df.index, df['ema_short'], label='Short EMA', alpha=0.7, linewidth=1.5)
    if 'ema_long' in df.columns:
        ax.plot(df.index, df['ema_long'], label='Long EMA', alpha=0.7, linewidth=1.5)
    
    # Buy signals (position changes from 0 to 1)
    if 'position' in df.columns:
        buys = df[(df['position'] == 1) & (df['position'].shift(1) == 0)]
        sells = df[(df['position'] == 0) & (df['position'].shift(1) == 1)]
        
        ax.scatter(buys.index, buys['Close'], marker='^', color='green', 
                  label='Buy Signal', s=100, zorder=5)
        ax.scatter(sells.index, sells['Close'], marker='v', color='red', 
                  label='Sell Signal', s=100, zorder=5)
    
    ax.set_title(f'{title} - Price & Signals', fontsize=14, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Price (INR)')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return fig


def format_metrics(metrics: dict) -> pd.DataFrame:
    """Format metrics dictionary to readable dataframe"""
    metric_names = {
        'total_trades': 'Total Trades',
        'winning_trades': 'Winning Trades',
        'losing_trades': 'Losing Trades',
        'win_rate': 'Win Rate %',
        'total_return': 'Total Return %',
        'avg_return': 'Avg Return %',
        'max_drawdown': 'Max Drawdown %',
        'avg_win': 'Avg Win %',
        'avg_loss': 'Avg Loss %',
        'sharpe': 'Sharpe Ratio'
    }
    
    formatted = {}
    for key, value in metrics.items():
        if key != 'trades':  # Skip trades dataframe
            pretty_name = metric_names.get(key, key)
            if isinstance(value, float):
                formatted[pretty_name] = f"{value:.2f}"
            else:
                formatted[pretty_name] = value
    
    return pd.DataFrame(list(formatted.items()), columns=['Metric', 'Value'])