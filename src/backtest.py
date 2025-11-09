import pandas as pd
import numpy as np
from typing import Tuple, Dict


def simple_ma_crossover_signals(df: pd.DataFrame, short: int = 10, long: int = 30) -> pd.DataFrame:
    """Assumes df has 'Close' column. Returns df with 'signal' column: 1=long, 0=flat"""
    df = df.copy()
    df['sma_short'] = df['Close'].rolling(window=short, min_periods=1).mean()
    df['sma_long'] = df['Close'].rolling(window=long, min_periods=1).mean()
    
    # Create signal: 1 when short > long, 0 otherwise
    df['signal'] = (df['sma_short'] > df['sma_long']).astype(int)
    df['position'] = df['signal'].shift(1).fillna(0).astype(int)
    
    return df


def ema_crossover_signals(df: pd.DataFrame, short: int = 20, long: int = 50) -> pd.DataFrame:
    """EMA crossover strategy - more responsive than SMA"""
    df = df.copy()
    df['ema_short'] = df['Close'].ewm(span=short, adjust=False).mean()
    df['ema_long'] = df['Close'].ewm(span=long, adjust=False).mean()
    
    # Create signal: 1 when short > long, 0 otherwise
    df['signal'] = (df['ema_short'] > df['ema_long']).astype(int)
    df['position'] = df['signal'].shift(1).fillna(0).astype(int)
    
    return df


def backtest(df: pd.DataFrame, initial_capital: float = 100000, 
             tx_cost: float = 0.0005, 
             exit_profit_pct: float = 2.0,
             exit_loss_pct: float = -1.5,
             exit_days: int = 5) -> Tuple[pd.DataFrame, Dict]:
    """
    Backtest a position series in df['position'] (0 or 1).
    Includes smart exit logic: profit target, stop loss, time-based exit.
    
    Returns dataframe with portfolio value and metrics dict.
    """
    data = df.copy()
    data = data.sort_index()
    data['returns'] = data['Close'].pct_change().fillna(0)
    
    if 'position' not in data.columns:
        raise ValueError('Dataframe must include a "position" column')
    
    trades = []
    in_trade = False
    entry_price = 0.0
    entry_idx = 0
    entry_date = None
    
    for i in range(len(data)):
        current_price = float(data['Close'].iloc[i])
        current_position = int(data['position'].iloc[i])
        
        # BUY SIGNAL: position changes from 0 to 1
        if not in_trade and current_position == 1:
            in_trade = True
            entry_price = current_price
            entry_idx = i
            entry_date = data.index[i]
        
        # EXIT LOGIC (when in trade)
        elif in_trade:
            days_held = i - entry_idx
            pnl_pct = ((current_price - entry_price) / entry_price) * 100
            
            exit_triggered = False
            exit_reason = None
            
            # Check exit conditions in order of priority
            if pnl_pct >= exit_profit_pct:
                exit_triggered = True
                exit_reason = f"Profit Target ({exit_profit_pct}%)"
            elif pnl_pct <= exit_loss_pct:
                exit_triggered = True
                exit_reason = f"Stop Loss ({exit_loss_pct}%)"
            elif days_held >= exit_days:
                exit_triggered = True
                exit_reason = f"Time Exit ({exit_days} days)"
            elif current_position == 0:  # Bearish signal
                exit_triggered = True
                exit_reason = "Signal Exit"
            
            if exit_triggered:
                # Account for transaction costs (entry + exit = 2x)
                net_pnl_pct = pnl_pct - (2 * tx_cost * 100)
                
                trades.append({
                    'entry_date': entry_date,
                    'entry_price': entry_price,
                    'exit_date': data.index[i],
                    'exit_price': current_price,
                    'days_held': days_held,
                    'return_pct': net_pnl_pct,
                    'exit_reason': exit_reason
                })
                in_trade = False
    
    # Calculate metrics
    metrics = _calculate_metrics(trades, data, initial_capital)
    
    return data, metrics


def _calculate_metrics(trades, df, initial_capital) -> Dict:
    """Calculate backtest metrics"""
    
    if not trades or len(trades) == 0:
        return {
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'win_rate': 0.0,
            'total_return': 0.0,
            'avg_return': 0.0,
            'max_drawdown': 0.0,
            'avg_win': 0.0,
            'avg_loss': 0.0,
            'sharpe': 0.0,
            'trades': pd.DataFrame()
        }
    
    trades_df = pd.DataFrame(trades)
    
    total_trades = len(trades_df)
    winning_trades = int((trades_df['return_pct'] > 0).sum())
    losing_trades = int((trades_df['return_pct'] <= 0).sum())
    win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0.0
    
    total_return = float(trades_df['return_pct'].sum())
    avg_return = float(trades_df['return_pct'].mean())
    
    # Max drawdown
    cumulative = (1 + trades_df['return_pct'] / 100).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = float(drawdown.min() * 100) if len(drawdown) > 0 else 0.0
    
    avg_win = float(trades_df[trades_df['return_pct'] > 0]['return_pct'].mean()) if winning_trades > 0 else 0.0
    avg_loss = float(trades_df[trades_df['return_pct'] <= 0]['return_pct'].mean()) if losing_trades > 0 else 0.0
    
    # Sharpe ratio
    returns_std = float(trades_df['return_pct'].std())
    sharpe = float((avg_return / returns_std * np.sqrt(252)) if returns_std > 0 else 0.0)
    
    return {
        'total_trades': total_trades,
        'winning_trades': winning_trades,
        'losing_trades': losing_trades,
        'win_rate': win_rate,
        'total_return': total_return,
        'avg_return': avg_return,
        'max_drawdown': max_drawdown,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'sharpe': sharpe,
        'trades': trades_df
    }