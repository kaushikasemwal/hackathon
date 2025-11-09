import pandas as pd
from src.data_fetch import fetch_eod
from src.backtest import ema_crossover_signals, backtest
import datetime as dt

stocks = ['RELIANCE', 'INFY', 'HDFC', 'ICICIBANK', 'WIPRO', 'LT', 'AXISBANK', 'MARUTI']

configs = [
    {'short': 10, 'long': 30, 'profit': 2.0, 'loss': -1.5, 'days': 5},
    {'short': 12, 'long': 26, 'profit': 2.5, 'loss': -2.0, 'days': 5},
    {'short': 20, 'long': 50, 'profit': 2.0, 'loss': -1.5, 'days': 5},
    {'short': 5, 'long': 20, 'profit': 1.5, 'loss': -1.0, 'days': 3},
]

best_config = None
best_return = -999

for config in configs:
    total_return = 0
    total_trades = 0
    
    for stock in stocks:
        try:
            df = fetch_eod(stock, 
                          (dt.date.today() - dt.timedelta(days=90)).isoformat(),
                          dt.date.today().isoformat())
            df = ema_crossover_signals(df, short=config['short'], long=config['long'])
            bt_df, metrics = backtest(df, 
                                     exit_profit_pct=config['profit'],
                                     exit_loss_pct=config['loss'],
                                     exit_days=config['days'])
            total_return += metrics['total_return']
            total_trades += metrics['total_trades']
        except:
            pass
    
    avg_return = total_return / len(stocks)
    print(f"Config {config}: Avg Return = {avg_return:.2f}%, Trades = {total_trades}")
    
    if avg_return > best_return:
        best_return = avg_return
        best_config = config

print(f"\n🏆 BEST CONFIG: {best_config} with {best_return:.2f}% avg return")