import streamlit as st
import pandas as pd
import datetime as dt
from src.data_fetch import fetch_eod
from src.indicators import sma, ema
from src.backtest import simple_ma_crossover_signals, ema_crossover_signals, backtest
from src.utils import plot_price_with_signals, format_metrics
import plotly.graph_objects as go

st.set_page_config(page_title='MA Crossover Backtest', layout='wide')

st.title('📊 Moving Average Crossover Strategy Backtest')
st.markdown('Backtest MA crossover strategies on NSE stocks with smart exit logic.')

# Sidebar configuration
st.sidebar.header('⚙️ Strategy Configuration')

strategy_type = st.sidebar.radio('Select Strategy', ['SMA Crossover', 'EMA Crossover'])
short_ma = st.sidebar.slider('Short MA Period', 5, 30, 20)
long_ma = st.sidebar.slider('Long MA Period', 30, 200, 50)

st.sidebar.markdown('---')
st.sidebar.header('Exit Strategy')
exit_profit = st.sidebar.number_input('Profit Target %', 0.5, 10.0, 2.0)
exit_loss = st.sidebar.number_input('Stop Loss % (negative)', -10.0, -0.1, -1.5)
exit_days = st.sidebar.slider('Exit Days (no move)', 1, 30, 5)

st.sidebar.markdown('---')
st.sidebar.header('Backtest Settings')
initial_capital = st.sidebar.number_input('Initial Capital (INR)', value=100000)
tx_cost = st.sidebar.number_input('Transaction Cost %', 0.01, 1.0, 0.05) / 100

st.sidebar.markdown('---')
st.sidebar.header('Stock Selection')
mode = st.sidebar.radio('Test Mode', ['Single Stock', 'Multiple Stocks'])

if mode == 'Single Stock':
    symbol = st.sidebar.text_input('NSE Symbol', value='TCS')
    stocks = [symbol]
else:
    stocks_input = st.sidebar.text_area('Comma-separated stocks', 
                                        value='RELIANCE,TCS,INFY,HDFC,ICICIBANK')
    stocks = [s.strip() for s in stocks_input.split(',')]

st.sidebar.markdown('---')
start_date = st.sidebar.date_input('Start Date', dt.date.today() - dt.timedelta(days=120))
end_date = st.sidebar.date_input('End Date', dt.date.today())

# Main logic
if st.sidebar.button('🚀 Run Backtest', key='run_btn'):
    all_results = []
    
    with st.spinner(f'Backtesting {len(stocks)} stock(s)...'):
        progress_bar = st.progress(0)
        
        for idx, symbol in enumerate(stocks):
            try:
                # Fetch data
                df = fetch_eod(symbol.strip(), start_date.isoformat(), end_date.isoformat())
                
                # Generate signals
                if strategy_type == 'SMA Crossover':
                    df = simple_ma_crossover_signals(df, short=short_ma, long=long_ma)
                else:
                    df = ema_crossover_signals(df, short=short_ma, long=long_ma)
                
                # Backtest
                bt_df, metrics = backtest(df, 
                                         initial_capital=initial_capital,
                                         tx_cost=tx_cost,
                                         exit_profit_pct=exit_profit,
                                         exit_loss_pct=exit_loss,
                                         exit_days=exit_days)
                
                all_results.append({
                    'stock': symbol.strip(),
                    'total_trades': metrics['total_trades'],
                    'win_rate': metrics['win_rate'],
                    'total_return': metrics['total_return'],
                    'avg_return': metrics['avg_return'],
                    'max_drawdown': metrics['max_drawdown'],
                    'sharpe': metrics['sharpe'],
                    'data': bt_df,
                    'metrics': metrics
                })
                
                progress_bar.progress((idx + 1) / len(stocks))
                
            except Exception as e:
                st.warning(f'⚠️ {symbol}: {str(e)[:50]}')
    
    if all_results:
        # Results Summary Table
        st.subheader('📋 Backtest Results Summary')
        
        summary_df = pd.DataFrame([{
            'Stock': r['stock'],
            'Trades': r['total_trades'],
            'Win Rate %': f"{r['win_rate']:.1f}",
            'Return %': f"{r['total_return']:.2f}",
            'Avg/Trade %': f"{r['avg_return']:.2f}",
            'Max DD %': f"{r['max_drawdown']:.2f}",
            'Sharpe': f"{r['sharpe']:.2f}"
        } for r in all_results])
        
        st.dataframe(summary_df, use_container_width=True)
        
        # Overall metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            avg_return = pd.DataFrame(all_results)['total_return'].mean()
            st.metric("Avg Return", f"{avg_return:.2f}%")
        with col2:
            avg_win_rate = pd.DataFrame(all_results)['win_rate'].mean()
            st.metric("Avg Win Rate", f"{avg_win_rate:.1f}%")
        with col3:
            total_trades = pd.DataFrame(all_results)['total_trades'].sum()
            st.metric("Total Trades", int(total_trades))
        with col4:
            avg_dd = pd.DataFrame(all_results)['max_drawdown'].mean()
            st.metric("Avg Max DD", f"{avg_dd:.2f}%")
        
        # Detailed view for each stock
        st.subheader('📈 Detailed Analysis')
        
        for result in all_results:
            with st.expander(f"{result['stock']} - Return: {result['total_return']:.2f}%"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Trades", result['total_trades'])
                    st.metric("Winning Trades", result['metrics']['winning_trades'])
                with col2:
                    st.metric("Win Rate", f"{result['win_rate']:.1f}%")
                    st.metric("Sharpe Ratio", f"{result['sharpe']:.2f}")
                with col3:
                    st.metric("Total Return", f"{result['total_return']:.2f}%")
                    st.metric("Max Drawdown", f"{result['max_drawdown']:.2f}%")
                
                # Price chart
                st.write("**Price & Signals**")
                fig = plot_price_with_signals(result['data'], result['stock'])
                st.pyplot(fig)
                
                # Trades table
                if not result['metrics']['trades'].empty:
                    st.write("**Trade Log**")
                    st.dataframe(result['metrics']['trades'], use_container_width=True)
        
        st.success(f'✅ Backtest complete for {len(all_results)} stocks!')
    else:
        st.error('❌ No successful backtests. Check stock symbols.')

else:
    st.info('👈 Configure strategy parameters and click "Run Backtest"')

st.markdown('---')
st.caption('MA Crossover Strategy | Hackathon')