import pandas as pd
from .decision_engine import greedy_schedule, backtest_schedule
from .train import train_and_forecast
from datetime import timedelta

def periodic_baseline(series: pd.Series, total_tons:int, period_days:int=365, batch_tons:int=1000):
    # split cycle into equal time windows and pick sell at start of each window, buy window within 120 days after sell
    start = series.index.min()
    end = series.index.max()
    windows = []
    current = start
    scheduled = []
    while current < end and sum([s['batch'] for s in scheduled])< total_tons if scheduled else True:
        sell_start = current
        sell_end = current + pd.Timedelta(days=period_days//4)  # arbitrary
        buy_start = sell_end + pd.Timedelta(days=1)
        buy_end = buy_start + pd.Timedelta(days=120)
        # pick best pair in that window
        best = greedy_schedule(
            pd.concat([series.loc[sell_start:sell_end], series.loc[buy_start:buy_end]]),
            total_tons=batch_tons, batch_tons=batch_tons
        )
        if not best.empty:
            scheduled.append(best.iloc[0].to_dict())
        current = current + pd.Timedelta(days=period_days//(total_tons//batch_tons if total_tons//batch_tons>0 else 1))
        if len(scheduled)>1000: break
    if scheduled:
        df = pd.DataFrame(scheduled)
    else:
        df = pd.DataFrame()
    return df

def compare_strategies(series, total_tons:int, batch_tons:int=1000):
    # model-driven: use greedy_schedule on historical series (proxy)
    schedule_model = greedy_schedule(series, total_tons, batch_tons)
    result_model = backtest_schedule(series, schedule_model)
    # periodic baseline
    schedule_base = periodic_baseline(series, total_tons, period_days=365, batch_tons=batch_tons)
    result_base = backtest_schedule(series, schedule_base)
    return {'model':result_model, 'baseline':result_base, 'schedule_model':schedule_model, 'schedule_base':schedule_base}
