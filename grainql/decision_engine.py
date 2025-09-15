import pandas as pd, numpy as np
from typing import List, Dict, Tuple

def enumerate_best_pair(series: pd.Series, sell_start, sell_end, buy_start, buy_end, quantity_tons, op_fee=128.0):
    best = None
    sells = series.loc[sell_start:sell_end]
    buys = series.loc[buy_start:buy_end]
    for s_date, s_price in sells.items():
        for b_date, b_price in buys.items():
            if b_date <= s_date: continue
            if (b_date - s_date).days > 120: continue
            cost = (s_price - b_price) * quantity_tons + op_fee * quantity_tons
            if best is None or cost < best['cost']:
                best = {'sell_date': s_date, 'buy_date': b_date, 'sell_price': float(s_price), 'buy_price': float(b_price), 'cost': float(cost)}
    return best

def greedy_schedule(series: pd.Series, total_tons:int, batch_tons:int=1000, op_fee:float=128.0):
    dates = series.index
    scheduled = []
    i = 0
    while i < len(dates)-1 and sum([d['batch'] for d in scheduled])< total_tons if scheduled else 0 or True:
        sell_date = dates[i]
        sell_end = sell_date
        buy_start = sell_date + pd.Timedelta(days=1)
        buy_end = sell_date + pd.Timedelta(days=120)
        if buy_start not in series.index:
            # find next available buy_start
            candidates = series.index[series.index>sell_date]
            if len(candidates)==0:
                break
            buy_start = candidates[0]
        best = enumerate_best_pair(series, sell_date, sell_end, buy_start, buy_end, batch_tons, op_fee)
        if best is None:
            i += 1
            continue
        best['batch'] = batch_tons
        scheduled.append(best)
        # advance i to index after buy_date
        i = np.searchsorted(dates, best['buy_date']) + 1
        if sum([d['batch'] for d in scheduled]) >= total_tons:
            break
    df = pd.DataFrame(scheduled)
    if not df.empty:
        df['cumulative_tons'] = df['batch'].cumsum()
    return df

def backtest_schedule(series: pd.Series, schedule_df: pd.DataFrame, op_fee=128.0):
    # compute total cost and compliance: each scheduled pair must satisfy buy-sell<=120 days, and buy after sell
    if schedule_df.empty:
        return {'total_cost':0.0, 'num_batches':0, 'compliance_rate':0.0}
    total_cost = schedule_df['cost'].sum()
    num = len(schedule_df)
    compliant = ((schedule_df['buy_date']>schedule_df['sell_date']) & ((schedule_df['buy_date']-schedule_df['sell_date']).dt.days<=120)).sum()
    compliance_rate = compliant/num
    return {'total_cost':float(total_cost),'num_batches':int(num),'compliance_rate':float(compliance_rate)}
