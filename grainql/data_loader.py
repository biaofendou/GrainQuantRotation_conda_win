import pandas as pd
from typing import Dict

def load_daily_series_from_excel(path: str) -> Dict[str, pd.Series]:
    df = pd.read_excel(path, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    # detect columns
    price_col = None
    date_col = None
    crop_col = None
    for c in df.columns:
        if '成交均价' in c or '成交价' in c or '成交平均' in c:
            price_col = c
        if '交易时间' in c or '时间' in c or 'date' in c.lower():
            date_col = c
        if '品种' in c or '作物' in c or '粮种' in c:
            crop_col = c
    if price_col is None or date_col is None or crop_col is None:
        raise ValueError('无法识别表格中的关键列，请确保包含: 品种, 成交均价(元/吨), 交易时间')
    # parse types
    df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
    df[date_col] = pd.to_datetime(df[date_col], format='%Y年%m月%d日', errors='coerce')
    df = df.dropna(subset=[date_col, price_col])
    def map_crop(x):
        x = str(x)
        if '小麦' in x:
            return 'wheat'
        if '粳' in x or '稻' in x or '粳稻' in x or '粳米' in x:
            return 'rice'
        return x.lower()
    df['crop_std'] = df[crop_col].apply(map_crop)
    series = {}
    for crop in df['crop_std'].unique():
        s = df[df['crop_std']==crop].set_index(date_col)[price_col].sort_index()
        s.index = pd.to_datetime(s.index)
        s = s.groupby(s.index).mean()
        series[crop] = s
    return series
