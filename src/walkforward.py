from __future__ import annotations
from typing import List, Dict, Any
import pandas as pd

def resample_to_timeframe(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp').sort_index()
    rule = {'1min': '1T', '20min': '20T', '60min': '60T'}.get(timeframe, timeframe)
    out = df['close'].resample(rule).last().dropna().to_frame(name='close').reset_index()
    return out

def month_add(d: pd.Timestamp, months: int) -> pd.Timestamp:
    y = d.year + (d.month - 1 + months) // 12
    m = (d.month - 1 + months) % 12 + 1
    day = min(d.day, pd.Period(f'{y}-{m:02d}').days_in_month)
    return pd.Timestamp(year=y, month=m, day=day, tz=d.tz)

def walkforward_partitions(df: pd.DataFrame,
                           train_years: int = 2,
                           test_months: int = 6,
                           step_months: int = 6) -> List[Dict[str, Any]]:
    ts = pd.to_datetime(df['timestamp'])
    start = ts.min().normalize()
    end = ts.max().normalize()
    folds: List[Dict[str, Any]] = []

    cur_train_start = start
    while True:
        cur_train_end = month_add(cur_train_start, train_years * 12) - pd.Timedelta(seconds=1)
        cur_test_start = cur_train_end + pd.Timedelta(seconds=1)
        cur_test_end = month_add(cur_test_start, test_months) - pd.Timedelta(seconds=1)
        if cur_test_end > end:
            break
        folds.append({
            'train_start': cur_train_start,
            'train_end': cur_train_end,
            'test_start': cur_test_start,
            'test_end': cur_test_end
        })
        cur_train_start = month_add(cur_train_start, step_months)
    return folds

def slice_df_by_window(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    ts = pd.to_datetime(df['timestamp'])
    mask = (ts >= start) & (ts <= end)
    return df.loc[mask].reset_index(drop=True)
