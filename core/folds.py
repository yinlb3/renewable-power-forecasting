# -*- coding: utf-8 -*-
# Founded: 2026-12-24
# Modified: 2026-12-24
# @author yinlb
"""Station-month rolling fold construction with training cutoff embargo."""

from __future__ import annotations

import pandas as pd


def make_folds(
    data: pd.DataFrame,
    protocol: dict,
    embargo_days: float,
    limit_folds: int,
) -> pd.DataFrame:
    """Build eligible station-month folds and return their metadata."""
    min_days = int(protocol['min_train_days'])
    min_rows = int(protocol['min_train_rows'])
    min_test = int(protocol['min_test_rows'])
    months = sorted(data['month'].unique())
    folds = []
    for station, group in data.groupby('station', sort=True):
        for month in months:
            test = group[group['month'] == month]
            if len(test) < min_test:
                continue
            cutoff = pd.Timestamp(month + '-01')
            train_cut = cutoff - pd.Timedelta(days=embargo_days)
            train = group[group['valid_bjt'] < train_cut]
            if train['day'].nunique() < min_days:
                continue
            if len(train) < min_rows:
                continue
            folds.append({
                'fold': f'{station}_{month}',
                'station': station,
                'month': month,
                'cutoff_bjt': str(cutoff),
                'train_cut_bjt': str(train_cut),
                'n_train_rows': int(len(train)),
                'n_train_days': int(train['day'].nunique()),
                'n_test_rows': int(len(test)),
                'n_test_days': int(test['day'].nunique()),
            })
    frame = pd.DataFrame(folds)
    if limit_folds > 0:
        frame = frame.head(limit_folds).copy()
    return frame.reset_index(drop=True)
