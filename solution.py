import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import evaluate_sku as ev


def build_features(
    df: pd.DataFrame,
    target_indices: List[Tuple[int, int]],
    is_train: bool = True,
):
    """Формирует масштабированные по каждому SKU признаки из двух 3-месячных окон."""
    m_cols = [c for c in df.columns if c.startswith('20')]
    vals = df[m_cols].to_numpy(dtype=float)
    vals_clean = np.clip(vals, 0.0, None)

    n_skus = len(df)
    unit_codes = df['unit'].astype('category').cat.codes.to_numpy()

    all_X = []
    all_y = []
    all_meta = []

    for t_idx, h in target_indices:
        c_idx = t_idx - h

        r0 = vals_clean[:, c_idx]
        r1 = vals_clean[:, c_idx - 1]
        r2 = vals_clean[:, c_idx - 2]

        w_s1 = vals_clean[:, c_idx - 11]
        w_s2 = vals_clean[:, c_idx - 10]
        w_s3 = vals_clean[:, c_idx - 9]
        s_exact = vals_clean[:, t_idx - 12]

        rec_mean = (r0 + r1 + r2) / 3.0
        rec_med = np.median(np.vstack([r0, r1, r2]), axis=0)
        rec_min = np.minimum(np.minimum(r0, r1), r2)
        rec_max = np.maximum(np.maximum(r0, r1), r2)
        rec_trend = r0 - r2

        sea_mean = (w_s1 + w_s2 + w_s3) / 3.0
        sea_med = np.median(np.vstack([w_s1, w_s2, w_s3]), axis=0)

        season_shape = np.clip((s_exact + 1.0) / (sea_mean + 1.0), 0.1, 3.0)
        rec_seasonal_adj = rec_med * season_shape

        scale = np.maximum(0.5 * rec_mean + 0.5 * sea_mean, 1.0)

        cal_month = np.full(n_skus, (t_idx % 12) + 1, dtype=float)
        hor_arr = np.full(n_skus, h, dtype=float)

        X_block = np.column_stack([
            r0 / scale, r1 / scale, r2 / scale,
            rec_mean / scale, rec_med / scale, rec_min / scale, rec_max / scale,
            rec_trend / scale,
            s_exact / scale, w_s1 / scale, w_s2 / scale, w_s3 / scale,
            sea_mean / scale, sea_med / scale,
            season_shape, rec_seasonal_adj / scale,
            (s_exact - rec_med) / scale,
            np.log1p(scale),
            (r0 == 0).astype(float),
            ((r0 == 0) & (r1 == 0) & (r2 == 0)).astype(float),
            (s_exact == 0).astype(float),
            cal_month, hor_arr, unit_codes,
        ])
        all_X.append(X_block)

        if is_train:
            all_y.append(vals[:, t_idx] / scale)

        all_meta.append(pd.DataFrame({
            'sku': df['sku'].values,
            't_idx': t_idx,
            'h': h,
            'scale': scale,
            'r0': r0, 'r1': r1, 'r2': r2,
            'w_s1': w_s1, 'w_s2': w_s2, 'w_s3': w_s3,
        }))

    X = np.vstack(all_X)
    meta = pd.concat(all_meta, ignore_index=True)
    if is_train:
        return X, np.concatenate(all_y), meta
    return X, meta


def train_and_predict(
    df: pd.DataFrame,
    cutoff_idx: int,
    target_pairs: List[Tuple[int, int]],
):
    train_pairs = [
        (t_idx, h)
        for t_idx in range(14, cutoff_idx + 1)
        for h in (1, 2, 3)
        if t_idx - h >= 14
    ]
    X_tr, y_tr, meta_tr = build_features(df, train_pairs, is_train=True)

    m_wape = HistGradientBoostingRegressor(
        loss='absolute_error',
        max_iter=350,
        learning_rate=0.04,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.5,
        random_state=42,
    )
    m_wape.fit(X_tr, y_tr, sample_weight=np.sqrt(meta_tr['scale'].values))

    m_mase = HistGradientBoostingRegressor(
        loss='absolute_error',
        max_iter=350,
        learning_rate=0.035,
        max_leaf_nodes=23,
        min_samples_leaf=40,
        l2_regularization=2.0,
        random_state=123,
    )
    m_mase.fit(X_tr, y_tr)

    X_te, meta_te = build_features(df, target_pairs, is_train=False)
    pred_norm = 0.55 * m_wape.predict(X_te) + 0.45 * m_mase.predict(X_te)
    pred_raw = np.clip(pred_norm * meta_te['scale'].values, 0.0, None)

    all_zero = (
        (meta_te['r0'] == 0) & (meta_te['r1'] == 0) & (meta_te['r2'] == 0) &
        (meta_te['w_s1'] == 0) & (meta_te['w_s2'] == 0) & (meta_te['w_s3'] == 0)
    )
    pred_raw = np.where(all_zero, 0.0, pred_raw)
    return pred_raw, meta_te


def main():
    np.random.seed(42)
    train_path = 'data/train.csv' if os.path.exists('data/train.csv') else 'train.csv'
    test_path = 'data/test.csv' if os.path.exists('data/test.csv') else 'test.csv'

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    month_cols = [c for c in train.columns if c.startswith('20')]

    print('--- Валидация на исторических отсечках ---')
    for cutoff in ['2020-11', '2021-02', '2021-05', '2021-08']:
        c_idx = month_cols.index(cutoff)
        val_pairs = [(c_idx + 1, 1), (c_idx + 2, 2), (c_idx + 3, 3)]
        preds, meta_va = train_and_predict(train, c_idx, val_pairs)

        val_df = pd.DataFrame({
            'id': [f"{s}_{month_cols[t]}" for s, t in zip(meta_va['sku'], meta_va['t_idx'])],
            'prediction': preds,
        })
        if cutoff == '2021-08':
            val_df.to_csv('validation.csv', index=False)

        history, actuals = ev.split_history(train, cutoff)
        evaluation = ev.build_evaluation(actuals, val_df)
        wape = ev.compute_wape(
            evaluation['actual'].to_numpy(dtype=float),
            evaluation['prediction'].to_numpy(dtype=float),
        )
        mase = ev.compute_mase_per_sku(history, evaluation)
        print(
            f"cutoff={cutoff} | WAPE={wape:.4f} | "
            f"Медиана MASE={mase.median():.4f} | MASE<1={(mase < 1).mean():.1%}"
        )

    last_idx = len(month_cols) - 1
    future_map = {'2021-12': (35, 1), '2022-01': (36, 2), '2022-02': (37, 3)}
    test_pairs = sorted(set(future_map[m] for m in test['month'].unique()))

    final_preds, meta_te = train_and_predict(train, last_idx, test_pairs)

    inv_future = {35: '2021-12', 36: '2022-01', 37: '2022-02'}
    pred_df = pd.DataFrame({
        'id': [f"{s}_{inv_future[t]}" for s, t in zip(meta_te['sku'], meta_te['t_idx'])],
        'prediction': final_preds,
    })

    sub = test[['id']].merge(pred_df, on='id', how='left')
    assert len(sub) == len(test) and sub['prediction'].notna().all()
    sub.to_csv('submission.csv', index=False)
    print(f"\nГотово: сохранено {len(sub)} строк в submission.csv по шаблону test.csv.")


if __name__ == '__main__':
    main()
