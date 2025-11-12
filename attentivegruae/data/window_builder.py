import numpy as np, pandas as pd
from tqdm import tqdm

FEATURES = ['sum_duration_asleep','avg_duration_asleep','avg_efficiency','avg_duration_to_fall_asleep','first_waketime','first_bedtime']

def create_enhanced_windows(sleep_df: pd.DataFrame, gt_df: pd.DataFrame, window_size: int = 28):
    sleep_df = sleep_df.copy(); gt_df = gt_df.copy()
    sleep_df['date'] = pd.to_datetime(sleep_df['date'])
    gt_df['date'] = pd.to_datetime(gt_df['date'])
    window_stats, raw_sequences = [], []
    for pid in tqdm(gt_df['pid'].unique(), desc='Processing participants'):
        part_sleep = sleep_df[sleep_df['pid'] == pid].sort_values('date').ffill().bfill()
        part_gt = gt_df[gt_df['pid'] == pid].sort_values('date')
        sidx = part_sleep.set_index('date')
        for _, row in part_gt.iterrows():
            label_date = row['date']
            start_date = label_date - pd.Timedelta(days=window_size)
            window_data = sidx.loc[start_date:label_date].reset_index()
            if len(window_data) < 7:
                continue
            stats = {
                'pid': pid, 'label_date': label_date, 'n_days_data': len(window_data),
                'mean_total_sleep': window_data['sum_duration_asleep'].mean(),
                'std_total_sleep': window_data['sum_duration_asleep'].std(),
                'min_total_sleep': window_data['sum_duration_asleep'].min(),
                'max_total_sleep': window_data['sum_duration_asleep'].max(),
                'mean_efficiency': window_data['avg_efficiency'].mean(),
                'std_efficiency': window_data['avg_efficiency'].std(),
                'mean_sleep_latency': window_data['avg_duration_to_fall_asleep'].mean(),
                'max_sleep_latency': window_data['avg_duration_to_fall_asleep'].max(),
                'mean_bedtime': window_data['first_bedtime'].mean(),
                'mean_waketime': window_data['first_waketime'].mean(),
                'bedtime_variability': window_data['first_bedtime'].std(),
                'waketime_variability': window_data['first_waketime'].std(),
                'ground_truth': row['ground_truth']
            }
            window_stats.append(stats)
            seq = window_data[FEATURES].values
            if len(seq) < 28:
                seq = np.pad(seq, ((0, 28-len(seq)), (0,0)), 'edge')
            elif len(seq) > 28:
                seq = seq[:28]
            raw_sequences.append(seq)
    return pd.DataFrame(window_stats), np.array(raw_sequences)
