import pandas as pd
from pathlib import Path

def _load_csv(base: Path, cohort: str, rel: str) -> pd.DataFrame:
    p = base / cohort / rel
    if not p.exists():
        raise FileNotFoundError(f"Expected file not found: {p}")
    return pd.read_csv(p)

def build_ground_truth_and_sleep(base_dir: str, sleep_rel='FeatureData/sleep.csv', dep_weekly_rel='SurveyData/dep_weekly.csv'):
    base = Path(base_dir)
    dep_w_train = pd.concat([_load_csv(base,'INS-W_1',dep_weekly_rel), _load_csv(base,'INS-W_2',dep_weekly_rel)])
    dep_w_val = pd.concat([_load_csv(base,'INS-W_3',dep_weekly_rel), _load_csv(base,'INS-W_4',dep_weekly_rel)])
    dep_w_train['ground_truth'] = dep_w_train['dep'].apply(lambda x: 1 if x >= 1 else 0)
    dep_w_val['ground_truth'] = dep_w_val['dep'].apply(lambda x: 1 if x >= 1 else 0)
    training_gt = dep_w_train[['pid','date','ground_truth']].copy()
    validation_gt = dep_w_val[['pid','date','ground_truth']].copy()
    training_gt['date'] = pd.to_datetime(training_gt['date'])
    validation_gt['date'] = pd.to_datetime(validation_gt['date'])
    training_gt = training_gt.dropna(subset=['ground_truth']).drop_duplicates(['pid','date'])
    validation_gt = validation_gt.dropna(subset=['ground_truth']).drop_duplicates(['pid','date'])

    def _sleep(cohort: str) -> pd.DataFrame:
        s = _load_csv(base, cohort, sleep_rel)
        keep = ['pid','date',
            'f_slp:fitbit_sleep_summary_rapids_sumdurationasleepmain:allday',
            'f_slp:fitbit_sleep_summary_rapids_avgdurationasleepmain:allday',
            'f_slp:fitbit_sleep_summary_rapids_avgefficiencymain:allday',
            'f_slp:fitbit_sleep_summary_rapids_avgdurationtofallasleepmain:allday',
            'f_slp:fitbit_sleep_summary_rapids_firstwaketimemain:allday',
            'f_slp:fitbit_sleep_summary_rapids_firstbedtimemain:allday']
        return s[keep].copy()
    tr_sleep = pd.concat([_sleep('INS-W_1'), _sleep('INS-W_2')])
    va_sleep = pd.concat([_sleep('INS-W_3'), _sleep('INS-W_4')])
    rename_map = {
        'f_slp:fitbit_sleep_summary_rapids_avgdurationasleepmain:allday': 'avg_duration_asleep',
        'f_slp:fitbit_sleep_summary_rapids_sumdurationasleepmain:allday': 'sum_duration_asleep',
        'f_slp:fitbit_sleep_summary_rapids_avgefficiencymain:allday': 'avg_efficiency',
        'f_slp:fitbit_sleep_summary_rapids_avgdurationtofallasleepmain:allday': 'avg_duration_to_fall_asleep',
        'f_slp:fitbit_sleep_summary_rapids_firstbedtimemain:allday': 'first_bedtime',
        'f_slp:fitbit_sleep_summary_rapids_firstwaketimemain:allday': 'first_waketime',
    }
    tr_sleep = tr_sleep.rename(columns=rename_map)
    va_sleep = va_sleep.rename(columns=rename_map)

    feats = ['sum_duration_asleep','avg_duration_asleep','avg_efficiency','avg_duration_to_fall_asleep','first_waketime','first_bedtime']
    def _filter_min_days(df: pd.DataFrame) -> pd.DataFrame:
        valid_days = df[feats].notnull().groupby(df['pid']).sum()
        keep = valid_days[valid_days >= 7].index
        return df[df['pid'].isin(keep)]
    tr_sleep = _filter_min_days(tr_sleep)
    va_sleep = _filter_min_days(va_sleep)
    return training_gt, validation_gt, tr_sleep, va_sleep
