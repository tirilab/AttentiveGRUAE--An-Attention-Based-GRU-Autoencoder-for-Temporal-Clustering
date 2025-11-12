import argparse, yaml
from pathlib import Path
from attentivegruae.data.globem_prep import build_ground_truth_and_sleep

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, required=True)
    ap.add_argument('--out-dir', type=str, default='npy/interim')
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config,'r'))

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    tr_gt, va_gt, tr_sleep, va_sleep = build_ground_truth_and_sleep(
        base_dir=cfg['BASE_DIR'],
        sleep_rel=cfg.get('sleep_rel','FeatureData/sleep.csv'),
        dep_weekly_rel=cfg.get('dep_weekly_rel','SurveyData/dep_weekly.csv')
    )
    tr_sleep.to_csv(out/'training_sleep.csv', index=False)
    va_sleep.to_csv(out/'validation_sleep.csv', index=False)
    tr_gt.to_csv(out/'training_gt.csv', index=False)
    va_gt.to_csv(out/'validation_gt.csv', index=False)
    print('Wrote:', [str(p) for p in out.iterdir()])

if __name__ == '__main__':
    main()
