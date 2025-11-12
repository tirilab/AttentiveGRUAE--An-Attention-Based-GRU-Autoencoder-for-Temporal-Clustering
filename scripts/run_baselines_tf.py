import argparse, yaml, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from attentivegruae.data.window_builder import create_enhanced_windows, FEATURES
from attentivegruae.models.baselines_tf import (
    flatten_windows, pca_gmm_bic, kmeans_clusters, ts_kmeans_dtw,
    logistic_regression_auc, random_forest_auc, build_lstm_classifier
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-config', type=str, required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.data_config, 'r'))
    tr_sleep = pd.read_csv(cfg['train_sleep_csv']); tr_gt = pd.read_csv(cfg['train_gt_csv'])
    train_stats, train_seqs = create_enhanced_windows(tr_sleep, tr_gt, window_size=cfg['window'])

    scaler = StandardScaler()
    flat = train_seqs.reshape(-1, train_seqs.shape[-1]); scaler.fit(flat)
    X = scaler.transform(flat).reshape(train_seqs.shape); y = train_stats['ground_truth'].values

    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    X_flat = flatten_windows(X_tr)
    res_pca_gmm = pca_gmm_bic(X_flat, k_min=1, k_max=9, n_pca=8); print({'PCA_GMM': {k: (float(v) if k not in ('labels','Z') else None) for k,v in res_pca_gmm.items()}})
    res_km = kmeans_clusters(X_flat, n_clusters=2); print({'KMeans': res_km})
    res_ts_km = ts_kmeans_dtw(X_tr, n_clusters=2); print({'TS_KMeans_DTW': res_ts_km})

if __name__ == '__main__':
    main()
