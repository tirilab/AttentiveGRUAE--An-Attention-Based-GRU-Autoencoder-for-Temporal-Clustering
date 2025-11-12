import argparse, yaml, numpy as np, pandas as pd, tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from attentivegruae.data.window_builder import create_enhanced_windows, FEATURES
from attentivegruae.models.tstcc_tf import TSTCCConfig, TSTCCEncoder, pretrain_tstcc, build_linear_eval_head

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-config', type=str, required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--out-dir', type=str, default='npy/tstcc')
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.data_config, 'r'))

    tr_sleep = pd.read_csv(cfg['train_sleep_csv']); tr_gt = pd.read_csv(cfg['train_gt_csv'])
    train_stats, train_seqs = create_enhanced_windows(tr_sleep, tr_gt, window_size=cfg['window'])

    scaler = StandardScaler()
    train_flat = train_seqs.reshape(-1, train_seqs.shape[-1]); scaler.fit(train_flat)
    train_seqs = scaler.transform(train_flat).reshape(train_seqs.shape)

    ds = tf.data.Dataset.from_tensor_slices(train_seqs.astype('float32')).shuffle(8192).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    enc = TSTCCEncoder(TSTCCConfig(timesteps=train_seqs.shape[1], feature_dim=train_seqs.shape[2]))
    pretrain_tstcc(enc, ds, epochs=args.epochs, temperature=0.1, lr=1e-3, verbose=1)

    Z = enc.predict(train_seqs, verbose=0)
    y = train_stats['ground_truth'].values
    X_tr, X_val, y_tr, y_val = train_test_split(Z, y, test_size=0.2, stratify=y, random_state=42)
    clf = build_linear_eval_head(Z.shape[-1])
    clf.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=50, batch_size=128, verbose=0)
    val_auc = float(clf.evaluate(X_val, y_val, verbose=0)[1])
    print({'linear_eval_auc': val_auc})

    import os, numpy as np
    os.makedirs(args.out_dir, exist_ok=True)
    np.save(f"{args.out_dir}/embeddings.npy", Z)
    clf.save(f"{args.out_dir}/linear_head.h5")

if __name__ == '__main__':
    main()
