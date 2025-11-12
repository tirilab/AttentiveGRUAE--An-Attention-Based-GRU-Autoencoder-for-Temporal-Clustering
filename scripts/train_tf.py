import argparse, yaml, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import Model
from attentivegruae.data.window_builder import create_enhanced_windows, FEATURES
from attentivegruae.models.attentive_gruae_tf import build_attentive_gru_ae

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-config', type=str, required=True)
    ap.add_argument('--out-dir', type=str, default='npy/artifacts')
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.data_config, 'r'))

    tr_sleep = pd.read_csv(cfg['train_sleep_csv']); va_sleep = pd.read_csv(cfg['val_sleep_csv'])
    tr_gt = pd.read_csv(cfg['train_gt_csv']); va_gt = pd.read_csv(cfg['val_gt_csv'])
    train_stats, train_seqs = create_enhanced_windows(tr_sleep, tr_gt, window_size=cfg['window'])
    valid_stats, valid_seqs = create_enhanced_windows(va_sleep, va_gt, window_size=cfg['window'])

    X_train, X_val, y_train, y_val = train_test_split(
        train_seqs, train_stats['ground_truth'].values, test_size=0.2, stratify=train_stats['ground_truth'].values, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
    X_val = scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)

    model = build_attentive_gru_ae(timesteps=cfg['window'], feature_dim=len(FEATURES)); model.summary()
    callbacks = [
        EarlyStopping(monitor='val_dep_pred_auc', patience=15, mode='max', restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
    ]
    hist = model.fit(
        X_train, {'recon': X_train, 'dep_pred': y_train},
        validation_data=(X_val, {'recon': X_val, 'dep_pred': y_val}),
        epochs=50, batch_size=64, callbacks=callbacks, verbose=1
    )

    from pathlib import Path; import numpy as np, os
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    model.save(str(out/'model_full.h5'))
    attn_layer = model.get_layer('attention_layer')
    aw = attn_layer.get_weights(); np.save(out/'attention_weights_0.npy', aw[0])
    if len(aw) > 1: np.save(out/'attention_weights_1.npy', aw[1])
    latent_model = Model(inputs=model.input, outputs=model.get_layer('latent').output)
    emb = latent_model.predict(train_seqs, verbose=0); np.save(out/'embeddings_train.npy', emb)
    np.save(out/'labels_train.npy', train_stats['ground_truth'].values)
    print('Saved to:', out)

if __name__ == '__main__':
    main()
