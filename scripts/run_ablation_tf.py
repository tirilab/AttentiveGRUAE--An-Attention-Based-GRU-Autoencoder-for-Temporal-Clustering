import argparse, yaml, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import Model
from attentivegruae.data.window_builder import create_enhanced_windows, FEATURES
from attentivegruae.models.attentive_gruae_tf import (
    build_attentive_gru_ae, build_no_attention_gru_autoencoder, build_ae_only, build_ae_phase, build_classifier_on_latent
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-config', type=str, required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.data_config, 'r'))

    tr_sleep = pd.read_csv(cfg['train_sleep_csv']); tr_gt = pd.read_csv(cfg['train_gt_csv'])
    train_stats, train_seqs = create_enhanced_windows(tr_sleep, tr_gt, window_size=cfg['window'])

    X_train, X_val, y_train, y_val = train_test_split(
        train_seqs, train_stats['ground_truth'].values, test_size=0.2, stratify=train_stats['ground_truth'].values, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
    X_val = scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)

    callbacks = [EarlyStopping(monitor='val_dep_pred_auc', patience=15, mode='max', restore_best_weights=True),
                 ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)]
    full_model = build_attentive_gru_ae(timesteps=cfg['window'], feature_dim=len(FEATURES))
    full_model.fit(X_train, {'recon':X_train,'dep_pred':y_train}, validation_data=(X_val, {'recon':X_val,'dep_pred':y_val}), epochs=50, batch_size=64, callbacks=callbacks, verbose=0)

    na_model = build_no_attention_gru_autoencoder(timesteps=cfg['window'], feature_dim=len(FEATURES))
    na_model.fit(X_train, {'recon':X_train,'dep_pred':y_train}, validation_data=(X_val, {'recon':X_val,'dep_pred':y_val}), epochs=50, batch_size=64, callbacks=callbacks, verbose=0)

    ae_model = build_ae_only(timesteps=cfg['window'], feature_dim=len(FEATURES))
    ae_model.fit(X_train, X_train, validation_data=(X_val, X_val), epochs=50, batch_size=64, verbose=0)

    ae_phase = build_ae_phase(timesteps=cfg['window'], feature_dim=len(FEATURES))
    ae_phase.fit(X_train, X_train, validation_data=(X_val, X_val), epochs=50, batch_size=64, verbose=0)
    latent_model = Model(ae_phase.input, ae_phase.get_layer('latent').output)
    Z_train = latent_model.predict(X_train, verbose=0); Z_val = latent_model.predict(X_val, verbose=0)
    clf = build_classifier_on_latent(latent_dim=Z_train.shape[-1])
    clf.fit(Z_train, y_train, validation_data=(Z_val, y_val), epochs=50, batch_size=64, verbose=0)
    print('Ablations complete.')

if __name__ == '__main__':
    main()
