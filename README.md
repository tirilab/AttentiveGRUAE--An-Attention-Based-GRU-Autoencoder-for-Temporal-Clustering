# AttentiveGRUAE (camera-ready, GloBEM-ready)
TensorFlow/Keras implementation of the attention-augmented GRU AutoEncoder for interpretable temporal phenotyping + binary outcome, aligned with your uploaded scripts, plus TS‑TCC and classic baselines.

### Key pieces
- **Data from GloBEM**: `scripts/prepare_globem.py`
- **Windows**: `attentivegruae/data/window_builder.py`
- **Model (TF/Keras)**: `attentivegruae/models/attentive_gruae_tf.py`
- **Train**: `scripts/train_tf.py`
- **Ablations**: `scripts/run_ablation_tf.py`
- **Clustering**: `scripts/cluster_and_analyze_tf.py`
- **TS‑TCC**: `attentivegruae/models/tstcc_tf.py`, `scripts/pretrain_tstcc_tf.py`
- **Baselines**: `attentivegruae/models/baselines_tf.py`, `scripts/run_baselines_tf.py`

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Build inputs/ground truth from GloBEM
1) Edit paths in `configs/globem_paths.yaml`.
2) Run:
```bash
python scripts/prepare_globem.py --config configs/globem_paths.yaml
```

### Train the AttentiveGRUAE
```bash
python scripts/train_tf.py --data-config configs/data_from_globem.yaml
```

### Ablations (no-attention, AE-only, sequential)
```bash
python scripts/run_ablation_tf.py --data-config configs/data_from_globem.yaml
```

### Cluster latent embeddings
```bash
python scripts/cluster_and_analyze_tf.py --emb npy/artifacts/embeddings_train.npy
```

### TS‑TCC (pretrain + linear eval)
```bash
python scripts/pretrain_tstcc_tf.py --data-config configs/data_from_globem.yaml --epochs 20
```

### Baselines (PCA+GMM, KMeans, TS‑KMeans, LogReg, RF, LSTM)
```bash
python scripts/run_baselines_tf.py --data-config configs/data_from_globem.yaml
```
