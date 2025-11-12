# AttentiveGRUAE: Interpretable Temporal Phenotyping on Wearables
Implementation of an attention-based GRU Autoencoder (AttentiveGRUAE) for interpretable temporal phenotyping and binary outcome prediction on longitudinal wearable data.
This repository builds inputs and ground truth from GloBEM INS-W exports [1], trains the model, runs clustering, subtype analysis, and ablations, and provides baseline comparisons (including TS-TCC [2]).

### At a glance
1. **Data Labels from GloBEM**: (INS-W_1..INS-W_4): weekly depression (dep) → binary ground truth. `scripts/prepare_globem.py`
2. **Windows**: 28-day sequences ending at label date, ≥7 valid days, 6 sleep features. `attentivegruae/data/window_builder.py`
3. **Model**: GRU (residual) -> Multi-Head Self-Attention -> GRU -> latent; decoder + sigmoid head. `attentivegruae/models/attentive_gruae_tf.py`
4. **Training**: TF, Adam (lr=1e-5, clipnorm=1.0), loss weights {recon: 0.7, dep: 1.0} using CV, EarlyStopping on AUC. `scripts/train_tf.py`
5. **Ablations**: no-attention, AE-only, sequential (AE pretrain → frozen-latent classifier). `scripts/run_ablation_tf.py`
6. **Clustering**: GMM with BIC model selection, Silhouette/DBI, t-SNE visualization. `scripts/cluster_and_analyze_tf.py`
7. **Baselines**: PCA+GMM, KMeans, TS-KMeans (DTW). `attentivegruae/models/baselines_tf.py`, `scripts/run_baselines_tf.py`
8. **Contrastive**: TS-TCC adapted for sleep data only + linear probe evaluation.`attentivegruae/models/tstcc_tf.py`, `scripts/pretrain_tstcc_tf.py`
9. **Cluster Subtype Analysis**: Cluster characterstic differences using statistical tests. `scripts/subtype_analysis_tf.py`


## Installation
```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Build inputs/ground truth from GloBEM
1) Export INS-W cohorts so your directory contains `INS-W_1`, `INS-W_2`, `INS-W_3`, `INS-W_4` from [3]
2) Edit paths in `configs/globem_paths.yaml`.
2) Run:
```bash
python scripts/prepare_globem.py --config configs/globem_paths.yaml
```

### Train the AttentiveGRUAE
```bash
python scripts/train_tf.py --data-config configs/data_from_globem.yaml
```

### Ablations (no-attention, AE-only, sequential)
1) No-Attention GRU-AE (classification head, no multi-head attention)
2) AE-Only (reconstruction only)
3) Sequential: AE pretrain -> frozen encoder -> classifier on latent
```bash
python scripts/run_ablation_tf.py --data-config configs/data_from_globem.yaml
```

### Cluster latent embeddings
```bash
python scripts/cluster_and_analyze_tf.py --emb npy/artifacts/embeddings_train.npy
```

### TS‑TCC (pretrain + linear eval) and other Baselines (PCA+GMM, KMeans, TS‑KMeans)
```bash
python scripts/pretrain_tstcc_tf.py --data-config configs/data_from_globem.yaml --epochs 20
```
```bash
python scripts/run_baselines_tf.py --data-config configs/data_from_globem.yaml
```
How to cite

If you use this repository, please cite:
```bash
@article{Soley2025AttentiveGRUAE,
  title   = {AttentiveGRUAE: An Attention-Based GRU Autoencoder for Temporal Clustering and Behavioral Characterization of Depression from Wearable Data},
  author  = {Soley, Nidhi and Patel, Vishal M. and Taylor, Casey O.},
  journal = {arXiv preprint arXiv:2510.02558},
  year    = {2025}
}
```
Acknowledgments
We acknowledge the creators and maintainers of datasets and comparative methods that enabled this work:
1. Xu, X., et al. “GLOBEM dataset: multi-year datasets for longitudinal human behavior modeling generalization.” Advances in Neural Information Processing Systems 35 (2022): 24655–24692.
2. Eldele, E., et al. (2021). Time-series representation learning via temporal and contextual contrasting. arXiv:2106.14112.
3. Xu, X., et al. (2023). GLOBEM Dataset: Multi-Year Datasets for Longitudinal Human Behavior Modeling Generalization (version 1.1). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/r9s1-s711


