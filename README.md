# AttentiveGRUAE-An-Attention-Based-GRU-Autoencoder-for-Temporal-Clustering
We present AttentiveGRUAE, a novel attention-based gated recurrent unit (GRU) autoencoder designed for temporal clustering and prediction of outcome from longitudinal wearable data. 


# AttentiveGRUAE

Implementation of an **Attention-augmented GRU AutoEncoder** for interpretable temporal phenotyping and outcome prediction on longitudinal wearable data.

**What’s included**
- **Data prep**: raw → daily features → fixed-length windows (14-day by default)
- **Models**: full AttentiveGRUAE, ablations, baselines
- **Training**: PyTorch Lightning, YAML configs
- **Experiments**: ablations, baseline comparison, clustering & subtype analysis
- **Clustering**: GMM, Silhouette/DBI, optional t-SNE/UMAP
- **Interpretability**: temporal attention profile utilities
- **Config versioning**: configs/version.yaml

## Quickstart
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"

# Train the full model
python -m attentivegruae.scripts.train --config configs/experiments/full.yaml

# Run ablations and baseline models
python -m attentivegruae.scripts.run_ablation --config configs/experiments/ablation.yaml
python -m attentivegruae.scripts.run_baseline --config configs/experiments/baseline.yaml

# Cluster embeddings from a checkpoint (or run after demo)
python -m attentivegruae.scripts.cluster_and_analyze --config configs/experiments/cluster.yaml


