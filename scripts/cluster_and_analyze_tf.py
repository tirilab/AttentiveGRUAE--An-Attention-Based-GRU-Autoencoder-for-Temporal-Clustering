import argparse, numpy as np, json
from pathlib import Path
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', type=str, required=True)
    ap.add_argument('--out', type=str, default='npy/cluster')
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    Z = np.load(args.emb)

    ks = range(1, 10); bics = []
    for k in ks:
        gmm = GaussianMixture(n_components=k, random_state=42); gmm.fit(Z); bics.append(gmm.bic(Z))
    best_k = ks[int(np.argmin(bics))]
    gmm = GaussianMixture(n_components=best_k, random_state=42).fit(Z)
    labels = gmm.predict(Z)
    sil = silhouette_score(Z, labels) if len(set(labels))>1 else float('nan')
    dbi = davies_bouldin_score(Z, labels) if len(set(labels))>1 else float('nan')

    json.dump({'best_k': int(best_k), 'silhouette': float(sil), 'dbi': float(dbi)}, open(out/'metrics.json','w'))
    np.save(out/'labels.npy', labels)

    emb_2d = TSNE(n_components=2, random_state=42, perplexity=20, learning_rate=100).fit_transform(Z)
    plt.figure(figsize=(10,6))
    cmap = plt.cm.get_cmap('viridis', int(labels.max()+1))
    for c in range(int(labels.max()+1)):
        pts = emb_2d[labels==c]
        plt.scatter(pts[:,0], pts[:,1], s=60, alpha=0.8, edgecolors='white', linewidth=0.5, color=cmap(c), label=f'Cluster {c}')
        if len(pts) > 1:
            cov = np.cov(pts.T); ev, v = np.linalg.eig(cov); ev = np.sqrt(ev)
            angle = np.degrees(np.arctan2(*v[:,0][::-1]))
            ell = Ellipse(xy=pts.mean(axis=0), width=ev[0]*3, height=ev[1]*3, angle=angle, color=cmap(c), alpha=0.15)
            plt.gca().add_patch(ell)
    plt.title('Cluster Visualization (t-SNE)'); plt.tight_layout(); plt.savefig(out/'tsne.png', dpi=150)
    print('Clustering finished:', out)

if __name__ == '__main__':
    main()
