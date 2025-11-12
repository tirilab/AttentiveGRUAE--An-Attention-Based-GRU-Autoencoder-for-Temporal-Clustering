import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, silhouette_score, davies_bouldin_score

def flatten_windows(X): return X.reshape(len(X), -1)

def pca_gmm_bic(X_flat, k_min=1, k_max=9, n_pca=8, random_state=42):
    Z = PCA(n_components=n_pca, random_state=random_state).fit_transform(X_flat)
    best_bic, best_k, best = 1e18, None, None
    for k in range(k_min, k_max+1):
        gmm = GaussianMixture(n_components=k, covariance_type='full', random_state=random_state).fit(Z)
        bic = gmm.bic(Z)
        if bic < best_bic:
            best_bic, best_k, best = bic, k, gmm
    labels = best.predict(Z)
    sil = silhouette_score(Z, labels) if len(set(labels))>1 else float('nan')
    dbi = davies_bouldin_score(Z, labels) if len(set(labels))>1 else float('nan')
    return {'k': int(best_k), 'bic': float(best_bic), 'silhouette': float(sil), 'dbi': float(dbi), 'labels': labels, 'Z': Z}

def kmeans_clusters(X_flat, n_clusters=2, random_state=42):
    km = KMeans(n_clusters=n_clusters, random_state=random_state).fit(X_flat)
    labels = km.labels_
    sil = silhouette_score(X_flat, labels) if len(set(labels))>1 else float('nan')
    dbi = davies_bouldin_score(X_flat, labels) if len(set(labels))>1 else float('nan')
    return {'silhouette': float(sil), 'dbi': float(dbi), 'labels': labels}

def ts_kmeans_dtw(X_seq, n_clusters=2):
    try:
        from tslearn.clustering import TimeSeriesKMeans
        model = TimeSeriesKMeans(n_clusters=n_clusters, metric='dtw', random_state=42)
        labels = model.fit_predict(X_seq)
        X_flat = flatten_windows(X_seq)
        sil = silhouette_score(X_flat, labels) if len(set(labels))>1 else float('nan')
        dbi = davies_bouldin_score(X_flat, labels) if len(set(labels))>1 else float('nan')
        return {'silhouette': float(sil), 'dbi': float(dbi), 'labels': labels}
    except Exception as e:
        return {'error': f'tslearn not available: {e}'}

