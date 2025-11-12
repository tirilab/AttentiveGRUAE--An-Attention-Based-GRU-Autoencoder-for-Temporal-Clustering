import argparse, json, yaml, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu, kruskal
from statsmodels.stats.multitest import multipletests
from attentivegruae.data.window_builder import create_enhanced_windows, FEATURES
def cohen_d(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y); vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    s = np.sqrt(((nx-1)*vx + (ny-1)*vy) / (nx+ny-2)) if (nx+ny-2)>0 else np.nan
    return (np.mean(x) - np.mean(y)) / s if s>0 else np.nan
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-config", type=str, required=True); ap.add_argument("--cluster-labels", type=str, required=True); ap.add_argument("--out-dir", type=str, default="npy/subtypes"); args = ap.parse_args()
    cfg = yaml.safe_load(open(args.data_config, "r")); tr_sleep = pd.read_csv(cfg["train_sleep_csv"]); tr_gt = pd.read_csv(cfg["train_gt_csv"]); stats_df, seqs = create_enhanced_windows(tr_sleep, tr_gt, window_size=cfg["window"])
    labels = np.load(args.cluster_labels); 
    if len(labels) != len(stats_df): n = min(len(labels), len(stats_df)); labels = labels[:n]; stats_df = stats_df.iloc[:n].reset_index(drop=True)
    stats_df = stats_df.assign(cluster=labels); out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    prev = stats_df.groupby("cluster")["ground_truth"].agg(["mean","sum","count"]).rename(columns={"mean":"prevalence"}); prev["prevalence"] = prev["prevalence"].astype(float); prev.to_csv(out/"cluster_prevalence.csv")
    feats = ["mean_total_sleep","std_total_sleep","min_total_sleep","max_total_sleep","mean_efficiency","std_efficiency","mean_sleep_latency","max_sleep_latency","mean_bedtime","mean_waketime","bedtime_variability","waketime_variability"]
    kw_rows = []
    for f in feats:
        groups = [g[f].dropna().values for _, g in stats_df.groupby("cluster")]
        if sum(len(g)>0 for g in groups) > 1:
            H, p = kruskal(*groups); kw_rows.append({"feature": f, "H": float(H), "p": float(p)})
    kw_df = pd.DataFrame(kw_rows).sort_values("p")
    if len(kw_df): kw_df["p_fdr"] = multipletests(kw_df["p"].values, method="fdr_bh")[1]
    kw_df.to_csv(out/"kruskal_global.csv", index=False)
    clusters = sorted(stats_df["cluster"].unique().tolist()); rows = []
    for f in feats:
        for i in range(len(clusters)):
            for j in range(i+1, len(clusters)):
                ci, cj = clusters[i], clusters[j]; xi = stats_df.loc[stats_df.cluster==ci, f].dropna().values; xj = stats_df.loc[stats_df.cluster==cj, f].dropna().values
                if len(xi)>3 and len(xj)>3:
                    U, p = mannwhitneyu(xi, xj, alternative="two-sided"); d = cohen_d(xi, xj); rows.append({"feature": f, "c1": int(ci), "c2": int(cj), "U": float(U), "p": float(p), "cohen_d": float(d) if d==d else np.nan})
    pair_df = pd.DataFrame(rows).sort_values("p")
    if len(pair_df): pair_df["p_fdr"] = multipletests(pair_df["p"].values, method="fdr_bh")[1]
    pair_df.to_csv(out/"pairwise_mwu.csv", index=False)
    json.dump({"n_clusters": int(stats_df["cluster"].nunique()), "n_sequences": int(len(stats_df))}, open(out/"summary.json","w")); print("Subtype analysis complete:", out)
if __name__ == "__main__": main()
