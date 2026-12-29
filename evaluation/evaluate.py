"""Reproduce the external results of the thesis (Tables 5.14 and 5.15 and the measured-time comparison
of Section 5.7.4) from the files in data/.

For each application:
  label   : a controller is slow in a period when its p95 (the largest p95 of its requests) is at or above
            the 70th percentile of all controllers in that period; it is positive when it is slow in at
            least 3 of the 7 periods.
  budget  : k = ceil(0.30 * n) controllers.
  hits    : positives among the k highest scores (ties at the boundary are shared in expectation).
  AUC-PR  : average precision of the model score.
  p       : endpoint-profile permutation reference (request p95 rows are shuffled, each controller keeps its
            number of requests, labels are rebuilt; 2,000 repetitions).

Table 5.15 ranks the controllers by each of the 14 features alone (larger values first) and by file
complexity, and compares these rankings with the model: total hits and mean AUC-PR over the eight
applications and over the five prospective ones. It also gives the 95% bootstrap interval of the
difference between the model and the largest-table ranking (controllers resampled within each
application, 2,000 repetitions).

The measured-time comparison computes the label from periods 2 to 7 only and ranks the controllers by
their measured p95 in period 1, the period in which the requests were run to record their SQL.

Usage: python evaluation/evaluate.py [--reps 2000]
"""
import argparse, math
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

DATA = Path(__file__).resolve().parents[1] / "data"
PROSPECTIVE = ["camunda", "thingsboard", "traccar", "hawkbit", "umbraco"]
APPS = ["camunda", "thingsboard", "traccar", "hawkbit", "umbraco", "fineract", "simplcommerce", "nopcommerce"]
Q, MIN_SLOW, BUDGET = 0.70, 3, 0.30


def controller_p95(values, codes, n):
    m = np.full((n, values.shape[1]), -np.inf)
    np.fmax.at(m, codes, values)
    m[m == -np.inf] = np.nan
    return m


def label(p95):
    return ((p95 >= np.nanquantile(p95, Q, axis=0)).sum(axis=1) >= MIN_SLOW).astype(int)


def expected_hits(y, s, k):
    cut = np.sort(s)[::-1][k - 1]
    higher, tied = s > cut, s == cut
    return y[higher].sum() + y[tied].sum() * (k - higher.sum()) / tied.sum()


def main(reps):
    print(f"{'application':14s} {'n':>3s} {'pos':>4s} {'k':>3s} {'model':>6s} {'code':>6s} {'AUC-PR':>7s} {'p':>7s}")
    for app in APPS:
        req = pd.read_csv(DATA / app / "request_p95.csv", index_col="request")
        sc = pd.read_csv(DATA / app / "scores.csv", index_col="controller")
        codes = sc.index.get_indexer(req.controller)
        values = req.drop(columns="controller").to_numpy(float)
        n = len(sc); y = label(controller_p95(values, codes, n)); k = math.ceil(BUDGET * n)
        m, c = sc.model_score.to_numpy(float), sc.file_complexity.to_numpy(float)
        a = average_precision_score(y, m)
        rng = np.random.default_rng(13); null = []
        for _ in range(reps):
            yy = label(controller_p95(values[rng.permutation(len(values))], codes, n))
            for _ in range(4):  # same draw order as the thesis run, which also tested q = 0.6, 0.7, 0.8, 0.9
                rng.permutation(n)
            if 0 < yy.sum() < n:
                null.append(average_precision_score(yy, m))
        p = (1 + (np.array(null) >= a).sum()) / (len(null) + 1)
        print(f"{app:14s} {n:3d} {y.sum():4d} {k:3d} {expected_hits(y, m, k):6.1f} {expected_hits(y, c, k):6.1f} {a:7.3f} {p:7.4f}")


NAMES = {
    "file_complexity": "File complexity", "complexity_total": "Combined complexity",
    "log_dep_complexity_sum": "Dependency complexity", "log_table_volume": "Largest table, volume",
    "log_max_table_rows": "Largest table, rows", "model_score": "Model with 14 features",
}


def single_features(reps):
    apps = {}
    for app in APPS:
        req = pd.read_csv(DATA / app / "request_p95.csv", index_col="request")
        sc = pd.read_csv(DATA / app / "scores.csv", index_col="controller")
        ft = pd.read_csv(DATA / app / "features.csv", index_col="controller").reindex(sc.index)
        codes = sc.index.get_indexer(req.controller)
        values = req.drop(columns="controller").to_numpy(float)
        n = len(sc); y = label(controller_p95(values, codes, n))
        rankings = {c: ft[c].to_numpy(float) for c in ft.columns}
        rankings["file_complexity"] = sc.file_complexity.to_numpy(float)
        rankings["model_score"] = sc.model_score.to_numpy(float)
        apps[app] = (y, rankings, math.ceil(BUDGET * n))

    rows = []
    for r in apps["camunda"][1]:
        h8 = sum(expected_hits(y, s[r], k) for y, s, k in apps.values())
        a8 = np.mean([average_precision_score(y, s[r]) for y, s, k in apps.values()])
        h5 = sum(expected_hits(apps[a][0], apps[a][1][r], apps[a][2]) for a in PROSPECTIVE)
        a5 = np.mean([average_precision_score(apps[a][0], apps[a][1][r]) for a in PROSPECTIVE])
        rows.append((r, h8, a8, h5, a5))
    t = pd.DataFrame(rows, columns=["ranking", "hits8", "auc8", "hits5", "auc5"]).set_index("ranking")
    shown = t.loc[list(NAMES)].sort_values("auc8")
    # log_ctrl_complexity gives the same ranking as file complexity, so it is not repeated here
    other = t.drop(index=list(NAMES) + ["log_ctrl_complexity"])

    print("\nTable 5.15  single-feature rankings and the model")
    print(f"{'ranking':24s} {'hits (8)':>11s} {'AUC-PR (8)':>13s} {'hits (5)':>11s} {'AUC-PR (5)':>13s}")
    rng = lambda c, f: f"{other[c].min():{f}}-{other[c].max():{f}}"
    print(f"{'Other nine features':24s} {rng('hits8', '.2f'):>11s} {rng('auc8', '.3f'):>13s} "
          f"{rng('hits5', '.2f'):>11s} {rng('auc5', '.3f'):>13s}")
    for r, v in shown.iterrows():
        print(f"{NAMES[r]:24s} {v.hits8:11.2f} {v.auc8:13.3f} {v.hits5:11.2f} {v.auc5:13.3f}")

    g = np.random.default_rng(13); dh, da = [], []
    for _ in range(reps):
        th = ta = 0.0
        for y, s, k in apps.values():
            while True:
                i = g.integers(0, len(y), len(y))
                if 0 < y[i].sum() < len(i):
                    break
            m, t_ = s["model_score"][i], s["log_max_table_rows"][i]
            th += expected_hits(y[i], m, k) - expected_hits(y[i], t_, k)
            ta += (average_precision_score(y[i], m) - average_precision_score(y[i], t_)) / len(apps)
        dh.append(th); da.append(ta)
    print("model minus largest table (8 applications), 95% bootstrap interval: "
          f"hits {np.percentile(dh, 2.5):.1f} to {np.percentile(dh, 97.5):.1f}, "
          f"AUC-PR {np.percentile(da, 2.5):.3f} to {np.percentile(da, 97.5):.3f}")


def measured_time():
    print("\nSection 5.7.4  measured p95 at period 1 against the model (label from periods 2 to 7)")
    pos = hm = hp = 0.0; am, apr = [], []
    for app in APPS:
        req = pd.read_csv(DATA / app / "request_p95.csv", index_col="request")
        sc = pd.read_csv(DATA / app / "scores.csv", index_col="controller")
        codes = sc.index.get_indexer(req.controller)
        p95 = controller_p95(req.drop(columns="controller").to_numpy(float), codes, len(sc))
        y = label(p95[:, 1:]); k = math.ceil(BUDGET * len(sc))
        m, p1 = sc.model_score.to_numpy(float), p95[:, 0]
        pos += y.sum(); hm += expected_hits(y, m, k); hp += expected_hits(y, p1, k)
        am.append(average_precision_score(y, m)); apr.append(average_precision_score(y, p1))
    print(f"positives {pos:.0f}; hits: model {hm:.1f}, measured p95 at period 1 {hp:.1f}; "
          f"mean AUC-PR: model {np.mean(am):.3f}, measured {np.mean(apr):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=2000)
    reps = ap.parse_args().reps
    main(reps)
    single_features(reps)
    measured_time()
