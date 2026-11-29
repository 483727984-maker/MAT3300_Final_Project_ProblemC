#!/usr/bin/env python3
"""Q7 (Task 7): Did the internet era (post-1995) change how artists influence each other?

Era split by FOLLOWER active-start decade (same clock as Models III-IV):
  pre        : cohorts 1930s-1980s (start < 1995)
  transition : cohort 1990s
  post       : cohorts 2000s-2010s (start >= 2000)

Metrics per era (all computed with conventions inherited from Models I-IV):
  1. edges and share of all 42,770 reported edges
  2. homophily: same-genre share; cross-genre share c(t) (unweighted)
  3. Katz-weighted cross-genre share c_K(t) (follower's outgoing Katz, q3 convention)
  4. mean influencer-follower active-start gap (positive = influencer earlier)
  5. mean sonic distance along reported edges (Model II z-space)
  6. matched-control excess similarity s* (aggregate of q4 edge_excess) + bootstrap CI
  7. influencer diversity: mean #distinct influencer genres per follower
  8. industry feature-centroid speed from data_by_year (11 features, z-scored)

Outputs: C/q7_outputs/{era_comparison.csv, era_speed.csv, q7_results.json}
"""
import json
import pathlib
import numpy as np
import pandas as pd
from scipy import stats

BASE = pathlib.Path(__file__).resolve().parent
DATA = BASE / "ProblemC_Music_data"
KATZ = BASE / "q1_outputs" / "artist_network_indicators.csv"
EXCESS = BASE / "q4_outputs" / "edge_excess.csv"
OUT = BASE / "q7_outputs"
OUT.mkdir(exist_ok=True)

PRE = [1930, 1940, 1950, 1960, 1970, 1980]
TRANS = [1990]
POST = [2000, 2010]
ERA = {d: "pre" for d in PRE} | {d: "transition" for d in TRANS} | {d: "post" for d in POST}
FEATURES = ["danceability", "energy", "valence", "tempo", "loudness", "acousticness",
            "instrumentalness", "liveness", "speechiness", "duration_ms", "popularity"]
rng = np.random.default_rng(2021)


def load_edges():
    e = pd.read_csv(DATA / "influence_data.csv",
                    dtype={"influencer_id": str, "follower_id": str,
                           "influencer_main_genre": "string", "follower_main_genre": "string",
                           "influencer_active_start": "Int64", "follower_active_start": "Int64"})
    for c in ["influencer_id", "follower_id"]:
        e[c] = e[c].str.strip()
    e = e.dropna(subset=["influencer_active_start", "follower_active_start",
                         "influencer_main_genre", "follower_main_genre"]).copy()
    e["jdec"] = e["follower_active_start"].astype(int)
    e["era"] = e["jdec"].map(ERA)
    # influencer lead in REAL decades (positive = influencer started earlier),
    # matching the Model I convention; raw labels are decade stamps (1930..2010)
    e["lead_decades"] = (e["follower_active_start"].astype(int)
                         - e["influencer_active_start"].astype(int)) / 10.0
    return e


def era_metrics(e, katz_map):
    katz_f = e["follower_id"].map(katz_map)
    cross = (e["influencer_main_genre"] != e["follower_main_genre"]).astype(float)
    rows = []
    for name, sub in [("pre", e[e["era"] == "pre"]),
                      ("transition", e[e["era"] == "transition"]),
                      ("post", e[e["era"] == "post"])]:
        x = cross.loc[sub.index]
        kw = katz_f.loc[sub.index].fillna(0.0)
        # influencer diversity per follower
        div = sub.groupby("follower_id")["influencer_main_genre"].nunique()
        rows.append({
            "era": name, "edges": len(sub), "edge_share": len(sub) / len(e),
            "same_genre_share": 1.0 - x.mean(),
            "cross_genre_share": x.mean(),
            "cross_genre_share_katz_weighted":
                float((x * kw).sum() / kw.sum()) if kw.sum() > 0 else np.nan,
            "mean_influencer_lead_decades": sub["lead_decades"].mean(),
            "mean_influencer_genre_diversity": div.mean(),
        })
    return pd.DataFrame(rows), cross, katz_f


def excess_by_era(ex):
    rows = []
    for name in ["pre", "transition", "post"]:
        s = ex.loc[ex["jdec"].map(ERA) == name, "excess"].dropna().to_numpy()
        boots = rng.choice(s, size=(2000, len(s))).mean(axis=1)
        rows.append({"era": name, "n": len(s), "mean_excess": s.mean(),
                     "ci_lo": np.quantile(boots, 0.025), "ci_hi": np.quantile(boots, 0.975)})
    return pd.DataFrame(rows)


def distance_by_era(ex):
    return ex.assign(era=ex["jdec"].map(ERA)).groupby("era")[["dist_edge", "dist_ctrl"]].mean()


def centroid_speed():
    y = pd.read_csv(DATA / "data_by_year.csv")
    z = (y[FEATURES] - y[FEATURES].mean()) / y[FEATURES].std(ddof=0)
    step = np.linalg.norm(np.diff(z.to_numpy(), axis=0), axis=1)
    years = y["year"].to_numpy()[1:]
    df = pd.DataFrame({"year": years, "speed": step})
    df["era"] = np.where(df["year"] < 1995, "pre", "post")
    return df.groupby("era")["speed"].agg(["mean", "std", "count"]).reset_index(), df


def main():
    e = load_edges()
    katz = pd.read_csv(KATZ, usecols=["artist_id", "katz_out"], dtype={"artist_id": str})
    katz["artist_id"] = katz["artist_id"].str.strip()
    katz_map = katz.set_index("artist_id")["katz_out"]

    tab, cross, katz_f = era_metrics(e, katz_map)
    ex = pd.read_csv(EXCESS, dtype={"influencer_id": str, "follower_id": str})
    extab = excess_by_era(ex)
    dist = distance_by_era(ex)
    speed, speed_df = centroid_speed()

    tab = tab.merge(extab, on="era", how="left").merge(dist, on="era", how="left")
    tab.to_csv(OUT / "era_comparison.csv", index=False)
    speed_df.to_csv(OUT / "era_speed_by_year.csv", index=False)

    # significance: pre vs post cross-genre share (two-proportion z via chi2) and excess
    pre_x = (e["era"] == "pre") & (e["influencer_main_genre"] != e["follower_main_genre"])
    post_x = (e["era"] == "post") & (e["influencer_main_genre"] != e["follower_main_genre"])
    chi2 = stats.chi2_contingency([[pre_x.sum(), (e["era"] == "pre").sum() - pre_x.sum()],
                                   [post_x.sum(), (e["era"] == "post").sum() - post_x.sum()]])
    pre_e = ex.loc[ex["jdec"].map(ERA) == "pre", "excess"].dropna()
    post_e = ex.loc[ex["jdec"].map(ERA) == "post", "excess"].dropna()
    t_ex = stats.ttest_ind(pre_e, post_e, equal_var=False)
    pre_sp = speed_df.loc[speed_df["era"] == "pre", "speed"]
    post_sp = speed_df.loc[speed_df["era"] == "post", "speed"]
    t_sp = stats.mannwhitneyu(pre_sp, post_sp)

    results = {
        "era_table": tab.to_dict("records"),
        "excess_by_era": extab.to_dict("records"),
        "centroid_speed": speed.to_dict("records"),
        "tests": {
            "cross_share_pre_vs_post": {"chi2": float(chi2.statistic), "p": float(chi2.pvalue),
                                        "pre": float(cross[e["era"] == "pre"].mean()),
                                        "post": float(cross[e["era"] == "post"].mean())},
            "excess_pre_vs_post": {"t": float(t_ex.statistic), "p": float(t_ex.pvalue),
                                   "pre_mean": float(pre_e.mean()), "post_mean": float(post_e.mean())},
            "centroid_speed_pre_vs_post": {"U": float(t_sp.statistic), "p": float(t_sp.pvalue),
                                           "pre_mean": float(pre_sp.mean()),
                                           "post_mean": float(post_sp.mean())},
        },
    }
    (OUT / "q7_results.json").write_text(json.dumps(results, indent=2))
    print(tab.to_string(index=False))
    print()
    print(speed.to_string(index=False))
    print()
    print(json.dumps(results["tests"], indent=2))


if __name__ == "__main__":
    main()
