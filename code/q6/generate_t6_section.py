"""Build the Task-6 (jazz evolution) subsection of Model IV.

Reads q6_results.json and q6_artists.csv, writes model4_t6.tex in the
joint report's notation, and stages the three figures for
report/figures/ under names fig_t6_*.pdf.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "q6_results.json"
ARTISTS = ROOT / "q6_artists.csv"
FIG = ROOT / "figures"
OUT_TEX = ROOT / "model4_t6.tex"
OUT_FIG = ROOT / "t6_figures"

REPL = {
    "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
}


def esc(text) -> str:
    return "".join(REPL.get(ch, ch) for ch in str(text))


def main() -> None:
    r = json.loads(RESULT.read_text(encoding="utf-8"))
    d, tl, ad = r["data"], r["timeline"], r["adoption"]
    ind, rob = r["indicators"], r["robustness"]
    corr = ind["spearman"]
    art = pd.read_csv(ARTISTS).set_index("artist")

    def v(name, col, fmt=".2f"):
        return format(float(art.loc[name, col]), fmt)

    def K(name):
        return v(name, "katz", ".1f")

    def A(name):
        return v(name, "anticipation", "+.2f")

    def H(name):
        return v(name, "H_shrunk", "+.2f")

    def B(name):
        return str(int(art.loc[name, "boundary"]))

    def D(dec, col, fmt=".2f"):
        return format(float(tl["decade_raw"][str(dec)][col]), fmt)

    ep = {e["year"]: e["velocity"] for e in tl["episodes"]}
    ep_years = [e["year"] for e in tl["episodes"]]
    ep_txt = ", ".join(str(y) for y in ep_years[:-1]) + " and " + str(ep_years[-1])
    changes = tl["episode_feature_change"]

    def ep_items(year, n=3):
        row = changes[str(year)]
        top = sorted(row.items(), key=lambda kv: -abs(kv[1]))[:n]
        return ", ".join(f"{f.replace('_ms', '')} ${val:+.2f}$" for f, val in top)

    top_rows = "\n".join(
        f"{i} & {esc(x['artist'])} & {x['start']}s & {x['novelty']:.2f} & "
        f"{x['anticipation']:+.2f} & {x['H_shrunk']:+.2f} & {x['followers']} & "
        f"{x['katz']:.2f} & {x['boundary']} \\\\"
        for i, x in enumerate(ind["top_dynamic"][:12], 1)
    )

    load1 = ", ".join(f"{k.replace('_ms', '')} ${val:+.2f}$" for k, val in
                      sorted(tl["pca_loadings_pc1"].items(), key=lambda kv: -abs(kv[1]))[:3])
    load2 = ", ".join(f"{k.replace('_ms', '')} ${val:+.2f}$" for k, val in
                      sorted(tl["pca_loadings_pc2"].items(), key=lambda kv: -abs(kv[1]))[:3])

    repl = {
        "J_A": f"{d['jazz_artists']}",
        "JNET": f"{d['jazz_network_nodes']}",
        "JJ": f"{d['jazz_jazz_edges']:,}",
        "J_SONGS": f"{d['jazz_songs']:,}",
        "J_SONG_ARTISTS": f"{d['jazz_song_artists']}",
        "J_USED": f"{d['jazz_artists_used']}",
        "J_POP": f"{d['jazz_to_pop_rock_edges']}",
        "EDGES": f"{d['network_edges']:,}",
        "REV": f"{d['reversed_edges']}",
        "TL_MIN": f"{d['timeline_min']}",
        "TL_MAX": f"{d['timeline_max']}",
        "PC1": f"{100 * tl['pca_explained'][0]:.1f}",
        "PC2": f"{100 * tl['pca_explained'][1]:.1f}",
        "LOAD1": load1,
        "LOAD2": load2,
        "EP_LIST": ep_txt,
        "EP49": ep_items(1949),
        "EP54": ep_items(1954),
        "EP69": ep_items(1969),
        "EP80": ep_items(1980),
        "D1930AC": D(1930, "acousticness"),
        "D1930DUR": D(1930, "duration_min", ".1f"),
        "D1930TEMPO": D(1930, "tempo", ".0f"),
        "D1930VAL": D(1930, "valence"),
        "D1970AC": D(1970, "acousticness"),
        "D1970EN": D(1970, "energy"),
        "D1970DUR": D(1970, "duration_min", ".1f"),
        "D1980AC": D(1980, "acousticness"),
        "D1990AC": D(1990, "acousticness"),
        "D2000AC": D(2000, "acousticness"),
        "D1960VAL": D(1960, "valence"),
        "D1960AC": D(1960, "acousticness"),
        "N_PAIRS": f"{ad['pairs']:,}",
        "N_ANT": f"{ind['with_anticipation']}",
        "N_FOL": f"{ind['with_followers']}",
        "N_ELIG": f"{ind['eligible']}",
        "ADOPT_OBS": f"{ad['mean_alignment']:.3f}",
        "ADOPT_NULL": f"{ad['null_mean']:.3f}",
        "ADOPT_SD": f"{ad['null_sd']:.3f}",
        "ADOPT_LO": f"{ad['bootstrap_ci95'][0]:.3f}",
        "ADOPT_HI": f"{ad['bootstrap_ci95'][1]:.3f}",
        "ADOPT_P": ("$p<0.001$" if ad["p_value"] < 0.001 else f"$p={ad['p_value']:.3f}$"),
        "ADOPT_POS": f"{100 * ad['positive_share']:.1f}\\%",
        "ADOPT_NULLPOS": f"{100 * ad['null_positive_share']:.1f}\\%",
        "CORR_NA": f"{corr['novelty']['anticipation']:+.2f}",
        "CORR_NK": f"{corr['novelty']['katz']:+.2f}",
        "CORR_AK": f"{corr['anticipation']['katz']:+.2f}",
        "CORR_HK": f"{corr['H_shrunk']['katz']:+.2f}",
        "CORR_NF": f"{corr['novelty']['future_followers']:+.2f}",
        "CORR_AF": f"{corr['anticipation']['future_followers']:+.2f}",
        "CORR_HF": f"{corr['H_shrunk']['future_followers']:+.2f}",
        "TOP_ROWS": top_rows,
        "WEIGHT_RHO": f"{min(ind['weight_robustness_spearman'].values()):.3f}--"
                      f"{max(ind['weight_robustness_spearman'].values()):.3f}",
        "SHRINK": f"{ind['shrinkage_spearman']:.3f}",
        "LOO_N": f"{rob['loo_spearman']['novelty']:.3f}",
        "LOO_A": f"{rob['loo_spearman']['anticipation']:.3f}",
        "H5": f"{rob['horizon5_spearman']:.3f}",
        "LIV_N": f"{rob['liveness_included_spearman']['novelty']:.3f}",
        "LIV_A": f"{rob['liveness_included_spearman']['anticipation']:.3f}",
        "LIV_SIZE": f"{rob['liveness_artifact']['cluster_size']}",
        "LIV_Z": f"{rob['liveness_artifact']['liveness_z']:+.1f}",
        "A_YOUNG": A("Lester Young"),
        "K_PARKER": K("Charlie Parker"),
        "K_YOUNG": K("Lester Young"),
        "K_MILES": K("Miles Davis"),
        "K_COLTRAINE": K("John Coltrane"),
        "K_ORNETTE": K("Ornette Coleman"),
        "K_CECIL": K("Cecil Taylor"),
        "A_PARKER": A("Charlie Parker"),
        "H_PARKER": H("Charlie Parker"),
        "A_POWELL": A("Bud Powell"),
        "H_GILLESPIE": H("Dizzy Gillespie"),
        "A_BRUBECK": A("Dave Brubeck"),
        "H_BRUBECK": H("Dave Brubeck"),
        "A_FARLOW": A("Tal Farlow"),
        "A_SILVER": A("Horace Silver"),
        "H_SILVER": H("Horace Silver"),
        "A_BROWN": A("Clifford Brown"),
        "A_ORNETTE": A("Ornette Coleman"),
        "H_ORNETTE": H("Ornette Coleman"),
        "A_CECIL": A("Cecil Taylor"),
        "A_HANCOCK": A("Herbie Hancock"),
        "H_HANCOCK": H("Herbie Hancock"),
        "A_HILL": A("Andrew Hill"),
        "H_HILL": H("Andrew Hill"),
        "A_TONY": A("Tony Williams"),
        "A_MCLAUGHLIN": A("John McLaughlin"),
        "H_MCLAUGHLIN": H("John McLaughlin"),
        "A_DUKE": A("George Duke"),
        "H_DUKE": H("George Duke"),
        "A_GROVER": A("Grover Washington, Jr."),
        "H_GROVER": H("Grover Washington, Jr."),
        "A_JAMES": A("Bob James"),
        "H_JAMES": H("Bob James"),
        "A_SANBORN": A("David Sanborn"),
        "H_SANBORN": H("David Sanborn"),
        "A_MARSALIS": A("Wynton Marsalis"),
        "B_MILES": B("Miles Davis"),
        "B_NAT": B("Nat King Cole"),
        "B_COLTRAINE": B("John Coltrane"),
        "B_QUINCY": B("Quincy Jones"),
        "B_SUNRA": B("Sun Ra"),
        "B_CALLOWAY": B("Cab Calloway"),
        "B_ORNETTE": B("Ornette Coleman"),
        "B_MCLAUGHLIN": B("John McLaughlin"),
        "B_WEATHER": B("Weather Report"),
    }

    text = TEMPLATE
    for k, val in repl.items():
        text = text.replace(f"@@{k}@@", str(val))
    OUT_TEX.write_text(text, encoding="utf-8")

    if OUT_FIG.exists():
        shutil.rmtree(OUT_FIG)
    OUT_FIG.mkdir()
    shutil.copyfile(FIG / "fig_t6_timeline.pdf", OUT_FIG / "fig_t6_timeline.pdf")
    print(f"Wrote {OUT_TEX}")
    print(f"Staged figures in {OUT_FIG}")


TEMPLATE = r"""
\subsection{The Jazz Influence Process over Time (Task~6)}\label{subsec:t6-jazz}

Task~6 asks for the influence process of one genre over time. We study jazz, continuing the
subnetwork of \cref{subsec:q1-jazz} (@@JNET@@ artists, @@JJ@@ edges) and checking it against the
revolution windows of T5 (\cref{subsec:t5-revolutions}). The data are the @@EDGES@@ influence
edges (Assumption~A3), @@J_A@@ jazz-labelled artists, and @@J_SONGS@@ jazz songs by
@@J_SONG_ARTISTS@@ artists; @@J_USED@@ artists have at least three songs. The timeline is the
yearly centroid \(\mathbf{x}_J(y)\) of the nine sound features of Model~II (liveness and
popularity excluded; adding liveness changes the rankings only marginally), from @@TL_MIN@@ to
@@TL_MAX@@.

\paragraph{Trajectory and episodes.}
PC1 of the yearly centroids explains @@PC1@@\%: acoustic, short recordings at one end and electric,
long ones at the other. The 1930s is the most acoustic and shortest decade (acousticness
@@D1930AC@@, duration @@D1930DUR@@ min, tempo @@D1930TEMPO@@ BPM); the 1970s is the most electric,
highest-energy and longest (acousticness @@D1970AC@@, energy @@D1970EN@@, duration @@D1970DUR@@
min); the 1980s--2000s recover part way (acousticness @@D1980AC@@, @@D1990AC@@, @@D2000AC@@).
Four episodes stand out: 1949 (@@EP49@@), 1954 (@@EP54@@, consistent with the LP), 1969
(@@EP69@@, fusion) and 1980 (@@EP80@@, crossover). The 1969 episode is the jazz face of T5's
strong 1970s window; the 1954 change is a format shift.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.86\textwidth]{fig_t6_timeline.pdf}
\caption{Jazz decade centroids in the first two principal components of the yearly release-year
centroids; arrows follow the decades.}
\label{fig:t6-timeline}
\end{figure}

\paragraph{Indicators and validation.}
For artist \(i\) with \(n_i\ge3\) songs, let \(r_i=n_i^{-1}\sum_{s\in i}(\tilde{\mathbf{x}}_s-
\mathbf{x}_J(y_s))\). Originality is \(N_i=\|r_i\|_\Sigma\); anticipation is
\(A_i=\cos(r_i,\Delta_i)\) with \(\Delta_i=\mathbf{x}_J(t_i+10)-\mathbf{x}_J(t_i)\); transmission
is the mean \(\cos(r_j,r_i)\) over later followers, shrunk as \(H_i^*=H_i n_i^H/(n_i^H+3)\).
Reach is \(K_i\) (within-jazz Katz, \cref{subsec:q1-jazz}) and \(B_i\) (non-jazz followers). The
indicators are defined for @@N_ANT@@ artists; @@N_FOL@@ have a usable \(H^*\) and @@N_ELIG@@ have
at least five jazz followers. On @@N_PAIRS@@ jazz$\to$jazz pairs with later followers, the mean
alignment is @@ADOPT_OBS@@ against a within-decade permutation null of
@@ADOPT_NULL@@\(\pm\)@@ADOPT_SD@@ (@@ADOPT_P@@; 95\% CI [@@ADOPT_LO@@,@@ADOPT_HI@@]);
@@ADOPT_POS@@ of real pairs are positive against @@ADOPT_NULLPOS@@. This complements Task~4's
matched-control test: the followers move towards the influencer's deviation. The indicators are
nearly orthogonal (\(A\)--\(K\) @@CORR_AK@@, \(N\)--\(K\) @@CORR_NK@@, \(H^*\)--\(K\) @@CORR_HK@@),
so they identify different roles.

\paragraph{Dynamic influencers.}
We rank by \(S_i=z(A_i)+z(H_i^*)\) among the @@N_ELIG@@ artists with at least five followers;
ranks are stable to the weights (Spearman @@WEIGHT_RHO@@). \cref{tab:t6-top} gives the top twelve.
The canon (high \(K\)) is Charlie Parker (@@K_PARKER@@), Lester Young (@@K_YOUNG@@), Miles Davis
(@@K_MILES@@) and John Coltrane (@@K_COLTRAINE@@); the catalysts (high \(A\) and \(H^*\)) are Dave
Brubeck (@@A_BRUBECK@@/@@H_BRUBECK@@), Tal Farlow (@@A_FARLOW@@), George Duke, Grover Washington,
Jr., David Sanborn and Bob James; the prophets (high \(A\), low \(H^*\)) include Herbie Hancock
(@@A_HANCOCK@@/@@H_HANCOCK@@) and Andrew Hill (@@A_HILL@@/@@H_HILL@@); the bridges are Miles
(@@B_MILES@@ non-jazz followers), Nat King Cole (@@B_NAT@@), Coltrane (@@B_COLTRAINE@@), Quincy
Jones (@@B_QUINCY@@) and Sun Ra (@@B_SUNRA@@).

\begin{table}[htbp]
\centering
\small
\caption{Top twelve dynamic influencers. \(N\) originality, \(A\) anticipation, \(H^*\)
transmission, ``Followers'' usable jazz followers, \(K\) within-jazz Katz, \(B\) non-jazz
followers.}
\label{tab:t6-top}
\begin{tabular}{rlccccccc}
\toprule
\# & Artist & Start & \(N\) & \(A\) & \(H^*\) & Followers & \(K\) & \(B\) \\
\midrule
@@TOP_ROWS@@
\bottomrule
\end{tabular}
\end{table}

\paragraph{How jazz changed.}
The swing baseline is acoustic and short; Young is its canon and Cab Calloway a bridge
(@@B_CALLOWAY@@). In 1949 Parker has the highest \(K\) but only \(A=@@A_PARKER@@\) and
\(H^*=@@H_PARKER@@\): the break is visible in the cohort, while Powell (\(A=@@A_POWELL@@\)) and
Gillespie (\(H^*=@@H_GILLESPIE@@\)) carry the direction. The 1950s add the LP and hard bop:
Brubeck, Farlow (\(A=@@A_FARLOW@@\)), Silver (\(A=@@A_SILVER@@\)/\(H^*=@@H_SILVER@@\)) and Brown
(\(A=@@A_BROWN@@\)). The 1960s separate the canon from the avant-garde: Coltrane and Miles stay
central but with negative \(A\), while Ornette Coleman (\(A=@@A_ORNETTE@@\)/\(H^*=@@H_ORNETTE@@\)),
Cecil Taylor (\(A=@@A_CECIL@@\)), Hancock and Hill are ahead. The 1970s is fusion (Hancock, Tony
Williams \(A=@@A_TONY@@\), McLaughlin \(A=@@A_MCLAUGHLIN@@\)/\(H^*=@@H_MCLAUGHLIN@@\), Weather
Report); the 1980s--2000s turn to crossover (Duke \(A=@@A_DUKE@@\)/\(H^*=@@H_DUKE@@\),
Washington \(A=@@A_GROVER@@\)/\(H^*=@@H_GROVER@@\), James \(A=@@A_JAMES@@\)/\(H^*=@@H_JAMES@@\),
Sanborn \(A=@@A_SANBORN@@\)/\(H^*=@@H_SANBORN@@\); Marsalis \(A=@@A_MARSALIS@@\) marks the
neoclassical reaction). Canonical transmission reproduces the centre (high \(K\), low \(A/H^*\));
catalytic transmission moves it (high \(A\) and \(H^*\)); the largest moves coincide with
non-musical openings---the LP, electric instruments, multitrack production.

\paragraph{Limits.}
Only @@J_USED@@ of @@J_A@@ artists have at least three songs and @@N_ELIG@@ have at least five
followers; the 2010s are excluded; active-start is a decade; the genre label is coarse; this is an
association, not a causal effect. Leave-one-out centroids, adding liveness, a five-year horizon and
alternative weights change the rankings only marginally (Spearman @@LOO_N@@/@@LOO_A@@,
@@LIV_N@@/@@LIV_A@@, @@H5@@); details in \cref{sec:validation}.
"""


if __name__ == "__main__":
    main()
