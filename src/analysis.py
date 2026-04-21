"""
analysis.py  —  Canadian Market Earnings Transcript: Insights & Visualizations
===============================================================================
Run AFTER ingestion.py has populated the database.

Produces (one PNG per analysis + combined HTML report):
  1.  sentiment_timeline.png       — Quarterly sentiment trend per ticker
  2.  sentiment_heatmap.png        — Ticker × Quarter sentiment heatmap
  3.  sector_sentiment.png         — Average sentiment + volatility by sector
  4.  topic_drift.png              — BERTopic distribution drift per ticker over time
  5.  topic_heatmap.png            — Dominant topic per ticker/quarter heatmap
  6.  sector_clustering.png        — 2-D PCA cluster of tickers by topic vector
  7.  sentiment_volatility.png     — Intra-transcript sentiment std (stability)
  8.  bank_comparison.png          — Deep-dive: RY vs TD vs BNS sentiment & topic
  9.  topic_keywords.png           — BERTopic top-words bar chart per topic
 10.  transcript_length_trend.png  — Transcript verbosity over time
 11.  narrative_arc.png            — Intra-call sentiment arc

All charts saved to ./analysis_output/ and combined into report.html.

Usage:
  python analysis.py

Dependencies:
  psycopg2, pgvector, pandas, numpy, matplotlib, seaborn, scikit-learn
"""

import json
import logging
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import psycopg2
import seaborn as sns
from dotenv import load_dotenv
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

load_dotenv()
OUT = Path("analysis_output")
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Palette / style
# ---------------------------------------------------------------------------
SECTOR_COLORS = {
    "Banking":           "#2563eb",
    "Energy-Pipelines":  "#16a34a",
    "Energy-Upstream":   "#15803d",
    "Technology":        "#7c3aed",
    "Agriculture":       "#d97706",
    "Transportation":    "#0891b2",
    "Waste-Management":  "#64748b",
    "Utilities":         "#db2777",
    "Telecom":           "#9333ea",
    "Other":             "#94a3b8",
}

QUARTER_ORDER = ["Q1", "Q2", "Q3", "Q4"]
VALID_QUARTERS = {"Q1", "Q2", "Q3", "Q4"}

sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight"})


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------
def get_conn():
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 5433)),
        dbname=os.getenv("DB_NAME", "postgres"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASS", "pass@123"),
    )


def load_summary(conn) -> pd.DataFrame:
    q = """
        SELECT ticker, year, quarter, sector,
               avg_sentiment, sentiment_std,
               dominant_topic, dominant_topic_label,
               topic_vector, transcript_len, chunk_count
        FROM transcript_summary
        ORDER BY ticker, year, quarter
    """
    df = pd.read_sql(q, conn)

    # Drop rows with invalid quarter values (e.g. "Unknown" from bad ingestion runs)
    df = df[df["quarter"].isin(VALID_QUARTERS)].copy()

    # Drop rows with year = 0 (failed year extraction)
    df = df[df["year"] > 2000].copy()

    if df.empty:
        return df

    df["period"] = df["year"].astype(str) + "-" + df["quarter"]
    df["q_num"]  = df["quarter"].str[1].astype(int)
    df = df.sort_values(["ticker", "year", "q_num"]).drop(columns="q_num")
    return df


def load_chunk_sentiments(conn) -> pd.DataFrame:
    q = """
        SELECT ticker, year, quarter, sector,
               chunk_index, sentiment_score,
               topic_id, dominant_topic_label, speaker
        FROM transcript_embeddings
        WHERE quarter IN ('Q1','Q2','Q3','Q4')
          AND year > 2000
        ORDER BY ticker, year, quarter, chunk_index
    """
    return pd.read_sql(q, conn)


# ---------------------------------------------------------------------------
# Helper: period sort key
# ---------------------------------------------------------------------------
def period_sort_key(p: str) -> tuple:
    try:
        y, q = p.split("-")
        return (int(y), int(q[1]))
    except Exception:
        return (9999, 9)


# ---------------------------------------------------------------------------
# 1. Sentiment timeline per ticker
# ---------------------------------------------------------------------------
def plot_sentiment_timeline(df: pd.DataFrame):
    log.info("Plotting sentiment timeline ...")
    tickers = sorted(df["ticker"].unique())
    n    = len(tickers)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 3.5), sharey=True)
    axes = axes.flatten()

    for i, ticker in enumerate(tickers):
        ax  = axes[i]
        sub = df[df["ticker"] == ticker].copy()
        sub = sub.sort_values("period", key=lambda s: s.map(period_sort_key))
        color = SECTOR_COLORS.get(sub["sector"].iloc[0], "#94a3b8")

        ax.plot(sub["period"], sub["avg_sentiment"], marker="o", color=color, lw=2)
        ax.fill_between(
            sub["period"],
            sub["avg_sentiment"] - sub["sentiment_std"],
            sub["avg_sentiment"] + sub["sentiment_std"],
            alpha=0.15, color=color,
        )
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_title(ticker, fontweight="bold")
        ax.set_xticklabels(sub["period"].tolist(), rotation=45, ha="right", fontsize=7)
        ax.set_ylim(-1.1, 1.1)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Quarterly Sentiment Trend per Ticker\n(shaded = ±1 std dev of chunk sentiments)", fontsize=13, y=1.01)
    plt.tight_layout()
    path = OUT / "sentiment_timeline.png"
    fig.savefig(path)
    plt.close(fig)
    log.info("  → %s", path)
    return path


# ---------------------------------------------------------------------------
# 2. Sentiment heatmap  (ticker × period)
# ---------------------------------------------------------------------------
def plot_sentiment_heatmap(df: pd.DataFrame):
    log.info("Plotting sentiment heatmap ...")
    all_periods = sorted(df["period"].unique(), key=period_sort_key)
    pivot = df.pivot_table(index="ticker", columns="period", values="avg_sentiment")
    pivot = pivot.reindex(columns=all_periods)

    fig, ax = plt.subplots(figsize=(max(12, len(all_periods) * 0.9), max(6, len(pivot) * 0.55)))
    sns.heatmap(
        pivot, ax=ax,
        cmap="RdYlGn", center=0, vmin=-0.8, vmax=0.8,
        linewidths=0.4, linecolor="white",
        annot=True, fmt=".2f", annot_kws={"size": 7},
        cbar_kws={"label": "Avg FinBERT sentiment score"},
    )
    ax.set_title("Sentiment Heatmap — Ticker × Quarter", fontsize=13, pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.tight_layout()
    path = OUT / "sentiment_heatmap.png"
    fig.savefig(path)
    plt.close(fig)
    log.info("  → %s", path)
    return path


# ---------------------------------------------------------------------------
# 3. Sector-level sentiment
# ---------------------------------------------------------------------------
def plot_sector_sentiment(df: pd.DataFrame):
    log.info("Plotting sector sentiment ...")
    sec = (
        df.groupby("sector")
        .agg(
            mean_sent=("avg_sentiment", "mean"),
            std_sent=("sentiment_std", "mean"),
            n=("ticker", "nunique"),
        )
        .reset_index()
        .sort_values("mean_sent", ascending=True)
    )
    colors = [SECTOR_COLORS.get(s, "#94a3b8") for s in sec["sector"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(sec["sector"], sec["mean_sent"], color=colors, xerr=sec["std_sent"],
                   error_kw={"ecolor": "gray", "capsize": 4}, height=0.6)
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_xlabel("Average FinBERT Sentiment Score")
    ax.set_title("Sector Sentiment: Mean ± Avg Intra-Transcript Std Dev", fontsize=12)
    for bar, n in zip(bars, sec["n"]):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f" n={n}", va="center", fontsize=8, color="gray")
    plt.tight_layout()
    path = OUT / "sector_sentiment.png"
    fig.savefig(path)
    plt.close(fig)
    log.info("  → %s", path)
    return path


# ---------------------------------------------------------------------------
# 4. Topic drift (stacked area per ticker)  — BERTopic topic vectors
# ---------------------------------------------------------------------------
def plot_topic_drift(df: pd.DataFrame):
    log.info("Plotting topic drift ...")

    def parse_tv(tv):
        if tv is None:
            return None
        if isinstance(tv, list):
            return np.array(tv, dtype=float)
        if isinstance(tv, str):
            cleaned = tv.strip("{}").split(",")
            try:
                return np.array([float(x) for x in cleaned])
            except ValueError:
                return None
        return np.array(tv)

    df2 = df.copy()
    df2["tv"] = df2["topic_vector"].apply(parse_tv)
    df2 = df2.dropna(subset=["tv"])
    if df2.empty:
        log.warning("No topic vectors available — skipping topic drift plot.")
        return None

    # Normalise all vectors to the same length (max across all rows)
    max_len  = max(len(v) for v in df2["tv"])
    def pad(v):
        if len(v) < max_len:
            v = np.concatenate([v, np.zeros(max_len - len(v))])
        return v[:max_len]
    df2["tv"] = df2["tv"].apply(pad)

    n_topics = max_len
    tickers  = sorted(df2["ticker"].unique())
    cols     = 4
    rows     = (len(tickers) + cols - 1) // cols

    cmap         = plt.get_cmap("tab10")
    topic_colors = [cmap(i % 10) for i in range(n_topics)]

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 3))
    axes = axes.flatten()

    for i, ticker in enumerate(tickers):
        ax  = axes[i]
        sub = df2[df2["ticker"] == ticker].copy()
        sub = sub.sort_values("period", key=lambda s: s.map(period_sort_key))
        if sub.empty:
            ax.set_visible(False)
            continue
        periods = sub["period"].tolist()
        matrix  = np.vstack(sub["tv"].values)

        ax.stackplot(range(len(periods)), matrix.T, colors=topic_colors, alpha=0.82)
        ax.set_xticks(range(len(periods)))
        ax.set_xticklabels(periods, rotation=45, ha="right", fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_title(ticker, fontweight="bold")
        ax.set_ylabel("Topic Weight" if i % cols == 0 else "")

    legend_patches = [
        mpatches.Patch(color=topic_colors[t], label=f"T{t}")
        for t in range(n_topics)
    ]
    fig.legend(handles=legend_patches, title="BERTopic", loc="lower center",
               ncol=min(n_topics, 10), bbox_to_anchor=(0.5, -0.02), fontsize=8)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("BERTopic Drift per Ticker over Quarters (Stacked Topic Weights)", fontsize=13, y=1.01)
    plt.tight_layout()
    path = OUT / "topic_drift.png"
    fig.savefig(path)
    plt.close(fig)
    log.info("  → %s", path)
    return path


# ---------------------------------------------------------------------------
# 5. Dominant topic heatmap
# ---------------------------------------------------------------------------
def plot_topic_heatmap(df: pd.DataFrame):
    log.info("Plotting dominant topic heatmap ...")
    all_periods = sorted(df["period"].unique(), key=period_sort_key)

    # dominant_topic can be -1 (BERTopic outlier) — shift to 0-based for colormap
    df2 = df.copy()
    df2["dominant_topic"] = df2["dominant_topic"].fillna(-1).astype(int)
    min_tid  = int(df2["dominant_topic"].min())
    df2["topic_shifted"] = df2["dominant_topic"] - min_tid

    pivot    = df2.pivot_table(index="ticker", columns="period", values="topic_shifted", aggfunc="first")
    pivot    = pivot.reindex(columns=all_periods)
    n_colors = int(df2["topic_shifted"].max()) + 1
    cmap     = plt.get_cmap("tab10", n_colors)

    fig, ax = plt.subplots(figsize=(max(12, len(all_periods) * 0.9), max(6, len(pivot) * 0.55)))
    im = ax.imshow(pivot.values, cmap=cmap, vmin=0, vmax=n_colors - 1, aspect="auto")
    ax.set_xticks(range(len(all_periods)))
    ax.set_xticklabels(all_periods, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(pivot)))
    ax.set_yticklabels(pivot.index.tolist(), fontsize=9)
    ax.set_title("Dominant BERTopic per Ticker/Quarter", fontsize=13, pad=10)

    cbar = fig.colorbar(im, ax=ax, ticks=range(n_colors))
    cbar.set_label("Topic ID (shifted)")
    plt.tight_layout()
    path = OUT / "topic_heatmap.png"
    fig.savefig(path)
    plt.close(fig)
    log.info("  → %s", path)
    return path


# ---------------------------------------------------------------------------
# 6. Sector clustering (PCA on avg topic vector per ticker)
# ---------------------------------------------------------------------------
def plot_sector_clustering(df: pd.DataFrame):
    log.info("Plotting sector clustering (PCA) ...")

    def parse_tv(tv):
        if tv is None:
            return None
        if isinstance(tv, list):
            return np.array(tv, dtype=float)
        if isinstance(tv, str):
            cleaned = tv.strip("{}").split(",")
            try:
                return np.array([float(x) for x in cleaned])
            except ValueError:
                return None
        return np.array(tv)

    df2 = df.copy()
    df2["tv"] = df2["topic_vector"].apply(parse_tv)
    df2 = df2.dropna(subset=["tv"])
    if df2.empty:
        log.warning("No topic vectors — skipping clustering plot.")
        return None

    max_len = max(len(v) for v in df2["tv"])
    df2["tv"] = df2["tv"].apply(
        lambda v: np.concatenate([v, np.zeros(max_len - len(v))]) if len(v) < max_len else v[:max_len]
    )

    ticker_vecs = (
        df2.groupby(["ticker", "sector"])["tv"]
        .apply(lambda s: np.mean(np.vstack(s.values), axis=0))
        .reset_index()
    )
    if len(ticker_vecs) < 3:
        log.warning("Too few tickers for PCA — skipping clustering plot.")
        return None

    X      = np.vstack(ticker_vecs["tv"].values)
    X      = StandardScaler().fit_transform(X)
    n_comp = min(2, X.shape[0] - 1, X.shape[1])
    pca    = PCA(n_components=n_comp, random_state=42)
    coords = pca.fit_transform(X)
    var_exp = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(9, 7))
    for idx, row in ticker_vecs.iterrows():
        ticker = row["ticker"]
        sector = row["sector"]
        color  = SECTOR_COLORS.get(sector, "#94a3b8")
        x_val  = coords[idx, 0]
        y_val  = coords[idx, 1] if n_comp > 1 else 0
        ax.scatter(x_val, y_val, color=color, s=220, zorder=3)
        ax.annotate(ticker, (x_val, y_val),
                    fontsize=9, fontweight="bold", ha="center", va="bottom",
                    xytext=(0, 6), textcoords="offset points")

    seen = {}
    for _, row in ticker_vecs.iterrows():
        s = row["sector"]
        if s not in seen:
            seen[s] = mpatches.Patch(color=SECTOR_COLORS.get(s, "#94a3b8"), label=s)
    ax.legend(handles=list(seen.values()), title="Sector", loc="best", fontsize=8)

    ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% var)", fontsize=10)
    ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% var)" if n_comp > 1 else "", fontsize=10)
    ax.set_title("Ticker Clustering by Avg BERTopic Vector (PCA)\n"
                 "Closer = similar discourse themes across all quarters", fontsize=12)
    plt.tight_layout()
    path = OUT / "sector_clustering.png"
    fig.savefig(path)
    plt.close(fig)
    log.info("  → %s", path)
    return path


# ---------------------------------------------------------------------------
# 7. Sentiment volatility
# ---------------------------------------------------------------------------
def plot_sentiment_volatility(df: pd.DataFrame):
    log.info("Plotting sentiment volatility ...")
    agg = (
        df.groupby(["ticker", "sector"])
        .agg(
            cross_quarter_std=("avg_sentiment", "std"),
            avg_intra_std=("sentiment_std", "mean"),
            quarters=("period", "count"),
        )
        .reset_index()
        .sort_values("cross_quarter_std", ascending=False)
    )
    colors = [SECTOR_COLORS.get(s, "#94a3b8") for s in agg["sector"]]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].barh(agg["ticker"], agg["cross_quarter_std"], color=colors, height=0.6)
    axes[0].set_title("Cross-Quarter Sentiment Std Dev\n(high = narrative changes a lot Q-to-Q)", fontsize=10)
    axes[0].set_xlabel("Std Dev of avg_sentiment across quarters")

    agg2    = agg.sort_values("avg_intra_std", ascending=False)
    colors2 = [SECTOR_COLORS.get(s, "#94a3b8") for s in agg2["sector"]]
    axes[1].barh(agg2["ticker"], agg2["avg_intra_std"], color=colors2, height=0.6)
    axes[1].set_title("Avg Intra-Call Sentiment Std Dev\n(high = mixed signals within a single call)", fontsize=10)
    axes[1].set_xlabel("Mean of per-call sentiment std dev")

    seen = {}
    for s, c in zip(agg["sector"], colors):
        if s not in seen:
            seen[s] = mpatches.Patch(color=c, label=s)
    fig.legend(handles=list(seen.values()), title="Sector", loc="lower center",
               ncol=len(seen), bbox_to_anchor=(0.5, -0.05), fontsize=8)

    fig.suptitle("Sentiment Volatility Analysis", fontsize=13)
    plt.tight_layout()
    path = OUT / "sentiment_volatility.png"
    fig.savefig(path)
    plt.close(fig)
    log.info("  → %s", path)
    return path


# ---------------------------------------------------------------------------
# 8. Bank deep-dive
# ---------------------------------------------------------------------------
def plot_bank_comparison(df: pd.DataFrame):
    log.info("Plotting bank comparison ...")
    banks   = ["RY", "TD", "BNS"]
    bank_df = df[df["ticker"].isin(banks)].copy()
    if bank_df.empty:
        log.warning("No bank data found — skipping bank comparison.")
        return None

    bank_df = bank_df.sort_values("period", key=lambda s: s.map(period_sort_key))
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=False)

    ax = axes[0]
    for ticker, grp in bank_df.groupby("ticker"):
        grp   = grp.sort_values("period", key=lambda s: s.map(period_sort_key))
        color = {"RY": "#1d4ed8", "TD": "#15803d", "BNS": "#b91c1c"}.get(ticker, "gray")
        ax.plot(grp["period"], grp["avg_sentiment"], marker="o", label=ticker, color=color, lw=2)
        ax.fill_between(grp["period"],
                        grp["avg_sentiment"] - grp["sentiment_std"],
                        grp["avg_sentiment"] + grp["sentiment_std"],
                        alpha=0.12, color=color)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_title("Canadian Big-3 Banks: Sentiment Comparison", fontsize=12)
    ax.set_ylabel("Avg Sentiment Score")
    ax.legend(fontsize=9)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8)

    ax2     = axes[1]
    pivoted = bank_df.pivot_table(index="period", columns="ticker", values="sentiment_std")
    pivoted = pivoted.sort_index(key=lambda s: s.map(period_sort_key))
    bank_colors = {"RY": "#1d4ed8", "TD": "#15803d", "BNS": "#b91c1c"}
    x     = np.arange(len(pivoted))
    width = 0.28
    for k, ticker in enumerate(["RY", "TD", "BNS"]):
        if ticker in pivoted.columns:
            ax2.bar(x + k * width, pivoted[ticker], width, label=ticker,
                    color=bank_colors[ticker], alpha=0.8)
    ax2.set_xticks(x + width)
    ax2.set_xticklabels(pivoted.index.tolist(), rotation=35, ha="right", fontsize=8)
    ax2.set_title("Intra-Call Sentiment Volatility (Chunk Std Dev)", fontsize=11)
    ax2.set_ylabel("Sentiment Std Dev")
    ax2.legend(fontsize=9)

    plt.tight_layout()
    path = OUT / "bank_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    log.info("  → %s", path)
    return path


# ---------------------------------------------------------------------------
# 9. Topic keyword frequency (BERTopic)
# ---------------------------------------------------------------------------
def plot_topic_keywords(df: pd.DataFrame):
    log.info("Plotting topic keyword summary ...")

    # Filter out outlier topic label and empty labels
    valid = df[
        df["dominant_topic_label"].notna() &
        (df["dominant_topic_label"] != "outlier") &
        (df["dominant_topic_label"] != "")
    ]

    if valid.empty:
        log.warning("No valid topic labels — skipping topic keywords plot.")
        return None

    label_counts = (
        valid.groupby("dominant_topic_label")["ticker"]
        .count()
        .reset_index()
        .rename(columns={"ticker": "count"})
        .sort_values("count", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(10, max(3, 0.45 * len(label_counts) + 2)))
    ax.barh(label_counts["dominant_topic_label"], label_counts["count"],
            color="#6366f1", height=0.6)
    ax.set_xlabel("Number of transcripts where this topic dominates")
    ax.set_title("Dominant BERTopic Distribution across All Transcripts", fontsize=12)
    plt.tight_layout()
    path = OUT / "topic_keywords.png"
    fig.savefig(path)
    plt.close(fig)
    log.info("  → %s", path)
    return path


# ---------------------------------------------------------------------------
# 10. Transcript length over time
# ---------------------------------------------------------------------------
def plot_transcript_length(df: pd.DataFrame):
    log.info("Plotting transcript length trend ...")
    df2 = df.copy()
    df2 = df2.sort_values("period", key=lambda s: s.map(period_sort_key))
    agg = (
        df2.groupby(["period", "sector"])["transcript_len"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    for sector, grp in agg.groupby("sector"):
        grp   = grp.sort_values("period", key=lambda s: s.map(period_sort_key))
        color = SECTOR_COLORS.get(sector, "#94a3b8")
        ax.plot(grp["period"], grp["transcript_len"] / 1000,
                marker="o", label=sector, color=color, lw=1.8)

    ax.set_title("Avg Transcript Length over Time by Sector\n(proxy for management disclosure depth)", fontsize=12)
    ax.set_ylabel("Avg Transcript Length (k chars)")
    ax.set_xlabel("Quarter")
    ax.legend(title="Sector", fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.xticks(rotation=40, ha="right", fontsize=8)
    plt.tight_layout()
    path = OUT / "transcript_length_trend.png"
    fig.savefig(path)
    plt.close(fig)
    log.info("  → %s", path)
    return path


# ---------------------------------------------------------------------------
# 11. Narrative arc (intra-call sentiment drift)
# ---------------------------------------------------------------------------
def plot_narrative_arc(chunk_df: pd.DataFrame):
    log.info("Plotting narrative arc (intra-call) ...")
    sample_tickers = ["RY", "SHOP", "SU", "TD"]
    sub = chunk_df[chunk_df["ticker"].isin(sample_tickers)].copy()
    if sub.empty:
        log.warning("No chunk data for narrative arc — skipping.")
        return None

    sub["period_key"] = sub["year"] * 10 + sub["quarter"].str[1].astype(int)
    latest = sub.groupby("ticker")["period_key"].max().reset_index()
    sub    = sub.merge(latest, on=["ticker", "period_key"])

    present = [t for t in sample_tickers if t in sub["ticker"].values]
    if not present:
        return None

    fig, axes = plt.subplots(1, len(present), figsize=(5 * len(present), 4), sharey=True)
    if len(present) == 1:
        axes = [axes]

    for ax, ticker in zip(axes, present):
        t = sub[sub["ticker"] == ticker].sort_values("chunk_index")
        if t.empty:
            ax.set_visible(False)
            continue
        rolled = t["sentiment_score"].rolling(5, min_periods=1, center=True).mean()
        color  = SECTOR_COLORS.get(t["sector"].iloc[0], "#94a3b8")
        ax.plot(t["chunk_index"], rolled, color=color, lw=2)
        ax.scatter(t["chunk_index"], t["sentiment_score"], color=color, alpha=0.3, s=15)
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_title(f"{ticker}\n({t['year'].iloc[0]} {t['quarter'].iloc[0]})", fontsize=10)
        ax.set_xlabel("Chunk index →")
        ax.set_ylim(-1.1, 1.1)
        if ax == axes[0]:
            ax.set_ylabel("FinBERT sentiment")

    fig.suptitle("Intra-Call Narrative Arc: Sentiment Evolution During Earnings Call\n"
                 "(most recent quarter, 5-chunk rolling mean)", fontsize=11, y=1.01)
    plt.tight_layout()
    path = OUT / "narrative_arc.png"
    fig.savefig(path)
    plt.close(fig)
    log.info("  → %s", path)
    return path


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------
def build_html_report(image_paths: list):
    titles = {
        "sentiment_timeline":      "Quarterly Sentiment Trend",
        "sentiment_heatmap":       "Sentiment Heatmap",
        "sector_sentiment":        "Sector Sentiment",
        "topic_drift":             "BERTopic Drift over Time",
        "topic_heatmap":           "Dominant Topic Heatmap",
        "sector_clustering":       "Sector Clustering (PCA)",
        "sentiment_volatility":    "Sentiment Volatility",
        "bank_comparison":         "Big-3 Bank Deep-Dive",
        "topic_keywords":          "BERTopic Keyword Distribution",
        "transcript_length_trend": "Transcript Verbosity Trend",
        "narrative_arc":           "Intra-Call Narrative Arc",
    }
    sections = []
    for p in image_paths:
        if p is None:
            continue
        key   = p.stem
        title = titles.get(key, key.replace("_", " ").title())
        sections.append(f"""
        <section>
            <h2>{title}</h2>
            <img src="{p.name}" style="max-width:100%;border:1px solid #e2e8f0;border-radius:6px;">
        </section>""")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Canadian Market Earnings Analysis</title>
<style>
  body    {{ font-family: system-ui, sans-serif; max-width: 1200px; margin: 0 auto;
             padding: 24px; background: #f8fafc; }}
  h1      {{ color: #1e293b; border-bottom: 2px solid #3b82f6; padding-bottom: 8px; }}
  h2      {{ color: #334155; margin-top: 40px; }}
  section {{ background: white; padding: 16px; border-radius: 8px; margin-bottom: 24px;
             box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
</style>
</head>
<body>
<h1>🍁 Canadian Market Earnings Transcript — Insights Report</h1>
<p>Charts derived from FinBERT sentiment scores and BERTopic topic models.</p>
{"".join(sections)}
</body>
</html>"""
    report_path = OUT / "report.html"
    report_path.write_text(html)
    log.info("HTML report → %s", report_path)
    return report_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    log.info("Connecting to database ...")
    conn = get_conn()

    log.info("Loading transcript_summary ...")
    df = load_summary(conn)
    if df.empty:
        log.error("transcript_summary is empty or has no valid rows — run ingestion.py first.")
        sys.exit(1)
    log.info("  %d transcript records loaded.", len(df))

    log.info("Loading chunk-level sentiments ...")
    chunk_df = load_chunk_sentiments(conn)
    conn.close()

    paths = []
    paths.append(plot_sentiment_timeline(df))
    paths.append(plot_sentiment_heatmap(df))
    paths.append(plot_sector_sentiment(df))
    paths.append(plot_topic_drift(df))
    paths.append(plot_topic_heatmap(df))
    paths.append(plot_sector_clustering(df))
    paths.append(plot_sentiment_volatility(df))
    paths.append(plot_bank_comparison(df))
    paths.append(plot_topic_keywords(df))
    paths.append(plot_transcript_length(df))

    if not chunk_df.empty:
        paths.append(plot_narrative_arc(chunk_df))

    build_html_report([p for p in paths if p])
    log.info("All done. Open analysis_output/report.html in your browser.")


if __name__ == "__main__":
    main()