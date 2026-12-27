"""Seaborn style and reusable figures, sized for one IEEE column (3.5 in)."""

import numpy as np
import pandas as pd
import seaborn as sns

from . import config as cfg

COLUMN_WIDTH = 3.5

# Colour-blind-safe pair. A colour always means the same class.
CLASS_COLORS = {"indoor": "#257de0", "outdoor": "#f47230"}
SPLIT_COLORS = {"train": "#666666", "test": "#00b894"}
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"
POINTS = {"markersize": 4, "linewidth": 1.5}


def set_style():
    sns.set_theme(context="paper", style="whitegrid", rc={
        "figure.dpi": 130, "savefig.dpi": 300,
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": GRID, "grid.color": GRID, "grid.linewidth": 0.6,
    })


def save_fig(grid, name):
    cfg.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    grid.savefig(cfg.FIGURES_DIR / f"{name}.png")


def _grid(data, height, nrows=1, ncols=1, **kwargs):
    """Seaborn grid with a total width of one column and the given total height."""
    panel = height / nrows
    return sns.FacetGrid(data, height=panel, aspect=COLUMN_WIDTH / ncols / panel,
                         legend_out=False, **kwargs)


def _single(height):
    """Grid with one panel, for plots that are not split by feature."""
    return _grid(pd.DataFrame({"x": [0]}), height)


def _long(df, features, keep):
    """One row per measurement, as seaborn expects for panels per feature."""
    return df[[*keep, *features]].melt(
        id_vars=keep, value_vars=features, var_name="feature").dropna(subset=["value"])


def _finish(grid, legend=False):
    top = 1
    if legend:
        grid.add_legend(title="")
        sns.move_legend(grid, "upper center", ncol=2, title="", frameon=False)
        top = 1 - 0.25 / grid.figure.get_figheight()
    grid.tight_layout(rect=(0, 0, 1, top))
    return grid


def missing_bars(summary):
    """Horizontal bars with the percentage of missing values per feature."""
    s = summary[summary["missing"] > 0].rename(index=cfg.LABELS)
    grid = _single(2.4)
    sns.barplot(x=s["percent"], y=s.index, color=BLUE, saturation=1, width=0.6, ax=grid.ax)
    grid.ax.bar_label(grid.ax.containers[0], fmt="%.1f", padding=2, fontsize=7)
    grid.set_axis_labels("Missing in train (%)", "")
    return _finish(grid)


def distributions(df, features, hue, colors, ncols=2, discrete_max=30):
    """One panel per feature: density curves, or share per value for discrete features."""
    df = df.reset_index(drop=True)  # train and test share IDs
    nrows = int(np.ceil(len(features) / ncols))
    grid = _grid(_long(df, features, [hue]), 1.25 * nrows + 0.3, nrows, ncols,
                 col="feature", col_wrap=ncols, col_order=features,
                 hue=hue, hue_order=list(colors), palette=colors,
                 sharex=False, sharey=False)
    for col, ax in grid.axes_dict.items():
        style = {"data": df, "x": col, "hue": hue, "hue_order": list(colors),
                 "palette": colors, "common_norm": False, "legend": False, "ax": ax}
        if df[col].nunique() <= discrete_max:
            sns.histplot(**style, stat="proportion", discrete=True, element="step", fill=False)
            ax.set_ylabel("Share")
        else:
            sns.kdeplot(**style, cut=0, linewidth=1.5)
            ax.set_ylabel("Density")
        ax.set(title="", xlabel=cfg.LABELS.get(col, col))
    # Invisible points, only so that the legend shows one line per colour.
    grid.map_dataframe(lambda data, color, label, **_: sns.lineplot(
        x=[np.nan], y=[np.nan], color=color, label=label, legend=False))
    grid.set(ylim=(0, None))
    return _finish(grid, legend=True)


def _wilson(values):
    """95% Wilson interval for a series of 0/1 values, in percent."""
    z, n, p = 1.96, len(values), np.mean(values) / 100
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return 100 * (centre - half), 100 * (centre + half)


def indoor_rate_table(df, col, order=None):
    """Indoor share, row count and 95% Wilson interval for each level of a feature."""
    groups = (100 * (df[cfg.TARGET] == "indoor")).groupby(df[col])
    out = groups.agg(n="size", indoor_rate=lambda s: s.mean() / 100,
                     low=lambda s: _wilson(s)[0] / 100, high=lambda s: _wilson(s)[1] / 100)
    return out if order is None else out.reindex([v for v in order if v in out.index])


def indoor_rates(df, features, orders=None):
    """Indoor share with 95% intervals; the vertical line is the overall share."""
    orders = orders or {}
    indoor = 100 * (df[cfg.TARGET] == "indoor")
    tables = {c: indoor_rate_table(df, c, orders.get(c)) for c in features}
    grid = _grid(pd.DataFrame({"feature": features}), 3.8, len(features),
                 row="feature", sharey=False,
                 gridspec_kws={"height_ratios": [len(t) + 0.6 for t in tables.values()]})
    for col, ax in grid.axes_dict.items():
        names = {v: f"{v:.0f} (n={n:,})" if isinstance(v, float) else f"{v} (n={n:,})"
                 for v, n in tables[col]["n"].items()}
        sns.pointplot(x=indoor, y=df[col].map(names), order=list(names.values()),
                      errorbar=_wilson, color=BLUE, linestyle="none", ax=ax, **POINTS)
        ax.set_ylabel("")
    grid.refline(x=indoor.mean(), color=MUTED, linestyle="-", linewidth=0.8)
    for col, ax in grid.axes_dict.items():
        ax.set_title("")  # seaborn adds "feature = ..." by default
        ax.set_title(cfg.LABELS[col], loc="left")
    grid.set(xlim=(0, 102))
    grid.set_xlabels("Indoor (%)")
    return _finish(grid)


def correlation_heatmap(corr):
    """Lower-triangle correlation heatmap."""
    names = [cfg.LABELS.get(c, c) for c in corr.columns]
    grid = _single(3.1)
    grid.ax.grid(False)
    sns.heatmap(corr.to_numpy(), mask=np.triu(np.ones(corr.shape, bool)),
                cmap=sns.blend_palette([BLUE, "#efefef", "#ec4647"], as_cmap=True),
                vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 6},
                linewidths=1, xticklabels=names, yticklabels=names,
                cbar_kws={"label": "Spearman correlation", "shrink": 0.7}, ax=grid.ax)
    return _finish(grid)


def indoor_rate_map(df, x, y, bins=16, min_count=15):
    """Indoor share in each cell of a 2-D grid; sparse cells are left blank."""
    d = df[[x, y, cfg.TARGET]].dropna()
    cells = {}
    for c in (x, y):
        edges = np.linspace(*d[c].quantile([0.005, 0.995]), bins + 1)
        centres = ((edges[:-1] + edges[1:]) / 2).round().astype(int)
        cells[c] = pd.cut(d[c], edges, labels=centres, include_lowest=True)
    groups = (100 * (d[cfg.TARGET] == "indoor")).groupby([cells[y], cells[x]], observed=False)
    rate = groups.mean().where(groups.size() >= min_count).unstack()
    grid = _single(2.6)
    grid.ax.grid(False)
    sns.heatmap(rate, cmap=sns.blend_palette(
                    [CLASS_COLORS["outdoor"], "#efefef", CLASS_COLORS["indoor"]], as_cmap=True),
                vmin=0, vmax=100, xticklabels=3, yticklabels=3,
                cbar_kws={"label": "Indoor (%)"}, ax=grid.ax)
    grid.ax.invert_yaxis()
    grid.ax.tick_params(axis="both", rotation=0)
    grid.set_axis_labels(cfg.LABELS.get(x, x), cfg.LABELS.get(y, y))
    return _finish(grid)


def by_operator(df, features):
    """Median and interquartile range per operator and class."""
    grid = _grid(_long(df, features, ["MNC", cfg.TARGET]), 2.9, 2, 2,
                 col="feature", col_wrap=2, col_order=features, sharex=False)
    grid.map_dataframe(
        sns.pointplot, x="value", y="MNC", order=sorted(df["MNC"].unique()),
        hue=cfg.TARGET, hue_order=cfg.CLASSES, palette=CLASS_COLORS, dodge=0.3,
        estimator="median", errorbar=("pi", 50), linestyle="none", **POINTS)
    for col, ax in grid.axes_dict.items():
        ax.set(title="", xlabel=cfg.LABELS[col], ylabel="")
    return _finish(grid, legend=True)


def indoor_rate_by_decile(df, features):
    """Indoor share within ten equally sized groups of each feature."""
    d = _long(df, features, [cfg.TARGET])
    d["indoor"] = 100 * (d[cfg.TARGET] == "indoor")
    by_feature = d.groupby("feature")["value"]
    d["decile"] = by_feature.transform(lambda s: pd.qcut(s, 10, labels=False))
    d["median"] = d.groupby(["feature", "decile"])["value"].transform("median")
    grid = _grid(d, 2.7, 2, 2, col="feature", col_wrap=2, col_order=features, sharex=False)
    grid.map_dataframe(sns.lineplot, x="median", y="indoor", errorbar=None,
                       color=BLUE, marker="o", markersize=4, markeredgewidth=0)
    grid.refline(y=d["indoor"].mean(), color=MUTED, linestyle="-", linewidth=0.8)
    for col, ax in grid.axes_dict.items():
        ax.set(title="", xlabel=cfg.LABELS[col], ylim=(0, 104))
    grid.set_ylabels("Indoor (%)")
    return _finish(grid)


def model_scores(results, metric="f1_macro", label="Macro F1"):
    """Mean and standard deviation across folds for each model, best on top."""
    stats = results.groupby("model")[metric].agg(["mean", "std"])
    stats = stats.sort_values("mean", ascending=False)
    grid = _single(0.2 * len(stats) + 0.5)
    sns.pointplot(data=results, x=metric, y="model", order=stats.index, errorbar="sd",
                  color=BLUE, linestyle="none", ax=grid.ax, **POINTS)
    for i, (mean, std) in enumerate(stats.itertuples(index=False)):
        grid.ax.annotate(f"{mean:.3f}", (mean + std, i), xytext=(4, 0),
                         textcoords="offset points", va="center", fontsize=6.5)
    grid.set(xlim=(None, stats.sum(axis=1).max() + 0.03))
    grid.set_axis_labels(f"{label} (mean ± SD over folds)", "")
    return _finish(grid)


def threshold_curve(curve):
    """F1 against the decision threshold; expects columns threshold, score, F1."""
    grid = _single(2.2)
    colors = {"macro": MUTED, **CLASS_COLORS}
    # Before the curves: refline removes an existing legend.
    grid.refline(x=0.5, color=MUTED, linestyle="-", linewidth=0.8)
    sns.lineplot(data=curve, x="threshold", y="F1", hue="score", hue_order=list(colors),
                 palette=colors, linewidth=1.5, ax=grid.ax)
    grid.set_axis_labels("Probability needed to predict indoor", "F1")
    sns.move_legend(grid.ax, "lower center", bbox_to_anchor=(0.5, 1), title="",
                    ncol=3, frameon=False)
    return _finish(grid)
