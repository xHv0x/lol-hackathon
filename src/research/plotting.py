"""Shared plotting helpers for Track A exploration notebooks.

Every chart labels its level of observation (game / team-game / pick),
count and denominator, universe, and whether vault games are included
(PROTOCOL.md §1a and §3). Functions return ``(fig, ax)`` and never call
``plt.show()`` so they work cleanly in both notebooks and headless tests.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LEAGUE_COLORS: dict[str, str] = {
    "LCK": "#1f77b4",
    "LEC": "#ff7f0e",
    "LCS": "#2ca02c",
    "LTA": "#9467bd",
}

ROLE_COLORS: dict[str, str] = {
    "TOP": "#1f77b4",
    "JUNGLE": "#2ca02c",
    "MID": "#d62728",
    "BOT": "#ff7f0e",
    "SUPPORT": "#9467bd",
}


def format_scope_subtitle(
    *,
    level: str,
    count: int,
    denominator: int,
    include_vault: bool,
    universe: str | None = None,
    extra: str | None = None,
) -> str:
    """Build a consistent subtitle line stating level, count/denominator, and vault status."""
    parts = [f"Level: {level}", f"n = {int(count):,} / {int(denominator):,}"]
    if universe:
        parts.append(f"Universe: {universe.capitalize()}")
    parts.append("Vault: INCLUDED" if include_vault else "Vault: EXCLUDED")
    if extra:
        parts.append(extra)
    return "  |  ".join(parts)


def _apply_titles(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title(f"{title}\n{subtitle}", loc="left", fontsize=11, pad=10)


def _empty_figure(title: str, subtitle: str, message: str = "No data in current filter scope") -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11, color="#555555")
    ax.set_axis_off()
    _apply_titles(ax, title, subtitle)
    fig.tight_layout()
    return fig, ax


def plot_eligibility_waterfall(
    waterfall_df: pd.DataFrame,
    *,
    title: str = "Game eligibility funnel",
    subtitle: str | None = None,
    figsize: tuple[float, float] = (9.5, 4.6),
) -> tuple[plt.Figure, plt.Axes]:
    """Horizontal bar chart of the game-level eligibility waterfall."""
    if waterfall_df.empty:
        return _empty_figure(title, subtitle or "Level: game | n = 0 / 0 | Vault: INCLUDED")

    total = int(waterfall_df["games_remaining"].iloc[0])
    sub = subtitle or format_scope_subtitle(
        level="game",
        count=total,
        denominator=total,
        include_vault=True,
        extra="Full Stage 0 pipeline counts",
    )

    df = waterfall_df.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(df))
    bars = ax.barh(y, df["games_remaining"], color="#2b6cb0", alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(df["step"], fontsize=9)
    ax.set_xlabel("Games")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_xlim(0, max(total, 1) * 1.24)

    for bar, (_, row) in zip(bars, df.iterrows()):
        rem = int(row["games_remaining"])
        lost = int(row["games_lost"])
        label = f"{rem:,}" if lost == 0 else f"{rem:,}  (-{lost:,})"
        ax.text(
            bar.get_width() + max(total, 1) * 0.012,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=8.5,
        )

    _apply_titles(ax, title, sub)
    fig.tight_layout()
    return fig, ax


def plot_stacked_games_by_month(
    monthly_df: pd.DataFrame,
    *,
    vault_window_starts: Mapping[str, str] | None = None,
    include_vault: bool = False,
    universe: str = "state",
    title: str = "Games per month by league group",
    figsize: tuple[float, float] = (11.5, 4.8),
) -> tuple[plt.Figure, plt.Axes]:
    """Stacked bar chart of monthly games by league group with vault window start markers."""
    league_cols = [c for c in monthly_df.columns if c != "total"]
    total_games = int(monthly_df["total"].sum()) if "total" in monthly_df.columns and not monthly_df.empty else 0
    sub = format_scope_subtitle(
        level="game",
        count=total_games,
        denominator=total_games,
        include_vault=include_vault,
        universe=universe,
    )
    if monthly_df.empty or not league_cols or total_games == 0:
        return _empty_figure(title, sub)

    months = list(monthly_df.index.astype(str))
    x = np.arange(len(months))
    fig, ax = plt.subplots(figsize=figsize)
    bottom = np.zeros(len(months), dtype=float)

    for lg in league_cols:
        vals = monthly_df[lg].to_numpy(dtype=float)
        ax.bar(x, vals, bottom=bottom, label=lg, color=LEAGUE_COLORS.get(lg, "#7f7f7f"), width=0.75)
        bottom += vals

    max_height = float(bottom.max()) if len(bottom) else 1.0
    for xi, tot in zip(x, bottom):
        if tot > 0:
            ax.text(xi, tot + max_height * 0.015, f"{int(tot)}", ha="center", va="bottom", fontsize=8)

    if vault_window_starts:
        month_to_idx = {m: i for i, m in enumerate(months)}
        y_offsets = np.linspace(0.96, 0.72, max(len(vault_window_starts), 1))
        for (lg, start_date), y_frac in zip(sorted(vault_window_starts.items()), y_offsets):
            ym = str(start_date)[:7]
            if ym in month_to_idx:
                idx = month_to_idx[ym]
                color = LEAGUE_COLORS.get(lg, "#333333")
                ax.axvline(idx - 0.42, color=color, linestyle="--", linewidth=1.3, alpha=0.85)
                ax.text(
                    idx - 0.36,
                    max_height * 1.12 * y_frac,
                    f"{lg} vault\n({start_date})",
                    fontsize=7.5,
                    color=color,
                    va="top",
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": color, "alpha": 0.85},
                )

    ax.set_xticks(x)
    ax.set_xticklabels(months, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("Games")
    ax.set_ylim(0, max_height * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="League group", frameon=True, loc="upper left")
    _apply_titles(ax, title, sub)
    fig.tight_layout()
    return fig, ax


def plot_horizontal_bar_counts(
    df: pd.DataFrame,
    *,
    label_col: str,
    value_col: str,
    title: str,
    subtitle: str,
    xlabel: str = "Count",
    top_n: int | None = None,
    color: str = "#2b6cb0",
    value_fmt: str = "{:,}",
    annotation_col: str | None = None,
    threshold: float | None = None,
    threshold_label: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Reusable annotated horizontal bar chart for counts or rates."""
    if df.empty:
        return _empty_figure(title, subtitle)

    plot_df = df.head(top_n).copy() if top_n is not None else df.copy()
    plot_df = plot_df.iloc[::-1].reset_index(drop=True)
    height = max(3.6, 0.33 * len(plot_df) + 1.4)
    fig, ax = plt.subplots(figsize=figsize or (9.5, height))

    y = np.arange(len(plot_df))
    vals = plot_df[value_col].to_numpy(dtype=float)
    bars = ax.barh(y, vals, color=color, alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df[label_col].astype(str), fontsize=8.5)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    max_v = float(vals.max()) if len(vals) else 1.0
    ax.set_xlim(0, max(max_v, 1.0) * 1.24)

    for bar, (_, row) in zip(bars, plot_df.iterrows()):
        val = row[value_col]
        txt = value_fmt.format(int(val) if float(val).is_integer() and "," in value_fmt else val)
        if annotation_col and annotation_col in row and pd.notna(row[annotation_col]):
            txt = f"{txt}  ({row[annotation_col]})"
        ax.text(
            bar.get_width() + max(max_v, 1.0) * 0.012,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=8,
        )

    if threshold is not None:
        ax.axvline(threshold, color="#c53030", linestyle="--", linewidth=1.3, label=threshold_label or f"Threshold = {threshold}")
        ax.legend(loc="lower right", fontsize=8.5)

    _apply_titles(ax, title, subtitle)
    fig.tight_layout()
    return fig, ax


def plot_champion_roles_stacked(
    flex_df: pd.DataFrame,
    *,
    role_cols: Sequence[str] = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT"),
    title: str = "Top multi-role (flex) champions: picks by inferred role",
    subtitle: str,
    top_n: int = 20,
    figsize: tuple[float, float] = (10.0, 6.4),
) -> tuple[plt.Figure, plt.Axes]:
    """Stacked horizontal bar chart of picks per champion broken down by realized role."""
    if flex_df.empty:
        return _empty_figure(title, subtitle)

    plot_df = flex_df.head(top_n).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(plot_df))
    left = np.zeros(len(plot_df), dtype=float)

    for role in role_cols:
        if role not in plot_df.columns:
            continue
        vals = plot_df[role].to_numpy(dtype=float)
        ax.barh(y, vals, left=left, label=role, color=ROLE_COLORS.get(role, "#7f7f7f"))
        left += vals

    max_w = float(left.max()) if len(left) else 1.0
    for yi, (_, row) in enumerate(plot_df.iterrows()):
        tot = int(row["total_picks"])
        off_pct = row.get("off_role_pct", 0.0)
        ax.text(
            tot + max_w * 0.012,
            yi,
            f"{tot:,} ({off_pct:.1f}% off-role)",
            va="center",
            fontsize=8,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["champion_name"].astype(str), fontsize=8.5)
    ax.set_xlabel("Picks (pick level)")
    ax.set_xlim(0, max_w * 1.28)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(title="Inferred role", loc="lower right", frameon=True)
    _apply_titles(ax, title, subtitle)
    fig.tight_layout()
    return fig, ax


def plot_distribution_with_threshold(
    values: Sequence[float] | np.ndarray,
    *,
    title: str,
    subtitle: str,
    xlabel: str,
    ylabel: str = "Count",
    threshold: float | None = None,
    threshold_label: str | None = None,
    bins: int = 25,
    figsize: tuple[float, float] = (9.0, 4.2),
) -> tuple[plt.Figure, plt.Axes]:
    """Histogram with median and optional support threshold reference lines."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return _empty_figure(title, subtitle)

    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(arr, bins=min(bins, max(5, int(np.unique(arr).size))), color="#3182ce", edgecolor="white", alpha=0.88)
    med = float(np.median(arr))
    ax.axvline(med, color="#1a202c", linestyle="-", linewidth=1.6, label=f"Median = {med:.1f}")
    if threshold is not None:
        ax.axvline(
            threshold,
            color="#c53030",
            linestyle="--",
            linewidth=1.5,
            label=threshold_label or f"Threshold = {threshold:g}",
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    _apply_titles(ax, title, subtitle)
    fig.tight_layout()
    return fig, ax


def plot_minute_coverage_and_duration(
    coverage_df: pd.DataFrame,
    durations_min: Sequence[float] | np.ndarray,
    *,
    horizon_min: int = 15,
    include_vault: bool = False,
    universe: str = "state",
    figsize: tuple[float, float] = (12.0, 4.4),
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Two-panel plot: minute-by-minute gold coverage/survival + game duration histogram."""
    arr = np.asarray(durations_min, dtype=float)
    arr = arr[~np.isnan(arr)]
    n_games = int(arr.size)
    sub = format_scope_subtitle(
        level="game",
        count=n_games,
        denominator=n_games,
        include_vault=include_vault,
        universe=universe,
        extra=f"Horizon = {horizon_min} min",
    )
    if coverage_df.empty or n_games == 0:
        fig, ax = _empty_figure("Minute-level gold coverage & game duration", sub)
        return fig, (ax, ax)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    ax1.plot(
        coverage_df["minute"],
        coverage_df["games_still_running"],
        label="Games still running",
        color="#2b6cb0",
        linewidth=2.0,
    )
    ax1.plot(
        coverage_df["minute"],
        coverage_df["games_with_both_team_gold"],
        label="Games with both-team gold",
        color="#dd6b20",
        linestyle="--",
        linewidth=1.8,
    )
    ax1.axvline(horizon_min, color="#c53030", linestyle=":", linewidth=1.5, label=f"Horizon ({horizon_min} min)")
    ax1.set_xlabel("In-game minute")
    ax1.set_ylabel("Games")
    ax1.set_title("Active games & gold reading coverage by minute", fontsize=10.5)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    ax2.hist(arr, bins=25, color="#38a169", edgecolor="white", alpha=0.88)
    med = float(np.median(arr))
    ax2.axvline(med, color="#1a202c", linestyle="-", linewidth=1.5, label=f"Median = {med:.1f} min")
    ax2.axvline(horizon_min, color="#c53030", linestyle=":", linewidth=1.5, label=f"Horizon ({horizon_min} min)")
    ax2.set_xlabel("Game duration (minutes)")
    ax2.set_ylabel("Games")
    ax2.set_title("Game duration distribution", fontsize=10.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)

    fig.suptitle(f"Minute-level coverage & duration\n{sub}", fontsize=11, y=1.02)
    fig.tight_layout()
    return fig, (ax1, ax2)


def plot_flag_cooccurrence_heatmap(
    cooc_df: pd.DataFrame,
    *,
    denominator_games: int,
    include_vault: bool = False,
    universe: str = "state",
    title: str = "Data quality issue co-occurrence (game counts)",
    figsize: tuple[float, float] = (8.8, 6.8),
) -> tuple[plt.Figure, plt.Axes]:
    """Annotated heatmap of pairwise issue-flag co-occurrence counts."""
    sub = format_scope_subtitle(
        level="game",
        count=denominator_games,
        denominator=denominator_games,
        include_vault=include_vault,
        universe=universe,
    )
    if cooc_df.empty:
        return _empty_figure(title, sub, message="No active quality issues in current filter scope")

    vals = cooc_df.to_numpy(dtype=float)
    labels = list(cooc_df.index.astype(str))
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(vals, cmap="YlOrRd", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Games with both flags", fontsize=9)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)

    vmax = float(vals.max()) if vals.size else 1.0
    for i in range(len(labels)):
        for j in range(len(labels)):
            count = int(vals[i, j])
            txt_color = "white" if count > vmax * 0.55 else "#1a202c"
            ax.text(j, i, f"{count:,}", ha="center", va="center", color=txt_color, fontsize=8.5)

    _apply_titles(ax, title, sub)
    fig.tight_layout()
    return fig, ax


def plot_elo_tuning_surfaces(
    m3_grid: pd.DataFrame,
    m4_grid: pd.DataFrame,
    *,
    subtitle: str,
    title: str = "Elo tuning surface: mean log loss over K × r (tuning folds)",
    figsize: tuple[float, float] = (11.5, 4.6),
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Side-by-side annotated heatmaps of tuning log loss for M3 (Team) and M4 (Lineup)."""
    if m3_grid.empty or m4_grid.empty:
        fig, ax = _empty_figure(title, subtitle)
        return fig, (ax, ax)

    p3 = m3_grid.pivot(index="K", columns="r", values="log_loss").sort_index()
    p4 = m4_grid.pivot(index="K", columns="r", values="log_loss").sort_index()
    vmin = float(min(p3.min().min(), p4.min().min()))
    vmax = float(max(p3.max().max(), p4.max().max()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for ax, piv, panel_title in (
        (ax1, p3, "M3: Team Elo"),
        (ax2, p4, "M4: Lineup Elo"),
    ):
        vals = piv.to_numpy(dtype=float)
        im = ax.imshow(vals, cmap="viridis_r", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(piv.columns)))
        ax.set_xticklabels([f"{c:g}" for c in piv.columns], fontsize=9)
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels([f"{k:g}" for k in piv.index], fontsize=9)
        ax.set_xlabel("Split regression factor r")
        ax.set_title(panel_title, fontsize=10.5)

        min_idx = np.unravel_index(int(np.argmin(vals)), vals.shape)
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                is_best = (i, j) == min_idx
                txt = f"{v:.4f}*" if is_best else f"{v:.4f}"
                norm = (v - vmin) / max(vmax - vmin, 1e-12)
                color = "white" if norm > 0.55 else "#1a202c"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold" if is_best else "normal",
                    color=color,
                )
        ax.add_patch(
            plt.Rectangle(
                (min_idx[1] - 0.5, min_idx[0] - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor="#e53e3e",
                linewidth=2.0,
            )
        )

    ax1.set_ylabel("Update step K (rating pts / game-scaled series)")
    cbar = fig.colorbar(im, ax=[ax1, ax2], fraction=0.03, pad=0.03)
    cbar.set_label("Tuning log loss (lower is better)", fontsize=9)
    fig.suptitle(f"{title}\n{subtitle}", fontsize=11, y=1.03)
    fig.subplots_adjust(top=0.82, wspace=0.12, right=0.88)
    return fig, (ax1, ax2)


def plot_model_logloss_comparison(
    models_df: pd.DataFrame,
    *,
    title: str = "Confirmation log loss and paired gain vs. M0 (constant 50%)",
    subtitle: str,
    reference_ll: float = float(np.log(2.0)),
    figsize: tuple[float, float] = (11.5, 4.8),
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Two-panel chart: (left) log loss with 95% CIs; (right) paired diff vs. M0."""
    if models_df.empty:
        fig, ax = _empty_figure(title, subtitle)
        return fig, (ax, ax)

    df = models_df.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(df))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=True)

    ll = df["log_loss"].to_numpy(dtype=float)
    lo = df["ll_ci_low"].to_numpy(dtype=float)
    hi = df["ll_ci_high"].to_numpy(dtype=float)
    colors = [
        "#c53030" if bool(row.get("is_best", False)) else "#2b6cb0"
        for _, row in df.iterrows()
    ]
    ax1.axvline(reference_ll, color="#718096", linestyle="--", linewidth=1.2, label="M0 = 0.6931")
    for yi, v, l_val, h_val, col in zip(y, ll, lo, hi, colors):
        ax1.errorbar(
            v,
            yi,
            xerr=[[max(0.0, v - l_val)], [max(0.0, h_val - v)]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.8,
            capsize=4,
            markersize=6.5,
        )
        ax1.text(h_val + 0.003, yi, f"{v:.4f}", va="center", fontsize=8.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["label"].astype(str), fontsize=9)
    ax1.set_xlabel("Log loss (lower is better)")
    ax1.set_title("Confirmation log loss (95% series CI)", fontsize=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    pad_l = max(0.015, (float(np.nanmax(hi)) - float(np.nanmin(lo))) * 0.25)
    ax1.set_xlim(float(np.nanmin(lo)) - 0.01, float(np.nanmax(hi)) + pad_l)
    ax1.legend(loc="upper left", fontsize=8)

    diff = df["diff_vs_m0"].to_numpy(dtype=float)
    d_lo = df["diff_ci_low"].to_numpy(dtype=float)
    d_hi = df["diff_ci_high"].to_numpy(dtype=float)
    ax2.axvline(0.0, color="#1a202c", linestyle="--", linewidth=1.2)
    for yi, v, l_val, h_val, col in zip(y, diff, d_lo, d_hi, colors):
        ax2.errorbar(
            v,
            yi,
            xerr=[[max(0.0, v - l_val)], [max(0.0, h_val - v)]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.8,
            capsize=4,
            markersize=6.5,
        )
        ax2.text(
            h_val + 0.003,
            yi,
            f"{v:+.4f} [{l_val:+.3f}, {h_val:+.3f}]",
            va="center",
            fontsize=8,
        )
    ax2.set_xlabel("Paired log-loss diff vs. M0 (negative = better)")
    ax2.set_title("Paired gain over M0 (95% series CI)", fontsize=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    span = max(0.04, float(np.nanmax(d_hi)) - float(np.nanmin(d_lo)))
    ax2.set_xlim(float(np.nanmin(d_lo)) - 0.01, float(np.nanmax(d_hi)) + span * 0.72)

    fig.suptitle(f"{title}\n{subtitle}", fontsize=11, y=1.02)
    fig.tight_layout()
    return fig, (ax1, ax2)


def plot_calibration_curve_with_counts(
    y_true: Sequence[float] | np.ndarray,
    p_pred: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
    cal_intercept: float | None = None,
    cal_slope: float | None = None,
    title: str = "Calibration plot (observed vs. predicted P(blue wins))",
    subtitle: str,
    figsize: tuple[float, float] = (8.0, 5.2),
) -> tuple[plt.Figure, plt.Axes]:
    """Reliability diagram with equal-width probability bins, Wilson CIs, and bin counts."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(p_pred, dtype=float)
    if y.size == 0 or p.size == 0:
        return _empty_figure(title, subtitle)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, edges, right=False) - 1, 0, n_bins - 1)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#718096", linewidth=1.3, label="Perfect calibration (y = x)")

    xs, ys, yerr_lo, yerr_hi, counts = [], [], [], [], []
    z = 1.959963984540054
    for b in range(n_bins):
        mask = bin_idx == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        phat = float(y[mask].mean())
        mean_p = float(p[mask].mean())
        denom = 1.0 + z * z / cnt
        center = (phat + z * z / (2.0 * cnt)) / denom
        half = z * np.sqrt((phat * (1.0 - phat) + z * z / (4.0 * cnt)) / cnt) / denom
        xs.append(mean_p)
        ys.append(phat)
        yerr_lo.append(max(0.0, phat - (center - half)))
        yerr_hi.append(max(0.0, (center + half) - phat))
        counts.append(cnt)

    ax.errorbar(
        xs,
        ys,
        yerr=[yerr_lo, yerr_hi],
        fmt="o-",
        color="#2b6cb0",
        ecolor="#2b6cb0",
        elinewidth=1.5,
        capsize=3.5,
        markersize=6.5,
        label="Observed rate (95% Wilson CI)",
    )
    for xv, yv, cnt in zip(xs, ys, counts):
        offset_y = 0.035 if yv <= 0.88 else -0.055
        ax.text(
            xv,
            yv + offset_y,
            f"n={cnt}",
            ha="center",
            va="center",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "#cbd5e0", "alpha": 0.9},
        )

    if cal_intercept is not None and cal_slope is not None:
        ax.text(
            0.04,
            0.84,
            f"Logistic calibration:\n  intercept = {cal_intercept:+.3f}\n  slope     = {cal_slope:.3f}",
            transform=ax.transAxes,
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7fafc", "edgecolor": "#a0aec0"},
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Mean predicted P(blue wins)")
    ax.set_ylabel("Observed blue win rate")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    _apply_titles(ax, title, subtitle)
    fig.tight_layout()
    return fig, ax


def plot_prediction_distribution(
    p_pred: Sequence[float] | np.ndarray,
    *,
    title: str = "Distribution of predicted P(blue wins)",
    subtitle: str,
    low_band: float = 0.40,
    high_band: float = 0.60,
    bins: int = 20,
    figsize: tuple[float, float] = (9.0, 4.4),
) -> tuple[plt.Figure, plt.Axes]:
    """Histogram of predicted probabilities highlighting the 40-60% band."""
    p = np.asarray(p_pred, dtype=float)
    p = p[~np.isnan(p)]
    if p.size == 0:
        return _empty_figure(title, subtitle)

    n_total = int(p.size)
    n_outside = int(np.sum((p < low_band) | (p > high_band)))
    share_outside = 100.0 * n_outside / n_total

    fig, ax = plt.subplots(figsize=figsize)
    ax.axvspan(
        low_band,
        high_band,
        color="#edf2f7",
        alpha=0.9,
        label=f"{int(low_band*100)}-{int(high_band*100)}% band ({n_total - n_outside}/{n_total})",
    )
    ax.hist(
        p,
        bins=np.linspace(0.0, 1.0, bins + 1),
        color="#3182ce",
        edgecolor="white",
        alpha=0.88,
    )
    ax.axvline(0.5, color="#1a202c", linestyle="-", linewidth=1.3, label="0.50")
    ax.axvline(low_band, color="#c53030", linestyle="--", linewidth=1.2)
    ax.axvline(high_band, color="#c53030", linestyle="--", linewidth=1.2)
    ax.text(
        0.02,
        0.88,
        f"Outside {int(low_band*100)}-{int(high_band*100)}%: {share_outside:.1f}% ({n_outside}/{n_total} games)",
        transform=ax.transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#c53030", "alpha": 0.9},
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Predicted P(blue wins)")
    ax.set_ylabel("Games (game level)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    _apply_titles(ax, title, subtitle)
    fig.tight_layout()
    return fig, ax


def plot_league_rating_trajectories(
    ratings_df: pd.DataFrame,
    *,
    league_group: str,
    rating_prefix: str = "lineup_elo",
    team_names: Mapping[str, str] | None = None,
    include_vault: bool = False,
    title: str | None = None,
    figsize: tuple[float, float] = (11.5, 5.6),
) -> tuple[plt.Figure, plt.Axes]:
    """Plot pre-series Elo rating trajectories over time for all teams in one league group."""
    df = ratings_df[ratings_df["league_group"] == league_group].copy()
    if not include_vault and "eval_split" in df.columns:
        df = df[df["eval_split"] != "vault"].copy()

    n_games = int(len(df))
    chart_title = title or f"{league_group} pre-series {rating_prefix.replace('_', ' ').title()} trajectories"
    sub = format_scope_subtitle(
        level="game (team appearances)",
        count=n_games,
        denominator=n_games,
        include_vault=include_vault,
        universe="state",
        extra=f"League: {league_group}",
    )
    if df.empty:
        return _empty_figure(chart_title, sub)

    blue_col = f"{rating_prefix}_blue"
    red_col = f"{rating_prefix}_red"
    t_blue = df[["series_start_date", "tournament_split", "blue_team_id", blue_col]].rename(
        columns={"blue_team_id": "team_id", blue_col: "rating"}
    )
    t_red = df[["series_start_date", "tournament_split", "red_team_id", red_col]].rename(
        columns={"red_team_id": "team_id", red_col: "rating"}
    )
    long_df = (
        pd.concat([t_blue, t_red], ignore_index=True)
        .groupby(["team_id", "series_start_date"], as_index=False)["rating"]
        .mean()
        .sort_values(["team_id", "series_start_date"])
    )
    long_df["dt"] = pd.to_datetime(long_df["series_start_date"])

    final_order = (
        long_df.groupby("team_id")["rating"]
        .last()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(1500.0, color="#718096", linestyle="--", linewidth=1.1, alpha=0.8)

    cmap = plt.get_cmap("tab20")
    for idx, tid in enumerate(final_order):
        sub_t = long_df[long_df["team_id"] == tid]
        label = team_names.get(str(tid), str(tid)) if team_names else str(tid)
        ax.plot(
            sub_t["dt"],
            sub_t["rating"],
            marker="o",
            markersize=3.0,
            linewidth=1.6,
            alpha=0.9,
            color=cmap(idx % 20),
            label=label,
        )

    split_starts = (
        df.groupby("tournament_split", sort=False)["series_start_date"]
        .min()
        .sort_values()
    )
    ymin, ymax = ax.get_ylim()
    for split_name, sdate in split_starts.items():
        sdt = pd.to_datetime(sdate)
        ax.axvline(sdt, color="#a0aec0", linestyle=":", linewidth=1.1)
        ax.text(
            sdt,
            ymax - (ymax - ymin) * 0.03,
            f" {split_name}",
            fontsize=7.5,
            color="#4a5568",
            va="top",
            rotation=90,
        )

    ax.set_xlabel("Series start date (UTC)")
    ax.set_ylabel("Pre-series Elo rating (base = 1500)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(
        title="Team (sorted by latest rating)",
        bbox_to_anchor=(1.01, 1.0),
        loc="upper left",
        fontsize=8,
        frameon=True,
    )
    _apply_titles(ax, chart_title, sub)
    fig.tight_layout()
    return fig, ax
