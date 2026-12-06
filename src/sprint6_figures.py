"""Figures for the Sprint 6 report (RQ3) and the pipeline flowchart. All numbers come from results/sprint6/.

Colour follows the model as in the earlier sprints (XGBoost orange, SARIMAX violet, Polynomial LR aqua, Random Forest green).
Marker shape, not colour, separates methods or periods inside a panel, so no hue is reused with a second meaning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

from . import config as C
from . import plot_style as PS
from .sprint6_explain import FEATURES, GROUPS, WEATHER

R = C.RESULTS / "sprint6"
FIG = C.FIGURES / "sprint6"
MODELS = ["XGBoost D", "SARIMAX D", "Polynomial LR D", "Random Forest D"]
COLOR = {"XGBoost D": PS.ORANGE, "SARIMAX D": PS.VIOLET, "Polynomial LR D": PS.AQUA, "Random Forest D": PS.GREEN}
LABEL = {f: lab for f, (lab, _) in FEATURES.items()}
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
FOLD_LABEL = {"Fold 1": "1\nQ4 2021", "Fold 2": "2\nQ1 2022", "Fold 3": "3\nQ2 2022", "Fold 4": "4\nQ3 2022"}
UNIT = {"temperature_fcst_c": ("Temperature forecast (°C)", 1.0), "relative_humidity_fcst_pct": ("Relative humidity forecast (%)", 1.0),
        "solar_radiation_fcst_j_m2": ("Radiation forecast (W/m², hourly mean)", 1 / 3600)}


def mw(value: float) -> str:
    """Whole megawatts without a negative zero."""
    text = f"{value:.0f}"
    return "0" if text == "-0" else text


def rows_with_headers(groups: dict[str, list[str]]) -> list[tuple[str, str | None]]:
    """Row layout: a bold header per group followed by its inputs. Returns (label, input or None) from top to bottom."""
    rows = []
    for group, members in groups.items():
        rows.append((group, None))
        rows += [(LABEL.get(m, m), m) for m in members]
    return rows


def style_rows(ax, rows):
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for lab, _ in rows])
    for tick, (_, member) in zip(ax.get_yticklabels(), rows):
        if member is None:
            tick.set_fontweight("bold")
            tick.set_color(PS.INK)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)


def _summary():
    return pd.read_csv(R / "pfi_summary.csv")


# ---------------------------------------------------------------------------------------------------------------------
def fig_pfi():
    """Marginal PFI on the validation folds: mean over folds, seeds and repeats; the whisker spans the four fold means."""
    s = _summary()
    s = s[(s["method"] == "marginal") & (s["unit_type"] == "feature")].set_index(["model", "unit"])
    rows = rows_with_headers(GROUPS)
    top = s["max_fold_mw"].max()
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 4.1), sharey=True, sharex=True)
    for ax, model in zip(axes, MODELS):
        for y, (_, member) in enumerate(rows):
            if member is None:
                continue
            if (model, member) not in s.index:
                ax.text(8, y, "in the error model", va="center", fontsize=7, color=PS.MUTED, style="italic")
                continue
            r = s.loc[(model, member)]
            ax.barh(y, r["mean_importance_mw"], height=0.62, color=COLOR[model], linewidth=0)
            ax.plot([r["min_fold_mw"], r["max_fold_mw"]], [y, y], color=PS.INK, linewidth=0.9)
            ax.text(max(r["max_fold_mw"], r["mean_importance_mw"], 0) + top * 0.02, y, mw(r["mean_importance_mw"]), va="center", fontsize=7, color=PS.INK)
        ax.axvline(0, color=PS.MUTED, linewidth=0.8)
        ax.set_title(model, loc="left")
        ax.set_xlabel("Increase in MAE when permuted (MW)")
        ax.set_xlim(min(-20, s["min_fold_mw"].min() * 1.1), top * 1.18)
        style_rows(ax, rows)
    fig.suptitle("Permutation importance on the four validation folds (bar: mean; line: range of the fold means)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_pfi_validation.png")
    plt.close(fig)


def fig_marginal_vs_conditional():
    """Marginal versus conditional (day-swap) PFI for the inputs that can be swapped between days."""
    s = _summary()
    groups = {"Demand history": ["Demand history"] + GROUPS["Demand history"], "Weather forecast": ["Weather forecast"] + GROUPS["Weather forecast"]}
    rows = []
    for group, members in groups.items():
        rows.append((group, None))
        rows += [("All three together" if m == group else LABEL[m], m) for m in members]
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.9), sharey=True)
    for ax, model in zip(axes, MODELS):
        part = s[s["model"] == model].set_index(["method", "unit"])
        for y, (_, member) in enumerate(rows):
            if member is None:
                continue
            if ("marginal", member) not in part.index:
                ax.text(0.02, y, "in the error model", va="center", fontsize=7, color=PS.MUTED, style="italic", transform=ax.get_yaxis_transform())
                continue
            m = part.loc[("marginal", member), "mean_importance_mw"]
            c = part.loc[("conditional", member), "mean_importance_mw"]
            ax.plot([m, c], [y, y], color="#c9c8c2", linewidth=2, zorder=1)
            ax.scatter([m], [y], s=34, facecolor="white", edgecolor=COLOR[model], linewidth=1.6, zorder=3)
            ax.scatter([c], [y], s=34, color=COLOR[model], edgecolor="white", linewidth=1.0, zorder=4)
        ax.axvline(0, color=PS.MUTED, linewidth=0.8)
        ax.set_title(model, loc="left")
        ax.set_xlabel("Increase in MAE (MW)")
        style_rows(ax, rows)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=PS.INK, label="marginal: permuted across all hours of the fold"),
               plt.Line2D([], [], marker="o", linestyle="", color=PS.INK, label="conditional: swapped between days of the same month and weekday")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("How much of the importance survives when the hour, weekday and season pattern is kept (validation folds; own scale per panel)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "fig2_marginal_vs_conditional.png")
    plt.close(fig)


def fig_rank_stability():
    """Rank of each input in each validation fold (marginal PFI); the number is the fold's importance in MW."""
    w = pd.read_csv(R / "pfi_by_window.csv")
    w = w[(w["period"] == "validation") & (w["method"] == "marginal") & (w["unit_type"] == "feature")]
    stab = pd.read_csv(R / "rank_stability.csv")
    folds = list(FOLD_LABEL)
    inputs = list(FEATURES)
    cmap = BLUES.reversed().copy()
    cmap.set_bad("white")
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 4.0), sharey=True)
    for ax, model in zip(axes, MODELS):
        part = w[w["model"] == model]
        rank = part.pivot(index="unit", columns="window", values="rank").reindex(index=inputs, columns=folds)
        value = part.pivot(index="unit", columns="window", values="importance_mw").reindex(index=inputs, columns=folds)
        n = int(rank.notna().any(axis=1).sum())
        ax.imshow(np.ma.masked_invalid(rank.to_numpy(dtype=float)), cmap=cmap, vmin=1, vmax=max(n, 2), aspect="auto")
        for i in range(len(inputs)):
            if rank.iloc[i].isna().all():
                ax.text(len(folds) / 2 - 0.5, i, "in the error model", ha="center", va="center", fontsize=7, color=PS.MUTED, style="italic")
                continue
            for j in range(len(folds)):
                ax.text(j, i, mw(value.iat[i, j]), ha="center", va="center", fontsize=7, color="white" if rank.iat[i, j] <= max(2, n / 3) else PS.INK)
        ax.set_xticks(range(len(folds)))
        ax.set_xticklabels([FOLD_LABEL[f] for f in folds], fontsize=7)
        ax.set_yticks(range(len(inputs)))
        ax.set_yticklabels([LABEL[f] for f in inputs])
        ax.grid(False)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        k = stab[(stab["comparison"] == "folds") & (stab["model"] == model) & (stab["method"] == "marginal")]
        ax.set_title(model, loc="left", pad=15)
        if len(k):
            ax.text(0, 1.01, f"Kendall's W over the folds = {k['kendall_w'].iloc[0]:.2f} ({n} inputs)", transform=ax.transAxes, fontsize=7.5, color=PS.MUTED, va="bottom")
    fig.suptitle("Rank of each input in each validation fold, marginal permutation importance (darker = higher rank; number = increase in MAE, MW)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_rank_stability.png")
    plt.close(fig)


def fig_shap():
    """TreeSHAP summary for XGBoost D on the validation folds (seed 42) and the mean SHAP value of the weather inputs by hour."""
    rows = pd.read_csv(R / "shap_xgboost_seed42_rows.csv")
    val = rows[rows["period"] == "validation"]
    order = sorted(FEATURES, key=lambda f: val["shap_" + f].abs().mean())
    rng = np.random.default_rng(6)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw={"width_ratios": [1.45, 1]})
    for y, f in enumerate(order):
        shap_values = val["shap_" + f].to_numpy()
        colour = val[f].rank(pct=True).to_numpy()
        hist, edges = np.histogram(shap_values, bins=80)
        density = hist[np.clip(np.searchsorted(edges, shap_values, side="right") - 1, 0, len(hist) - 1)] / hist.max()
        jitter = rng.uniform(-1, 1, len(shap_values)) * density * 0.38
        ax.scatter(shap_values, y + jitter, c=colour, cmap=BLUES, s=1.6, linewidths=0, rasterized=True)
        ax.text(1.0, y, mw(np.abs(shap_values).mean()), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, color=PS.INK)
    ax.text(1.0, len(order) - 0.45, "mean |SHAP|", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7, color=PS.MUTED)
    ax.axvline(0, color=PS.MUTED, linewidth=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABEL[f] for f in order])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("SHAP value: contribution to the forecast (MW)")
    ax.set_title("A  TreeSHAP values of XGBoost D, validation folds (seed 42)", loc="left")
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=BLUES), ax=ax, fraction=0.025, pad=0.01)
    bar.set_ticks([0, 1])
    bar.set_ticklabels(["low", "high"])
    bar.set_label("input value (rank within the folds)", fontsize=7)
    bar.outline.set_visible(False)
    periods = [("validation", "-", "validation folds"), ("held-out before change", "--", "held-out, before 1 April 2023"), ("held-out after change", ":", "held-out, from 1 April 2023")]
    inputs = (("solar_radiation_fcst_j_m2", PS.ORANGE), ("temperature_fcst_c", PS.INK))
    for f, colour in inputs:
        for period, style, _ in periods:
            part = rows[rows["period"] == period].groupby("hour")["shap_" + f].mean()
            ax2.plot(part.index, part.to_numpy(), linestyle=style, color=colour, linewidth=1.6)
    ax2.axhline(0, color=PS.MUTED, linewidth=0.8)
    ax2.set_xticks(range(0, 24, 3))
    ax2.set_xlabel("Hour of day (local)")
    ax2.set_ylabel("Mean SHAP value (MW)")
    ax2.set_title("B  Mean contribution of two weather inputs by hour", loc="left")
    colour_legend = ax2.legend(handles=[plt.Line2D([], [], color=c, linewidth=2, label=LABEL[f]) for f, c in inputs], fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 0.0))
    ax2.add_artist(colour_legend)
    ax2.legend(handles=[plt.Line2D([], [], color=PS.MUTED, linestyle=st, linewidth=1.6, label=name) for _, st, name in periods], fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 0.14))
    fig.tight_layout()
    fig.savefig(FIG / "fig4_shap_xgboost.png")
    plt.close(fig)


def fig_ale():
    """First-order ALE of the three weather inputs, pooled over the validation folds (and seeds)."""
    curves = pd.read_csv(R / "ale_curves.csv")
    curves = curves[curves["scope"] == "all folds"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7))
    for ax, f in zip(axes, WEATHER):
        name, scale = UNIT[f]
        for model in MODELS:
            c = curves[(curves["model"] == model) & (curves["feature"] == f)]
            ax.plot(c["value"] * scale, c["ale_mw"], color=COLOR[model], linewidth=1.8, label=model)
        edges = curves[(curves["model"] == MODELS[0]) & (curves["feature"] == f)]["value"].to_numpy() * scale
        ymin = ax.get_ylim()[0]
        ax.plot(edges, np.full(len(edges), ymin), "|", color=PS.MUTED, markersize=6)
        ax.axhline(0, color=PS.MUTED, linewidth=0.8)
        ax.set_xlabel(name)
        ax.set_ylabel("Effect on the forecast (MW, centred)")
        ax.set_title(LABEL[f], loc="left")
    axes[0].legend(fontsize=7)
    fig.suptitle("Accumulated local effects of the weather inputs (validation folds; ticks at the bottom mark 5% quantiles of the data)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_weather_ale.png")
    plt.close(fig)


def fig_heldout():
    """Marginal PFI of the final models on the held-out year, before and after the change, next to the validation mean."""
    held = pd.read_csv(R / "pfi_heldout.csv")
    held = held[(held["method"] == "marginal") & (held["unit_type"] == "feature")].set_index(["model", "unit"])
    s = _summary()
    s = s[(s["method"] == "marginal") & (s["unit_type"] == "feature")].set_index(["model", "unit"])
    rows = rows_with_headers(GROUPS)
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 4.2), sharey=True)
    for ax, model in zip(axes, MODELS):
        for y, (_, member) in enumerate(rows):
            if member is None:
                continue
            if (model, member) not in held.index:
                ax.text(0.02, y, "in the error model", va="center", fontsize=7, color=PS.MUTED, style="italic", transform=ax.get_yaxis_transform())
                continue
            before, after = held.loc[(model, member), ["before_importance_mw", "after_importance_mw"]]
            ax.plot([before, after], [y, y], color="#c9c8c2", linewidth=2, zorder=1)
            ax.scatter([s.loc[(model, member), "mean_importance_mw"]], [y], marker="|", s=60, color=PS.MUTED, zorder=2)
            ax.scatter([before], [y], s=34, facecolor="white", edgecolor=COLOR[model], linewidth=1.6, zorder=3)
            ax.scatter([after], [y], s=40, marker="D", color=COLOR[model], edgecolor="white", linewidth=0.8, zorder=4)
        ax.axvline(0, color=PS.MUTED, linewidth=0.8)
        ax.set_title(model, loc="left")
        ax.set_xlabel("Increase in MAE when permuted (MW)")
        style_rows(ax, rows)
    handles = [plt.Line2D([], [], marker="|", linestyle="", color=PS.MUTED, markersize=8, label="validation folds (mean)"),
               plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=PS.INK, label="held-out, before 1 April 2023"),
               plt.Line2D([], [], marker="D", linestyle="", color=PS.INK, label="held-out, from 1 April 2023")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Final models on the held-out year: a negative value means the forecast improves when the input is scrambled (own scale per panel)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "fig6_heldout_before_after.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
STAGES = [
    # (column, row, title, detail, sprint)
    (0, 0, "Raw data (data/raw)", "ENTSO-E load (NL)\nKNMI De Bilt observations\nHARMONIE D-1 06 UTC reforecast\nDutch public holidays", "S1"),
    (1, 0, "Modelling table", "src/build_dataset.py\norigin D-1 06:00 UTC, 24 local hours\nlags 2, 7, 14 days; calendar\nweather sets A, B, C, D", "S1"),
    (2, 0, "Audits", "time base of the hour labels\n1 April 2023 change\nHARMONIE alignment and skill", "S1"),
    (3, 0, "Exploration", "src/eda.py\npre-test days only", "S1"),
    (0, 1, "Validation design", "4 expanding folds (Oct 2021-Sep 2022)\nfold-fitted preprocessing\n5 seeds for RF and XGBoost", "S2-3"),
    (1, 1, "Tuning", "XGBoost and RF grids on set D\nSARIMA order on set A\nmean-fold MAE", "S4"),
    (2, 1, "Validation forecasts", "naive, SARIMA(X), LR, Polynomial LR,\nRF, XGBoost x sets A-D", "S3-4"),
    (3, 1, "Frozen selection", "validation winner XGBoost D\nhashes in freeze_manifest.json", "S4"),
    (0, 2, "Held-out year", "refit on 713 pre-test days\nscored once, 357 days\nOct 2022-Sep 2023", "S4"),
    (1, 2, "Error analysis (RQ4)", "errors by hour, day type, weather\nregional check, mitigation", "S5"),
    (2, 2, "Explanations (RQ3)", "PFI marginal, grouped, conditional\nTreeSHAP, ALE, held-out PFI", "S6"),
    (3, 2, "Report assets", "tables and figures\nverification scripts, tests", "S1-6"),
]
SPRINT_COLOR = {"S1": "#e7f0fc", "S2-3": "#e2f5ee", "S3-4": "#e2f5ee", "S4": "#fdf0dc", "S5": "#fbe7ef", "S6": "#ece9fb", "S1-6": "#f1f0ec"}


def pipeline_stage_count() -> int:
    """Number of stages in run_pipeline.py, counted in the file so that the flowchart never goes out of date."""
    import re

    return len(re.findall(r"^\s+Stage\(", (C.ROOT / "run_pipeline.py").read_text(), flags=re.MULTILINE))


def fig_pipeline():
    """Methodology flowchart: the order in which run_pipeline.py executes the stages."""
    fig, ax = plt.subplots(figsize=(12.6, 6.2))
    ax.set_xlim(0, 4)
    ax.set_ylim(3.32, 0)
    ax.axis("off")
    w, h = 0.86, 0.66
    corner = {}
    for col, row, title, detail, sprint in STAGES:
        x, y = col + 0.07, row + 0.12
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.04", facecolor=SPRINT_COLOR[sprint], edgecolor=PS.MUTED, linewidth=0.8))
        ax.text(x + 0.03, y + 0.07, title, fontsize=9, fontweight="bold", va="top", color=PS.INK)
        ax.text(x + w - 0.03, y + 0.07, sprint, fontsize=7, va="top", ha="right", color=PS.MUTED)
        ax.text(x + 0.03, y + 0.21, detail, fontsize=7.2, va="top", color=PS.INK, linespacing=1.35)
        corner[(col, row)] = (x, y)
    arrow = dict(arrowstyle="-|>", color=PS.MUTED, linewidth=1.1, mutation_scale=10, shrinkA=0, shrinkB=0)
    for row in range(3):
        for col in range(3):
            x, y = corner[(col, row)]
            ax.annotate("", xy=(x + 1.0, y + h / 2), xytext=(x + w, y + h / 2), arrowprops=arrow)
    for row in range(2):   # the last box of a row feeds the first box of the next row, routed through the gap between the rows
        x_end, y_end = corner[(3, row)]
        x_start, y_start = corner[(0, row + 1)]
        gap = (y_end + h + y_start) / 2
        ax.plot([x_end + w / 2, x_end + w / 2, x_start + w / 2], [y_end + h, gap, gap], color=PS.MUTED, linewidth=1.1)
        ax.annotate("", xy=(x_start + w / 2, y_start), xytext=(x_start + w / 2, gap), arrowprops=arrow)
    ax.text(0.07, 3.27, f"Entry point: python run_pipeline.py ({pipeline_stage_count()} stages; logs and run_summary.json per run). The held-out year is used once, after the selection is frozen;\n"
            "the Sprint 5 and 6 analyses describe the frozen models and change no score or selection. S1 to S6: sprint in which the step was introduced.", fontsize=7.5, color=PS.MUTED, va="bottom")
    ax.set_title("Methodology and code pipeline", loc="left", fontsize=11, fontweight="bold")
    fig.savefig(FIG / "fig7_pipeline_flowchart.png")
    plt.close(fig)


def main():
    PS.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_pfi()
    fig_marginal_vs_conditional()
    fig_rank_stability()
    fig_shap()
    fig_ale()
    fig_heldout()
    fig_pipeline()


if __name__ == "__main__":
    main()
