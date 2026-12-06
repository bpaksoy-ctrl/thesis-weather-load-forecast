"""Figures for the Sprint 5 report. All numbers come from the stored result files in results/sprint5/."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from . import config as C
from . import plot_style as PS
from . import sprint5_common as S

R = C.RESULTS / "sprint5"
FIG = C.FIGURES / "sprint5"
COLOR = {"XGBoost D": PS.ORANGE, "SARIMAX D": PS.VIOLET, "Polynomial LR D": PS.AQUA, "XGBoost C": PS.BLUE, "Weekly naive": PS.GREY, "Random Forest D": PS.GREEN, "Linear Regression D": PS.MAGENTA}
PERIOD_LABEL = {"validation": "Validation folds", "held-out before change": "Held-out, before 1 April 2023", "held-out after change": "Held-out, from 1 April 2023"}


LABEL_BREAK = {"working day": "working\nday", "day next to a holiday": "day next\nto holiday", "public holiday": "public\nholiday", "low demand": "low\ndemand", "middle demand": "middle\ndemand", "high demand": "high\ndemand"}


def wrap_label(level):
    if level in LABEL_BREAK:
        return LABEL_BREAK[level]
    return level.replace(" ", "\n", 1)


def errors_for(models):
    return S.add_groups(S.long_errors(S.load_oos_predictions(), models), S.thresholds())


def fig_residuals():
    errors = errors_for(["XGBoost D", "SARIMAX D"])
    bins = pd.read_csv(R / "residual_bins.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5))
    grid = np.linspace(-4000, 4000, 81)
    for ax, model in zip(axes[:2], ("XGBoost D", "SARIMAX D")):
        for period, color in zip(S.PERIODS, (PS.GREY, PS.BLUE, PS.ORANGE)):
            e = errors[(errors["model"] == model) & (errors["period"] == period)]["signed_error"]
            hist, edges = np.histogram(e, bins=grid, density=True)
            ax.plot((edges[:-1] + edges[1:]) / 2000, hist * 1000, color=color, label=PERIOD_LABEL[period], linewidth=1.5)
        ax.axvline(0, color=PS.MUTED, linewidth=0.9)
        ax.set_title(f"{'A' if model == 'XGBoost D' else 'B'}  {model}: forecast minus actual")
        ax.set_xlabel("Signed error (GW)")
        ax.set_ylabel("Density")
    axes[0].legend(loc="upper left", fontsize=7)
    ax = axes[2]
    for model in ("XGBoost D", "SARIMAX D"):
        for period, style in (("held-out before change", "-"), ("held-out after change", ":")):
            b = bins[(bins["model"] == model) & (bins["period"] == period) & (bins["feature"] == "forecast")]
            ax.plot(b["x_mean"] / 1000, b["bias_mw"], color=COLOR[model], linestyle=style, marker="o", markersize=3, label=f"{model}, {'before' if style == '-' else 'after'}")
    ax.axhline(0, color=PS.MUTED, linewidth=0.9)
    ax.set_title("C  Signed error by forecast level")
    ax.set_xlabel("Forecast, decile mean (GW)")
    ax.set_ylabel("Mean signed error (MW)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_residuals.png")
    plt.close(fig)


def fig_features():
    bins = pd.read_csv(R / "residual_bins.csv")
    specs = [("temperature_fcst_c", "Forecast temperature (C)", 1), ("relative_humidity_fcst_pct", "Forecast humidity (%)", 1), ("solar_radiation_fcst_j_m2", "Forecast solar radiation (MJ/m2 per hour)", 1e-6)]
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.6), sharey="row")
    for row, period in enumerate(("held-out before change", "held-out after change")):
        for col, (feature, label, scale) in enumerate(specs):
            ax = axes[row, col]
            for model in ("XGBoost D", "SARIMAX D", "XGBoost C"):
                b = bins[(bins["model"] == model) & (bins["period"] == period) & (bins["feature"] == feature)]
                ax.plot(b["x_mean"] * scale, b["bias_mw"], color=COLOR[model], marker="o", markersize=3, label=model)
            ax.axhline(0, color=PS.MUTED, linewidth=0.9)
            ax.set_xlabel(label)
            if col == 0:
                ax.set_ylabel("Mean signed error (MW)")
            ax.set_title("Before 1 April 2023" if "before" in period else "From 1 April 2023", fontsize=9)
    axes[0, 2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_residuals_by_feature.png")
    plt.close(fig)


def fig_hourly():
    h = pd.read_csv(R / "errors_by_hour.csv")
    models = ["XGBoost D", "SARIMAX D", "Polynomial LR D", "XGBoost C", "Weekly naive"]
    fig, axes = plt.subplots(2, 2, figsize=(PS.W, 4.6), sharex=True, sharey="row")
    for col, period in enumerate(("held-out before change", "held-out after change")):
        for model in models:
            part = h[(h["model"] == model) & (h["period"] == period)]
            axes[0, col].plot(part["hour"], part["mae_mw"], color=COLOR[model], marker="o", markersize=2.5, linewidth=1.3, label=model)
            axes[1, col].plot(part["hour"], part["bias_mw"], color=COLOR[model], marker="o", markersize=2.5, linewidth=1.3)
        axes[0, col].set_title("Before 1 April 2023" if "before" in period else "From 1 April 2023", loc="left")
        axes[1, col].axhline(0, color=PS.MUTED, linewidth=0.9)
        axes[1, col].set_xlabel("Hour (local)")
        axes[1, col].set_xticks(range(0, 24, 3))
    axes[0, 0].set_ylabel("MAE (MW)")
    axes[1, 0].set_ylabel("Mean signed error (MW)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, handlelength=1.6, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_error_by_hour.png")
    plt.close(fig)


def fig_calendar():
    d = pd.read_csv(R / "daily_errors_key_models.csv")
    d = d[d["period"].str.startswith("held-out")].copy()
    d["date"] = pd.to_datetime(d["local_date"])
    d["week"] = ((d["date"] - pd.Timestamp("2022-09-26")).dt.days // 7)
    d["weekday"] = d["date"].dt.dayofweek
    cmap = LinearSegmentedColormap.from_list("mae", ["#eef3fb", "#9cc0ea", "#2a78d6", "#0d3b7a"])
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 3.9), sharex=True)
    for ax, model in zip(axes, ("XGBoost D", "SARIMAX D")):
        grid = d[d["model"] == model].pivot(index="weekday", columns="week", values="mae_mw").reindex(index=range(7), columns=range(d["week"].max() + 1))
        im = ax.imshow(grid.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=1800, origin="upper")
        ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], fontsize=7)
        ax.set_title(model, fontsize=9, loc="left")
        ax.grid(False)
        break_week = (pd.Timestamp(S.BREAK) - pd.Timestamp("2022-09-26")).days / 7
        ax.axvline(break_week - 0.5, color=PS.ORANGE, linewidth=1.5)
    months = pd.date_range("2022-10-01", "2023-09-01", freq="MS")
    axes[1].set_xticks([(m - pd.Timestamp("2022-09-26")).days / 7 for m in months], [m.strftime("%b") for m in months], fontsize=8)
    fig.colorbar(im, ax=axes, label="Daily MAE (MW)", fraction=0.025, pad=0.02)
    fig.savefig(FIG / "fig4_daily_error_calendar.png")
    plt.close(fig)


def _dots(ax, table, levels, models, offsets):
    for model, off in zip(models, offsets):
        part = table[table["model"] == model].set_index("level").reindex(levels)
        x = np.arange(len(levels)) + off
        ax.errorbar(x, part["mae_mw"], yerr=[part["mae_mw"] - part["mae_lo"], part["mae_hi"] - part["mae_mw"]], fmt="o", color=COLOR[model], markersize=4, linewidth=1.1, capsize=2.2, label=model)
    ax.set_xticks(np.arange(len(levels)), [wrap_label(v) for v in levels])


def fig_groups():
    g = pd.read_csv(R / "group_errors.csv")
    models = ["XGBoost D", "SARIMAX D"]
    demand = ["low demand", "middle demand", "high demand"]
    fig, axes = plt.subplots(3, 2, figsize=(PS.W, 6.0), sharey="row")
    for col, period in enumerate(("validation", "held-out before change")):
        t = g[(g["period"] == period) & g["model"].isin(models)]
        _dots(axes[0, col], t[t["group"] == "day_type"], S.DAY_ORDER, models, (-0.09, 0.09))
        axes[0, col].set_xticks(np.arange(len(S.DAY_ORDER)), [{"day next to a holiday": "next to\nholiday"}.get(v, wrap_label(v)) for v in S.DAY_ORDER], fontsize=7.5)
        _dots(axes[1, col], t[t["group"] == "demand_band"], demand, models, (-0.09, 0.09))
        for model, off in zip(models, (-0.09, 0.09)):
            part = t[(t["group"] == "demand_band") & (t["model"] == model)].set_index("level").reindex(demand)
            axes[2, col].errorbar(np.arange(3) + off, part["bias_mw"], yerr=[part["bias_mw"] - part["bias_lo"], part["bias_hi"] - part["bias_mw"]], fmt="o", color=COLOR[model], markersize=4, linewidth=1.1, capsize=2.2)
        axes[2, col].axhline(0, color=PS.MUTED, linewidth=0.9)
        axes[2, col].set_xticks(np.arange(3), ["low\ndemand", "middle\ndemand", "high\ndemand"])
        axes[0, col].set_title("Validation folds" if period == "validation" else "Held-out, before 1 April 2023", loc="left")
    for row, (letter, label) in enumerate((("A", "MAE (MW)"), ("B", "MAE (MW)"), ("C", "Mean signed error (MW)"))):
        axes[row, 0].set_ylabel(label)
        axes[row, 0].text(-0.27, 1.04, letter, transform=axes[row, 0].transAxes, fontsize=10, fontweight="bold", va="bottom")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_day_type_and_demand.png")
    plt.close(fig)


def fig_weather():
    models = ["XGBoost D", "SARIMAX D", "XGBoost A"]
    e = errors_for(models)
    gains = pd.read_csv(R / "extreme_day_weather_gain.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7))
    ax = axes[0]
    e["t_bin"] = pd.cut(e["temperature_obs_target_c"], [-15, 0, 5, 10, 15, 20, 25, 40], labels=["≤0", "0-5", "5-10", "10-15", "15-20", "20-25", ">25"])
    pal = {"XGBoost D": PS.ORANGE, "SARIMAX D": PS.VIOLET, "XGBoost A": PS.GREY}
    keep = e[e["period"].isin(["validation", "held-out before change"])]
    t = keep.groupby(["model", "t_bin"], observed=True, as_index=False)["abs_error"].mean()
    for model in models:
        part = t[t["model"] == model]
        ax.plot(part["t_bin"].astype(str), part["abs_error"], color=pal[model], marker="o", markersize=3.5, label=model)
    ax.set_title("A  MAE by observed temperature")
    ax.set_xlabel("Observed temperature at target hour (C)")
    ax.set_ylabel("MAE (MW)")
    ax.legend(fontsize=7)
    ax = axes[1]
    g = pd.read_csv(R / "group_errors.csv")
    t = g[(g["group"] == "extreme_day") & (g["model"].isin(["XGBoost D", "SARIMAX D"])) & (g["period"] != "held-out year")]
    order = [("validation", "hot day"), ("validation", "cold day"), ("held-out before change", "cold day"), ("held-out after change", "hot day")]
    labels = []
    for i, (period, level) in enumerate(order):
        for model, off in zip(("XGBoost D", "SARIMAX D"), (-0.1, 0.1)):
            row = t[(t["period"] == period) & (t["level"] == level) & (t["model"] == model)]
            if len(row):
                r = row.iloc[0]
                ax.errorbar(i + off, r["mae_mw"], yerr=[[r["mae_mw"] - r["mae_lo"]], [r["mae_hi"] - r["mae_mw"]]], fmt="o", color=pal[model], markersize=4.5, capsize=2.5, linewidth=1.2)
        n = int(t[(t["period"] == period) & (t["level"] == level)]["n_days"].iloc[0])
        labels.append(f"{level.split()[0]}, {n} days\n{'val.' if period == 'validation' else ('before' if 'before' in period else 'after')}")
    ax.set_xticks(range(len(order)), labels, fontsize=8)
    ax.set_title("B  Extreme days (exploratory)")
    ax.set_ylabel("MAE (MW)")
    ax = axes[2]
    w = gains[(gains["period"] == "all out-of-sample days") & (gains["candidate"].isin(["XGBoost C", "XGBoost D", "SARIMAX D"]))]
    rows = [("XGBoost A", "XGBoost C", "XGB A to C"), ("XGBoost C", "XGBoost D", "XGB C to D"), ("SARIMAX C", "SARIMAX D", "SARIMAX C to D")]
    for i, (ref, cand, label) in enumerate(rows):
        for cond, off, color in (("normal day", -0.2, PS.GREY), ("cold day", 0.0, PS.BLUE), ("hot day", 0.2, PS.ORANGE)):
            r = w[(w["reference"] == ref) & (w["candidate"] == cand) & (w["condition"] == cond)].iloc[0]
            ax.errorbar(i + off, r["gain_mw"], yerr=[[r["gain_mw"] - r["gain_lo"]], [r["gain_hi"] - r["gain_mw"]]], fmt="o", color=color, markersize=4.5, capsize=2.5, linewidth=1.2, label=cond if i == 0 else None)
    ax.axhline(0, color=PS.MUTED, linewidth=0.9)
    ax.set_xticks(range(len(rows)), [r[2] for r in rows], fontsize=8)
    ax.set_ylabel("Gain in daily MAE (MW)")
    ax.set_title("C  Weather gain by condition")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_weather_conditions.png")
    plt.close(fig)


def fig_generalization():
    g = pd.read_csv(R / "generalization_by_group.csv")
    order = ["training", "validation", "held-out before change", "held-out after change"]
    names = {"training": "Training data", "validation": "Validation folds", "held-out before change": "Held-out, before 1 April 2023", "held-out after change": "Held-out, from 1 April 2023"}
    colors = {"training": PS.GREY, "validation": PS.VIOLET, "held-out before change": PS.BLUE, "held-out after change": PS.ORANGE}
    fig, axes = plt.subplots(2, 2, figsize=(PS.W, 4.8))
    specs = (("daypart", list(S.DAYPARTS), "A  By part of the day"), ("day_type", S.DAY_ORDER, "B  By day type"), ("demand_band", ["low demand", "middle demand", "high demand"], "C  By demand band"))
    for ax, (group, levels, title) in zip(axes.flat, specs):
        t = g[(g["model"] == "XGBoost D") & (g["group"] == group)]
        for period in order:
            p = t[t["period"] == period].set_index("level").reindex(levels)
            ax.plot(np.arange(len(levels)), p["mae_mw"], color=colors[period], marker="o", markersize=3.5, linewidth=1.3, label=names[period])
        ax.set_xticks(np.arange(len(levels)), [{"day next to a holiday": "next to\nholiday"}.get(v, wrap_label(v)) for v in levels], fontsize=7.5)
        ax.set_title(title, loc="left")
        ax.set_ylabel("MAE of XGBoost D (MW)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 1].axis("off")
    axes[1, 1].legend(handles, labels, loc="center")
    fig.tight_layout()
    fig.savefig(FIG / "fig7_generalization_by_group.png")
    plt.close(fig)


def fig_mitigation():
    m = pd.read_csv(R / "mitigation_scores.csv")
    fig, axes = plt.subplots(2, 1, figsize=(PS.W, 5.4), gridspec_kw={"height_ratios": [1.45, 1]})
    ax = axes[0]
    models = ["XGBoost D", "Random Forest D", "Polynomial LR D", "Linear Regression D", "XGBoost C", "SARIMAX D"]
    y = 0
    ticks, labels = [], []
    for model in models[::-1]:
        for period, color in (("held-out after change", PS.ORANGE), ("held-out before change", PS.BLUE)):
            p = m[(m["model"] == model) & (m["period"] == period)].set_index("mitigation")
            before, after = p.loc["none", "mae_mw"], p.loc["rolling same-hour bias correction", "mae_mw"]
            ax.hlines(y, min(before, after), max(before, after), color="#d9d8d2", linewidth=2, zorder=1)
            ax.scatter(before, y, s=30, facecolor="white", edgecolor=color, linewidth=1.3, zorder=3)
            ax.scatter(after, y, s=30, color=color, zorder=3)
            y += 1
        ticks.append(y - 1.5)
        labels.append(model)
        y += 0.6
    ax.set_yticks(ticks, labels)
    ax.set_xlabel("MAE (MW)")
    ax.set_title("A  Rolling same-hour bias correction", loc="left")
    ax.scatter([], [], s=30, facecolor="white", edgecolor=PS.MUTED, label="Without correction")
    ax.scatter([], [], s=30, color=PS.MUTED, label="With correction")
    ax.scatter([], [], s=30, color=PS.BLUE, label="Before 1 April 2023")
    ax.scatter([], [], s=30, color=PS.ORANGE, label="From 1 April 2023")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=1.0, handletextpad=0.3)
    ax = axes[1]
    g = pd.read_csv(R / "mitigation_groups.csv")
    t = g[(g["model"] == "XGBoost D") & (g["group"] == "day_type") & (g["level"] == "public holiday")]
    x = np.arange(3)
    for off, mit, color, name in ((-0.13, "none", PS.GREY, "Frozen XGBoost D"), (0.13, "holiday indicator", PS.AQUA, "With holiday indicator")):
        p = t[t["mitigation"] == mit].set_index("period").reindex(S.PERIODS)
        ax.bar(x + off, p["mae_mw"], width=0.24, color=color, label=name)
    days = t[t["mitigation"] == "none"].set_index("period").reindex(S.PERIODS)["n_days"].astype(int)
    ax.set_xticks(x, [f"Validation\n({days.iloc[0]} days)", f"Before the change\n({days.iloc[1]} days)", f"After the change\n({days.iloc[2]} days)"])
    ax.set_ylabel("MAE on public holidays (MW)")
    ax.set_title("B  Holiday indicator", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig8_mitigation.png")
    plt.close(fig)


def fig_predicted_vs_actual():
    """Forecast against actual hourly load on the held-out year, before and from 1 April 2023 (error pattern on the test set).
    XGBoost D is shown as the mean over its five seeds, as in the error analysis; points below the diagonal are under-forecasts."""
    errors = errors_for(["XGBoost D", "SARIMAX D"])
    held = errors[errors["period"].isin(["held-out before change", "held-out after change"])]
    lo, hi = 5.0, 18.5
    fig, axes = plt.subplots(1, 2, figsize=(PS.W, 3.2), sharex=True, sharey=True)
    for ax, model, letter in zip(axes, ("XGBoost D", "SARIMAX D"), "AB"):
        for period, color, name in (("held-out before change", PS.BLUE, "Before 1 April 2023"), ("held-out after change", PS.ORANGE, "From 1 April 2023")):
            p = held[(held["model"] == model) & (held["period"] == period)]
            mae = p["abs_error"].mean()   # mean over seeds of the absolute error, as in the reported scores
            ax.scatter(p[C.TARGET] / 1000, p["forecast"] / 1000, s=1.2, color=color, alpha=0.35, linewidths=0, rasterized=True, label=f"{name}: MAE {mae:,.0f} MW")
        ax.plot([lo, hi], [lo, hi], color=PS.INK, linewidth=0.9)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(f"{letter}  {model}" + (" (mean of five seeds)" if model.startswith("XGBoost") else ""), loc="left")
        ax.set_xlabel("Actual load (GW)")
        leg = ax.legend(loc="upper left", markerscale=6, handletextpad=0.3, fontsize=7.5)
        for handle in leg.legend_handles:
            handle.set_alpha(1)
    axes[0].set_ylabel("Forecast (GW)")
    fig.tight_layout()
    fig.savefig(FIG / "fig9_predicted_vs_actual.png")
    plt.close(fig)


def main():
    PS.apply_thesis()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_residuals()
    fig_features()
    fig_hourly()
    fig_calendar()
    fig_groups()
    fig_weather()
    fig_generalization()
    fig_mitigation()
    fig_predicted_vs_actual()


if __name__ == "__main__":
    main()
