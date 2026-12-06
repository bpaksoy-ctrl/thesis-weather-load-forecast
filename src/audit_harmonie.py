"""Sprint 1 audit of the HARMONIE-AROME reforecast extraction (structure, alignment and skill versus KNMI De Bilt).

The reforecast dataset is published as a completed archive (KNMI Data Platform, published 2024-03-15). This audit documents what can be verified
from the data themselves and does not claim anything about how the run was initialised beyond the published metadata.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C, plot_style as PS
from .build_dataset import read_harmonie, read_knmi

OUT = C.RESULTS / "sprint1"
FIG = C.FIGURES / "sprint1"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    PS.apply()
    h = read_harmonie().sort_values("target_utc").reset_index(drop=True)
    knmi = read_knmi()

    # 1. Structure
    per_origin = h.groupby("origin_utc")["lead_hour"].agg(["min", "max", "size"])
    structure = {
        "n_origins": int(per_origin.shape[0]),
        "rows_per_origin": sorted(int(x) for x in per_origin["size"].unique()),
        "lead_ranges": {f"{a}-{b}": int(c) for (a, b), c in per_origin.groupby(["min", "max"]).size().items()},
        "origin_hours_utc": sorted(int(x) for x in h["origin_utc"].dt.hour.unique()),
        "target_days_without_run": sorted(set(pd.date_range("2020-10-02", "2023-09-30").strftime("%Y-%m-%d")) - set(h["local_date"])),
    }

    # 2. Alignment scan against KNMI De Bilt (T: instantaneous at HH UT; Q: sum over the hour ending at HH UT)
    def aligned(col_h, col_k, kind):
        out = []
        for k in range(-2, 4):
            obs = knmi[col_k].reindex(h["target_utc"] + pd.Timedelta(hours=k)).to_numpy()
            fc = h[col_h].to_numpy()
            ok = np.isfinite(obs) & np.isfinite(fc)
            out.append(dict(variable=kind, knmi_shift_h=k, corr=float(np.corrcoef(fc[ok], obs[ok])[0, 1]), mae=float(np.mean(np.abs(fc[ok] - obs[ok])))))
        return out
    scan = pd.DataFrame(aligned("temperature_fcst_c", "T_c", "temperature_C") + aligned("solar_radiation_fcst_j_m2", "Q_j_m2", "radiation_J_per_m2") + aligned("relative_humidity_fcst_pct", "U_pct", "humidity_pct"))
    scan.to_csv(OUT / "harmonie_alignment_scan.csv", index=False, float_format="%.5f")

    # 3. Forecast skill by lead time and by quarter (temperature: KNMI at the same instant; radiation: KNMI interval ending at t+1)
    d = h[["origin_utc", "target_utc", "lead_hour", "local_date", "temperature_fcst_c", "relative_humidity_fcst_pct", "solar_radiation_fcst_j_m2"]].copy()
    d["T_obs"] = knmi["T_c"].reindex(d["target_utc"]).to_numpy()
    d["U_obs"] = knmi["U_pct"].reindex(d["target_utc"]).to_numpy()
    d["Q_obs"] = knmi["Q_j_m2"].reindex(d["target_utc"] + pd.Timedelta(hours=1)).to_numpy()
    d["T_err"] = d["temperature_fcst_c"] - d["T_obs"]
    d["Q_err"] = d["solar_radiation_fcst_j_m2"] - d["Q_obs"]
    d["U_err"] = d["relative_humidity_fcst_pct"] - d["U_obs"]
    d["daylight"] = d["Q_obs"] > 0
    d["lead_bin"] = pd.cut(d["lead_hour"], [15, 22, 28, 34, 40], labels=["16-22h", "23-28h", "29-34h", "35-40h"])
    by_lead = d.groupby("lead_bin", observed=True).agg(n=("T_err", "size"), T_mae=("T_err", lambda s: float(s.abs().mean())), T_bias=("T_err", "mean"), U_mae=("U_err", lambda s: float(s.abs().mean()))).reset_index()
    day = d[d["daylight"]].groupby("lead_bin", observed=True).agg(Q_mae_daylight_MJ=("Q_err", lambda s: float(s.abs().mean()) / 1e6), Q_bias_daylight_MJ=("Q_err", lambda s: float(s.mean()) / 1e6)).reset_index()
    by_lead = by_lead.merge(day, on="lead_bin")
    by_lead.to_csv(OUT / "harmonie_skill_by_lead.csv", index=False, float_format="%.4f")
    d["quarter"] = pd.to_datetime(d["local_date"]).dt.to_period("Q").astype(str)
    by_q = d.groupby("quarter").agg(T_mae=("T_err", lambda s: float(s.abs().mean())), T_bias=("T_err", "mean")).reset_index()
    day_q = d[d["daylight"]].groupby("quarter").agg(Q_mae_MJ=("Q_err", lambda s: float(s.abs().mean()) / 1e6), Q_bias_MJ=("Q_err", lambda s: float(s.mean()) / 1e6)).reset_index()
    by_q = by_q.merge(day_q, on="quarter")
    by_q.to_csv(OUT / "harmonie_skill_by_quarter.csv", index=False, float_format="%.4f")

    # 4. Persistence reference for temperature: yesterday's observation at the same UTC hour (a same-day forecast is compared with it)
    persist = knmi["T_c"].reindex(d["target_utc"] - pd.Timedelta(hours=24)).to_numpy()
    structure["temperature_mae_harmonie_C"] = float(d["T_err"].abs().mean())
    structure["temperature_mae_24h_persistence_C"] = float(np.mean(np.abs(persist - d["T_obs"].to_numpy())))
    structure["daylight_radiation_mae_harmonie_MJ_per_m2"] = float(d.loc[d["daylight"], "Q_err"].abs().mean() / 1e6)
    structure["daylight_radiation_bias_harmonie_MJ_per_m2"] = float(d.loc[d["daylight"], "Q_err"].mean() / 1e6)
    (OUT / "harmonie_audit.json").write_text(json.dumps(structure, indent=2))

    fig, axes = PS.plt.subplots(1, 3, figsize=(11, 3.2))
    ax = axes[0]
    for var, color, name in (("temperature_C", PS.BLUE, "Temperature"), ("radiation_J_per_m2", PS.ORANGE, "Radiation")):
        g = scan[scan["variable"] == var]
        ax.plot(g["knmi_shift_h"], g["corr"], marker="o", color=color, label=name)
    ax.set(title="A. Forecast vs KNMI obs", xlabel="KNMI observation time minus forecast time (h)", ylabel="Correlation")
    ax.legend(loc="lower left")
    ax = axes[1]
    ax.plot(by_lead["lead_bin"].astype(str), by_lead["T_mae"], marker="o", color=PS.BLUE)
    ax.set(title="B. Temperature error by lead", xlabel="Lead time", ylabel="MAE (°C)")
    ax.set_ylim(0, max(by_lead["T_mae"]) * 1.25)
    ax = axes[2]
    ax.plot(by_q["quarter"], by_q["Q_mae_MJ"], marker="o", color=PS.ORANGE)
    ax.tick_params(axis="x", rotation=60, labelsize=6.5)
    ax.set(title="C. Radiation error by quarter (daylight)", ylabel="MAE (MJ/m² per hour)")
    ax.set_ylim(0, max(by_q["Q_mae_MJ"]) * 1.25)
    fig.tight_layout()
    fig.savefig(FIG / "harmonie_audit.png")
    print(json.dumps(structure, indent=2))
    print(scan.round(4).to_string(index=False))
    print(by_lead.round(3).to_string(index=False))
    print(by_q.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
