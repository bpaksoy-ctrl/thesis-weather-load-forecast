"""Sprint 5: does one De Bilt grid point represent the country?

There are no regional load data, so errors cannot be measured per region. This script asks a narrower question: are national forecast errors larger on days when the weather across the
Netherlands differs more? It uses observed hourly data of ten KNMI stations (data/raw/05_KNMI_Uurmetingen_10_stations, a subset of the KNMI open data files) and never feeds them to a model.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile

import pandas as pd
import statsmodels.api as sm

from . import config as C
from . import sprint5_common as S

STATIONS = {235: "De Kooy", 240: "Schiphol", 260: "De Bilt", 270: "Leeuwarden", 280: "Eelde", 290: "Twenthe", 310: "Vlissingen", 344: "Rotterdam", 370: "Eindhoven", 380: "Maastricht"}
CACHE = C.EXTERNAL / "knmi"
OUT = C.RESULTS / "sprint5"


def read_station(station: int) -> pd.DataFrame:
    """Hourly T and Q of one station: the shipped subset in data/raw if present, else the download cache, else the KNMI website."""
    path = C.RAW / "05_KNMI_Uurmetingen_10_stations" / f"uurgeg_{station}_2021-2030.txt"
    if not path.exists():
        path = CACHE / f"uurgeg_{station}_2021-2030.txt"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        url = f"https://cdn.knmi.nl/knmi/map/page/klimatologie/gegevens/uurgegevens/uurgeg_{station}_2021-2030.zip"
        with urllib.request.urlopen(url, timeout=120) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(CACHE)
    lines = path.read_text(encoding="latin-1").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("# STN,YYYYMMDD"))
    names = [x.strip() for x in lines[start].lstrip("#").split(",")]
    frame = pd.read_csv(io.StringIO("\n".join(lines[start + 1:])), header=None, names=names, skipinitialspace=True, low_memory=False)
    frame["t_end"] = pd.to_datetime(frame["YYYYMMDD"].astype(int).astype(str), format="%Y%m%d", utc=True) + pd.to_timedelta(frame["HH"], unit="h")
    return frame.set_index("t_end")[["T", "Q"]].apply(pd.to_numeric, errors="coerce")


def heterogeneity() -> pd.DataFrame:
    temps, rads = {}, {}
    for station in STATIONS:
        frame = read_station(station)
        temps[station] = frame["T"] / 10.0
        rads[station] = frame["Q"] * 1e4 / 1e6   # J/cm2 per hour to MJ/m2 per hour
    t = pd.DataFrame(temps).loc["2021-09-30":"2023-10-01"]
    q = pd.DataFrame(rads).loc["2021-09-30":"2023-10-01"]
    local = t.index.tz_convert(C.TZ)
    dates = pd.Series(local.strftime("%Y-%m-%d"), index=t.index)
    national_q = q.mean(axis=1)
    frame = pd.DataFrame({
        "local_date": dates,
        "t_spread": t.std(axis=1),
        "q_spread": q.std(axis=1).where(national_q > 0.05),
        "t_debilt_gap": (t[260] - t.mean(axis=1)).abs(),
        "q_debilt": q[260], "q_national": national_q, "t_debilt": t[260], "t_national": t.mean(axis=1),
    })
    daily = frame.groupby("local_date").agg(t_spread_c=("t_spread", "mean"), q_spread_mj=("q_spread", "mean"), t_debilt_gap_c=("t_debilt_gap", "mean"), q_debilt_mj=("q_debilt", "sum"), q_national_mj=("q_national", "sum"), t_debilt_c=("t_debilt", "mean"), t_national_c=("t_national", "mean"))
    daily["q_debilt_gap_mj"] = (daily["q_debilt_mj"] - daily["q_national_mj"]).abs()
    return daily.fillna({"q_spread_mj": 0.0})


def main():
    daily = heterogeneity()
    daily.to_csv(OUT / "regional_heterogeneity_daily.csv", float_format="%.4f")
    stats = {
        "stations": len(STATIONS),
        "corr_daily_temperature_debilt_national": float(daily["t_debilt_c"].corr(daily["t_national_c"])),
        "corr_daily_radiation_debilt_national": float(daily["q_debilt_mj"].corr(daily["q_national_mj"])),
        "mean_abs_daily_radiation_gap_mj": float(daily["q_debilt_gap_mj"].mean()),
        "mean_daily_radiation_national_mj": float(daily["q_national_mj"].mean()),
        "mean_abs_hourly_temperature_gap_c": float(daily["t_debilt_gap_c"].mean()),
    }
    wide = S.load_oos_predictions()
    models = ["XGBoost D", "SARIMAX D", "XGBoost C", "XGBoost A", "SARIMA A"]
    errors = S.long_errors(wide, models)
    day = errors.groupby(["model", "period", "local_date"], as_index=False).agg(mae=("abs_error", "mean"), bias=("signed_error", "mean"))
    day = day.merge(daily.reset_index(), on="local_date", validate="many_to_one").merge(S.calendar_groups(day["local_date"]), on="local_date", validate="many_to_one")
    day["month"] = pd.to_datetime(day["local_date"]).dt.to_period("M").astype(str)
    day["calendar_month"] = pd.to_datetime(day["local_date"]).dt.month
    rows, quartiles = [], []
    for scope, periods in (("one definition: validation and held-out before change", ("validation", "held-out before change")), ("held-out after change", ("held-out after change",))):
        for model in models:
            d = day[(day["model"] == model) & (day["period"].isin(periods))].sort_values("local_date").copy()
            for name in ("t_spread_c", "q_spread_mj", "t_debilt_gap_c", "q_debilt_gap_mj"):
                z = (d[name] - d[name].mean()) / d[name].std()
                X = pd.get_dummies(d[["month", "day_type"]], drop_first=True, dtype=float)
                X.insert(0, "z", z.to_numpy())
                X = sm.add_constant(X)
                fit = sm.OLS(d["mae"].to_numpy(), X.to_numpy(dtype=float)).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
                j = list(X.columns).index("z")
                rows.append(dict(scope=scope, model=model, predictor=name, n_days=len(d), effect_mw_per_sd=float(fit.params[j]), lo=float(fit.conf_int()[j, 0]), hi=float(fit.conf_int()[j, 1]), p=float(fit.pvalues[j])))
                adj = d["mae"] - d.groupby("month")["mae"].transform("mean")
                q1, q3 = d[name].quantile(0.25), d[name].quantile(0.75)
                quartiles.append(dict(scope=scope, model=model, predictor=name, bottom_quarter_mae=float(d.loc[d[name] <= q1, "mae"].mean()), top_quarter_mae=float(d.loc[d[name] >= q3, "mae"].mean()), bottom_quarter_adj=float(adj[d[name] <= q1].mean()), top_quarter_adj=float(adj[d[name] >= q3].mean())))
    pd.DataFrame(rows).to_csv(OUT / "regional_effects.csv", index=False, float_format="%.3f")
    pd.DataFrame(quartiles).to_csv(OUT / "regional_quartiles.csv", index=False, float_format="%.2f")
    pd.Series(stats).to_json(OUT / "regional_summary.json", indent=2)
    print(pd.Series(stats).round(3).to_string())
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
