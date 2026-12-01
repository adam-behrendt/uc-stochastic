"""Download public data and write the model inputs: fleet.csv, days.csv, fuel.csv.

Sources
    EIA-930   New England hourly demand, generation by fuel and interchange
    EIA-860M  generator inventory, October 2026
    EIA-923   2025 plant fuel use, generation and delivered fuel cost
    RTS-GMLC  operating limits by unit type (NREL reliability test system)
    EIA       daily spot prices: Henry Hub gas, NY Harbor ULSD and No. 2 heating oil
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
RAW = HERE / "raw"

DAYS = {"cold": "2026-01-27", "typical": "2026-03-05", "windy": "2026-10-30", "ramp": "2026-10-02"}

EIA930 = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2026_{}.csv"
EIA860M = "https://www.eia.gov/electricity/data/eia860m/xls/october_generator2026.xlsx"
EIA923 = "https://www.eia.gov/electricity/data/eia923/xls/f923_2025.zip"
RTS = "https://raw.githubusercontent.com/GridMod/RTS-GMLC/3ece0d3725c844056132393ee252b3083dd4eab4/RTS_Data/SourceData/gen.csv"
SPOT = {
    "henry_hub": "https://www.eia.gov/dnav/ng/hist_xls/RNGWHHDd.xls",
    "ulsd": "https://www.eia.gov/dnav/pet/hist_xls/EER_EPD2DXL0_PF4_Y35NY_DPGd.xls",
    "heating_oil": "https://www.eia.gov/dnav/pet/hist_xls/EER_EPD2F_PF4_Y35NY_DPGd.xls",
}
MMBTU_PER_GAL = {"ulsd": 0.1374, "heating_oil": 0.1385}

# Algonquin citygate next-day price where Henry Hub misses the New England basis.
ALGONQUIN = {
    "2026-01-27": (
        173.0,
        "https://boereport.com/2026/01/27/us-northeast-spot-natgas-and-power-prices-hit-record-highs-as-arctic-blast-boosts-heating-demand-freezes-gas-wells",
    ),
}

# Cluster -> (EIA-860M technology, prime movers, RTS-GMLC unit group, fuel, fast start)
CLUSTERS = {
    "cc": ("Natural Gas Fired Combined Cycle", ["CT", "CA", "CS"], "U355", "gas", False),
    "oil_steam": (
        "Petroleum Liquids",
        ["ST"],
        "U155",
        "heating_oil",
        False,
    ),  # RTS-GMLC has no oil steam; U155 is coal steam
    "coal": ("Conventional Steam Coal", ["ST"], "U350", "coal", False),
    "gas_ct": ("Natural Gas Fired Combustion Turbine", ["GT"], "U55", "gas", True),
    "oil_ct": ("Petroleum Liquids", ["GT", "IC"], "U20", "ulsd", True),
}
CC_TIERS = ["cc_efficient", "cc_mid", "cc_old"]
HEAT_RATE_RANGE = (5000, 18000)  # Btu/kWh; outside this, plant data reflect cogeneration or negligible output
MIN_PLANT_MW = 10  # drops backup diesels and campus heating plants
NE_STATES = ["CT", "ME", "MA", "NH", "RI", "VT"]


def fetch(url: str) -> Path:
    path = RAW / url.rsplit("/", 1)[-1]
    if not path.exists():
        RAW.mkdir(exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        path.write_bytes(urllib.request.urlopen(req).read())
    return path


def eia930() -> pd.DataFrame:
    frames = [pd.read_csv(fetch(EIA930.format(h)), thousands=",", low_memory=False) for h in ("Jan_Jun", "Jul_Dec")]
    raw = pd.concat(frames)
    raw = raw[raw["Balancing Authority"] == "ISNE"]

    def gen(*sources: str) -> pd.Series:
        """Sum of EIA-adjusted net generation over columns starting with any source name."""
        prefixes = tuple(f"Net Generation (MW) from {s}" for s in sources)
        cols = [c for c in raw.columns if c.startswith(prefixes) and c.endswith("(Adjusted)")]
        return raw[cols].fillna(0).sum(axis=1)

    return pd.DataFrame(
        {
            "date": pd.to_datetime(raw["Data Date"]),
            "hour": raw["Hour Number"],
            "load": raw["Demand (MW) (Adjusted)"],
            "imports": -raw["Total Interchange (MW) (Adjusted)"],
            "nuclear": gen("Nuclear"),
            "hydro": gen("Hydropower", "Pumped Storage"),
            "solar": gen("Solar"),
            "other": gen("Battery", "Other", "Unknown", "Geothermal"),
            "wind": gen("Wind"),
            "thermal": gen("Natural Gas", "All Petroleum", "Coal"),
        }
    )


def generators() -> pd.DataFrame:
    g = pd.read_excel(fetch(EIA860M), "Operating", header=2, engine="calamine")
    g = g[g["Balancing Authority Code"] == "ISNE"]
    g["MW"] = pd.to_numeric(g["Net Winter Capacity (MW)"], errors="coerce").fillna(0)
    g["online"] = pd.to_datetime({"year": g["Operating Year"], "month": g["Operating Month"], "day": 1})
    return g


def wind_capacity(g: pd.DataFrame, day: str) -> float:
    wind = g[g["Technology"].str.contains("Wind Turbine")]
    return wind.loc[wind.online <= pd.Timestamp(day), "MW"].sum()


def build_days(g: pd.DataFrame) -> pd.DataFrame:
    h = eia930()
    rows = []
    for name, day in DAYS.items():
        d = h[h.date == day].sort_values("hour").copy()
        assert len(d) == 24, f"{day}: {len(d)} hours"
        d["wind_cf"] = (d.wind / wind_capacity(g, day)).clip(0, 1)
        d["fixed"] = d[["imports", "nuclear", "hydro", "solar", "other"]].sum(axis=1)
        gap = (d.load - d.fixed - d.wind - d.thermal).abs().max()
        assert gap < 0.02 * d.load.max(), f"{day}: balance gap {gap:.0f} MW"
        rows.append(d.assign(day=name))
    mw = ["load", "imports", "nuclear", "hydro", "solar", "other", "fixed", "wind"]
    return pd.concat(rows)[["day", "hour", *mw, "wind_cf"]].round({c: 1 for c in mw} | {"wind_cf": 4})


def eia923(sheet: str, header: int) -> pd.DataFrame:
    with zipfile.ZipFile(fetch(EIA923)) as z:
        name = next(n for n in z.namelist() if "Schedules_2_3_4_5" in n)
        page = pd.read_excel(io.BytesIO(z.read(name)), sheet, header=header, engine="calamine")
    page.columns = [str(c).replace("\n", " ").strip() for c in page.columns]
    return page


def plants(g: pd.DataFrame) -> pd.DataFrame:
    """One row per (plant, cluster) with winter capacity and 2025 heat rate."""
    p1 = eia923("Page 1 Generation and Fuel Data", header=5)
    p1 = p1[p1["Plant State"].isin(NE_STATES)]
    rows = []
    for cluster, (tech, movers, *_) in CLUSTERS.items():
        units = g[(g["Technology"] == tech) & g["Prime Mover Code"].isin(movers)]
        for pid, u in units.groupby("Plant ID"):
            fuel = p1[(p1["Plant Id"] == pid) & p1["Reported Prime Mover"].isin(movers)]
            mmbtu = pd.to_numeric(fuel["Elec Fuel Consumption MMBtu"], errors="coerce").sum()
            mwh = pd.to_numeric(fuel["Net Generation (Megawatthours)"], errors="coerce").sum()
            hr = 1000 * mmbtu / mwh if mwh > 0 else np.nan
            rows.append(
                {"cluster": cluster, "plant": u["Plant Name"].iloc[0], "MW": u.MW.sum(), "mwh": mwh, "heat_rate": hr}
            )
    p = pd.DataFrame(rows)
    p = p[p.MW >= MIN_PLANT_MW]
    cc = p.cluster == "cc"
    order = p[cc].sort_values("heat_rate")
    share = order.MW.cumsum() / order.MW.sum()
    p.loc[order.index, "cluster"] = pd.cut(share, [0, 1 / 3, 2 / 3, 1 + 1e-9], labels=CC_TIERS).astype(str)
    return p


def build_fleet(g: pd.DataFrame) -> pd.DataFrame:
    p = plants(g)
    rts = pd.read_csv(fetch(RTS)).groupby("Unit Group").first()
    rows = []
    for cluster, d in p.groupby("cluster", sort=False):
        _, _, group, fuel, fast = CLUSTERS["cc" if cluster in CC_TIERS else cluster]
        r = rts.loc[group]
        ok = d[d.heat_rate.between(*HEAT_RATE_RANGE) & (d.mwh > 0)]
        rows.append(
            {
                "name": cluster,
                "fuel": fuel,
                "units": len(d),
                "unit_mw": d.MW.sum() / len(d),
                "heat_rate": np.average(ok.heat_rate, weights=ok.mwh),
                "pmin": r["PMin MW"] / r["PMax MW"],
                "ramp": min(1.0, 60 * r["Ramp Rate MW/Min"] / r["PMax MW"]),
                "min_up": int(np.ceil(r["Min Up Time Hr"])),
                "min_down": int(np.ceil(r["Min Down Time Hr"])),
                "start_fuel": r["Start Heat Warm MBTU"] / r["PMax MW"],
                "fast_start": fast,
            }
        )
    f = pd.DataFrame(rows).set_index("name").loc[CC_TIERS + [c for c in CLUSTERS if c != "cc"]].reset_index()
    return f.round({"unit_mw": 1, "heat_rate": 0, "pmin": 3, "ramp": 3, "start_fuel": 2})


def coal_price() -> float:
    """2025 US average delivered cost of coal to power plants, $/MMBtu (New England plant data are withheld)."""
    r = eia923("Page 5 Fuel Receipts and Costs", header=4)
    r = r[r["FUEL_GROUP"] == "Coal"]
    cost = pd.to_numeric(r["FUEL_COST"], errors="coerce") / 100
    mmbtu = pd.to_numeric(r["QUANTITY"], errors="coerce") * pd.to_numeric(r["Average Heat Content"], errors="coerce")
    ok = cost.notna() & mmbtu.notna()
    return float(np.average(cost[ok], weights=mmbtu[ok]))


def spot(series: str) -> pd.Series:
    d = pd.read_excel(fetch(SPOT[series]), "Data 1", header=2, engine="calamine")
    d.columns = ["date", "price"]
    return d.set_index(pd.to_datetime(d.date)).price.sort_index()


def build_fuel() -> pd.DataFrame:
    hh, coal = spot("henry_hub"), coal_price()
    oil = {k: spot(k) / v for k, v in MMBTU_PER_GAL.items()}
    rows = []
    for name, day in DAYS.items():
        t = pd.Timestamp(day)
        gas, source = ALGONQUIN.get(day, (hh.asof(t), "EIA Henry Hub daily spot"))
        rows.append(
            {
                "day": name,
                "date": day,
                "gas": gas,
                "ulsd": oil["ulsd"].asof(t),
                "heating_oil": oil["heating_oil"].asof(t),
                "coal": coal,
                "gas_source": source,
            }
        )
    return pd.DataFrame(rows).round(2)


if __name__ == "__main__":
    g = generators()
    for name, df in [("fleet", build_fleet(g)), ("days", build_days(g)), ("fuel", build_fuel())]:
        df.to_csv(HERE / f"{name}.csv", index=False)
        print(f"{name}.csv\n{df.head(12).to_string(index=False)}\n")
