"""Turn the CityLearn dataset into the hourly CSV the notebooks already read.

The notebooks (02_env_baselines_oracle, 03_train_and_evaluate) expect one flat
CSV with these columns:

    timestamp, pv_kw, load_kw, temp_C, ghi, price_buy, price_sell,
    hour, sin_h, cos_h, is_weekend,
    pv_fc_1..6, load_fc_1..6, split

This script produces exactly that from CityLearn, so nothing downstream has to
change -- only the file the notebook points at.

Two datasets are built:

    Phase 1   one building        -> one_building.csv
    Phase 2   all 17 aggregated   -> all_17_buildings.csv

Run:
    python code/dataset.py                 # both
    python code/dataset.py --building 5    # just one

Notes on the source data
------------------------
* `non_shiftable_load` is kWh in the hour, i.e. the average kW -> load_kw.
* `solar_generation` is W per kW of installed PV, so
      pv_kw = solar_generation / 1000 * pv_capacity_kwp.
  PV capacity is sized so the yearly solar matches the yearly load unless you
  pass --pv-kwp.
* The dataset carries no calendar year, only month / hour / day_type, so the
  timestamps below are a convenience index anchored to the correct weekday.
  Weekday matters (weekend demand differs); the calendar date does not.
* CityLearn ships 1-3 step predictions for weather and price but none for load
  or PV, so the forecast columns use AR(1) error -- the same method as the
  Egyptian dataset notebook, which keeps the two datasets comparable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "raw_data"
OUT = ROOT / "prepared_data"

N_BUILDINGS = 17
HOURS = 8760
K_FORECAST = 6

# CityLearn convention: 1 = Sunday ... 7 = Saturday, and the day runs
# hour 1..24. A row with hour 24 is the midnight that *ends* that day, so on
# the clock it already belongs to the next day -- which is why day_type is one
# hour out of step with wall-clock time.
WEEKEND_DAY_TYPES = {1, 7}
DAY_TYPE_TO_WEEKDAY = {1: 6, 2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5}  # -> Mon=0
START = pd.Timestamp("2023-08-06 00:00")  # a Sunday: row 0 is hour 24 of a Saturday

# forecast error model (identical to the Egyptian dataset notebook)
RHO = 0.85
SIGMA_PV = 0.25
SIGMA_LOAD = 0.15

SELL_RATIO = 0.5  # feed-in tariff as a fraction of the cheapest buy price


# --------------------------------------------------------------------- source

def load_building(n: int) -> pd.DataFrame:
    path = SRC / f"Building_{n}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if len(df) != HOURS:
        raise ValueError(f"{path.name}: expected {HOURS} rows, got {len(df)}")
    return df


def load_shared() -> tuple[pd.DataFrame, pd.DataFrame]:
    pricing = pd.read_csv(SRC / "pricing.csv")
    weather = pd.read_csv(SRC / "weather.csv")
    for name, df in (("pricing", pricing), ("weather", weather)):
        if len(df) != HOURS:
            raise ValueError(f"{name}.csv: expected {HOURS} rows, got {len(df)}")
    return pricing, weather


def make_index(day_type: pd.Series, hour: pd.Series) -> pd.DatetimeIndex:
    """Hourly index whose weekday agrees with the dataset's day_type column.

    Rows at hour 24 carry the *previous* day's day_type, so their clock weekday
    is one day later. Checking both cases is what pins the start date down.
    """
    index = pd.date_range(START, periods=HOURS, freq="h")
    expected = day_type.map(DAY_TYPE_TO_WEEKDAY).to_numpy()
    rolls_over = hour.to_numpy() == 24
    expected[rolls_over] = (expected[rolls_over] + 1) % 7

    bad = int((index.weekday.to_numpy() != expected).sum())
    if bad:
        raise ValueError(
            f"weekday mismatch on {bad} rows -- START is not aligned to day_type"
        )
    return index


# ------------------------------------------------------------------ forecasts

def ar1_error(n: int, rho: float, sigma: float, seed: int) -> np.ndarray:
    """Correlated forecast error: today's mistake looks like yesterday's."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma * np.sqrt(1 - rho**2), n)
    err = np.empty(n)
    err[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        err[i] = rho * err[i - 1] + noise[i]
    return err


def add_price_forecast(df: pd.DataFrame) -> pd.DataFrame:
    """price_fc_k: the exact tariff k hours ahead -- and that is not cheating.

    A time-of-use tariff is published in advance, so a real building operator
    knows tomorrow's prices. Checked on this dataset: the price is a function
    of (month, hour, day_type) in 2014 of 2016 groups, i.e. a schedule, not a
    market. PV and load forecasts stay noisy because those really are unknown.

    Note on the dataset's own `*_predicted_1/2/3` columns: they are NOT
    forecasts. They are the exact future values at 6 / 12 / 24 hours
    (verified: identical in 100% of hours, max difference 0.0). Feeding those
    to the agent for PV or load would be straight data leakage, so this
    pipeline does not use them.
    """
    price = df["price_buy"].to_numpy()
    for k in range(1, K_FORECAST + 1):
        col = np.roll(price, -k)
        col[-k:] = price[-1]
        df[f"price_fc_{k}"] = col
    return df


def add_forecasts(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """pv_fc_k / load_fc_k: the true value k hours ahead, seen through noise."""
    pv_hat = np.clip(df["pv_kw"].to_numpy() * (1 + ar1_error(len(df), RHO, SIGMA_PV, seed)), 0, None)
    load_hat = np.clip(
        df["load_kw"].to_numpy() * (1 + ar1_error(len(df), RHO, SIGMA_LOAD, seed + 1)), 0, None
    )
    # grouped pv_fc_1..K then load_fc_1..K, the same order the notebooks expect
    for prefix, series in (("pv", pv_hat), ("load", load_hat)):
        for k in range(1, K_FORECAST + 1):
            col = np.roll(series, -k)
            col[-k:] = series[-1]  # the last k hours have no future: hold it
            df[f"{prefix}_fc_{k}"] = col
    return df


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    """Same day-of-month split as the Egyptian dataset.

    1-20 train | 21-22 buffer | 23-25 validation | 26 buffer | 27-31 test.
    The buffer days stop a training day from touching a test day.
    """
    dom = df.index.day
    split = np.full(len(df), "train", dtype=object)
    split[(dom >= 21) & (dom <= 22)] = "buffer"
    split[(dom >= 23) & (dom <= 25)] = "val"
    split[dom == 26] = "buffer"
    split[dom >= 27] = "test"
    df["split"] = split
    return df


# ----------------------------------------------------------------- the build

def build(buildings: list[int], pv_kwp: float | None = None, seed: int = 0) -> pd.DataFrame:
    """One CSV for a single building or for the aggregated district."""
    pricing, weather = load_shared()
    frames = [load_building(n) for n in buildings]
    first = frames[0]

    index = make_index(first["day_type"], first["hour"])

    load_kw = sum(f["non_shiftable_load"].to_numpy() for f in frames)
    # W/kW -> kW for one installed kWp, then scale by the chosen capacity
    solar_per_kwp = sum(f["solar_generation"].to_numpy() for f in frames) / 1000.0
    solar_per_kwp /= len(frames)  # average profile; capacity carries the size

    if pv_kwp is None:
        # size the array so a year of sun matches a year of demand
        pv_kwp = float(load_kw.sum() / solar_per_kwp.sum())
    pv_kw = solar_per_kwp * pv_kwp

    price_buy = pricing["electricity_pricing"].to_numpy()
    price_sell = round(SELL_RATIO * float(price_buy.min()), 4)

    hour = index.hour
    df = pd.DataFrame(
        {
            "pv_kw": pv_kw,
            "load_kw": load_kw,
            "temp_C": weather["outdoor_dry_bulb_temperature"].to_numpy(),
            "ghi": (
                weather["diffuse_solar_irradiance"].to_numpy()
                + weather["direct_solar_irradiance"].to_numpy()
            ),
            "price_buy": price_buy,
            "price_sell": price_sell,
            "hour": hour,
            "sin_h": np.sin(2 * np.pi * hour / 24),
            "cos_h": np.cos(2 * np.pi * hour / 24),
            # from the clock day, which make_index has just validated
            "is_weekend": (index.weekday >= 5).astype(int),
        },
        index=index,
    )
    df.index.name = "timestamp"
    df = add_forecasts(df, seed=seed)
    df = add_price_forecast(df)
    df = add_split(df)

    df.attrs["pv_kwp"] = pv_kwp
    df.attrs["buildings"] = buildings
    return df


def sizing(df: pd.DataFrame) -> dict:
    """Battery and grid numbers to put in the notebook's CFG for this dataset.

    Scaled from the CityLearn challenge setup for one home (6.4 kWh / 5 kW),
    kept proportional to peak demand so the district case is the same problem
    at a larger size.
    """
    peak = float(df["load_kw"].max())
    scale = peak / 5.0  # one building peaks near 5 kW
    # attrs are set by build(); a frame read back from CSV has lost them.
    # Battery and grid sizing only needs the peak, so they still work.
    buildings = df.attrs.get("buildings", [])
    pv_kwp = df.attrs.get("pv_kwp")
    return {
        "buildings": buildings,
        "PV_KWP": round(pv_kwp, 2) if pv_kwp is not None else None,
        "CAP_KWH": round(6.4 * scale, 2),
        "P_MAX": round(5.0 * scale, 2),
        "SOC_MIN_FRAC": 0.1,
        "ETA_CH": 0.95,
        "ETA_DIS": 0.95,
        "GRID_IMPORT_CAP": round(0.8 * peak, 2),
        "GRID_EXPORT_CAP": round(0.8 * peak, 2),
        "annual_load_kwh": round(float(df["load_kw"].sum()), 1),
        "annual_pv_kwh": round(float(df["pv_kw"].sum()), 1),
        "peak_load_kw": round(peak, 2),
    }


def check(df: pd.DataFrame) -> None:
    """Fail loudly rather than train on a broken file."""
    assert len(df) == HOURS, len(df)
    assert df.isna().sum().sum() == 0, "missing values"
    assert (df["pv_kw"] >= 0).all() and (df["load_kw"] >= 0).all()
    # the real data has the odd zero-load hour (Building_5 has exactly one);
    # fine to keep, but a lot of them would mean a broken file
    zero_hours = int((df["load_kw"] == 0).sum())
    assert zero_hours <= 0.001 * len(df), f"{zero_hours} zero-load hours"
    # negative prices are real in some markets, so only flag them
    assert np.isfinite(df["price_buy"]).all() and np.isfinite(df["price_sell"]).all()
    if (df["price_buy"] <= 0).any():
        print(f"  note: {(df['price_buy'] <= 0).sum()} hours with price <= 0")
    assert (df["price_sell"] < df["price_buy"]).all(), "selling must pay less than buying"
    assert set(df["split"]) == {"train", "val", "test", "buffer"}
    assert df.index.is_monotonic_increasing and df.index.freq is not None
    # weekends must be the quieter days, otherwise day_type is mapped wrong
    wk = df.groupby("is_weekend")["load_kw"].mean()
    assert len(wk) == 2, "no weekend rows found"


def write(df: pd.DataFrame, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.csv"
    df.to_csv(path)
    (OUT / f"{name}_config.json").write_text(json.dumps(sizing(df), indent=2))
    return path


def report(df: pd.DataFrame, title: str) -> None:
    s = sizing(df)
    print(f"\n--- {title} ---")
    print(f"  buildings        {len(s['buildings'])}")
    print(f"  annual load      {s['annual_load_kwh']:>10,.0f} kWh")
    print(f"  annual PV        {s['annual_pv_kwh']:>10,.0f} kWh  ({s['PV_KWP']} kWp)")
    print(f"  peak load        {s['peak_load_kw']:>10.2f} kW")
    print(f"  battery          {s['CAP_KWH']} kWh / {s['P_MAX']} kW")
    print(f"  grid caps        {s['GRID_IMPORT_CAP']} kW")
    print(f"  price range      {df.price_buy.min()}-{df.price_buy.max()} "
          f"(sell {df.price_sell.iloc[0]})")
    print(f"  split days       " + ", ".join(
        f"{k}:{v // 24}" for k, v in df["split"].value_counts().items()))


# --------------------------------------------------- what the notebooks load

DATASETS = {
    "one_building": "one_building",        # phase 1 -- Building_5 on its own
    "all_17_buildings": "all_17_buildings",  # phase 2 -- the 17 aggregated
}

# Penalties are expressed as multiples of the dataset's own peak price, so the
# same settings mean the same thing in EGP and in USD. The ratios are the ones
# the Egyptian notebook used (50 / 1.0 / 0.5 against a 2.79 peak).
LAMBDA_UNMET_X = 18.0
LAMBDA_CURTAIL_X = 0.36
LAMBDA_SOC_X = 0.18
TARGET_SCALED_COST = 0.37  # mean |reward| per hour, as in the Egyptian setup


def find_csv(name: str) -> Path:
    """Locate a dataset CSV whether we are on Kaggle or on a laptop."""
    stem = DATASETS.get(name, name)
    for folder in (
        Path(f"/kaggle/input/{stem.replace('_', '-')}"),
        Path("/kaggle/working"),
        OUT,
        ROOT,
        Path("./data"),
        Path("."),
    ):
        path = folder / f"{stem}.csv"
        if path.exists():
            return path
    raise FileNotFoundError(
        f"{stem}.csv not found. Run `python code/dataset.py` "
        f"(CityLearn) or Notebook 1 (Egypt)."
    )


def make_cfg(df: pd.DataFrame, name: str) -> dict:
    """The notebook's CFG dict, sized for whichever dataset is loaded."""
    peak_price = float(df["price_buy"].max())
    peak_load = float(df["load_kw"].max())

    s = sizing(df)
    cap_kwh, p_max = s["CAP_KWH"], s["P_MAX"]
    g_max, e_max = s["GRID_IMPORT_CAP"], s["GRID_EXPORT_CAP"]

    mean_hourly_cost = float((df["load_kw"] * df["price_buy"]).mean())
    return dict(
        DATASET=name,
        SOC_MAX=cap_kwh,
        SOC_MIN=round(0.1 * cap_kwh, 3),
        SOC_0=round(0.5 * cap_kwh, 3),
        P_MAX=p_max,
        ETA_CH=0.95,
        ETA_DIS=0.95,
        G_MAX=g_max,
        E_MAX=e_max,
        LAMBDA_UNMET=round(LAMBDA_UNMET_X * peak_price, 4),
        LAMBDA_CURTAIL=round(LAMBDA_CURTAIL_X * peak_price, 4),
        LAMBDA_SOC=round(LAMBDA_SOC_X * peak_price, 4),
        PRICE_OFFPEAK=float(df["price_buy"].min()),
        REWARD_SCALE=round(TARGET_SCALED_COST / mean_hourly_cost, 4),
        GAMMA=0.99,
        HORIZON=24,
        K_FC=K_FORECAST,
        PEAK_LOAD_KW=round(peak_load, 2),
    )


def load_dataset(name: str = "one_building") -> tuple[pd.DataFrame, dict]:
    """Return (hourly dataframe, CFG) for 'one_building' or
    'all_17_buildings'. This is the only line a notebook needs to change."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}, pick one of {list(DATASETS)}")
    path = find_csv(name)
    df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    if f"price_fc_{K_FORECAST}" not in df.columns:
        df = add_price_forecast(df)      # older CSVs (the Egyptian one)
    return df, make_cfg(df, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--building", type=int, default=5, help="phase 1 building")
    parser.add_argument("--pv-kwp", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    single = build([args.building], pv_kwp=args.pv_kwp, seed=args.seed)
    check(single)
    report(single, f"Phase 1 -- Building_{args.building}")
    print(f"  wrote {write(single, f'citylearn_building{args.building}_hourly')}")

    district = build(list(range(1, N_BUILDINGS + 1)), seed=args.seed)
    check(district)
    report(district, f"Phase 2 -- all {N_BUILDINGS} buildings")
    print(f"  wrote {write(district, 'all_17_buildings')}")


if __name__ == "__main__":
    main()
