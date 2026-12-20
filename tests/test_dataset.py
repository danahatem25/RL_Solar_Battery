"""Checks on the CityLearn -> hourly CSV conversion.

The point of these: the notebooks must not notice which dataset they are
reading. Same columns, same split rule, same units.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from dataset import (  # noqa: E402
    HOURS,
    K_FORECAST,
    SELL_RATIO,
    build,
    check,
    load_building,
    make_index,
    sizing,
)

DATA = ROOT / "prepared_data"
SRC_DIR = ROOT / "raw_data"
EXPECTED_COLUMNS = [
    "pv_kw", "load_kw", "temp_C", "ghi", "price_buy", "price_sell",
    "hour", "sin_h", "cos_h", "is_weekend",
    *[f"pv_fc_{k}" for k in range(1, K_FORECAST + 1)],
    *[f"load_fc_{k}" for k in range(1, K_FORECAST + 1)],
    *[f"price_fc_{k}" for k in range(1, K_FORECAST + 1)],
    "split",
]


@pytest.fixture(scope="module")
def single():
    return build([5])


@pytest.fixture(scope="module")
def district():
    return build(list(range(1, 18)))


# ------------------------------------------------------------------- schema

def test_columns_match_the_notebook_contract(single):
    assert list(single.columns) == EXPECTED_COLUMNS


def test_price_forecast_is_the_published_schedule(single):
    """Exact future prices: a time-of-use tariff is known in advance."""
    price = single["price_buy"].to_numpy()
    for k in (1, 3, K_FORECAST):
        got = single[f"price_fc_{k}"].to_numpy()[:-K_FORECAST]
        want = np.roll(price, -k)[:-K_FORECAST]
        np.testing.assert_allclose(got, want)


def test_the_tariff_really_is_a_schedule():
    """Justifies the exact price forecast: price is set by the calendar.

    If this ever fails, the price is market-driven and the forecast must be
    made noisy like PV and load.
    """
    raw = load_building(5)
    pricing = pd.read_csv(SRC_DIR / "pricing.csv")
    frame = raw[["month", "hour", "day_type"]].copy()
    frame["price"] = pricing["electricity_pricing"].to_numpy()
    groups = frame.groupby(["month", "hour", "day_type"]).price.nunique()
    assert (groups > 1).mean() < 0.01, "tariff is not a fixed schedule"


def test_dataset_prediction_columns_are_perfect_foresight_and_unused():
    """The shipped *_predicted_* columns are the true future at 6/12/24h.

    Using them for PV or load would be data leakage, so the pipeline must not
    read them. This test records the evidence and guards the decision.
    """
    pricing = pd.read_csv(SRC_DIR / "pricing.csv")
    truth = pricing["electricity_pricing"].to_numpy()
    for col, horizon in (("1", 6), ("2", 12), ("3", 24)):
        pred = pricing[f"electricity_pricing_predicted_{col}"].to_numpy()[:-24]
        np.testing.assert_allclose(pred, np.roll(truth, -horizon)[:-24])

    source = (ROOT / "code" / "dataset.py").read_text(encoding="utf-8")
    used = [line for line in source.splitlines()
            if "_predicted_" in line and not line.strip().startswith("#")
            and "`" not in line]
    assert not used, f"pipeline reads a perfect-foresight column: {used}"


def test_shape_and_index(single):
    assert len(single) == HOURS
    assert single.index.name == "timestamp"
    assert single.index.is_monotonic_increasing
    assert single.isna().sum().sum() == 0


# ----------------------------------------------------------------- the data

def test_units_are_kw(single):
    """non_shiftable_load is kWh in the hour, so it is already kW."""
    raw = load_building(5)
    np.testing.assert_allclose(
        single["load_kw"].to_numpy(), raw["non_shiftable_load"].to_numpy()
    )


def test_pv_is_sized_to_the_annual_load(single):
    assert single["pv_kw"].sum() == pytest.approx(single["load_kw"].sum(), rel=1e-6)


def test_explicit_pv_capacity_scales_linearly():
    a, b = build([5], pv_kwp=4.0), build([5], pv_kwp=8.0)
    np.testing.assert_allclose(b["pv_kw"].to_numpy(), 2 * a["pv_kw"].to_numpy())


def test_pv_only_during_daylight(single):
    by_hour = single.groupby("hour")["pv_kw"].max()
    assert by_hour.loc[0] == 0.0 and by_hour.loc[23] == 0.0
    assert by_hour.loc[12] > 0.0
    assert 10 <= int(by_hour.idxmax()) <= 14


def test_prices_are_time_of_use_and_selling_pays_less(single):
    assert single["price_buy"].nunique() > 1, "a flat tariff leaves no arbitrage"
    assert (single["price_sell"] < single["price_buy"]).all()
    assert single["price_sell"].iloc[0] == pytest.approx(
        SELL_RATIO * single["price_buy"].min()
    )


def test_weekend_flag_tracks_the_calendar(single):
    weekday = single.index.weekday
    np.testing.assert_array_equal(
        single["is_weekend"].to_numpy(), (weekday >= 5).astype(int)
    )
    assert single["is_weekend"].sum() > 0


def test_day_type_alignment_is_verified_not_assumed():
    """make_index raises rather than silently mislabelling weekends."""
    raw = load_building(5)
    make_index(raw["day_type"], raw["hour"])          # the real one passes
    with pytest.raises(ValueError):
        make_index(raw["day_type"], raw["hour"] * 0)  # pretend nothing rolls over


# ---------------------------------------------------------------- forecasts

def test_forecasts_look_ahead_by_k_hours(single):
    """pv_fc_k must correlate best with pv shifted k hours, not with the present."""
    pv = single["pv_kw"].to_numpy()
    for k in (1, 3, 6):
        fc = single[f"pv_fc_{k}"].to_numpy()[:-K_FORECAST]
        future = np.roll(pv, -k)[:-K_FORECAST]
        now = pv[:-K_FORECAST]
        assert np.corrcoef(fc, future)[0, 1] > np.corrcoef(fc, now)[0, 1]


def test_forecasts_are_not_perfect(single):
    """A noiseless forecast would make the ablation meaningless."""
    pv = single["pv_kw"].to_numpy()
    fc = single["pv_fc_1"].to_numpy()[:-K_FORECAST]
    assert not np.allclose(fc, np.roll(pv, -1)[:-K_FORECAST])


def test_forecasts_are_non_negative(single):
    for k in range(1, K_FORECAST + 1):
        assert (single[f"pv_fc_{k}"] >= 0).all()
        assert (single[f"load_fc_{k}"] >= 0).all()


# -------------------------------------------------------------------- split

def test_split_rule_is_by_day_of_month(single):
    dom = single.index.day
    assert set(single.loc[dom <= 20, "split"]) == {"train"}
    assert set(single.loc[dom >= 27, "split"]) == {"test"}
    assert set(single.loc[(dom >= 23) & (dom <= 25), "split"]) == {"val"}


def test_every_day_belongs_to_exactly_one_split(single):
    """An episode is one day, so a day must never straddle two splits."""
    per_day = single.groupby(single.index.normalize())["split"].nunique()
    assert (per_day == 1).all()


def test_buffer_days_separate_the_splits_within_a_month(single):
    """Inside a month, train never sits next to val or test.

    (Across a month boundary 31 -> 1 is test -> train by construction; that is
    fine because episodes are whole days and never span the two.)
    """
    daily = single.groupby(single.index.normalize())["split"].first()
    same_month = daily.index.to_series().dt.month.diff().fillna(0) == 0
    pairs = {
        tuple(sorted((a, b)))
        for a, b, keep in zip(daily, daily[1:], same_month[1:])
        if keep and a != b
    }
    assert ("test", "train") not in pairs
    assert ("train", "val") not in pairs


# ----------------------------------------------------------------- district

def test_district_load_is_the_sum_of_the_buildings(district):
    total = sum(load_building(n)["non_shiftable_load"].to_numpy() for n in range(1, 18))
    np.testing.assert_allclose(district["load_kw"].to_numpy(), total)


def test_district_is_bigger_but_the_same_problem(single, district):
    assert district["load_kw"].sum() > 10 * single["load_kw"].sum()
    # diversity: 17 homes do not all peak at the same minute
    individual_peaks = sum(load_building(n)["non_shiftable_load"].max() for n in range(1, 18))
    assert district["load_kw"].max() < individual_peaks


def test_sizing_scales_with_the_site(single, district):
    s, d = sizing(single), sizing(district)
    assert d["CAP_KWH"] > s["CAP_KWH"] and d["P_MAX"] > s["P_MAX"]
    for cfg in (s, d):
        assert cfg["GRID_IMPORT_CAP"] < cfg["peak_load_kw"], "cap must actually bind"
        assert cfg["CAP_KWH"] > 0 and cfg["PV_KWP"] > 0


def test_check_rejects_a_broken_frame(single):
    broken = single.copy()
    broken.loc[broken.index[:20], "load_kw"] = 0.0
    with pytest.raises(AssertionError):
        check(broken)


# ------------------------------------------------------------- written files

@pytest.mark.parametrize("name", ["one_building", "all_17_buildings"])
def test_written_files_are_loadable(name):
    path = DATA / f"{name}.csv"
    if not path.exists():
        pytest.skip("run python code/dataset.py first")
    df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    assert list(df.columns) == EXPECTED_COLUMNS
    assert len(df) == HOURS
    cfg = json.loads((DATA / f"{name}_config.json").read_text())
    assert cfg["CAP_KWH"] > 0 and cfg["P_MAX"] > 0
