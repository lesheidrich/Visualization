"""Throughput rows' spread columns (p0..p100, stdev_agg_forks, stdevs, stdev_p99_est) are in ops/s like `score`.

Owner, 2026-11-15, after two unit audits: the per-rerun tables showed these in the ledger's unit
(ops/ms or ops/us) beside `score_unit` = ops/s; convert them with the score's factor.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from audit_support import run_main, write_run
from conftest import observation
from src import cli
from src.config import STRATEGY_LABELS as DEFAULT_LABELS
from src.utils import SPREAD_COLUMNS, normalize_throughput

ROOT = Path(__file__).resolve().parents[1]
RAW3 = ROOT / "docs" / "raw3.csv"
MB1 = "mb1_rawNoFinalize"
FACTORS = {"ops/s": 1, "ops/ms": 1_000, "ops/us": 1_000_000, "ops/µs": 1_000_000}


def spread_row(unit, scale=1.0, **extra):
    """One thrpt row whose numbers are 1/scale of the ops/ms values, in `unit`."""
    values = {"p0": 1.0, "p50": 2.0, "p90": 2.5, "p95": 3.0, "p99": 3.5, "p99_9": 4.0, "p99_99": 4.5,
              "p99_999": 5.0, "p99_9999": 5.5, "p100": 6.0, "stdev_agg_forks": 0.5, "stdev_p99_est": 0.75}
    row = observation(score=2.0 / scale, score_unit=unit,
                      **{k: repr(v / scale) for k, v in values.items()},
                      stdevs=json.dumps([0.25 / scale, 0.5 / scale]))
    row.update(extra)
    return row


def normalize(rows):
    return normalize_throughput(pd.DataFrame(rows), [MB1], DEFAULT_LABELS)


def test_unit_spread_columns_take_the_score_factor():
    frame = normalize([spread_row("ops/ms")])
    row = frame.iloc[0]
    assert row["score"] == pytest.approx(2000)
    assert row["p0"] == pytest.approx(1000) and row["p50"] == pytest.approx(2000)
    assert row["p100"] == pytest.approx(6000) and row["p99_9999"] == pytest.approx(5500)
    assert row["stdev_agg_forks"] == pytest.approx(500) and row["stdev_p99_est"] == pytest.approx(750)
    assert json.loads(row["stdevs"]) == pytest.approx([250, 500])


@pytest.mark.parametrize("unit, scale", [("ops/s", 1 / 1000), ("ops/ms", 1), ("ops/us", 1000), ("ops/µs", 1000)])
def test_unit_every_score_unit_gives_the_same_ops_per_second(unit, scale):
    row = normalize([spread_row(unit, scale)]).iloc[0]
    reference = normalize([spread_row("ops/ms")]).iloc[0]
    for column in SPREAD_COLUMNS:
        assert row[column] == pytest.approx(reference[column], rel=1e-12), column
    assert json.loads(row["stdevs"]) == pytest.approx(json.loads(reference["stdevs"]), rel=1e-12)
    assert row["score_unit"] == "ops/s" and row["original_score_unit"] == unit


def test_unit_rows_convert_with_their_own_factor():
    frame = normalize([spread_row("ops/ms", rerun="01"), spread_row("ops/us", 1000, rerun="02")])
    assert frame["p50"].tolist() == pytest.approx([2000, 2000])
    assert [json.loads(s) for s in frame["stdevs"]] == [pytest.approx([250, 500])] * 2


def test_unit_blank_and_missing_values_stay_blank():
    row = spread_row("ops/ms", p50="", stdevs="", stdev_agg_forks=np.nan)
    frame = normalize([row])
    assert pd.isna(frame.iloc[0]["p50"]) and pd.isna(frame.iloc[0]["stdev_agg_forks"])
    assert frame.iloc[0]["stdevs"] == ""
    assert frame.iloc[0]["p90"] == pytest.approx(2500)


def test_unit_absent_columns_are_fine():
    frame = normalize([observation(score=2, score_unit="ops/ms")])
    assert frame.iloc[0]["score"] == pytest.approx(2000)
    assert not set(SPREAD_COLUMNS) & set(frame.columns)


@pytest.mark.parametrize("column, value", [("p50", "abc"), ("stdev_agg_forks", "inf")])
def test_unit_malformed_spread_number_fails_with_the_row(column, value):
    with pytest.raises(ValueError, match=rf"Invalid {column} at ledger row\(s\) \[2\]"):
        normalize([spread_row("ops/ms", **{column: value})])


@pytest.mark.parametrize("value", ["[1, x]", "{\"a\": 1}", "[1, true]", "[1, NaN]", "1.5"])
def test_unit_malformed_stdevs_fails_with_the_row(value):
    with pytest.raises(ValueError, match=r"Invalid stdevs at ledger row\(s\) \[2\]: \[.*\]") as caught:
        normalize([spread_row("ops/ms", stdevs=value)])
    assert repr(value) in str(caught.value)  # the bad text is named


def test_unit_stdevs_keep_the_ledger_list_format():
    row = normalize([spread_row("ops/ms", stdevs="[0.25,0.5]")]).iloc[0]
    assert row["stdevs"] == "[250.0,500.0]"


def test_integration_per_rerun_tables_hold_spread_in_ops_per_second(tmp_path, capsys):
    rows = [spread_row("ops/ms", rerun=r) for r in ("01", "02")]
    rows += [spread_row("ops/us", 1000, strategy="1a", threads=2, rerun=r) for r in ("01", "02")]
    for command, part in ((cli.main, "thrpt"), (cli.speedup_main, "speedup")):
        place = tmp_path / part
        place.mkdir()
        code, paths, _, _ = run_main(command, write_run(place, rows), capsys)
        assert code == 0
        reruns = sorted(p for p in paths if p.endswith(".csv") and f"{part}_{MB1}_r" in p and "_r_all" not in p)
        assert len(reruns) == 2
        table = pd.read_csv(reruns[0])
        assert table["p50"].tolist() == pytest.approx([2000] * len(table))
        assert table["stdev_p99_est"].tolist() == pytest.approx([750] * len(table))
        assert [json.loads(s) for s in table["stdevs"]] == [pytest.approx([250, 500])] * len(table)


def _to_microseconds(source, target):
    """docs/raw3.csv with every thrpt-row rate in ops/us (÷1000); everything else unchanged."""
    frame = pd.read_csv(source, sep=None, engine="python", dtype=str, keep_default_na=False)
    thrpt = frame["mode"].eq("thrpt") & frame["score_unit"].eq("ops/ms")
    for column in ("score", "score_confidence_low", "score_confidence_high", "score_error", *SPREAD_COLUMNS):
        values = pd.to_numeric(frame.loc[thrpt, column].replace("", np.nan))
        frame.loc[thrpt, column] = [repr(v / 1000) if pd.notna(v) else "" for v in values]
    frame.loc[thrpt, "stdevs"] = [json.dumps([v / 1000 for v in json.loads(s)]) if s else ""
                                  for s in frame.loc[thrpt, "stdevs"]]
    frame.loc[thrpt, "score_unit"] = "ops/us"
    frame.to_csv(target, index=False)


@pytest.mark.skipif(not RAW3.exists(), reason="docs/raw3.csv is not in this clone")
def test_feature_raw3_in_ms_and_us_gives_the_same_per_rerun_tables(tmp_path):
    from src import thrpt
    from src.config import load_config

    _to_microseconds(RAW3, tmp_path / "raw3_us.csv")
    tables = {}
    for name, ledger in (("ms", RAW3), ("us", tmp_path / "raw3_us.csv")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.yaml").write_text(yaml.safe_dump({
            "input": {"path": str(ledger)}, "output": {"directory": "out", "formats": ["png"]},
            "strategies": {"exclude": ["2null"]}, "plot": {"figsize": [4, 3], "dpi": 30}}))
        paths = thrpt.run(load_config(tmp_path / name / "config.yaml"))
        tables[name] = pd.read_csv(next(p for p in paths if p.name == f"thrpt_{MB1}_r1.csv"))
    ms, us = tables["ms"], tables["us"]
    for column in ("score", *SPREAD_COLUMNS):
        assert ms[column].tolist() == pytest.approx(us[column].tolist(), rel=1e-9), column
    assert [json.loads(s) for s in ms["stdevs"]] == [pytest.approx(json.loads(s), rel=1e-9) for s in us["stdevs"]]
    # ms ledger: each spread value is the ledger's ops/ms value times 1000.
    ledger = pd.read_csv(RAW3, sep=None, engine="python")
    ledger["source_row"] = np.arange(len(ledger)) + 2
    by_row = ledger.set_index("source_row")
    for _, row in ms.iterrows():
        assert row["p50"] == pytest.approx(by_row.loc[row["source_row"], "p50"] * 1000, rel=1e-12)
        assert row["stdev_agg_forks"] == pytest.approx(by_row.loc[row["source_row"], "stdev_agg_forks"] * 1000,
                                                       rel=1e-12)
