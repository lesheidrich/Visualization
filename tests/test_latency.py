"""Change add-tail-latency: `uv run latency` tables and plots from sample rows.

Expected values are literal, derived by hand in the comments. t(2) = 4.302653. On 100, 100, 400 the
mean is 200, the SD 173.2051, so t half width = 4.302653 * 173.2051 / sqrt(3) = 430.2653. Resampled
means of three draws have P(all 100) = 8/27 > 2.5% and P(all 400) = 1/27 > 2.5%, so the percentile
bootstrap is exactly [100, 400]."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba

from audit_support import read_csv, run_main, write_run
from src import cli, latency
from src.ci import T_METHOD, CI_METHOD, bootstrap_ci, cell_seed
from src.config import load_config
from src.utils import PlainLogFormatter

MB1 = "mb1_rawNoFinalize"
MB2 = "mb2_rawFinalize"
BANDS = {"95% t interval of reruns": "with 95% t-interval bands across reruns",
         "95% percentile bootstrap of reruns": "with 95% percentile-bootstrap interval bands across reruns"}
ROOT = Path(__file__).parents[1]
RAW3 = ROOT / "docs" / "raw3.csv"
P = ("p50", "p90", "p95", "p99", "p99_9", "p99_99", "p100")
BASE_VALUES = (100, 110, 120, 130, 140, 150, 160)
TEN = [1, 2, 3.5, 5, 9, 11, 14, 17, 23, 31]  # Ten distinct reruns: the resampled CI depends on seed and order.


def row(strategy="1a", threads=1, rerun="01", values=BASE_VALUES, unit="ns/op", benchmark=MB1, mode="sample", **extra):
    return {"strategy": strategy, "rerun": rerun, "benchmark_short": benchmark, "mode": mode,
            "threads_blobshuffle": str(threads), "score": "1", "score_unit": unit,
            **{p: str(v) for p, v in zip(P, values)}, **extra}


def group(strategy, threads, scale_by_rerun, **kw):
    """One row per rerun; each percentile is its base value times that rerun's scale."""
    return [row(strategy, threads, f"{i + 1:02d}", tuple(v * s for v in BASE_VALUES), **kw)
            for i, s in enumerate(scale_by_rerun)]


def run(tmp_path, monkeypatch, capsys, rows, method=None, benchmarks=(MB1,), formats=("png",)):
    """Return (exit code, folder, warnings, {stem: figure}, stderr)."""
    figures = {}
    real = latency.save_figure

    def spy(fig, stem, config):
        figures[Path(stem).name] = fig
        return real(fig, stem, config)

    monkeypatch.setattr(latency, "save_figure", spy)
    place = tmp_path / (method or "default")
    place.mkdir()
    path = write_run(place, rows, benchmarks=benchmarks, ci_method=method, formats=formats)
    code, _, messages, stderr = run_main(cli.latency_main, path, capsys)
    out = place / "out"
    folders = list(out.iterdir()) if out.exists() else []
    return code, folders[0] if folders else None, messages, figures, stderr


def bands(ax):
    return [c for c in ax.collections if isinstance(c, PolyCollection)]


def band_ends(band):
    """(x, low, high) of a fill_between polygon."""
    vertices = band.get_paths()[0].vertices
    result = {}
    for x, y in vertices:
        result.setdefault(round(float(x), 6), []).append(float(y))
    return {x: (min(ys), max(ys)) for x, ys in result.items()}


# ------------------------------------------------------------------------ unit: reading rows


@pytest.mark.parametrize("unit, value, expected", [("ns/op", 174, 174), ("us/op", 0.174, 174),
                                                   ("µs/op", 0.174, 174), ("ms/op", 0.000174, 174),
                                                   ("s/op", 1.74e-7, 174)])
def test_spec_unit_conversion(config, unit, value, expected):
    frame = pd.DataFrame([row(values=(value,) * 7, unit=unit)])
    out = latency.normalize_sample(frame, config)
    assert out["p50"].iloc[0] == pytest.approx(expected)
    assert out["latency_unit"].iloc[0] == "ns/op" and out["original_score_unit"].iloc[0] == unit


def test_spec_unsupported_unit_names_the_row(config):
    with pytest.raises(ValueError, match=r"Unsupported score_unit at ledger row\(s\) \[2\]"):
        latency.normalize_sample(pd.DataFrame([row(unit="ops/s")]), config)


def test_spec_decreasing_percentiles_warn_and_keep_numbers(config):
    frame = pd.DataFrame([row(values=(100, 200, 150, 300, 400, 500, 600))])
    with pytest.warns(UserWarning, match=r"Percentiles decrease at ledger row\(s\) \[2\]"):
        out = latency.normalize_sample(frame, config)
    assert out["p95"].iloc[0] == 150


@pytest.mark.parametrize("bad", ["", "abc", "nan", "inf"])
def test_unit_bad_percentile_names_the_row(config, bad):
    rows = row()
    rows["p99"] = bad
    with pytest.raises(ValueError, match=r"Invalid p99 at ledger row\(s\) \[2\]"):
        latency.normalize_sample(pd.DataFrame([rows]), config)


def test_unit_negative_percentile_names_the_row(config):
    with pytest.raises(ValueError, match=r"p50 must be nonnegative at ledger row\(s\) \[2\]"):
        latency.normalize_sample(pd.DataFrame([row(values=(-1, 1, 1, 1, 1, 1, 1))]), config)


def test_unit_duplicates_name_the_rows(config):
    with pytest.raises(ValueError, match=r"Duplicate sample observations at ledger row\(s\) \[2, 3\]"):
        latency.normalize_sample(pd.DataFrame([row(), row()]), config)


def test_unit_missing_column(config):
    frame = pd.DataFrame([row()]).drop(columns="p99_99")
    with pytest.raises(ValueError, match=r"Missing ledger column\(s\): \['p99_99'\]"):
        latency.normalize_sample(frame, config)


def test_spec_throughput_rows_are_ignored(tmp_path, monkeypatch, capsys):
    rows = group("1a", 1, [1, 1, 4])
    bad = row("1a", 1, "01", mode="thrpt")
    bad["p50"] = "garbage"
    _, one, _, _, _ = run(tmp_path, monkeypatch, capsys, rows)
    _, two, _, _, _ = run(tmp_path, monkeypatch, capsys, rows + [bad], method="t")
    cols = [c for c in read_csv(one / f"latency_{MB1}_avg.csv") if c.startswith("p")]
    assert read_csv(one / f"latency_{MB1}_avg.csv")[cols].equals(read_csv(two / f"latency_{MB1}_avg.csv")[cols])


def test_spec_no_sample_rows(tmp_path, monkeypatch, capsys):
    code, folder, _, _, stderr = run(tmp_path, monkeypatch, capsys, [row(mode="thrpt")])
    assert code == 1 and folder is None and "No sample results for benchmark(s)" in stderr
    assert not (tmp_path / "default" / "out").exists()


def test_unit_excluded_strategy_is_gone_before_checks(tmp_path):
    from src.config import Config
    config = Config(tmp_path, tmp_path, benchmarks=(MB1,), exclude=("2null",))
    broken = row("2NULL ", 1)
    broken["p50"] = "garbage"
    out = latency.normalize_sample(pd.DataFrame([row("1a", 1), broken]), config)
    assert out["strategy"].tolist() == ["1a"]


# ------------------------------------------------------------------------ tables


def test_spec_literal_means_and_intervals(tmp_path, monkeypatch, capsys):
    rows = [row("1a", 1, f"{i + 1:02d}", (10, 20, 30, v, 50, 60, 70)) for i, v in enumerate((100, 100, 400))]
    _, folder, _, _, _ = run(tmp_path, monkeypatch, capsys, rows)
    table = read_csv(folder / f"latency_{MB1}_avg.csv")
    assert table.shape[0] == 1
    assert float(table.p99[0]) == 200
    assert (float(table.p99_ci_low[0]), float(table.p99_ci_high[0])) == (100, 400)
    assert (float(table.p99_t_low[0]), float(table.p99_t_high[0])) == pytest.approx((-230.2653, 630.2653), abs=1e-3)
    assert table.p50_t_low[0] == "" and table.p50_ci_high[0] == ""   # 10, 10, 10: no spread
    assert (int(table.n_reruns[0]), int(table.total_reruns[0])) == (3, 3)
    assert table.latency_unit[0] == "ns/op" and table.summary_kind[0] == "mean of reruns"
    assert table.contributing_reruns[0] == '["01", "02", "03"]'


def test_unit_table_columns_and_shape(tmp_path, monkeypatch, capsys):
    rows = group("1a", 1, [1, 2, 3]) + group("1a", 2, [1, 2, 3]) + group("base", 1, [1, 2, 3])
    _, folder, _, _, _ = run(tmp_path, monkeypatch, capsys, rows)
    table = read_csv(folder / f"latency_{MB1}_avg.csv")
    columns = table.columns.tolist()
    assert columns[:5] == ["benchmark_short", "strategy", "threads_blobshuffle", "n_reruns", "total_reruns"]
    assert columns[5:40] == [name for p in P for name in (p, f"{p}_t_low", f"{p}_t_high", f"{p}_ci_low", f"{p}_ci_high")]
    assert table[["strategy", "threads_blobshuffle"]].values.tolist() == [["base", "1"], ["1a", "1"], ["1a", "2"]]
    per_rerun = read_csv(folder / f"latency_{MB1}_r_all.csv")
    assert per_rerun.shape[0] == 9 and all(p in per_rerun for p in P)
    assert "threads_jmh" not in per_rerun and "p99_999" not in table and "p99_9999" not in table


def test_unit_seeds_are_per_percentile_and_row_order_free(config):
    rows = group("1a", 1, TEN)
    _, one = latency.prepare(pd.DataFrame(rows), config)
    _, two = latency.prepare(pd.DataFrame(rows[::-1]), config)
    expected = bootstrap_ci(np.array(TEN) * 130, seed=cell_seed(MB1, "1a", 1, "latency_p99"))
    assert (one.p99_ci_low[0], one.p99_ci_high[0]) == pytest.approx(expected)
    assert one.p99_ci_low[0] == two.p99_ci_low[0] and one.p99_ci_high[0] == two.p99_ci_high[0]
    assert one.p99_t_high[0] == two.p99_t_high[0]
    other = bootstrap_ci(np.array(TEN) * 130, seed=cell_seed(MB1, "1a", 1, "latency_p50"))
    assert other != expected    # the seed really matters here, so a wrong seed fails above


def test_spec_no_spread_blank_with_one_warning(tmp_path, monkeypatch, capsys):
    _, folder, messages, figures, _ = run(tmp_path, monkeypatch, capsys, group("1a", 1, [1, 1, 1]))
    table = read_csv(folder / f"latency_{MB1}_avg.csv")
    assert all(table[f"{p}_t_low"][0] == "" and table[f"{p}_ci_high"][0] == "" for p in P)
    found = [m for m in messages if m.startswith("No latency CI")]
    assert found == [f"No latency CI for {MB1}/1a/threads=1 at {', '.join(P)}: fewer than two reruns or no spread"]
    assert figures


def test_spec_missing_rerun(tmp_path, monkeypatch, capsys):
    rows = group("1a", 1, [1, 2, 3]) + group("1a", 2, [1, 2])
    _, folder, messages, _, _ = run(tmp_path, monkeypatch, capsys, rows)
    table = read_csv(folder / f"latency_{MB1}_avg.csv").set_index("threads_blobshuffle")
    assert (table.loc["2", "n_reruns"], table.loc["2", "total_reruns"]) == ("2", "3")
    assert f"{MB1}/1a_n02_r03/sample missing." in messages


def test_spec_tables_do_not_depend_on_the_method(tmp_path, monkeypatch, capsys):
    rows = group("1a", 1, [1, 2, 3])
    folders = [run(tmp_path, monkeypatch, capsys, rows, method=m)[1] for m in ("t", "resampled")]
    for name in (f"latency_{MB1}_avg.csv", f"latency_{MB1}_r_all.csv"):
        drop = lambda f: f.drop(columns=[c for c in f if "source_file" in c])
        pd.testing.assert_frame_equal(drop(read_csv(folders[0] / name)), drop(read_csv(folders[1] / name)))


# ------------------------------------------------------------------------ spectrum


def test_spec_files(tmp_path, monkeypatch, capsys):
    code, folder, _, _, _ = run(tmp_path, monkeypatch, capsys, group("1a", 1, [1, 2, 3]))
    assert code == 0 and folder.name.endswith("_latency")
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        [f"latency_{MB1}_r_all.csv", f"latency_{MB1}_avg.csv", f"latency_{MB1}_spectrum.png", f"latency_{MB1}_percentiles.png",
         f"latency_{MB1}_ecdf.png"])


def test_spec_positions_and_values(tmp_path, monkeypatch, capsys):
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, group("1a", 1, [1, 2, 3]))
    ax = figures[f"latency_{MB1}_spectrum"].axes[0]
    line = ax.get_lines()[0]
    assert line.get_xdata() == pytest.approx((0.30103, 1, 1.30103, 2, 3), abs=1e-4)
    assert line.get_ydata() == pytest.approx([2 * v for v in BASE_VALUES[:5]])     # mean of scales 1, 2, 3 is 2
    assert [t.get_text() for t in ax.get_xticklabels()] == ["50", "90", "95", "99", "99.9"]
    assert ax.get_yscale() == "log" and ax.get_title() == "N = 1"


def test_spec_panels(tmp_path, monkeypatch, capsys):
    rows = group("base", 1, [1, 2, 3])
    for n in (1, 2, 4, 6, 8):
        rows += group("1a", n, [1, 2, 3])
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    fig = figures[f"latency_{MB1}_spectrum"]
    axes = fig.axes
    assert [a.get_title() for a in axes] == ["N = 1", "N = 2", "N = 4", "N = 6", "N = 8"]
    assert [len(a.get_lines()) for a in axes] == [2, 1, 1, 1, 1]
    assert axes[0].get_shared_y_axes().joined(axes[0], axes[4])
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["Base", "S1_A"]


# ------------------------------------------------------------------------ percentile vs N


def test_spec_vs_n_values(tmp_path, monkeypatch, capsys):
    rows = group("1a", 1, [1, 2, 3]) + group("1a", 2, [2, 4, 6])
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    axes = figures[f"latency_{MB1}_percentiles"].axes
    assert [a.get_title() for a in axes] == ["p50", "p95", "p99"]
    line = axes[1].get_lines()[0]
    assert list(line.get_xdata()) == [1, 2]
    assert line.get_ydata() == pytest.approx([240, 480])   # p95 base 120, means of scales are 2 and 4
    assert axes[0].get_lines()[0].get_ydata() == pytest.approx([200, 400])
    assert axes[2].get_lines()[0].get_ydata() == pytest.approx([260, 520])
    assert [t for t in axes[0].get_xticks()] == [1, 2]
    assert axes[0].get_yscale() == "log" and axes[0].get_shared_y_axes().joined(axes[0], axes[2])


def test_spec_base_is_marker_with_error_bar(tmp_path, monkeypatch, capsys):
    rows = [row("base", 1, f"{i + 1:02d}", (v,) * 7) for i, v in enumerate((100, 100, 400))]
    rows += group("1a", 1, [2, 2, 2.5]) + group("1a", 2, [2, 2, 2.5])
    # The lowest mean on the axis is Base's 200, so the bottom is 160 and a lower end of 100 is drawn there.
    for method, expected in (("t", (160, 630.2653)), ("resampled", (160, 400))):
        _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows, method=method)
        ax = figures[f"latency_{MB1}_percentiles"].axes[0]
        marker = next(c for c in ax.containers if len(c.lines[0].get_xdata()) == 1)
        assert list(marker.lines[0].get_xdata()) == [1] and marker.lines[0].get_ydata()[0] == 200
        assert to_rgba(marker.lines[0].get_color())[:3] == pytest.approx(to_rgba("#1f77b4")[:3])
        segment = marker.lines[2][0].get_segments()[0]
        assert float(segment[:, 1].max()) == pytest.approx(expected[1], abs=1e-3)
        assert float(segment[:, 1].min()) == pytest.approx(expected[0])
        assert len(bands(ax)) == 1       # 1a has a band; Base does not


# ------------------------------------------------------------------------ style


@pytest.mark.parametrize("stem", ["spectrum", "percentiles"])
def test_spec_line_alpha_one_band_alpha_low_in_strategy_colour(tmp_path, monkeypatch, capsys, stem):
    rows = group("1a", 1, [1, 2, 3]) + group("1a", 2, [1, 2, 3])
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    ax = figures[f"latency_{MB1}_{stem}"].axes[0]
    line = ax.get_lines()[0]
    assert line.get_alpha() == 1
    band = bands(ax)[0]
    assert band.get_alpha() == 0.3
    assert tuple(band.get_facecolor()[0][:3]) == pytest.approx(to_rgba(line.get_color())[:3])


def test_spec_bands_follow_the_method(tmp_path, monkeypatch, capsys):
    rows = [row("1a", n, f"{i + 1:02d}", (v * n,) * 7) for n in (1, 2) for i, v in enumerate((500, 500, 800))]
    # n=1: mean 600, SD 173.2051: t half 430.2653; resampled [500, 800]. n=2 doubles all of these.
    for method, title, low, high in (("t", T_METHOD, 169.7347, 1030.2653), ("resampled", CI_METHOD, 500, 800)):
        _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows, method=method)
        fig = figures[f"latency_{MB1}_percentiles"]
        assert BANDS[title] in fig._suptitle.get_text()
        ends = band_ends(bands(fig.axes[0])[0])
        bottom = fig.axes[0].get_ylim()[0]
        assert ends[1.0] == pytest.approx((max(low, bottom), high), abs=1e-3)
        spectrum = figures[f"latency_{MB1}_spectrum"]
        assert BANDS[title] in spectrum._suptitle.get_text()
        assert band_ends(bands(spectrum.axes[0])[0])[3.0] == pytest.approx((max(low, spectrum.axes[0].get_ylim()[0]), high), abs=1e-3)


def test_spec_no_interval_has_no_band_and_no_method_in_title(tmp_path, monkeypatch, capsys):
    rows = group("1a", 1, [1, 1, 1]) + group("1a", 2, [1, 1, 1])
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    for stem in ("spectrum", "percentiles"):
        fig = figures[f"latency_{MB1}_{stem}"]
        assert all(not bands(a) for a in fig.axes)
        assert "bands across reruns" not in fig._suptitle.get_text() and "latency percentile" in fig._suptitle.get_text()
        assert fig.axes[0].get_lines()


def test_unit_colours_follow_strategy_position(tmp_path, monkeypatch, capsys):
    rows = group("base", 1, [1, 2, 3]) + group("1a", 1, [1, 2, 3])
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    lines = figures[f"latency_{MB1}_spectrum"].axes[0].get_lines()
    assert to_rgba(lines[0].get_color())[:3] == pytest.approx(to_rgba("#1f77b4")[:3])
    assert to_rgba(lines[1].get_color())[:3] == pytest.approx(to_rgba("#ff7f0e")[:3])


def test_unit_colours_follow_config(tmp_path):
    from src.config import Config
    config = Config(tmp_path, tmp_path, benchmarks=(MB1,), figsize=(6, 3), dpi=40, colors={"1a": "#123456", "base": "#654321"})
    rows = group("base", 1, [1, 2, 3]) + group("1a", 1, [1, 2, 3]) + group("1a", 2, [1, 2, 3])
    _, averages = latency.prepare(pd.DataFrame(rows), config)
    spectrum = latency.render_spectrum(averages, config, MB1, strategies=["base", "1a"], threads=[1, 2])
    lines = spectrum.axes[0].get_lines()
    assert lines[0].get_color() == "#654321" and lines[1].get_color() == "#123456"
    assert to_rgba("#123456")[:3] == pytest.approx(tuple(bands(spectrum.axes[1])[0].get_facecolor()[0][:3]))
    assert [to_rgba(h.get_color()) for h in spectrum.legends[0].get_lines()] == [to_rgba("#654321"), to_rgba("#123456")]
    both = latency.render_percentiles(averages, config, MB1, strategies=["base", "1a"], threads=[1, 2])
    marker = both.axes[0].containers[0]
    assert to_rgba(marker.lines[0].get_color()) == to_rgba("#654321")
    assert [l for l in both.axes[0].get_lines() if l.get_linestyle() != "--"][-1].get_color() == "#123456"
    assert both.axes[0].get_lines()[-1].get_color() == "#654321"  # Base's dashed reference line, in Base's colour


def test_spec_lone_interval_draws_an_error_bar(tmp_path, monkeypatch, capsys):
    rows = [row("1a", n, f"{i + 1:02d}", (v,) * 7) for n, values in ((1, (5, 5, 5)), (2, (5, 5, 5)), (4, (2, 2, 5)), (6, (5, 5, 5)))
            for i, v in enumerate(values)]
    for method, high in (("t", 3 + 4.302653 * 3 ** 0.5 / 3 ** 0.5), ("resampled", 5)):
        _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows, method=method)
        fig = figures[f"latency_{MB1}_percentiles"]
        ax = fig.axes[0]
        assert not bands(ax)                       # no neighbour: no zero-width band
        bar = ax.containers[0]
        segment = bar.lines[2][0].get_segments()[0]
        assert float(segment[0, 0]) == 4 and float(segment[:, 1].max()) == pytest.approx(high, abs=1e-3)
        assert "bands across reruns" in fig._suptitle.get_text()


def test_unit_two_neighbours_are_a_band_and_a_lone_one_a_bar():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    nan = float("nan")
    drawn = latency._draw_interval(ax, [1, 2, 4, 6, 8], np.array([9.0, 9, 9, 9, 9]), np.array([8.0, 8, nan, 8, nan]),
                                   np.array([10.0, 10, nan, 10, nan]), "#123456")
    assert drawn
    assert sorted(band_ends(bands(ax)[0])) == [1.0, 2.0]
    assert [float(s[0, 0]) for s in ax.containers[0].lines[2][0].get_segments()] == [6.0]


def test_unit_nothing_known_draws_nothing():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    nan = float("nan")
    assert not latency._draw_interval(ax, [1, 2], np.array([9.0, 9]), np.array([nan, nan]), np.array([nan, nan]), "k")
    assert not bands(ax) and not ax.containers


@pytest.mark.parametrize("stem", ["spectrum", "percentiles"])
def test_spec_y_label_and_plain_ticks(tmp_path, monkeypatch, capsys, stem):
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, group("1a", 1, [1, 2, 3]))
    ax = figures[f"latency_{MB1}_{stem}"].axes[0]
    assert ax.get_ylabel() == "Log latency (ns/op)"
    formatter = ax.yaxis.get_major_formatter()
    assert isinstance(formatter, PlainLogFormatter) and formatter._num_to_string(1000.0, 1, 10000) == "1000"
    assert isinstance(ax.yaxis.get_minor_formatter(), PlainLogFormatter)


def test_spec_settings_must_agree_within_a_benchmark(config):
    rows = [row("1a", 1, "01", forks="5"), row("1a", 1, "02", forks="3")]
    with pytest.raises(ValueError, match="Incompatible settings in mb1_rawNoFinalize: forks"):
        latency.normalize_sample(pd.DataFrame(rows), config)


# ------------------------------------------------------------------------ log axis


def test_spec_limits(config):
    table = pd.DataFrame([{"p50": 100.0, "p50_t_low": 90.0, "p50_t_high": 1000.0, "p50_ci_low": 95.0, "p50_ci_high": 200.0}])
    assert latency.axis_limits(table, ("p50",), config) == pytest.approx((80, 1250))


def test_unit_limits_use_the_chosen_method(tmp_path):
    from src.config import Config
    config = Config(tmp_path, tmp_path, ci_method="resampled")
    table = pd.DataFrame([{"p50": 100.0, "p50_t_low": 90.0, "p50_t_high": 1000.0, "p50_ci_low": 95.0, "p50_ci_high": 200.0}])
    assert latency.axis_limits(table, ("p50",), config) == pytest.approx((80, 250))


def test_unit_limits_without_intervals(config):
    table = pd.DataFrame([{"p50": 100.0, "p50_t_low": np.nan, "p50_t_high": np.nan, "p50_ci_low": np.nan, "p50_ci_high": np.nan}])
    assert latency.axis_limits(table, ("p50",), config) == pytest.approx((80, 125))


def test_spec_lower_end_below_zero(tmp_path, monkeypatch, capsys):
    rows = [row("1a", n, f"{i + 1:02d}", (v,) * 7) for n in (1, 2) for i, v in enumerate((100, 100, 400))]
    _, folder, messages, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    ax = figures[f"latency_{MB1}_percentiles"].axes[0]
    assert ax.get_ylim() == pytest.approx((160, 630.2653 * 1.25), abs=1e-2)   # lowest mean 200 / 1.25
    assert band_ends(bands(ax)[0])[1.0] == pytest.approx((160, 630.2653), abs=1e-3)
    table = read_csv(folder / f"latency_{MB1}_avg.csv")
    assert float(table.p99_t_low[0]) == pytest.approx(-230.2653, abs=1e-3)
    tail = "drawn at the axis bottom, the table keeps the true value"
    assert messages.count(f"Latency band low end at or below zero for {MB1}/1a/threads=1 at p99: {tail}") == 1


def test_unit_resampled_has_no_low_end_warning(tmp_path, monkeypatch, capsys):
    rows = [row("1a", 1, f"{i + 1:02d}", (v,) * 7) for i, v in enumerate((100, 100, 400))]
    _, _, messages, _, _ = run(tmp_path, monkeypatch, capsys, rows, method="resampled")
    assert not [m for m in messages if m.startswith("Latency band")]


def test_spec_zero_mean_left_out_with_warning(tmp_path, monkeypatch, capsys):
    rows = [row("1a", 1, f"{i + 1:02d}", (0, 110, 120, 130, 140, 150, 160)) for i in range(3)]
    code, _, messages, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    assert code == 0
    assert f"Zero p50 mean left out of the log plot for {MB1}/1a/threads=1" in messages
    data = figures[f"latency_{MB1}_spectrum"].axes[0].get_lines()[0].get_ydata()
    assert np.isnan(data[0]) and data[1] == 110


def test_spec_p100_stays_out_of_the_plot(tmp_path, monkeypatch, capsys):
    rows = [row("1a", n, f"{i + 1:02d}", (100, 110, 120, 130, 140, 150, v)) for n in (1, 2)
            for i, v in enumerate((200, 200, 90000))]
    _, folder, messages, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    ax = figures[f"latency_{MB1}_spectrum"].axes[0]
    assert ax.get_ylim() == pytest.approx((80, 175))     # 100 / 1.25 and 140 * 1.25: no group's p99_99 or p100
    assert len(ax.get_lines()[0].get_ydata()) == 5 and not bands(ax)
    assert not [m for m in messages if "p100" in m and "band" in m and "ECDF" not in m]
    table = read_csv(folder / f"latency_{MB1}_avg.csv").iloc[0]
    # 200, 200, 90000: mean 30133.33, SD = 89800 / sqrt(3), half = 4.302653 * 89800 / 3 = 128792.74
    assert float(table.p100) == pytest.approx(30133.33, abs=0.01)
    assert float(table.p100_t_low) == pytest.approx(-98659.41, abs=0.01)
    assert (float(table.p100_ci_low), float(table.p100_ci_high)) == (200, 90000)


@pytest.mark.parametrize("column", ["p50", "p90", "p95", "p99", "p99_9"])
def test_spec_every_drawn_percentile_warns(config, column):
    empty = {f"{p}_{k}": np.nan for p in P for k in ("t_low", "t_high", "ci_low", "ci_high")}
    zero = pd.DataFrame([{"strategy": "1a", "threads_blobshuffle": 1, **{p: 1.0 for p in P}, column: 0.0, **empty}])
    with pytest.warns(UserWarning, match=f"Zero {column} mean left out"):
        latency.warn_unplottable(zero, MB1, config)
    low = pd.DataFrame([{"strategy": "1a", "threads_blobshuffle": 1, **{p: 1.0 for p in P}, **empty, f"{column}_t_low": -1.0}])
    with pytest.warns(UserWarning, match=f"at or below zero for {MB1}/1a/threads=1 at {column}:"):
        latency.warn_unplottable(low, MB1, config)


def test_spec_spectrum_ends_at_99_9(tmp_path, monkeypatch, capsys):
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, group("1a", 1, [1, 2, 3]))
    ax = figures[f"latency_{MB1}_spectrum"].axes[0]
    assert list(ax.get_xticks()) == pytest.approx([0.30103, 1, 1.30103, 2, 3], abs=1e-4)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["50", "90", "95", "99", "99.9"]
    assert tuple(latency.SPECTRUM) == ("p50", "p90", "p95", "p99", "p99_9")
    assert max(max(line.get_xdata()) for line in ax.get_lines()) == pytest.approx(3)   # nothing at x = 4
    assert ax.get_xlim()[1] < 4


def test_spec_p99_99_stays_out_of_the_plot(tmp_path, monkeypatch, capsys):
    rows = [row("1a", n, f"{i + 1:02d}", (100, 110, 120, 130, 140, v, 90000)) for n in (1, 2)
            for i, v in enumerate((150, 150, 80000))]
    _, folder, messages, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    ax = figures[f"latency_{MB1}_spectrum"].axes[0]
    assert ax.get_ylim() == pytest.approx((80, 175))     # a huge p99_99 does not raise the top
    assert len(ax.get_lines()[0].get_ydata()) == 5 and not bands(ax)
    assert not [m for m in messages if "p99_99" in m and not m.startswith("ECDF")]   # the spectrum stays silent
    table = read_csv(folder / f"latency_{MB1}_avg.csv").iloc[0]
    assert float(table.p99_99) == pytest.approx((150 + 150 + 80000) / 3, abs=0.01)
    assert "p99_99_t_low" in table.index and "p99_99_ci_high" in table.index
    per_rerun = read_csv(folder / f"latency_{MB1}_r_all.csv")
    assert list(per_rerun.columns[per_rerun.columns.str.startswith("p")]) == list(P)


def test_spec_p99_99_alone_gives_no_plot_warning(config):
    empty = {f"{p}_{k}": np.nan for p in P for k in ("t_low", "t_high", "ci_low", "ci_high")}
    averages = pd.DataFrame([{"strategy": "1a", "threads_blobshuffle": 1, **{p: 1.0 for p in P}, "p99_99": 0.0,
                              **empty, "p99_99_t_low": -1.0, "p99_99_ci_low": -1.0}])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        latency.warn_unplottable(averages, MB1, config)


def test_unit_table_percentiles_keep_p99_99_in_order():
    assert latency.PERCENTILES == ("p50", "p90", "p95", "p99", "p99_9", "p99_99", "p100")


def test_spec_percentile_plot_limits_ignore_other_percentiles(tmp_path, monkeypatch, capsys):
    rows = [row("1a", n, "01", (10, 500, 100, 200, 9000, 9000, 90000)) for n in (1, 2)]
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    # Only p50, p95 and p99 count: 10 / 1.25 and 200 * 1.25.
    assert figures[f"latency_{MB1}_percentiles"].axes[0].get_ylim() == pytest.approx((8, 250))


def test_unit_zero_p100_gives_no_plot_warning(config):
    averages = pd.DataFrame([{"strategy": "1a", "threads_blobshuffle": 1, **{p: 1.0 for p in P}, "p100": 0.0,
                              **{f"{p}_{k}": np.nan for p in P for k in ("t_low", "t_high", "ci_low", "ci_high")}}])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        latency.warn_unplottable(averages, MB1, config)


def test_unit_all_zero_still_draws(tmp_path, monkeypatch, capsys):
    rows = [row("1a", 1, f"{i + 1:02d}", (0,) * 7) for i in range(3)]
    code, folder, _, _, _ = run(tmp_path, monkeypatch, capsys, rows)
    assert code == 0 and (folder / f"latency_{MB1}_spectrum.png").is_file()


# ------------------------------------------------------------------------ ECDF plot

ECDF = f"latency_{MB1}_ecdf"
ECDF_POINTS = [(100, 0.5), (120, 0.9), (130, 0.95), (150, 0.99), (200, 0.999), (300, 0.9999), (900, 1.0)]


def ecdf_rows(values=(100, 120, 130, 150, 200, 300, 900), strategy="1a", threads=1):
    return [row(strategy, threads, f"{i + 1:02d}", values) for i in range(3)]


def test_spec_ecdf_points(tmp_path, monkeypatch, capsys):
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, ecdf_rows())
    line = figures[ECDF].axes[0].get_lines()[0]
    assert line.get_xdata() == pytest.approx([x for x, _ in ECDF_POINTS])
    assert line.get_ydata() == pytest.approx([y for _, y in ECDF_POINTS])
    assert line.get_marker() == "o" and line.get_linestyle() == "-"       # straight segments, markers, no smoothing


def test_unit_ecdf_points_are_means_of_reruns(tmp_path, monkeypatch, capsys):
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, group("1a", 1, [1, 2, 3]))
    line = figures[ECDF].axes[0].get_lines()[0]
    assert line.get_xdata() == pytest.approx([2 * v for v in BASE_VALUES])     # mean of scales 1, 2, 3 is 2
    assert list(line.get_ydata()) == [0.5, 0.9, 0.95, 0.99, 0.999, 0.9999, 1.0]


def test_unit_ecdf_ignores_the_two_extra_ledger_percentiles(tmp_path, monkeypatch, capsys):
    rows = [{**r, "p99_999": "9999999", "p99_9999": "9999999"} for r in ecdf_rows()]
    _, folder, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    line = figures[ECDF].axes[0].get_lines()[0]
    assert len(line.get_xdata()) == 7 and max(line.get_xdata()) == 900
    assert tuple(latency.ECDF_FRACTIONS) == latency.PERCENTILES
    assert "p99_999" not in read_csv(folder / f"latency_{MB1}_avg.csv")


def test_spec_ecdf_linear_axes(tmp_path, monkeypatch, capsys):
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, ecdf_rows())
    ax = figures[ECDF].axes[0]
    assert ax.get_xscale() == "linear" and ax.get_yscale() == "linear"
    assert ax.get_ylim() == (0.5, 1.0)


def test_unit_ecdf_ticks_and_labels(tmp_path, monkeypatch, capsys):
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, ecdf_rows())
    fig = figures[ECDF]
    ax = fig.axes[0]
    assert list(ax.get_yticks()) == pytest.approx([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    assert [t.get_text() for t in ax.get_yticklabels()] == ["50", "60", "70", "80", "90", "100"]
    assert ax.get_ylabel() == "Percentile" and ax.get_xlabel() == "Latency (ns/op)"
    assert fig.texts == [fig._suptitle] and not ax.texts                  # no notes on the plot


def test_unit_ecdf_panels_share_axes_and_follow_the_spectrum(tmp_path, monkeypatch, capsys):
    rows = group("base", 1, [1, 2, 3])
    for n in (1, 2, 4):
        rows += group("1a", n, [1, 2, 3])
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    fig, spectrum = figures[ECDF], figures[f"latency_{MB1}_spectrum"]
    assert [a.get_title() for a in fig.axes] == ["N = 1", "N = 2", "N = 4"]
    assert [len(a.get_lines()) for a in fig.axes] == [2, 1, 1]
    assert fig.axes[0].get_shared_x_axes().joined(fig.axes[0], fig.axes[2])
    assert fig.axes[0].get_shared_y_axes().joined(fig.axes[0], fig.axes[2])
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["Base", "S1_A"]
    assert [to_rgba(h.get_color()) for h in fig.legends[0].get_lines()] == [
        to_rgba(h.get_color()) for h in spectrum.legends[0].get_lines()]
    assert [to_rgba(l.get_color()) for l in fig.axes[0].get_lines()] == [
        to_rgba(l.get_color()) for l in spectrum.axes[0].get_lines()]


def test_unit_ecdf_line_alpha_one_band_alpha_low_in_strategy_colour(tmp_path, monkeypatch, capsys):
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, group("1a", 1, [1, 2, 3]))
    ax = figures[ECDF].axes[0]
    line = ax.get_lines()[0]
    band = bands(ax)[0]
    assert line.get_alpha() == 1 and band.get_alpha() == pytest.approx(0.3)
    assert to_rgba(line.get_color())[:3] == pytest.approx(tuple(band.get_facecolor()[0][:3]))


def test_unit_ecdf_band_runs_sideways_with_the_chosen_method(tmp_path, monkeypatch, capsys):
    rows = [row("1a", 1, f"{i + 1:02d}", (v,) * 7) for i, v in enumerate((100, 100, 400))]
    for method, low, high, title in (("t", -230.2653, 630.2653, "95% t interval of reruns"),
                                     ("resampled", 100, 400, "95% percentile bootstrap of reruns")):
        _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows, method=method)
        fig = figures[ECDF]
        vertices = bands(fig.axes[0])[0].get_paths()[0].vertices
        assert float(vertices[:, 0].min()) == pytest.approx(max(low, 0), abs=1e-3)   # x is latency, drawn from zero
        assert float(vertices[:, 0].max()) == pytest.approx(high, abs=1e-3)
        assert set(np.round(vertices[:, 1], 6)) >= {0.5, 1.0}                       # y is the fraction
        assert fig._suptitle.get_text() == f"MB1 (without finalization) — latency ECDF\n{BANDS[title]}"


def test_unit_ecdf_band_pairs_each_fraction_with_its_own_interval(tmp_path, monkeypatch, capsys):
    # Every percentile gets a different spread, so a band paired with the wrong fraction would show.
    spreads = (10, 20, 40, 80, 160, 320, 640)
    rows = [row("1a", 1, f"{i + 1:02d}", tuple(1000 + 100 * k + sign * d for k, d in enumerate(spreads)))
            for i, sign in enumerate((-1, 0, 1))]
    for method in ("t", "resampled"):
        _, folder, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows, method=method)
        avg = read_csv(folder / f"latency_{MB1}_avg.csv").iloc[0]
        low_col, high_col = ("t_low", "t_high") if method == "t" else ("ci_low", "ci_high")
        vertices = bands(figures[ECDF].axes[0])[0].get_paths()[0].vertices
        for column, fraction in latency.ECDF_FRACTIONS.items():
            at = vertices[np.isclose(vertices[:, 1], fraction, rtol=0, atol=1e-12)][:, 0]
            low, high = float(avg[f"{column}_{low_col}"]), float(avg[f"{column}_{high_col}"])
            assert low < high
            assert float(at.min()) == pytest.approx(max(low, 0), rel=1e-9), (method, column)
            assert float(at.max()) == pytest.approx(high, rel=1e-9), (method, column)


def test_unit_cli_help_names_the_ecdf_plot():
    assert "ECDF" in cli.COMMANDS["latency"]


def test_spec_ecdf_no_interval_has_no_band_and_no_method_in_title(tmp_path, monkeypatch, capsys):
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, group("1a", 1, [1, 1, 1]))
    fig = figures[ECDF]
    assert not bands(fig.axes[0]) and not fig.axes[0].containers
    assert fig._suptitle.get_text() == f"MB1 (without finalization) — latency ECDF"
    assert len(fig.axes[0].get_lines()) == 1


def test_spec_ecdf_lone_interval_draws_a_horizontal_error_bar(tmp_path, monkeypatch, capsys):
    # Percentiles p50 and p99 alone have spread: neighbours have none, so each is a lone error bar.
    rows = [row("1a", 1, f"{i + 1:02d}", (a, 120, 130, b, 200, 300, 900)) for i, (a, b) in
            enumerate(((100, 150), (100, 150), (400, 450)))]
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows, method="resampled")
    fig = figures[ECDF]
    ax = fig.axes[0]
    assert not bands(ax)
    segments = [s for s in ax.containers[0].lines[2][0].get_segments()]
    assert sorted((float(s[0, 1]), float(s[0, 0]), float(s[1, 0])) for s in segments) == [
        (0.5, 100.0, 400.0), (0.99, 150.0, 450.0)]
    assert "bands across reruns" in fig._suptitle.get_text()


def test_unit_ecdf_two_neighbours_are_a_band_and_a_lone_one_a_bar():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    nan = float("nan")
    drawn = latency._draw_interval_sideways(ax, [0.5, 0.9, 0.95, 0.99], np.array([9.0, 9, 9, 9]),
                                            np.array([8.0, 8, nan, nan]), np.array([10.0, 10, nan, nan]), "#123456")
    assert drawn
    assert sorted(set(np.round(bands(ax)[0].get_paths()[0].vertices[:, 1], 6))) == [0.5, 0.9]
    assert not ax.containers
    drawn = latency._draw_interval_sideways(ax, [0.5, 0.9, 0.95], np.array([9.0, 9, 9]),
                                            np.array([nan, 8, nan]), np.array([nan, 10, nan]), "#123456")
    assert drawn and [float(s[0, 1]) for s in ax.containers[0].lines[2][0].get_segments()] == [0.9]


def test_unit_ecdf_nothing_known_draws_nothing():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    nan = float("nan")
    assert not latency._draw_interval_sideways(ax, [0.5, 0.9], np.array([9.0, 9]), np.array([nan, nan]),
                                               np.array([nan, nan]), "k")
    assert not bands(ax) and not ax.containers


def _averages(means, lows=None, highs=None, config_method="t"):
    empty = {f"{p}_{k}": np.nan for p in P for k in ("t_low", "t_high", "ci_low", "ci_high")}
    record = {"strategy": "1a", "threads_blobshuffle": 1, **dict(zip(P, means)), **empty}
    for p, low, high in zip(P, lows or [np.nan] * 7, highs or [np.nan] * 7):
        record[f"{p}_{config_method}_low"], record[f"{p}_{config_method}_high"] = low, high
    return pd.DataFrame([record])


def test_spec_ecdf_limits(config):
    means = (100, 200, 300, 400, 500, 600, 1100)
    assert latency.ecdf_limits(_averages(means), config) == pytest.approx((50, 1150))


def test_unit_ecdf_limits_ignore_interval_ends(config):
    # Owner 2026-11-15: the axis fits the lines; a low end of -50 or an upper end of 1000 does not widen it.
    means = (100, 200, 300, 400, 500, 600, 700)
    lows, highs = [-50] + [np.nan] * 6, [np.nan] * 6 + [1000]
    assert latency.ecdf_limits(_averages(means, lows, highs), config) == pytest.approx((70, 730))
    resampled = Config_with(config, "resampled")
    assert latency.ecdf_limits(_averages(means, lows, highs, "ci"), resampled) == pytest.approx((70, 730))


def test_unit_ecdf_limits_stop_at_zero(config):
    assert latency.ecdf_limits(_averages((0, 10, 20, 30, 40, 50, 100)), config) == pytest.approx((0, 105))


def test_feature_ecdf_axis_fits_the_lines_on_wide_intervals(tmp_path, monkeypatch, capsys):
    # p100 varies wildly across reruns, so its t upper end is far past every mean; the axis ignores it.
    rows = [row("1a", 1, f"{i + 1:02d}", (100, 120, 130, 150, 200, 300, top)) for i, top in enumerate((400, 500, 4000))]
    _, folder, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    avg = read_csv(folder / f"latency_{MB1}_avg.csv").iloc[0]
    assert float(avg["p100_t_high"]) > 5000
    mean_top = (400 + 500 + 4000) / 3
    left, right = figures[ECDF].axes[0].get_xlim()
    assert right == pytest.approx(mean_top + 0.05 * (mean_top - 100))
    assert left == pytest.approx(100 - 0.05 * (mean_top - 100))


def test_unit_ecdf_limits_with_one_value_do_not_collapse(config):
    left, right = latency.ecdf_limits(_averages((100,) * 7), config)
    assert (left, right) == pytest.approx((95, 105))
    assert latency.ecdf_limits(_averages((0,) * 7), config) == pytest.approx((0, 1))


def test_unit_ecdf_figure_x_limits(tmp_path, monkeypatch, capsys):
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, ecdf_rows((100, 120, 130, 150, 200, 300, 1100)))
    assert figures[ECDF].axes[0].get_xlim() == pytest.approx((50, 1150))


def Config_with(config, method):
    import dataclasses
    return dataclasses.replace(config, ci_method=method)


def test_spec_ecdf_lower_end_below_zero_drawn_at_zero_with_one_warning(tmp_path, monkeypatch, capsys):
    rows = [row("1a", 1, f"{i + 1:02d}", (v,) * 7) for i, v in enumerate((100, 100, 400))]
    _, folder, messages, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    found = [m for m in messages if m.startswith("ECDF latency low end below zero")]
    assert len(found) == 7                                         # one per percentile of the group
    assert found[3] == (f"ECDF latency low end below zero for {MB1}/1a/threads=1 at p99: "
                        "drawn at zero, the table keeps the true value")
    assert len(set(found)) == 7
    vertices = bands(figures[ECDF].axes[0])[0].get_paths()[0].vertices
    assert float(vertices[:, 0].min()) == 0
    assert figures[ECDF].axes[0].get_xlim() == pytest.approx((190, 210))  # axis fits the means; band cut off
    assert float(read_csv(folder / f"latency_{MB1}_avg.csv").p99_t_low[0]) == pytest.approx(-230.2653, abs=1e-3)


def test_unit_ecdf_no_warning_when_low_end_is_not_below_zero(tmp_path, monkeypatch, capsys):
    rows = [row("1a", 1, f"{i + 1:02d}", (v,) * 7) for i, v in enumerate((100, 100, 400))]
    _, _, messages, _, _ = run(tmp_path, monkeypatch, capsys, rows, method="resampled")
    assert not [m for m in messages if m.startswith("ECDF")]


def test_unit_ecdf_zero_mean_is_drawn_at_zero(tmp_path, monkeypatch, capsys):
    rows = ecdf_rows((0, 120, 130, 150, 200, 300, 900))
    code, _, messages, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    assert code == 0 and figures[ECDF].axes[0].get_lines()[0].get_xdata()[0] == 0
    assert figures[ECDF].axes[0].get_xlim()[0] == 0


def test_unit_ecdf_all_zero_still_draws(tmp_path, monkeypatch, capsys):
    rows = [row("1a", 1, f"{i + 1:02d}", (0,) * 7) for i in range(3)]
    code, folder, _, _, _ = run(tmp_path, monkeypatch, capsys, rows)
    assert code == 0 and (folder / f"{ECDF}.png").is_file()


def test_unit_ecdf_formats_follow_config(tmp_path, monkeypatch, capsys):
    _, folder, _, _, _ = run(tmp_path, monkeypatch, capsys, ecdf_rows(), formats=("png", "pdf"))
    assert {f"{ECDF}.png", f"{ECDF}.pdf"} <= {p.name for p in folder.iterdir()}


def test_integration_ecdf_is_saved_in_the_run_paths(tmp_path):
    from src.config import Config
    pd.DataFrame(ecdf_rows()).to_csv(tmp_path / "ledger.csv", index=False)
    config = Config(tmp_path / "ledger.csv", tmp_path / "out", benchmarks=(MB1,), figsize=(5, 3), dpi=40)
    names = [p.name for p in latency.run(config)]
    assert names == [f"latency_{MB1}_r_all.csv", f"latency_{MB1}_avg.csv", f"latency_{MB1}_spectrum.png",
                     f"latency_{MB1}_percentiles.png", f"{ECDF}.png"]


def _drawn(fig):
    """Everything a figure draws: line data (Base's dashed reference line left out) and band vertices, per axes."""
    return [([(l.get_xdata().tolist(), l.get_ydata().tolist()) for l in ax.get_lines() if l.get_linestyle() != "--"],
             [b.get_paths()[0].vertices.tolist() for b in bands(ax)], ax.get_ylim(), ax.get_title())
            for ax in fig.axes], fig._suptitle.get_text()


def test_spec_other_outputs_unchanged(tmp_path, monkeypatch, capsys):
    """Tables are byte-identical to what the table code alone writes, and the spectrum and percentile figures
    draw the same data as a direct call of their renderers (the ECDF step adds a file, nothing else)."""
    rows = group("base", 1, TEN) + group("1a", 1, TEN) + group("1a", 2, TEN)
    code, folder, _, figures, _ = run(tmp_path, monkeypatch, capsys, rows)
    config = load_config(tmp_path / "default" / "config.yaml")
    from src.utils import load_ledger, sorted_for_csv
    observations, averages = latency.prepare(load_ledger(config.ledger, config.delimiter), config)
    for name, table in ((f"latency_{MB1}_r_all.csv", observations), (f"latency_{MB1}_avg.csv", averages)):
        expected = tmp_path / f"expected_{name}"
        sorted_for_csv(table, config).to_csv(expected, index=False)
        assert (folder / name).read_bytes() == expected.read_bytes()
    strategies, threads = ["base", "1a"], [1, 2]
    for stem, render in (("spectrum", latency.render_spectrum), ("percentiles", latency.render_percentiles)):
        direct = render(averages, config, MB1, strategies=strategies, threads=threads)
        assert _drawn(figures[f"latency_{MB1}_{stem}"]) == _drawn(direct)


def test_unit_tables_have_the_same_columns_as_before(tmp_path, monkeypatch, capsys):
    _, folder, _, _, _ = run(tmp_path, monkeypatch, capsys, group("1a", 1, [1, 2, 3]))
    columns = read_csv(folder / f"latency_{MB1}_avg.csv").columns.tolist()
    assert len(columns) == 5 + 35 + 8 and not [c for c in columns if "ecdf" in c or "fraction" in c]
    assert read_csv(folder / f"latency_{MB1}_r_all.csv").columns.tolist()[:4] == [
        "benchmark_short", "strategy", "strategy_original", "threads_blobshuffle"]


def test_unit_spectrum_and_percentiles_keep_their_data(tmp_path, monkeypatch, capsys):
    _, _, _, figures, _ = run(tmp_path, monkeypatch, capsys, group("1a", 1, [1, 2, 3]))
    spectrum = figures[f"latency_{MB1}_spectrum"].axes[0]
    assert spectrum.get_yscale() == "log" and len(spectrum.get_lines()[0].get_ydata()) == 5
    assert spectrum.get_ylabel() == "Log latency (ns/op)"
    percentiles = figures[f"latency_{MB1}_percentiles"].axes[0]
    assert percentiles.get_yscale() == "log" and percentiles.get_ylabel() == "Log latency (ns/op)"


@pytest.mark.skipif(not RAW3.exists(), reason="docs/raw3.csv is not in this clone")
def test_feature_ecdf_raw3(tmp_path):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "input": {"path": str(RAW3)}, "output": {"directory": "out", "formats": ["png"]},
        "strategies": {"exclude": ["2null"]}, "plot": {"figsize": [6, 3], "dpi": 40}}))
    config = load_config(tmp_path / "config.yaml")
    with pytest.warns(UserWarning):
        paths = latency.run(config)
    assert sorted(p.name for p in paths if p.name.endswith("_ecdf.png")) == [
        f"latency_{MB1}_ecdf.png", f"latency_{MB2}_ecdf.png"]
    assert all(p.stat().st_size > 0 for p in paths)


# ------------------------------------------------------------------------ command, help, docs


def test_unit_command_is_registered():
    assert "latency" in cli.COMMANDS
    project = (ROOT / "pyproject.toml").read_text()
    assert 'latency = "src.cli:latency_main"' in project


def test_integration_help_lists_latency(capsys):
    cli.help_main([])
    assert "uv run latency" in capsys.readouterr().out


def test_unit_readme_describes_it():
    text = re.sub(r"\s+", " ", (ROOT / "README.md").read_text())
    for phrase in ("uv run latency", "latency_<benchmark>_spectrum", "latency_<benchmark>_percentiles",
                   "latency_<benchmark>_ecdf", "alpha 0.3"):
        assert phrase in text


def test_unit_formats_follow_config(tmp_path, monkeypatch, capsys):
    _, folder, _, _, _ = run(tmp_path, monkeypatch, capsys, group("1a", 1, [1, 2, 3]), formats=("png", "pdf"))
    names = {p.name for p in folder.iterdir()}
    assert f"latency_{MB1}_spectrum.pdf" in names and f"latency_{MB1}_percentiles.png" in names


# ------------------------------------------------------------------------ feature, on the real format


@pytest.mark.skipif(not RAW3.exists(), reason="docs/raw3.csv is not in this clone")
def test_feature_raw3(tmp_path):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "input": {"path": str(RAW3)}, "output": {"directory": "out", "formats": ["png"]},
        "strategies": {"exclude": ["2null"]}, "plot": {"figsize": [6, 3], "dpi": 40}}))
    config = load_config(tmp_path / "config.yaml")
    with pytest.warns(UserWarning):
        paths = latency.run(config)
    assert len(paths) == 10
    table = pd.read_csv(next(p for p in paths if p.name == f"latency_{MB2}_avg.csv"), dtype={"strategy": str})
    # 8 strategies: base at N=1 and the 7 others at 5 thread counts.
    raw = pd.read_csv(RAW3, sep="\t", dtype=str, keep_default_na=False)
    assert table.shape[0] == 36 and set(table.n_reruns) == {raw["rerun"].nunique()} and "2null" not in set(table.strategy)
    source = raw[raw["mode"].eq("sample") & raw["benchmark_short"].eq(MB2) & raw["strategy"].eq("2a")
                 & raw["threads_blobshuffle"].eq("8")]
    mean = source["p99"].astype(float).mean() * 1e6
    cell = table[table.strategy.eq("2a") & table.threads_blobshuffle.eq(8)].p99.iloc[0]
    assert cell == pytest.approx(mean)
    assert (table.p50 <= table.p90).all() and (table.p99_99 <= table.p100).all()
