"""Changes add-base-reference-line and add-latency-ecdf (3b): Base's dashed N = 1 line, and the ECDF figure shape.

Expected values are literal. The base rows of the latency tests have p50 100, p95 130, p99 150."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib.colors import to_rgba
from matplotlib.image import imread

from audit_support import run_main, write_run
from conftest import observation
from src import cli, latency, thrpt
from src.config import Config, load_config
from src.utils import load_ledger, sorted_for_csv

MB1 = "mb1_rawNoFinalize"
ROOT = Path(__file__).parents[1]
RAW3 = ROOT / "docs" / "raw3.csv"
P = ("p50", "p90", "p95", "p99", "p99_9", "p99_99", "p100")
BASE_LATENCY = (100, 110, 130, 150, 160, 170, 180)
BLUE, ORANGE = to_rgba("#1f77b4"), to_rgba("#ff7f0e")


# ------------------------------------------------------------------------ helpers


def dashed(ax):
    return [l for l in ax.get_lines() if l.get_linestyle() == "--"]


def conf(tmp_path, figsize=(5, 3), **kw):
    return Config(tmp_path / "ledger.csv", tmp_path / "out", benchmarks=(MB1,), figsize=figsize, dpi=40, **kw)


def thrpt_figure(config, rows, strategies, threads, stem="avg", rerun=None):
    frame = pd.DataFrame(rows)
    observations, averages = thrpt.prepare(frame, config)
    table = averages if stem == "avg" else observations[observations["rerun"].eq(rerun)]
    return thrpt.render(table, config, "t", strategies=strategies, threads=threads)


def sample_row(strategy, threads, rerun="01", values=BASE_LATENCY, **extra):
    return {"strategy": strategy, "rerun": rerun, "benchmark_short": MB1, "mode": "sample",
            "threads_blobshuffle": str(threads), "score": "1", "score_unit": "ns/op",
            **{p: str(v) for p, v in zip(P, values)}, **extra}


def latency_rows(with_base=True, other_threads=(1, 2, 4)):
    rows = []
    for rerun in ("01", "02", "03"):
        if with_base:
            rows.append(sample_row("base", 1, rerun))
        for n in other_threads:
            rows.append(sample_row("1a", n, rerun, tuple(v * n for v in BASE_LATENCY)))
    return rows


def latency_figures(tmp_path, monkeypatch, capsys, rows, **kw):
    figures = {}
    real = latency.save_figure

    def spy(fig, stem, config):
        figures[Path(stem).name] = fig
        return real(fig, stem, config)

    monkeypatch.setattr(latency, "save_figure", spy)
    path = write_run(tmp_path, rows, **kw)
    code, _, messages, _ = run_main(cli.latency_main, path, capsys)
    assert code == 0
    return figures, messages, tmp_path / "out"


def latency_render(tmp_path, rows, figsize=(5, 3), colors=None, strategies=None, threads=None, name="percentiles"):
    config = conf(tmp_path, figsize, colors=colors or {})
    _, averages = latency.prepare(pd.DataFrame(rows), config)
    strategies = strategies or sorted(set(averages["strategy"]), key=lambda s: s != "base")
    threads = threads or sorted(averages["threads_blobshuffle"].unique())
    render = {"percentiles": latency.render_percentiles, "spectrum": latency.render_spectrum,
              "ecdf": latency.render_ecdf}[name]
    return render(averages, config, MB1, strategies=strategies, threads=threads), config, averages


# ------------------------------------------------------------------------ throughput: unit


def three_strategy_rows():
    return [observation("base", r, 1, s) for r, s in (("1", 900), ("2", 1100))] + \
           [observation("1a", r, n, s * n) for n in (1, 2) for r, s in (("1", 500), ("2", 700))]


def test_spec_thrpt_mean_of_reruns_line(config):
    fig = thrpt_figure(config, [observation("base", "1", 1, 900), observation("base", "2", 1, 1100)], ["base"], [1])
    ax = fig.axes[0]
    (line,) = dashed(ax)
    assert list(line.get_ydata()) == [1000, 1000]
    assert line.get_alpha() == 0.6 and line.get_linestyle() == "--"
    assert to_rgba(line.get_color())[:3] == pytest.approx(BLUE[:3])
    assert list(line.get_xdata()) == [0, 1] and line.get_transform() == ax.get_yaxis_transform()  # whole x axis


def test_spec_thrpt_per_rerun_lines(config):
    rows = three_strategy_rows()
    for rerun, expected in (("1", 900), ("2", 1100)):
        fig = thrpt_figure(config, rows, ["base", "1a"], [1, 2], stem="rr", rerun=rerun)
        (line,) = dashed(fig.axes[0])
        assert list(line.get_ydata()) == [expected, expected]
    avg = thrpt_figure(config, rows, ["base", "1a"], [1, 2])
    assert list(dashed(avg.axes[0])[0].get_ydata()) == [1000, 1000]


def test_spec_thrpt_no_base_no_line_legend_unchanged(config, recwarn):
    rows = [r for r in three_strategy_rows() if r["strategy"] != "base"]
    fig = thrpt_figure(config, rows, ["1a"], [1, 2])
    ax = fig.axes[0]
    assert not dashed(ax) and [t.get_text() for t in ax.get_legend().get_texts()] == ["S1_A"]
    assert not [w for w in recwarn if "base" in str(w.message).lower()]


def test_unit_thrpt_base_absent_from_the_strategy_list_draws_nothing(config):
    fig = thrpt_figure(config, three_strategy_rows(), ["1a"], [1, 2])
    assert not dashed(fig.axes[0])


def test_unit_thrpt_line_is_below_bars_and_error_bars_and_not_in_the_legend(config):
    fig = thrpt_figure(config, three_strategy_rows(), ["base", "1a"], [1, 2])
    ax = fig.axes[0]
    (line,) = dashed(ax)
    assert line.get_zorder() == 1 and line.get_zorder() < min(p.get_zorder() for p in ax.patches)
    assert line.get_zorder() < min(c.get_zorder() for c in ax.collections)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Base", "S1_A"]
    assert len(ax.get_legend().get_lines()) == 0 and not ax.texts


def test_unit_thrpt_line_colour_follows_base_colour_rule(config):
    rows = three_strategy_rows()
    fig = thrpt_figure(replace(config, colors={"base": "#654321"}), rows, ["base", "1a"], [1, 2])
    assert dashed(fig.axes[0])[0].get_color() == "#654321"
    assert fig.axes[0].patches[0].get_facecolor() == to_rgba("#654321")
    fig = thrpt_figure(config, rows, ["1a", "base"], [1, 2])  # Base second: second palette colour, like its bar
    assert to_rgba(dashed(fig.axes[0])[0].get_color())[:3] == pytest.approx(ORANGE[:3])
    assert fig.axes[0].patches[-1].get_facecolor()[:3] == pytest.approx(ORANGE[:3])


def test_unit_thrpt_existing_bars_and_error_bars_are_unchanged(config):
    fig = thrpt_figure(config, three_strategy_rows(), ["base", "1a"], [1, 2])
    ax = fig.axes[0]
    assert [b.get_height() for b in ax.patches] == [1000, 600, 1200]
    assert len(ax.patches) == 3 and ax.get_ylim()[0] == 0
    assert len(ax.collections) == 2 and len(dashed(ax)) == 1
    top = max(b.get_height() for b in ax.patches)
    assert ax.get_ylim()[1] >= top  # the line adds no space of its own


# ------------------------------------------------------------------------ throughput: integration and feature


def test_integration_thrpt_every_saved_plot_has_the_line(tmp_path, monkeypatch):
    figures = {}
    real = thrpt.save_figure
    monkeypatch.setattr(thrpt, "save_figure", lambda fig, stem, c: figures.update({Path(stem).name: fig}) or real(fig, stem, c))
    pd.DataFrame(three_strategy_rows()).to_csv(tmp_path / "ledger.csv", index=False)
    thrpt.run(conf(tmp_path))
    assert sorted(figures) == [f"thrpt_{MB1}_avg", f"thrpt_{MB1}_r1", f"thrpt_{MB1}_r2"]
    expected = {"avg": 1000, "r1": 900, "r2": 1100}
    for name, fig in figures.items():
        (line,) = dashed(fig.axes[0])
        assert list(line.get_ydata()) == [expected[name.rsplit("_", 1)[1]]] * 2


@pytest.mark.skipif(not RAW3.exists(), reason="docs/raw3.csv is not in this clone")
def test_feature_thrpt_raw3(tmp_path, monkeypatch):
    figures = {}
    real = thrpt.save_figure
    monkeypatch.setattr(thrpt, "save_figure", lambda fig, stem, c: figures.update({Path(stem).name: fig}) or real(fig, stem, c))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "input": {"path": str(RAW3)}, "output": {"directory": "out", "formats": ["png"]},
        "strategies": {"exclude": ["2null"]}, "plot": {"figsize": [6, 3], "dpi": 40}}))
    config = load_config(tmp_path / "config.yaml")
    paths = thrpt.run(config)
    observations, averages = thrpt.prepare(load_ledger(config.ledger, config.delimiter), config)
    assert len(figures) == len([p for p in paths if p.suffix == ".png"]) and figures
    for name, fig in figures.items():
        benchmark = next(b for b in config.benchmarks if b in name)
        part = name.rsplit("_", 1)[1]
        if part == "avg":
            table = averages[averages["benchmark_short"].eq(benchmark)]
        else:
            table = observations[observations["benchmark_short"].eq(benchmark) & observations["rerun"].astype(str).str.contains(part[1:])]
        base = table[table["strategy"].eq("base") & table["threads_blobshuffle"].eq(1)]["score"]
        (line,) = dashed(fig.axes[0])
        assert line.get_ydata()[0] == pytest.approx(base.iloc[0] if part == "avg" else base.mean())
    # Tables are byte-identical to what the table code alone writes.
    for path in (p for p in paths if p.suffix == ".csv" and p.name.endswith("_avg.csv")):
        benchmark = next(b for b in config.benchmarks if b in path.name)
        expected = tmp_path / "expected.csv"
        sorted_for_csv(averages[averages["benchmark_short"].eq(benchmark)], config).to_csv(expected, index=False)
        assert path.read_bytes() == expected.read_bytes()


# ------------------------------------------------------------------------ latency percentiles


def test_spec_percentile_panels_have_base_lines(tmp_path):
    fig, _, _ = latency_render(tmp_path, latency_rows())
    values = []
    for ax in fig.axes:
        (line,) = dashed(ax)
        assert line.get_alpha() == 0.6 and to_rgba(line.get_color())[:3] == pytest.approx(BLUE[:3])
        assert line.get_zorder() == 1 and list(line.get_xdata()) == [0, 1]
        values.append(line.get_ydata()[0])
    assert values == [100, 130, 150]


def test_spec_not_on_spectrum_or_ecdf(tmp_path, monkeypatch, capsys):
    figures, _, _ = latency_figures(tmp_path, monkeypatch, capsys, latency_rows())
    assert len(dashed(figures[f"latency_{MB1}_percentiles"].axes[0])) == 1
    for stem in ("spectrum", "ecdf"):
        assert all(not dashed(ax) for ax in figures[f"latency_{MB1}_{stem}"].axes)


def test_unit_percentile_line_means_are_means_of_reruns(tmp_path):
    rows = [sample_row("base", 1, f"0{i}", tuple(v * s for v in BASE_LATENCY)) for i, s in ((1, 1), (2, 2), (3, 3))]
    rows += [sample_row("1a", 2, "01")]
    fig, _, _ = latency_render(tmp_path, rows)
    assert [dashed(ax)[0].get_ydata()[0] for ax in fig.axes] == pytest.approx([200, 260, 300])


def test_unit_percentile_no_base_no_line_legend_unchanged(tmp_path):
    fig, _, _ = latency_render(tmp_path, latency_rows(with_base=False))
    assert all(not dashed(ax) for ax in fig.axes)
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["S1_A"]


def test_unit_percentile_excluded_base_draws_no_line(tmp_path, monkeypatch, capsys):
    rows = latency_rows()
    path = write_run(tmp_path, rows)
    cfg = yaml.safe_load(path.read_text())
    cfg["strategies"] = {"exclude": ["base"]}
    path.write_text(yaml.safe_dump(cfg))
    figs = {}
    real = latency.save_figure
    monkeypatch.setattr(latency, "save_figure", lambda f, s, c: figs.update({Path(s).name: f}) or real(f, s, c))
    code, _, messages, _ = run_main(cli.latency_main, path, capsys)
    assert code == 0 and all(not dashed(ax) for ax in figs[f"latency_{MB1}_percentiles"].axes)
    assert not [m for m in messages if "base" in m.lower()]


def test_unit_percentile_non_positive_base_mean_gives_no_line_for_that_panel(tmp_path):
    rows = [sample_row("base", 1, r, (0, 0, 130, 150, 160, 170, 180)) for r in ("01", "02", "03")]
    rows += [sample_row("1a", 2, r) for r in ("01", "02", "03")]
    with pytest.warns(UserWarning):
        fig, _, _ = latency_render(tmp_path, rows)
        # one more call inside the warning scope is not needed: the render itself does not warn
    assert [len(dashed(ax)) for ax in fig.axes] == [0, 1, 1]


def test_unit_percentile_blank_base_mean_gives_no_line(tmp_path):
    config = conf(tmp_path)
    _, averages = latency.prepare(pd.DataFrame(latency_rows()), config)
    averages.loc[averages["strategy"].eq("base"), "p50"] = np.nan
    fig = latency.render_percentiles(averages, config, MB1, strategies=["base", "1a"], threads=[1, 2, 4])
    assert [len(dashed(ax)) for ax in fig.axes] == [0, 1, 1]


def test_unit_percentile_line_colour_follows_config_and_position(tmp_path):
    fig, _, _ = latency_render(tmp_path, latency_rows(), colors={"base": "#654321"})
    assert dashed(fig.axes[1])[0].get_color() == "#654321"
    fig, _, _ = latency_render(tmp_path, latency_rows(), strategies=["1a", "base"])
    assert to_rgba(dashed(fig.axes[1])[0].get_color())[:3] == pytest.approx(ORANGE[:3])


def test_unit_percentile_line_is_not_in_the_legend_and_adds_no_text(tmp_path):
    fig, _, _ = latency_render(tmp_path, latency_rows())
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["Base", "S1_A"]
    assert all(not ax.texts for ax in fig.axes)


def _data(fig):
    """Line data (dashed excluded), bands, limits, markers, per axes."""
    return [([(l.get_xdata().tolist(), l.get_ydata().tolist()) for l in ax.get_lines() if l.get_linestyle() != "--"],
             [c.get_paths()[0].vertices.tolist() for c in ax.collections], ax.get_ylim(), ax.get_title(),
             [[l.get_ydata().tolist() for l in cont.lines[:1]] for cont in ax.containers])
            for ax in fig.axes], fig._suptitle.get_text()


def test_spec_other_outputs_unchanged(tmp_path, monkeypatch, capsys):
    """Tables are byte-identical to the table code; the spectrum is drawn as by a direct call; the percentile
    figure's lines, bands, markers and limits are the same without its dashed lines."""
    figures, _, out = latency_figures(tmp_path, monkeypatch, capsys, latency_rows())
    folder = next(out.iterdir())
    config = load_config(tmp_path / "config.yaml")
    observations, averages = latency.prepare(load_ledger(config.ledger, config.delimiter), config)
    for name, table in ((f"latency_{MB1}_r_all.csv", observations), (f"latency_{MB1}_avg.csv", averages)):
        expected = tmp_path / f"expected_{name}"
        sorted_for_csv(table, config).to_csv(expected, index=False)
        assert (folder / name).read_bytes() == expected.read_bytes()
    direct = latency.render_spectrum(averages, config, MB1, strategies=["base", "1a"], threads=[1, 2, 4])
    assert _data(figures[f"latency_{MB1}_spectrum"]) == _data(direct)
    # Percentiles: same data as with Base's dashed lines removed (and removal changes no limit).
    fig = figures[f"latency_{MB1}_percentiles"]
    before = _data(fig)
    for ax in fig.axes:
        for line in dashed(ax):
            line.remove()
        ax.relim()
    assert _data(fig) == before
    assert before[0][0][2] == fig.axes[0].get_ylim()


# ------------------------------------------------------------------------ ECDF figure shape


def five_panel_rows():
    return latency_rows(other_threads=(1, 2, 4, 6, 8))


def test_spec_ecdf_five_panels_is_20_by_4_with_legend_below_in_one_row(tmp_path):
    fig, _, _ = latency_render(tmp_path, five_panel_rows(), figsize=(12, 6), name="ecdf")
    assert tuple(fig.get_size_inches()) == pytest.approx((20, 4))
    legend = fig.legends[0]
    assert legend._ncols == 2 and len(legend.get_texts()) == 2
    fig.canvas.draw()
    box = legend.get_window_extent()
    axes_bottom = min(ax.get_window_extent().y0 for ax in fig.axes)
    assert box.y1 <= axes_bottom                                # below the panels
    assert (box.x0 + box.x1) / 2 == pytest.approx(fig.bbox.width / 2, abs=2)  # centred
    assert len({t.get_position()[1] for t in legend.get_texts()}) == 1  # one row


def test_unit_ecdf_width_is_the_larger_of_config_and_4_inches_per_panel(tmp_path):
    rows = latency_rows(other_threads=(1, 2))
    wide, _, _ = latency_render(tmp_path, rows, figsize=(12, 6), name="ecdf")
    assert tuple(wide.get_size_inches()) == pytest.approx((12, 4))   # 2 panels: 8 < 12
    rows = five_panel_rows()
    big, _, _ = latency_render(tmp_path, rows, figsize=(30, 9), name="ecdf")
    assert tuple(big.get_size_inches()) == pytest.approx((30, 6))    # 20 < 30


def test_unit_ecdf_legend_has_one_column_per_entry(tmp_path):
    rows = five_panel_rows() + [sample_row("1b", 2, r) for r in ("01", "02", "03")]
    fig, _, _ = latency_render(tmp_path, rows, figsize=(12, 6), name="ecdf")
    assert fig.legends[0]._ncols == len(fig.legends[0].get_texts()) == 3


def test_spec_other_latency_plots_keep_size_and_right_legend(tmp_path):
    rows = five_panel_rows()
    spectrum, _, _ = latency_render(tmp_path, rows, figsize=(12, 6), name="spectrum")
    percentiles, _, _ = latency_render(tmp_path, rows, figsize=(12, 6), name="percentiles")
    assert tuple(spectrum.get_size_inches()) == pytest.approx((16, 6))   # max(12, 3.2 * 5), unchanged
    assert tuple(percentiles.get_size_inches()) == pytest.approx((12, 6))
    for fig in (spectrum, percentiles):
        legend = fig.legends[0]
        assert legend._ncols == 1 and legend._loc == 6  # center left
        fig.canvas.draw()
        assert legend.get_window_extent().x0 >= max(ax.get_window_extent().x1 for ax in fig.axes)


def test_unit_ecdf_saved_png_keeps_the_legend_clear_of_the_x_labels(tmp_path, monkeypatch, capsys):
    rows = five_panel_rows()
    figures, _, out = latency_figures(tmp_path, monkeypatch, capsys, rows)
    fig = figures[f"latency_{MB1}_ecdf"]
    fig.canvas.draw()
    renderer = fig._get_renderer()
    legend = fig.legends[0].get_window_extent(renderer)
    for ax in fig.axes:
        label = ax.xaxis.label.get_window_extent(renderer)
        assert not legend.overlaps(label)
        assert legend.y1 <= min(t.get_window_extent(renderer).y0 for t in ax.get_xticklabels()) + 1
    tight = fig.get_tightbbox(renderer)
    assert tight.y0 * fig.dpi <= legend.y0 + 1  # the tight box saved by bbox_inches="tight" reaches the legend
    png = imread(next(out.rglob(f"latency_{MB1}_ecdf.png")))
    assert png.shape[0] > 2 * 40  # taller than the 2 in figure (3 in config height x 2/3): the legend is inside the file, not cut off
    # the bottom rows of the file hold the legend's text and handles, so they are not blank
    assert (png[-12:, :, :3] < 0.99).any()


@pytest.mark.skipif(not RAW3.exists(), reason="docs/raw3.csv is not in this clone")
def test_feature_latency_raw3(tmp_path, monkeypatch):
    figures = {}
    real = latency.save_figure
    monkeypatch.setattr(latency, "save_figure", lambda f, s, c: figures.update({Path(s).name: f}) or real(f, s, c))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "input": {"path": str(RAW3)}, "output": {"directory": "out", "formats": ["png"]},
        "strategies": {"exclude": ["2null"]}, "plot": {"figsize": [12, 6], "dpi": 40}}))
    config = load_config(tmp_path / "config.yaml")
    with pytest.warns(UserWarning):
        paths = latency.run(config)
    _, averages = latency.prepare(load_ledger(config.ledger, config.delimiter), config)
    for benchmark in config.benchmarks:
        base = averages[averages["benchmark_short"].eq(benchmark) & averages["strategy"].eq("base")
                        & averages["threads_blobshuffle"].eq(1)].iloc[0]
        fig = figures[f"latency_{benchmark}_percentiles"]
        assert [dashed(ax)[0].get_ydata()[0] for ax in fig.axes] == pytest.approx([base["p50"], base["p95"], base["p99"]])
        assert all(not dashed(ax) for stem in ("spectrum", "ecdf") for ax in figures[f"latency_{benchmark}_{stem}"].axes)
        ecdf = figures[f"latency_{benchmark}_ecdf"]
        assert tuple(ecdf.get_size_inches()) == pytest.approx((20, 4)) and ecdf.legends[0]._ncols == 8
        assert tuple(figures[f"latency_{benchmark}_percentiles"].get_size_inches()) == pytest.approx((12, 6))
    assert all(p.stat().st_size > 0 for p in paths)
