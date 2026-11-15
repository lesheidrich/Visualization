"""Plot text: titles, axis labels and the speedup legend (openspec change clean-plot-labels).

Text only: the tables and everything a figure draws are pinned to digests taken from the code before the change
(fixtures/labels_before.json, made by running the old code on docs/raw3.csv)."""
import hashlib
import io
import json
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import pytest
import yaml

from src import cli, compare, gc_metrics, latency, speedup, thrpt
from src.ci import interval_line, interval_name
from src.utils import benchmark_name, title_lines
from figure_fingerprint import digest

ROOT = Path(__file__).parents[1]
RAW3 = ROOT / "docs" / "raw3.csv"
BEFORE = json.loads((Path(__file__).parent / "fixtures" / "labels_before.json").read_text())
MB1, MB2 = "mb1_rawNoFinalize", "mb2_rawFinalize"
N1, N2 = "MB1 (without finalization)", "MB2 (with finalization)"
INTERVAL = {"t": "95% t-interval", "resampled": "95% percentile-bootstrap interval"}
ENTRIES = ((thrpt, "main"), (speedup, "speedup_main"), (gc_metrics, "gc_main"), (latency, "latency_main"),
           (compare, "compare_main"))


# ------------------------------------------------------------------------------------------- the helpers


@pytest.mark.parametrize("name, shown", [
    ("mb1_rawNoFinalize", "MB1 (without finalization)"),
    ("mb2_rawFinalize", "MB2 (with finalization)"),
    ("mb12_rawNoFinalize", "MB12 (without finalization)"),
    ("mb3_rawFinalize", "MB3 (with finalization)"),
    ("mb1", "mb1"),                                   # any other name is shown as it is
    ("custom_bench", "custom_bench"),
    ("", ""),
    ("MB1_rawNoFinalize", "MB1_rawNoFinalize"),      # case-sensitive
    ("mb1_rawnofinalize", "mb1_rawnofinalize"),
    ("mb1_RawFinalize", "mb1_RawFinalize"),
    ("mb_rawFinalize", "mb_rawFinalize"),             # k is digits
    ("mbx_rawFinalize", "mbx_rawFinalize"),
    ("xmb1_rawFinalize", "xmb1_rawFinalize"),         # the whole name has the pattern
    ("mb1_rawFinalize2", "mb1_rawFinalize2"),
    ("mb1_rawNoFinalize ", "mb1_rawNoFinalize "),
])
def test_unit_benchmark_name(name, shown):
    assert benchmark_name(name) == shown


def test_unit_interval_names_and_line():
    assert interval_name("t") == "95% t-interval"
    assert interval_name("resampled") == "95% percentile-bootstrap interval"
    assert interval_line(interval_name("t")) == "with 95% t-interval error bars across reruns"
    assert interval_line(interval_name("resampled"), "bands") == \
        "with 95% percentile-bootstrap interval bands across reruns"
    assert interval_line("95% paired Fieller interval") == "with 95% paired Fieller interval error bars across reruns"


def test_unit_title_lines_joins_with_a_newline_only_when_there_is_a_second_line():
    assert title_lines("a", "b") == "a\nb"
    assert title_lines("a") == "a" and title_lines("a", None) == "a"


def test_unit_table_text_of_the_method_is_not_the_plot_text():
    from src.ci import method_title
    assert method_title("t") == "95% t interval of reruns"
    assert method_title("resampled") == "95% percentile bootstrap of reruns"


# ------------------------------------------------------------------------------------------------ plots


def _run(tmp_path, method):
    """Run the five commands on raw3 and collect each figure's text, digest and every output file."""
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "input": {"path": str(RAW3), "delimiter": "auto"},
        "output": {"directory": str(tmp_path / "out"), "formats": ["png"]},
        "benchmarks": [MB1, MB2], "plot": {"figsize": [6, 4], "dpi": 40},
        "strategies": {"exclude": ["2null"]}, "ci": {"method": method}, "comparison": {"margin": 0.05}}))
    seen, names = {}, []
    import matplotlib.pyplot as plt
    for module, entry in ENTRIES:
        real = module.save_figure

        def spy(fig, stem, config, real=real):
            ax = fig.axes[0]
            legend = ax.get_legend() or (fig.legends[0] if fig.legends else None)
            seen[Path(stem).name] = {
                "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
                "title": fig._suptitle.get_text() if fig._suptitle else ax.get_title(),
                "legend": [t.get_text() for t in legend.get_texts()], "digest": digest(fig),
                "xlabels": [a.get_xlabel() for a in fig.axes]}
            return real(fig, stem, config)

        out = io.StringIO()
        module.save_figure = spy
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with redirect_stdout(out):
                    assert getattr(cli, entry)(["--config", str(config)]) == 0
        finally:
            module.save_figure = real
        names += out.getvalue().splitlines()
    plt.close("all")
    files = [Path(n) for n in names]
    return seen, files


@pytest.fixture(scope="module", params=["t", "resampled"])
def output(request, tmp_path_factory):
    seen, files = _run(tmp_path_factory.mktemp(request.param), request.param)
    return request.param, seen, files


def _line2(method, kind):
    return {"bars": f"with {INTERVAL[method]} error bars across reruns",
            "bands": f"with {INTERVAL[method]} bands across reruns",
            "fieller": "with 95% paired Fieller interval error bars across reruns",
            "jmh": "with 99.9% JMH confidence bounds",
            "logt": "with paired log-t interval error bars across reruns",
            None: None}[kind]


# stem -> (x label, y label, title line 1, kind of line 2)
def _plots():
    plots = {}
    for bench, name in ((MB1, N1), (MB2, N2)):
        for r in ("1", "2", "3"):
            plots[f"thrpt_{bench}_r{r}"] = ("Threads (num)", "Throughput (ops/s)", f"{name} — throughput, rerun {r}", "jmh")
            plots[f"speedup_{bench}_r{r}"] = ("Threads (num)", "Speedup",
                                              f"{name} — speedup vs. Base (dimensionless), rerun {r}", None)
        plots[f"thrpt_{bench}_avg"] = ("Threads (num)", "Throughput (ops/s)", f"{name} — throughput", "bars")
        plots[f"speedup_{bench}_avg"] = ("Threads (num)", "Speedup", f"{name} — speedup vs. Base (dimensionless)", "fieller")
        plots[f"latency_{bench}_ecdf"] = ("Latency (ns/op)", "Percentile", f"{name} — latency ECDF", "bands")
        plots[f"latency_{bench}_percentiles"] = ("Threads (num)", "Log latency (ns/op)", f"{name} — latency percentiles", "bands")
        plots[f"latency_{bench}_spectrum"] = ("Percentile", "Log latency (ns/op)",
                                              f"{name} — latency percentile spectrum", "bands")
        plots[f"gc_{bench}_gc_alloc_rate_norm"] = ("Threads (num)", "gc_alloc_rate_norm (bytes/op)",
                                                   f"{name} — GC allocation rate (norm)", "bars")
        plots[f"gc_{bench}_pauses_max"] = ("Threads (num)", "Log max pauses (ms)",
                                           f"{name} — max pauses, log scale (all reruns)", None)
        plots[f"gc_{bench}_gc_time_pct"] = ("Threads (num)", "GC time (% of measurement time)",
                                            f"{name} — GC time share of measurement", "bars")
        plots[f"compare_{bench}_ratio"] = ("Threads (num)", "2A / 2B throughput ratio",
                                           f"{name} — 2A / 2B, geometric mean of per-rerun ratios", "logt")
    plots[f"gc_{MB2}_batch_fill"] = ("Threads (num)", "batch_fill (batch_bytes / cfg_batchDesiredBytes)",
                                     f"{N2} — batch fill", "bars")
    return plots


PLOTS = _plots()


@pytest.mark.parametrize("stem", sorted(PLOTS))
def test_plot_text(output, stem):
    method, seen, _ = output
    x, y, first, kind = PLOTS[stem]
    shown = seen[stem]
    assert shown["xlabel"] == x
    assert shown["ylabel"] == y
    assert shown["title"] == title_lines(first, _line2(method, kind))


@pytest.mark.parametrize("stem", [s for s in sorted(PLOTS) if s.startswith("latency")])
def test_latency_panels_all_carry_the_x_label(output, stem):
    _, seen, _ = output
    assert set(seen[stem]["xlabels"]) == {PLOTS[stem][0]}


def test_every_plot_is_covered(output):
    _, seen, _ = output
    assert set(seen) == set(PLOTS)


def test_the_titles_are_pinned_literally_for_one_plot_each(output):
    method, seen, _ = output
    name = {"t": "95% t-interval", "resampled": "95% percentile-bootstrap interval"}[method]
    assert seen[f"thrpt_{MB1}_avg"]["title"] == f"MB1 (without finalization) — throughput\nwith {name} error bars across reruns"
    assert seen[f"thrpt_{MB1}_r1"]["title"] == "MB1 (without finalization) — throughput, rerun 1\nwith 99.9% JMH confidence bounds"
    assert seen[f"latency_{MB2}_ecdf"]["title"] == f"MB2 (with finalization) — latency ECDF\nwith {name} bands across reruns"
    assert seen[f"gc_{MB1}_pauses_max"]["title"] == "MB1 (without finalization) — max pauses, log scale (all reruns)"


@pytest.mark.parametrize("stem", [s for s in sorted(PLOTS) if s.startswith("speedup")])
def test_speedup_legend_says_base_in_brackets(output, stem):
    _, seen, _ = output
    assert seen[stem]["legend"][:2] == ["Ideal (y=N)", "Base (N=1)"]
    assert "Base N=1" not in seen[stem]["legend"]


# ----------------------------------------------------------------------- nothing but text changed


def test_figure_data_is_what_the_old_code_drew(output):
    method, seen, _ = output
    assert {stem: shown["digest"] for stem, shown in seen.items()} == BEFORE[method]["figures"]


def test_tables_are_byte_identical_to_the_old_code(output):
    method, _, files = output
    found = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.suffix == ".csv"}
    assert found == BEFORE[method]["csv"]


def test_file_names_are_unchanged(output):
    method, _, files = output
    assert sorted({p.name for p in files}) == BEFORE[method]["files"]


def test_the_digest_sees_data_but_not_text(config):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.bar([0, 1], [1, 2])
    first = digest(fig)
    ax.set_title("a title")
    ax.set_xlabel("a label")
    assert digest(fig) == first
    ax.patches[0].set_height(1.5)
    assert digest(fig) != first
