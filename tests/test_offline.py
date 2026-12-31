"""Offline tests on a tiny hand-made dataset (no downloads).

The dataset has 2 series, 2 signals and 5 distinct timestamps:

    series  signal  time  value
    a       s1      1     1.0
    a       s1      2     2.0
    a       s1      3     3.0
    a       s2      2     20.0
    a       s2      3     30.0
    b       s1      10    100.0
    b       s2      10    1000.0
    b       s2      20    2000.0

Global time axis: [1, 2, 3, 10, 20], so the raw array has shape (2, 2, 5).
After resetting the time index, series a has 3 timestamps and series b has 2,
so the dense time axis has length 3.

Tests marked xfail(strict=True) document known bugs: they fail today, and
pytest will error as soon as a fix makes them pass, so the fix must remove
the marker.
"""

import json
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pyrregular.accessor  # noqa: F401 (registers the .irr accessor)
from pyrregular import list_datasets, list_paper_datasets, list_paper_models
from pyrregular.io_utils import load_from_file, read_csv, save_to_file

nan = np.nan

ROWS = [
    ("a", "s1", 1, 1.0),
    ("a", "s1", 2, 2.0),
    ("a", "s1", 3, 3.0),
    ("a", "s2", 2, 20.0),
    ("a", "s2", 3, 30.0),
    ("b", "s1", 10, 100.0),
    ("b", "s2", 10, 1000.0),
    ("b", "s2", 20, 2000.0),
]

ATTRS = {"configs": {"default": {"target": "y", "split": "s"}}, "name": "toy"}


def _write_csv(path, rows):
    pd.DataFrame(rows, columns=["ts_id", "signal_id", "time_id", "value_id"]).to_csv(
        path, index=False
    )
    return path


@pytest.fixture
def da_csv(tmp_path):
    """DataArray as returned by read_csv."""
    return read_csv(
        _write_csv(tmp_path / "toy.csv", ROWS),
        time_index_as_datetime=False,
        attrs=ATTRS,
    )


@pytest.fixture
def da(da_csv, tmp_path):
    """DataArray after an HDF5 round trip, i.e. what load_dataset returns."""
    save_to_file(da_csv, tmp_path / "toy.h5")
    return load_from_file(tmp_path / "toy.h5")


def assert_equal_nan(actual, expected):
    np.testing.assert_array_equal(np.asarray(actual), np.array(expected))


# --- read_csv ---------------------------------------------------------------


def test_read_csv_layout(da_csv):
    assert da_csv.dims == ("ts_id", "signal_id", "time_id")
    assert da_csv.shape == (2, 2, 5)
    assert list(da_csv.ts_id.values) == ["a", "b"]
    assert list(da_csv.signal_id.values) == ["s1", "s2"]
    assert list(da_csv.time_id.values) == [1, 2, 3, 10, 20]
    assert da_csv.data.nnz == len(ROWS)


def test_read_csv_parses_date_strings_in_time_order(tmp_path):
    # as text these sort as 01/05/2023, 06/15/2022, 12/31/2022
    rows = [
        ("a", "s", "12/31/2022", 1.0),
        ("a", "s", "01/05/2023", 2.0),
        ("a", "s", "06/15/2022", 3.0),
    ]
    da = read_csv(_write_csv(tmp_path / "dates.csv", rows))
    assert da.time_id.dtype.kind == "M"
    assert_equal_nan(
        da.time_id.values.astype("datetime64[D]"),
        np.array(["2022-06-15", "2022-12-31", "2023-01-05"], dtype="datetime64[D]"),
    )
    assert_equal_nan(da.data.todense()[0, 0], [3.0, 1.0, 2.0])


# --- to_dense -----------------------------------------------------------------


def test_to_dense_default(da):
    X, T = da.irr.to_dense(index_scale=1)
    assert_equal_nan(
        X,
        [
            [[1, 2, 3], [nan, 20, 30]],  # a: s2 has no value at t=1
            [[100, nan, nan], [1000, 2000, nan]],  # b: padded to length 3
        ],
    )
    assert_equal_nan(T, [[[1, 2, 3]], [[10, 20, nan]]])  # one time row per series


def test_to_dense_signal_level(da):
    # ts_level=False: each signal gets its own time index, so a/s2 starts at t=2
    X, T = da.irr.to_dense(index_scale=1, ts_level=False)
    assert_equal_nan(
        X,
        [
            [[1, 2, 3], [20, 30, nan]],
            [[100, nan, nan], [1000, 2000, nan]],
        ],
    )
    assert_equal_nan(
        T,
        [
            [[1, 2, 3], [2, 3, nan]],
            [[10, nan, nan], [10, 20, nan]],
        ],
    )


def test_to_dense_relative_time(da):
    _, T = da.irr.to_dense(index_scale=1, absolute_time=False)
    assert_equal_nan(T, [[[0, 1, 2]], [[0, 10, nan]]])


def test_to_dense_normalized_time(da):
    # each series is rescaled to [0, 1); the tiny epsilon avoids division by 0
    _, T = da.irr.to_dense(index_scale=1, normalize_time=True)
    np.testing.assert_allclose(T, [[[0, 0.5, 1]], [[0, 1, nan]]], rtol=1e-6)


def test_to_dense_concatenate_time(da):
    X, T = da.irr.to_dense(index_scale=1, concatenate_time=True)
    assert X.shape == (2, 3, 3)  # time appended as a third signal
    assert_equal_nan(X[:, 2:3, :], T)


def test_to_dense_without_reset(da):
    # T is the global time axis, shared by all series
    X, T = da.irr.to_dense(index_scale=1, reset_time_index=False)
    assert_equal_nan(
        X,
        [
            [[1, 2, 3, nan, nan], [nan, 20, 30, nan, nan]],
            [[nan, nan, nan, 100, nan], [nan, nan, nan, 1000, 2000]],
        ],
    )
    assert_equal_nan(T, [[[1, 2, 3, 10, 20]]])


def test_to_dense_without_reset_rejects_concatenate_time(da):
    with pytest.raises(ValueError, match="requires reset_time_index=True"):
        da.irr.to_dense(reset_time_index=False, concatenate_time=True)


def test_to_dense_directly_after_read_csv(da_csv):
    # read_csv yields Fortran-ordered coords; the numba kernel needs C order
    X, _ = da_csv.irr.to_dense(index_scale=1)
    assert X.shape == (2, 2, 3)


def test_to_dense_passes_shape_to_sparse(da):
    # sparse<0.16 warns when COO gets no shape; sparse>=0.16 raises ValueError
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="shape should be provided")
        da.irr.to_dense()


# --- to_long ------------------------------------------------------------------


def test_to_long_rows(da):
    # the original long format: the toy rows, with labels and original times
    L = da.irr.to_long()
    assert isinstance(L["ts_id"].dtype, pd.CategoricalDtype)
    assert isinstance(L["signal_id"].dtype, pd.CategoricalDtype)
    expected = pd.DataFrame(ROWS, columns=["ts_id", "signal_id", "time_id", "value_id"])
    pd.testing.assert_frame_equal(
        L.astype({"ts_id": str, "signal_id": str}), expected, check_dtype=False
    )


def test_to_long_relative_time(da):
    # per series: a starts at t=1, b at t=10
    L = da.irr.to_long(absolute_time=False)
    assert L["time_id"].tolist() == [0, 1, 2, 1, 2, 0, 0, 10]
    # per series/signal pair: a/s2 starts at t=2
    L = da.irr.to_long(absolute_time=False, ts_level=False)
    assert L["time_id"].tolist() == [0, 1, 2, 0, 1, 0, 0, 10]


# --- .irr[...] ----------------------------------------------------------------


def test_getitem_single_series_and_signal(da):
    out = da.irr[0, 0]
    assert_equal_nan(out.time_id, [1, 2, 3])
    assert_equal_nan(out.data.todense(), [1, 2, 3])


def test_getitem_drops_empty_timestamps(da):
    # s2 across both series: t=1 has no s2 value, so it is dropped
    out = da.irr[:, 1]
    assert_equal_nan(out.time_id, [2, 3, 10, 20])


def test_getitem_no_duplicate_timestamps(da):
    out = da.irr[0]  # series a: t=2 and t=3 exist in both signals
    assert_equal_nan(out.time_id, [1, 2, 3])


# --- HDF5 ---------------------------------------------------------------------


def test_hdf5_roundtrip(da_csv, da):
    assert da.dims == da_csv.dims
    assert_equal_nan(da.data.todense(), da_csv.data.todense())
    for coord in da_csv.coords:
        assert_equal_nan(da[coord].values, da_csv[coord].values)
    assert da.attrs == ATTRS


def test_hdf5_roundtrip_keeps_int64_coords(tmp_path):
    t0 = 1_600_000_000_000_000_000  # epoch nanoseconds stored as plain ints
    rows = [("a", "s", t0 + i, 1.0) for i in range(3)]
    da = read_csv(_write_csv(tmp_path / "big.csv", rows), time_index_as_datetime=False)
    save_to_file(da, tmp_path / "big.h5")
    loaded = load_from_file(tmp_path / "big.h5")
    assert loaded.time_id.dtype == np.int64
    assert_equal_nan(loaded.time_id.values, da.time_id.values)


def test_hdf5_roundtrip_keeps_datetime_unit(da_csv, tmp_path):
    # pandas >= 3 produces datetime64[us]; loading must not read it as ns
    times = np.array(
        [
            "2023-01-01T01:00",
            "2023-01-01T02:00",
            "2023-01-01T03:00",
            "2023-01-02T00:00",
            "2023-01-03T00:00",
        ],
        dtype="datetime64[us]",
    )
    da = da_csv.assign_coords(time_id=times)
    save_to_file(da, tmp_path / "us.h5")
    loaded = load_from_file(tmp_path / "us.h5")
    assert loaded.time_id.dtype == "datetime64[ns]"
    assert_equal_nan(loaded.time_id.values, times.astype("datetime64[ns]"))


def test_hdf5_attrs_are_not_executed(da_csv, tmp_path):
    marker = tmp_path / "executed"
    path = tmp_path / "evil.h5"
    save_to_file(da_csv, path)
    with h5py.File(path, "a") as f:
        f.attrs["evil"] = f"open({str(marker)!r}, 'w').close()"
    loaded = load_from_file(path)
    assert not marker.exists()
    assert isinstance(loaded.attrs["evil"], str)


# --- dataset from docs/notebooks/dataset_conversion.ipynb --------------------

DOCS = Path(__file__).parent.parent / "docs" / "notebooks"


def _read_docs_csv():
    # same call as in dataset_conversion.ipynb
    return read_csv(
        filenames=DOCS / "your_original_dataset.csv",
        ts_id="time_series_id",
        time_id="timestamp",
        signal_id="channel_id",
        value_id="value",
        dims={"ts_id": ["labels"], "signal_id": [], "time_id": []},
        time_index_as_datetime=True,
    )


def test_docs_csv_matches_committed_h5():
    da = _read_docs_csv()
    ref = load_from_file(DOCS / "your_dataset.h5")
    assert da.shape == ref.shape == (3, 3, 100)
    assert_equal_nan(da.data.todense(), ref.data.todense())
    for coord in ref.coords:
        assert_equal_nan(da[coord].values, ref[coord].values)


def test_docs_h5_to_dense():
    X, T = load_from_file(DOCS / "your_dataset.h5").irr.to_dense()
    assert X.shape[:2] == (3, 3)


def test_docs_to_long_static_roundtrip(tmp_path):
    # to_long(static=True) gives back a file that read_csv turns into the same data
    ref = load_from_file(DOCS / "your_dataset.h5")
    df = ref.irr.to_long(static=True)
    assert list(df.columns) == ["ts_id", "signal_id", "time_id", "value_id", "labels"]
    df.to_csv(tmp_path / "long.csv", index=False)
    back = read_csv(
        tmp_path / "long.csv",
        dims={"ts_id": ["labels"], "signal_id": [], "time_id": []},
        time_index_as_datetime=True,
    )
    assert_equal_nan(back.data.todense(), ref.data.todense())
    for coord in ref.coords:
        assert_equal_nan(back[coord].values, ref[coord].values)


# --- dataset lists ------------------------------------------------------------


def test_list_datasets_includes_first_registry_line():
    from pyrregular.data_versions import DATA_VERSIONS, registry_path

    for data_version in [None, *DATA_VERSIONS]:  # None: the default version
        lines = registry_path(data_version).read_text().splitlines()
        names = [line.split()[0] for line in lines if line]
        # names as load_dataset takes them: no file extension
        assert list_datasets(data_version) == sorted(
            name.rsplit(".", 1)[0] for name in names
        )
        assert "InsectWingbeat" in list_datasets(data_version)
    assert len(list_datasets("data-v1")) == 38 and len(list_datasets("data-v2")) == 36


def test_list_paper_datasets():
    not_in_the_paper = {
        "data-v1": {"Ais", "CombinedTrajectories", "Geolife", "TDrive"},
        "data-v2": {"AisVessels", "TDrive"},
    }
    for data_version, others in not_in_the_paper.items():
        paper = list_paper_datasets(data_version)
        assert len(paper) == 34
        assert set(paper) <= set(list_datasets(data_version))
        assert set(list_datasets(data_version)) - set(paper) == others
    assert list_paper_datasets() == list_paper_datasets("data-v2")  # the default


def test_version():
    import pyrregular

    assert isinstance(pyrregular.__version__, str) and pyrregular.__version__


def test_read_csv_rejects_non_static_columns(tmp_path):
    # label changes inside series a: it is not static, so read_csv must not split a
    rows = [
        ("a", "s", 1, 1.0, "x"),
        ("a", "s", 2, 2.0, "x"),
        ("a", "s", 3, 3.0, "y"),
        ("b", "s", 1, 5.0, "z"),
    ]
    path = tmp_path / "static.csv"
    pd.DataFrame(
        rows, columns=["ts_id", "signal_id", "time_id", "value_id", "label"]
    ).to_csv(path, index=False)
    with pytest.raises(ValueError, match="'label' is not static for ts_id 'a'"):
        read_csv(
            path,
            dims={"ts_id": ["label"], "signal_id": [], "time_id": []},
            time_index_as_datetime=False,
        )


def test_api_token_is_sent(monkeypatch):
    # capture the downloader instead of downloading
    from pyrregular import repository

    seen = {}

    def fake_fetch(name, downloader):
        seen["name"], seen["downloader"] = name, downloader
        return "fake/path.h5"

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(repository.REPOSITORY, "fetch", fake_fetch)
    assert (
        repository.load_dataset_from_file("Garment", api_token="hf_x") == "fake/path.h5"
    )
    assert seen["name"] == "Garment.nc"  # the file of the default data version
    assert seen["downloader"].kwargs["headers"] == {"Authorization": "Bearer hf_x"}


def test_fill_time_index():
    from pyrregular.conversion_utils import _fill_time_index

    T = np.array(
        [
            [[0.0, 1.0, 3.0, nan, nan]],  # mean step 1.5
            [[5.0, nan, nan, nan, nan]],  # one timestamp: no step, use nan_delta
        ]
    )
    assert_equal_nan(_fill_time_index(T)[:, 0, :], [[0, 1, 3, 4.5, 6], [5, 6, 7, 8, 9]])
    assert_equal_nan(_fill_time_index(T, nan_delta=2)[1, 0], [5, 7, 9, 11, 13])


def test_paper_module_is_pinned_to_the_paper(monkeypatch, da_tasks):
    from pyrregular import paper
    from pyrregular.data_versions import DATA_VERSIONS

    assert paper.DATA_VERSION == "data-v1" and "data-v1" in DATA_VERSIONS
    assert paper.list_datasets() == list_paper_datasets("data-v1")
    assert {"Mimic3", "Taxi"} <= set(paper.list_datasets())  # the paper's names
    assert paper.list_models() == list_paper_models()

    # every table has the paper's datasets as rows and its models as columns
    for metric in paper.METRICS:
        for statistic in ("mean", "std"):
            table = paper.results(metric, statistic)
            assert sorted(table.index) == paper.list_datasets()
            assert list(table.columns) == paper.list_models()
    assert paper.results().loc["Garment", "ROCKET"] == pytest.approx(0.666667)
    with pytest.raises(ValueError, match="Unknown metric"):
        paper.results("auc")

    # only NCDE was given the time, normalised, as the last channel
    assert paper.conversion("NCDE")["concatenate_time"] is True
    assert paper.conversion("NCDE")["normalize_time"] is True
    for model in set(paper.list_models()) - {"NCDE"}:
        assert "concatenate_time" not in paper.conversion(model)
    assert paper.conversion() == paper.conversion("ROCKET")
    with pytest.raises(ValueError, match="not a model of the paper"):
        paper.conversion("mtand")

    # the data version does not follow the default of the release
    asked = {}

    def fake_load(name, api_token=None, data_version=None):
        asked.update(name=name, data_version=data_version)
        return SimpleNamespace(data=da_tasks)

    monkeypatch.setattr(paper, "load_dataset_from_huggingface_via_xarray", fake_load)
    X_train, y_train, X_test, y_test = paper.load("Garment")
    assert asked == {"name": "Garment", "data_version": "data-v1"}
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)
    assert paper.load("Garment", model="NCDE")[0].shape[1] == X_train.shape[1] + 1


def test_list_paper_models():
    # same names as the columns of the paper's result tables
    header = (
        DOCS.parent.parent / "pyrregular/paper_results/accuracy_mean.csv"
    ).read_text()
    assert list_paper_models() == header.splitlines()[0].split(",")[2:]
    # every entry points to an existing pipeline, checked without importing it
    from pyrregular.models import PAPER_MODELS

    for path in PAPER_MODELS.values():
        module, pipeline = path.split(":")
        source = (DOCS.parent.parent / f"pyrregular/models/{module}.py").read_text()
        assert f"\n{pipeline} = " in source


def test_downloads_are_pinned_to_a_data_version():
    import pooch

    from pyrregular import repository

    # a fixed commit of the Hugging Face repo, never the moving main branch
    assert f"/resolve/{repository.DATA_REVISION}/" in repository.REPOSITORY.base_url
    assert "/resolve/main/" not in repository.REPOSITORY.base_url
    assert len(repository.DATA_REVISION) == 40
    # data-v1 keeps the original cache folder (no re-download for existing users)
    if repository.DATA_VERSION == "data-v1":
        assert str(repository.REPOSITORY.path) == str(pooch.os_cache("pyrregular"))


def test_dataset_card_lists_every_metadata_file():
    from pyrregular.data_utils import list_metadata_files
    from pyrregular.dataset_card import dataset_card

    # fails when a metadata file lacks a license field or uses an unmapped license
    card = dataset_card()
    for file in list_metadata_files():
        assert f"| {file.stem} |" in card


def test_to_list_aligns_values_with_timestamps(da):
    # ts_level=True: one timeline per series, NaN where a signal has no value
    X, T = da.irr.to_list(index_scale=1)
    assert T == [[[1.0, 2.0, 3.0]], [[10.0, 20.0]]]
    assert_equal_nan(np.array(X[0]), [[1.0, 2.0, 3.0], [nan, 20.0, 30.0]])
    assert_equal_nan(np.array(X[1]), [[100.0, nan], [1000.0, 2000.0]])
    # ts_level=False: one timeline per signal, no NaN
    X, T = da.irr.to_list(index_scale=1, ts_level=False)
    assert X == [[[1.0, 2.0, 3.0], [20.0, 30.0]], [[100.0], [1000.0, 2000.0]]]
    assert T == [[[1.0, 2.0, 3.0], [2.0, 3.0]], [[10.0], [10.0, 20.0]]]


@pytest.mark.parametrize(
    "times_a, times_b, irregular",
    [
        # the minimal examples of the paper's appendix: each shows one irregularity
        ([0, 1, 3], [0, 1, 3], "uneven sampling"),
        ([0, 1], [0, 1, 2], "ragged length"),
        ([0, 1], [1, 2], "shift"),
        ([0, 1], [0, 2], "ragged sampling"),
    ],
)
def test_regularity_checks_follow_the_paper_definitions(
    tmp_path, times_a, times_b, irregular
):
    from pyrregular import describe

    rows = [("x", "a", t, 1.0) for t in times_a] + [("x", "b", t, 1.0) for t in times_b]
    da = read_csv(_write_csv(tmp_path / "t.csv", rows), time_index_as_datetime=False)
    checks = {
        "uneven sampling": describe.are_all_signals_sampled_at_constant_intervals,
        "ragged length": describe.are_all_signals_equal_length,
        "shift": describe.are_all_signals_not_strongly_offset,
        "ragged sampling": describe.do_all_signals_have_equal_sampling,
    }
    for name, check in checks.items():
        regular = describe.check_regularity(check, da, ts_level=False)
        assert regular == (name != irregular), name


def test_regularity_checks_are_exact_for_subsecond_datetimes(tmp_path):
    from pyrregular import describe

    times = pd.date_range("2020-03-01 12:00", periods=50, freq="100ms")
    rows = [("x", "a", t.strftime("%Y-%m-%d %H:%M:%S.%f"), 1.0) for t in times]
    da = read_csv(_write_csv(tmp_path / "t.csv", rows))
    check = describe.are_all_signals_sampled_at_constant_intervals
    assert describe.check_regularity(check, da, ts_level=False) == 1.0
    assert describe.check_regularity(check, da, ts_level=True) == 1.0


def test_read_csv_datetimes_are_ns_and_to_dense_gives_seconds(tmp_path):
    rows = [
        ("a", "s", "2023-01-01 00:00:00", 1.0),
        ("a", "s", "2023-01-01 01:00:00", 2.0),
    ]
    da = read_csv(_write_csv(tmp_path / "t.csv", rows))
    assert da["time_id"].dtype == np.dtype("datetime64[ns]")
    _, T = da.irr.to_dense()
    assert np.diff(T.ravel())[0] == pytest.approx(3600.0)


def test_read_csv_epoch_seconds_are_utc(tmp_path, monkeypatch):
    import time

    if not hasattr(time, "tzset"):
        pytest.skip("needs time.tzset (Unix)")
    monkeypatch.setenv("TZ", "Europe/Rome")  # a machine not on UTC
    time.tzset()
    try:
        rows = [("a", "s", 1672531200, 1.0), ("a", "s", 1672534800, 2.0)]
        da = read_csv(_write_csv(tmp_path / "t.csv", rows))
    finally:
        monkeypatch.undo()
        time.tzset()
    expected = np.array(
        ["2023-01-01T00:00", "2023-01-01T01:00"], dtype="datetime64[ns]"
    )
    np.testing.assert_array_equal(da["time_id"].values, expected)


def test_read_csv_missing_static_across_reader_chunks(tmp_path):
    # the rows of series "a" span several chunks of the CSV reader, each with its
    # own NaN objects; the series must stay one series and pass the static check
    rows = [("a", "s", t, 1.0, nan) for t in range(1500)] + [("b", "s", 0, 2.0, "x")]
    df = pd.DataFrame(
        rows, columns=["ts_id", "signal_id", "time_id", "value_id", "lab"]
    )
    df.to_csv(tmp_path / "t.csv", index=False)
    da = read_csv(
        tmp_path / "t.csv",
        dims={"ts_id": ["lab"], "signal_id": [], "time_id": []},
        time_index_as_datetime=False,
        chunksize=500,
    )
    assert da.shape == (2, 1, 1500)
    assert da["ts_id"].values.tolist() == ["a", "b"]


def _same_dataarray(a, b):
    """Same values, coordinates (names, dims, dtypes, values) and attrs."""
    order_a = np.lexsort(a.data.coords[::-1])
    order_b = np.lexsort(b.data.coords[::-1])
    assert a.shape == b.shape and a.dims == b.dims and a.attrs == b.attrs
    assert a.data.dtype == b.data.dtype
    np.testing.assert_array_equal(a.data.coords[:, order_a], b.data.coords[:, order_b])
    np.testing.assert_array_equal(a.data.data[order_a], b.data.data[order_b])
    assert set(a.coords) == set(b.coords)
    for k in a.coords:
        assert a[k].dims == b[k].dims and a[k].dtype == b[k].dtype, k
        pd.testing.assert_series_equal(
            pd.Series(a[k].values.ravel()), pd.Series(b[k].values.ravel()), obj=k
        )


@pytest.mark.parametrize("seed", range(40))
def test_read_csv_matches_legacy(tmp_path, seed):
    # random long tables: numeric or string ids, statics with NaN, duplicate cells,
    # missing and empty values, numeric / epoch / date-string times, small chunks
    from pyrregular.io_utils import read_csv_legacy

    rng = np.random.default_rng(seed)
    ts = [f"s{i}" for i in range(rng.integers(1, 8))]
    if seed % 2:
        ts = [3 * i for i in range(len(ts))]
    signals = [f"v{i}" for i in range(rng.integers(1, 4))]
    kind = ["int", "epoch", "datestr", "float"][seed % 4]
    base = rng.choice(1000, rng.integers(1, 12), replace=False)
    times = {
        "int": base.tolist(),
        "float": (base / 7).tolist(),
        "epoch": (1.6e9 + base * 3600).tolist(),
        "datestr": [
            str(pd.Timestamp("2020-01-01") + pd.Timedelta(minutes=int(b))) for b in base
        ],
    }[kind]
    label = {t: rng.choice(["a", "b", None]) for t in ts}
    unit = {s: rng.choice(["m", "kg"]) for s in signals}
    rows = []
    for _ in range(rng.integers(1, 120)):
        t, s = ts[rng.integers(len(ts))], signals[rng.integers(len(signals))]
        r = rng.random()
        value = nan if r < 0.1 else ("" if r < 0.13 else round(rng.normal(), 3))
        rows.append((t, s, times[rng.integers(len(times))], value, label[t], unit[s]))
    pd.DataFrame(
        rows,
        columns=["ts_id", "signal_id", "time_id", "value_id", "label", "unit"],
    ).to_csv(tmp_path / "t.csv", index=False)
    kwargs = dict(
        dims={"ts_id": ["label"], "signal_id": ["unit"], "time_id": []},
        time_index_as_datetime=kind in ("epoch", "datestr"),
        attrs={"seed": seed},
        chunksize=int(rng.choice([3, 17, 1000])),
    )
    with pytest.warns(DeprecationWarning):
        expected = read_csv_legacy(tmp_path / "t.csv", **kwargs)
    _same_dataarray(read_csv(tmp_path / "t.csv", **kwargs), expected)


def test_read_csv_last_row_wins_and_nan_empties_the_cell(tmp_path):
    rows = [
        ("a", "s", 1, 1.0),
        ("a", "s", 1, 2.0),  # same cell: the last row wins
        ("a", "s", 2, 3.0),
        ("a", "s", 2, nan),  # a later missing value empties the cell
        ("a", "s", 3, nan),  # a missing value alone: the timestamp is kept
    ]
    da = read_csv(_write_csv(tmp_path / "t.csv", rows), time_index_as_datetime=False)
    assert da.shape == (1, 1, 3)
    assert da.data.nnz == 1
    np.testing.assert_array_equal(da.data.todense()[0, 0], [2.0, nan, nan])


def test_read_csv_accepts_readers_of_rows_and_of_dataframes(tmp_path):
    df = pd.DataFrame(ROWS, columns=["ts_id", "signal_id", "time_id", "value_id"])

    def rows(filenames):
        yield from df.to_dict(orient="records")

    def frames(filenames):
        yield df.iloc[:3]
        yield df.iloc[3:]

    expected = read_csv(
        _write_csv(tmp_path / "toy.csv", ROWS), time_index_as_datetime=False
    )
    for reader in (rows, frames):
        _same_dataarray(
            read_csv(None, reader_fun=reader, time_index_as_datetime=False), expected
        )


def test_to_dense_numeric_times_are_returned_unchanged(da):
    # up to 0.4 the default multiplied numeric times by 1e-9 (meant for datetimes)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, T = da.irr.to_dense()
    _, T_explicit = da.irr.to_dense(index_scale=1)
    np.testing.assert_array_equal(T, T_explicit)
    np.testing.assert_array_equal(T[0, 0], [1.0, 2.0, 3.0])
    _, T_old = da.irr.to_dense(index_scale=1e-9)
    np.testing.assert_allclose(T_old[0, 0], [1e-9, 2e-9, 3e-9])


def test_to_dense_explicit_index_scale_or_normalize_time_does_not_warn(da):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        da.irr.to_dense(index_scale=1)
        da.irr.to_dense(normalize_time=True)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_to_dense_datetimes_become_seconds_whatever_the_unit(da, unit):
    start = np.datetime64("2023-01-01T00:00:00", unit)
    times = (
        start
        + np.array([0, 1, 2, 10, 20]).astype(f"timedelta64[{unit}]")
        * {"s": 1, "ms": 1000, "us": 10**6, "ns": 10**9}[unit]
    )
    dt = da.assign_coords(time_id=times)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        _, T = dt.irr.to_dense(absolute_time=False)
    # series a at 0, 1, 2 s; series b at 10, 20 s (relative: 0, 10)
    np.testing.assert_array_equal(T[0, 0], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(T[1, 0, :2], [0.0, 10.0])


@pytest.mark.parametrize(
    "key",
    [
        {"signal_id": ["s2"]},  # timestamp 1 has no s2 value: dropped
        {"ts_id": ["b"]},
        {"ts_id": "a"},  # a single label drops the dimension
        {"ts_id": ["b", "a"], "signal_id": ["s2", "s1"]},  # order of the labels kept
        {"time_id": slice(2, 10)},
        {"time_id": [3, 20]},
        {"ts_id": []},
        {"signal_id": ["s1", "s1"]},  # repeated label
    ],
)
def test_irr_sel_matches_sel_then_getitem(da, key):
    out, expected = da.irr.sel(**key), da.sel(**key).irr[:]
    assert out.dims == expected.dims and out.shape == expected.shape
    np.testing.assert_array_equal(out.data.todense(), expected.data.todense())
    for name in expected.coords:
        np.testing.assert_array_equal(out[name].values, expected[name].values)
    assert out.attrs == expected.attrs


def test_irr_sel_drops_empty_timestamps(da):
    out = da.irr.sel(ts_id=["b"])
    assert out["time_id"].values.tolist() == [10, 20]


def test_irr_sel_rejects_unknown_labels_and_dimensions(da):
    with pytest.raises(KeyError):
        da.irr.sel(ts_id=["zzz"])
    with pytest.raises(ValueError, match="not a dimension"):
        da.irr.sel(label="x")


# --- task configs -----------------------------------------------------------


@pytest.fixture
def da_tasks(tmp_path):
    """Four series with per-series columns: a target, its text form, a split
    and an ordinary feature."""
    rows = [
        (f"s{i}", "x", t, float(i + t), i % 2, ["no", "yes"][i % 2], split, 10 * i)
        for i, split in enumerate(["train", "train", "test", "test"])
        for t in (1, 2)
    ]
    columns = ["ts_id", "signal_id", "time_id", "value_id", "y", "y_text", "s", "age"]
    path = tmp_path / "tasks.csv"
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    configs = {
        "default": {
            "task": "classification",
            "target": "y",
            "split": "s",
            "exclude_from_features": ["y_text"],
        }
    }
    return read_csv(
        path,
        dims={"ts_id": ["y", "y_text", "s", "age"], "signal_id": [], "time_id": []},
        time_index_as_datetime=False,
        attrs={"configs": configs},
    )


def test_metadata_task_configs_are_valid():
    from pyrregular.data_utils import list_metadata_files
    from pyrregular.io_utils import load_yaml
    from pyrregular.task_configs import validate_configs

    files = list_metadata_files()
    assert len(files) >= 36
    for file in files:
        configs = load_yaml(file)["configs"]
        try:
            validate_configs(configs)
        except ValueError as e:
            pytest.fail(f"{file}: {e}")
        for name, config in configs.items():
            if "target" in config:  # an explicit list, even when empty
                assert "exclude_from_features" in config, (file, name)
            # avg_speed was computed from the series themselves: the tasks and the
            # coordinate are not part of data-v2
            assert config.get("target") != "avg_speed", (file, name)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"task": "clustering"}, "task must be one of"),
        ({"target": None}, "target is required"),
        ({"split": None}, "split is required"),
        ({"level": "batch"}, "level must be one of"),
        ({"targets": "y"}, "unknown field"),
        ({"segment": "seg"}, "segment is only for forecasting"),
        ({"exclude_from_features": "y_text"}, "must be a list"),
        ({"exclude_from_features": ["y"]}, "always excluded"),
        ({"exclude_from_features": ["a", "a"]}, "twice"),
    ],
)
def test_validate_configs_reports_schema_problems(change, message):
    from pyrregular.task_configs import validate_configs

    config = {"task": "classification", "target": "y", "split": "s", **change}
    with pytest.raises(ValueError, match=message):
        validate_configs({"default": config})


def test_validate_configs_accepts_the_other_task_kinds():
    from pyrregular.task_configs import validate_configs

    validate_configs(
        {
            "default": {"task": "other"},
            "forecast": {"task": "forecasting", "segment": "segment", "split": None},
            "anomalies": {
                "task": "classification",
                "target": "is_anomaly",
                "split": "s",
                "level": "observation",
            },
        }
    )
    with pytest.raises(ValueError, match='no "default" config'):
        validate_configs({"regression": {"task": "other"}})
    with pytest.raises(ValueError, match="segment is required"):
        validate_configs({"default": {"task": "forecasting"}})


def test_validate_configs_against_the_data(da_tasks):
    from pyrregular.task_configs import validate_configs

    configs = da_tasks.attrs["configs"]
    validate_configs(configs, da_tasks)
    for change, message in [
        ({"target": "missing"}, "target 'missing' is not a coordinate"),
        ({"exclude_from_features": ["nope"]}, "'nope' is not a coordinate"),
        ({"target": "time_id"}, "must be a per-series coordinate"),
        (
            {"split": "y_text", "exclude_from_features": []},
            "only \\['train', 'test'\\] are allowed",
        ),
    ]:
        with pytest.raises(ValueError, match=message):
            validate_configs({"default": {**configs["default"], **change}}, da_tasks)


def test_get_static_features(da_tasks):
    features = da_tasks.irr.get_static_features()
    # target, split and the excluded text form of the target are left out
    assert list(features.columns) == ["age"]
    assert features.index.name == "ts_id"
    assert features.index.tolist() == ["s0", "s1", "s2", "s3"]
    assert features["age"].tolist() == [0, 10, 20, 30]
    assert "y_text" in da_tasks.coords  # still available as a coordinate


def test_get_static_features_warns_without_an_exclusion_list(da_tasks):
    # files built before exclude_from_features existed (data-v1)
    del da_tasks.attrs["configs"]["default"]["exclude_from_features"]
    with pytest.warns(UserWarning, match="no exclude_from_features") as record:
        features = da_tasks.irr.get_static_features()
    assert record[0].filename == __file__
    assert list(features.columns) == ["y_text", "age"]


# --- expected-but-missing values (explicit NaN) ------------------------------

MISSING_ROWS = [
    ("a", "s1", 1, 1.0),
    ("a", "s1", 2, nan),  # expected but missing
    ("a", "s1", 3, 3.0),
    ("a", "s2", 1, 10.0),
    ("b", "s1", 10, 100.0),
    ("b", "s1", 20, nan),  # every signal missing at t=20
    ("b", "s2", 20, nan),
]


@pytest.fixture
def da_missing(tmp_path):
    return read_csv(
        _write_csv(tmp_path / "missing.csv", MISSING_ROWS),
        time_index_as_datetime=False,
        keep_missing=True,
        attrs=ATTRS,
    )


def test_read_csv_keep_missing_stores_explicit_nans(tmp_path, da_missing):
    path = tmp_path / "missing.csv"
    default = read_csv(path, time_index_as_datetime=False, attrs=ATTRS)
    # default: the rows with a missing value leave their cells empty
    assert default.data.nnz == 4 and "explicit_missing" not in default.attrs
    assert ATTRS == {
        "configs": {"default": {"target": "y", "split": "s"}},
        "name": "toy",
    }
    # keep_missing: they are stored as NaN, and the dataset says so
    assert da_missing.data.nnz == 7
    assert int(np.isnan(da_missing.data.data).sum()) == 3
    assert da_missing.attrs["explicit_missing"] is True
    assert da_missing.shape == default.shape
    np.testing.assert_array_equal(
        da_missing.data.todense(), default.data.todense()
    )  # same values: a stored NaN and an empty cell both read as NaN


def test_read_csv_keep_missing_last_row_wins(tmp_path):
    rows = [
        ("a", "s", 1, 1.0),
        ("a", "s", 1, nan),  # a later missing value replaces the value
        ("a", "s", 2, nan),
        ("a", "s", 2, 2.0),  # a later value replaces the missing one
    ]
    da = read_csv(
        _write_csv(tmp_path / "t.csv", rows),
        time_index_as_datetime=False,
        keep_missing=True,
    )
    assert da.data.nnz == 2
    assert_equal_nan(da.data.data, [nan, 2.0])


def test_read_csv_keep_missing_changes_nothing_without_missing_values(tmp_path):
    path = _write_csv(tmp_path / "toy.csv", ROWS)
    a = read_csv(path, time_index_as_datetime=False)
    b = read_csv(path, time_index_as_datetime=False, keep_missing=True)
    np.testing.assert_array_equal(a.data.coords, b.data.coords)
    np.testing.assert_array_equal(a.data.data, b.data.data)
    assert b.attrs == {"explicit_missing": True}  # "nothing was missing"


def test_to_dense_masks(da_missing):
    X, T, observed, expected = da_missing.irr.to_dense(return_mask=True)
    X2, T2 = da_missing.irr.to_dense()
    # the default output is not changed by the new option
    assert_equal_nan(X, X2)
    assert_equal_nan(T, T2)
    assert observed.shape == expected.shape == X.shape == (2, 2, 3)
    assert observed.dtype == expected.dtype == bool
    # series a: s1 at t=1,2,3 (t=2 missing), s2 at t=1; series b: t=10, 20
    assert expected[0].tolist() == [[True, True, True], [True, False, False]]
    assert observed[0].tolist() == [[True, False, True], [True, False, False]]
    assert expected[1].tolist() == [[True, True, False], [False, True, False]]
    assert observed[1].tolist() == [[True, False, False], [False, False, False]]
    # an expected-but-missing step keeps its time; padding has none
    assert_equal_nan(T[1, 0], [10.0, 20.0, nan])


@pytest.mark.parametrize("ts_level", [True, False])
def test_to_dense_masks_cover_the_time_channels(da_missing, ts_level):
    X, T, observed, expected = da_missing.irr.to_dense(
        ts_level=ts_level, index_scale=1, concatenate_time=True, return_mask=True
    )
    n_times = 1 if ts_level else 2
    assert X.shape == observed.shape == expected.shape
    assert X.shape[1] == 2 + n_times
    exists = ~np.isnan(X[:, 2:])
    np.testing.assert_array_equal(observed[:, 2:], exists)
    np.testing.assert_array_equal(expected[:, 2:], exists)
    assert not observed[np.isnan(X)].any()  # never observed where X is NaN
    np.testing.assert_array_equal(observed[:, :2], ~np.isnan(X[:, :2]))


def test_to_dense_masks_without_reset(da_missing):
    X, T, observed, expected = da_missing.irr.to_dense(
        reset_time_index=False, return_mask=True
    )
    assert X.shape == observed.shape == expected.shape == (2, 2, 5)
    assert expected.sum() == 7 and observed.sum() == 4


def test_masks_are_equal_without_explicit_nans(da):
    X, T, observed, expected = da.irr.to_dense(index_scale=1, return_mask=True)
    np.testing.assert_array_equal(observed, expected)
    np.testing.assert_array_equal(observed, ~np.isnan(X))


def test_explicit_nans_survive_hdf5_and_selection(da_missing, tmp_path):
    save_to_file(da_missing, tmp_path / "m.h5")
    back = load_from_file(tmp_path / "m.h5")
    assert back.data.nnz == 7 and back.attrs["explicit_missing"] is True
    # series b at t=20 has only missing values: the timestamp is kept
    assert back.irr.sel(ts_id=["b"])["time_id"].values.tolist() == [10, 20]
    assert back.irr[1:]["time_id"].values.tolist() == [10, 20]


# --- ragged netCDF format ----------------------------------------------------


@pytest.fixture
def da_rich(tmp_path):
    """Datetime times, coordinates on every dimension (one with a space in its
    name), nested attrs and an expected-but-missing value."""
    rows = [
        ("a", "s1", "2020-01-01 00:00:00", 1.0, 0, "no", "m", "wed"),
        ("a", "s1", "2020-01-02 00:00:00", nan, 0, "no", "m", "thu"),
        ("a", "s2", "2020-01-01 00:00:00", 10.0, 0, "no", "kg", "wed"),
        ("b", "s1", "2020-01-03 12:30:00", 100.0, 1, "yes", "m", "fri"),
        ("b", "s2", "2020-01-02 00:00:00", 1000.0, 1, "yes", "kg", "thu"),
    ]
    columns = ["ts_id", "signal_id", "time_id", "value_id"]
    columns += ["y", "y text", "unit", "day"]
    path = tmp_path / "rich.csv"
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return read_csv(
        path,
        dims={"ts_id": ["y", "y text"], "signal_id": ["unit"], "time_id": ["day"]},
        keep_missing=True,
        attrs={
            "title": "rich",
            "configs": {"default": {"task": "classification", "target": "y"}},
            "authors": ["A", "B"],
            "n": 3,
        },
    )


def _assert_same_dataset(a, b):
    assert a.dims == b.dims and a.shape == b.shape
    np.testing.assert_array_equal(a.data.coords, b.data.coords)
    np.testing.assert_array_equal(a.data.data, b.data.data)
    assert set(a.coords) == set(b.coords)
    for name in a.coords:
        assert a[name].dims == b[name].dims, name
        va, vb = a[name].values, b[name].values
        if va.dtype.kind in "US":
            np.testing.assert_array_equal(va.astype(str), vb.astype(str))
        else:
            assert va.dtype == vb.dtype, name
            np.testing.assert_array_equal(va, vb)
    assert a.attrs == b.attrs


@pytest.mark.parametrize("fixture", ["da", "da_rich", "da_missing"])
def test_netcdf_roundtrip_is_exact(fixture, request, tmp_path):
    original = request.getfixturevalue(fixture)
    original.irr.to_netcdf(tmp_path / "d.nc")
    _assert_same_dataset(load_from_file(tmp_path / "d.nc"), original)


def test_netcdf_file_is_plain_xarray(da_rich, tmp_path):
    da_rich.irr.to_netcdf(tmp_path / "d.nc")
    with xr.open_dataset(tmp_path / "d.nc", engine="h5netcdf") as ds:
        # one row per observation, sorted by series, signal, time
        assert ds.sizes == {"obs": 5, "ts_id": 2, "signal_id": 2, "time_id": 3}
        assert ds["row_size"].values.tolist() == [3, 2]
        assert ds["signal_index"].values.tolist() == [0, 0, 1, 0, 1]
        assert_equal_nan(ds["value"].values, [1.0, nan, 10.0, 100.0, 1000.0])
        assert ds["time"].dtype == "datetime64[ns]"
        assert str(ds["time"].values[3]) == "2020-01-03T12:30:00.000000000"
        # CF contiguous ragged array representation
        assert ds.attrs["featureType"] == "timeSeries"
        assert ds["ts_id"].attrs["cf_role"] == "timeseries_id"
        assert ds["row_size"].attrs["sample_dimension"] == "obs"
        assert ds.attrs["pyrregular_format"] == "ragged-1"
        assert ds.attrs["title"] == "rich"  # strings as they are, the rest as JSON
        assert json.loads(ds.attrs["configs"])["default"]["target"] == "y"


def test_netcdf_stores_the_time_axis_only_with_time_coordinates(da, da_rich, tmp_path):
    da.irr.to_netcdf(tmp_path / "plain.nc")
    da_rich.irr.to_netcdf(tmp_path / "rich.nc")
    with xr.open_dataset(tmp_path / "plain.nc", engine="h5netcdf") as ds:
        assert "time_id" not in ds.dims
    with xr.open_dataset(tmp_path / "rich.nc", engine="h5netcdf") as ds:
        assert ds["day"].dims == ("time_id",)


def test_netcdf_drops_timestamps_without_cells(da, tmp_path):
    empty_time = da.irr.sel(signal_id=["s2"])  # .irr.sel already drops them
    kept_time = da.sel(signal_id=["s2"])  # timestamp 1 has no s2 value
    assert kept_time.sizes["time_id"] == 5
    kept_time.irr.to_netcdf(tmp_path / "d.nc")
    back = load_from_file(tmp_path / "d.nc")
    assert back["time_id"].values.tolist() == empty_time["time_id"].values.tolist()
    np.testing.assert_array_equal(back.data.todense(), empty_time.data.todense())


@pytest.mark.parametrize("dim", ["ts_id", "signal_id", "time_id"])
def test_netcdf_rejects_repeated_labels(da, dim, tmp_path):
    labels = da[dim].values.copy()
    labels[1] = labels[0]
    with pytest.raises(ValueError, match=f"{dim} has 1 repeated label"):
        da.assign_coords({dim: labels}).irr.to_netcdf(tmp_path / "d.nc")
    assert not (tmp_path / "d.nc").exists()


def test_netcdf_accepts_any_dimension_order(da, tmp_path):
    da.transpose("time_id", "ts_id", "signal_id").irr.to_netcdf(tmp_path / "d.nc")
    _assert_same_dataset(load_from_file(tmp_path / "d.nc"), da)


def test_both_file_formats_are_recognised(da, tmp_path):
    from pyrregular.ragged import is_ragged_file

    save_to_file(da, tmp_path / "old.h5")
    da.irr.to_netcdf(tmp_path / "new.nc")
    assert not is_ragged_file(tmp_path / "old.h5")
    assert is_ragged_file(tmp_path / "new.nc")
    _assert_same_dataset(
        load_from_file(tmp_path / "old.h5"), load_from_file(tmp_path / "new.nc")
    )
    ds = xr.load_dataset(tmp_path / "new.nc", engine="pyrregular")
    X, _ = ds["data"].irr.to_dense(index_scale=1)
    assert X.shape == (2, 2, 3)


def test_netcdf_from_a_newer_format_is_refused(da, tmp_path):
    da.irr.to_netcdf(tmp_path / "d.nc")
    with h5py.File(tmp_path / "d.nc", "r+") as f:
        f.attrs["pyrregular_format"] = "ragged-9"
    with pytest.raises(ValueError, match="newer pyrregular"):
        load_from_file(tmp_path / "d.nc")


# --- data versions and provenance ------------------------------------------------


def test_dataset_name_ignores_the_extension():
    from pyrregular.data_versions import dataset_file

    for name in ("Garment", "Garment.h5", "Garment.nc"):
        assert dataset_file(name, "data-v1") == "Garment.h5"
    assert dataset_file("Garment") == dataset_file("Garment", None)
    with pytest.raises(ValueError, match="No dataset named 'Garmen' in data-v1"):
        dataset_file("Garmen", "data-v1")  # no prefix matching


def test_unknown_data_version_lists_the_known_ones():
    from pyrregular import repository

    with pytest.raises(ValueError, match="data-v0.*knows: data-v1"):
        repository.get_repository("data-v0")
    with pytest.raises(ValueError, match="knows: data-v1"):
        list_datasets(data_version="data-v0")


def test_each_data_version_is_pinned_and_has_its_own_cache():
    import pooch

    from pyrregular import repository
    from pyrregular.data_versions import DATA_VERSIONS, DEFAULT_DATA_VERSION

    assert DEFAULT_DATA_VERSION == list(DATA_VERSIONS)[-1]
    assert repository.get_repository() is repository.get_repository(
        DEFAULT_DATA_VERSION
    )
    folders = set()
    for data_version, commit in DATA_VERSIONS.items():
        repo = repository.get_repository(data_version)
        assert len(commit) == 40
        assert f"/resolve/{commit}/" in repo.base_url
        assert len(repo.registry) > 0
        folders.add(str(repo.path))
    assert len(folders) == len(DATA_VERSIONS)
    # data-v1 keeps the original cache folder (no re-download for existing users)
    assert str(repository.get_repository("data-v1").path) == str(
        pooch.os_cache("pyrregular")
    )


def test_load_dataset_passes_the_data_version(monkeypatch):
    from pyrregular import repository

    seen = {}

    def fake_fetch(name, downloader):
        seen["name"] = name
        return "fake/path.h5"

    monkeypatch.setattr(repository.get_repository("data-v1"), "fetch", fake_fetch)
    path = repository.load_dataset_from_file("Garment.nc", data_version="data-v1")
    assert path == "fake/path.h5" and seen["name"] == "Garment.h5"


def test_next_data_version_follows_the_latest_published():
    from pyrregular import data_versions

    latest = max(int(v.rsplit("-v", 1)[1]) for v in data_versions.DATA_VERSIONS)
    assert data_versions.next_data_version() == f"data-v{latest + 1}"


def test_build_provenance_fields(monkeypatch):
    from pyrregular import data_versions

    monkeypatch.setattr(
        data_versions, "_git", lambda *args: "a" * 40 if args[0] == "rev-parse" else ""
    )
    attrs = data_versions.build_provenance()
    assert set(attrs) == {
        "data_version",
        "pyrregular_version",
        "pyrregular_commit",
        "built_at",
    }
    assert attrs["pyrregular_commit"] == "a" * 40
    assert attrs["data_version"] == data_versions.next_data_version()
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", attrs["built_at"])
    assert all(isinstance(value, str) for value in attrs.values())


def test_build_refuses_uncommitted_builder_code(monkeypatch):
    from pyrregular import data_versions

    def dirty(*args):
        return (
            "b" * 40 if args[0] == "rev-parse" else " M pyrregular/datasets/garment.py"
        )

    monkeypatch.setattr(data_versions, "_git", dirty)
    with pytest.raises(RuntimeError, match="(?s)Uncommitted changes.*garment.py"):
        data_versions.build_provenance()
    attrs = data_versions.build_provenance(allow_dirty=True)
    assert attrs["pyrregular_commit"] == "b" * 40 + "-dirty"


def test_build_outside_a_git_checkout(monkeypatch):
    import subprocess

    from pyrregular import data_versions

    def no_git(*args):
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(data_versions, "_git", no_git)
    with pytest.raises(RuntimeError, match="git checkout"):
        data_versions.builder_commit()
    assert data_versions.builder_commit(allow_dirty=True) == "unknown"


def test_renamed_datasets_load_under_both_names(monkeypatch):
    from pyrregular import data_versions

    registries = {
        "data-v1": {"Mimic3.h5": "x", "Garment.h5": "x"},
        "data-v2": {"Mimic3Demo.nc": "x", "Garment.nc": "x"},
    }
    monkeypatch.setitem(data_versions.DATA_VERSIONS, "data-v2", "c" * 40)
    monkeypatch.setattr(
        data_versions,
        "read_registry",
        lambda version=None: registries[data_versions.resolve_data_version(version)],
    )
    monkeypatch.setattr(data_versions, "RENAMED", {"data-v2": {"Mimic3": "Mimic3Demo"}})
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # none of these warns
        assert data_versions.dataset_file("Mimic3", "data-v1") == "Mimic3.h5"
        assert data_versions.dataset_file("Mimic3Demo", "data-v1") == "Mimic3.h5"
        assert data_versions.dataset_file("Mimic3Demo", "data-v2") == "Mimic3Demo.nc"
        assert data_versions.dataset_file("Garment.h5", "data-v2") == "Garment.nc"
    with pytest.warns(
        FutureWarning, match="Mimic3 is called Mimic3Demo since data-v2"
    ) as w:
        assert data_versions.dataset_file("Mimic3.h5", "data-v2") == "Mimic3Demo.nc"
    assert w[0].filename == __file__  # points at the caller


def test_renames_are_declared_for_future_versions_only():
    from pyrregular import data_versions

    # a published version is frozen: its names cannot change afterwards
    registry_names = {
        version: {
            file.rsplit(".", 1)[0] for file in data_versions.read_registry(version)
        }
        for version in data_versions.DATA_VERSIONS
    }
    for renamed_in, names in data_versions.RENAMED.items():
        if renamed_in in registry_names:
            assert not set(names) & registry_names[renamed_in]
            assert set(names.values()) <= registry_names[renamed_in]


def test_renamed_datasets_use_the_new_name_everywhere():
    # builders, task configs and the paper list use the name of the next data version
    from pyrregular.data_utils import (
        PAPER_DATASETS,
        list_metadata_files,
        metadata_folder,
    )
    from pyrregular.data_versions import RENAMED

    configs = {file.stem for file in list_metadata_files()}
    builders = (metadata_folder().parent / "pyrregular" / "datasets").glob("*.py")
    code = "".join(file.read_text() for file in builders)
    for renames in RENAMED.values():
        for old, new in renames.items():
            assert new in configs and old not in configs
            assert f"class {new}(ReaderInterface)" in code
            assert f"class {old}(ReaderInterface)" not in code
            assert old not in PAPER_DATASETS


def test_paper_datasets_resolve_in_data_v1():
    files = list_paper_datasets("data-v1")
    assert {"Mimic3", "Taxi"} <= set(files)
    assert len(files) == 34


def test_read_csv_static_column_can_be_the_id_column(tmp_path):
    # Pamap2 keeps the time in seconds as a coordinate next to the datetime axis
    rows = [("a", "s1", 1.5, 1.0), ("a", "s1", 2.5, 2.0), ("b", "s1", 1.5, 3.0)]
    path = tmp_path / "t.csv"
    pd.DataFrame(rows, columns=["ts_id", "signal_id", "seconds", "value_id"]).to_csv(
        path, index=False
    )
    da = read_csv(
        path,
        time_id="seconds",
        dims={"ts_id": [], "signal_id": [], "time_id": ["seconds"]},
    )
    assert da.shape == (2, 1, 2)
    assert da["time_id"].dtype.kind == "M"
    assert da["seconds"].dims == ("time_id",)
    assert da["seconds"].values.tolist() == [1.5, 2.5]
    np.testing.assert_array_equal(
        da.data.todense()[:, 0, :], [[1.0, 2.0], [3.0, np.nan]]
    )


def test_pamap2_splits_by_subject(tmp_path):
    from pyrregular.datasets.pamap2 import TEST_SUBJECTS, Pamap2

    series = [  # activity, subject (P: Protocol file, O: Optional file)
        (1, "lying", "P101"),
        (1, "lying", "P106"),
        (20, "playing_soccer", "O108"),
        (20, "playing_soccer", "O109"),
        (4, "walking", "P102"),  # an activity with one series is dropped
    ]
    rows = [(i, "s", 1.0, float(i), *row) for i, row in enumerate(series)]
    names = ["ts_id", "signal_id", "time_id", "value_id"]
    statics = ["activity_id", "activity_name", "subject_id"]
    path = tmp_path / "p.csv"
    pd.DataFrame(rows, columns=names + statics).to_csv(path, index=False)
    da = read_csv(path, dims={"ts_id": statics, "signal_id": [], "time_id": []})
    out = Pamap2._fix_intermediate_version(da, False)
    assert TEST_SUBJECTS == {"106", "108"}
    # the subjects of the test set are never seen in training
    assert out["subject_id"].values.tolist() == ["P101", "P106", "O108", "O109"]
    assert out["split_default"].values.tolist() == ["train", "test", "test", "train"]
    assert out["class_default"].values.tolist() == [0, 0, 1, 1]


def test_builders_write_final_files_as_ragged_netcdf(tmp_path, monkeypatch, da):
    # the final file of a builder is netCDF in the ragged layout, with provenance
    from pyrregular import reader_interface
    from pyrregular.data_versions import next_data_version
    from pyrregular.dev.repository_dev import new_registry_from_data_folder
    from pyrregular.ragged import is_ragged_file
    from pyrregular.reader_interface import ReaderInterface

    class Toy(ReaderInterface):
        @staticmethod
        def read_original_version(verbose=False):
            return da

        @staticmethod
        def _fix_intermediate_version(data, verbose=True):
            return data.assign_coords(split_default=("ts_id", ["train", "test"]))

    for folder in ("data_final_folder", "data_intermediate_folder"):
        monkeypatch.setattr(reader_interface, folder, lambda: tmp_path)
    metadata = {"title": "Toy", "configs": {"default": {"task": "other"}}}
    monkeypatch.setattr(Toy, "_get_metadata", classmethod(lambda cls: metadata))

    Toy.save_intermediate_version()
    Toy.save_final_version(allow_dirty=True)
    assert (tmp_path / "Toy.h5").exists()  # intermediate: old layout
    assert is_ragged_file(tmp_path / "Toy.nc")
    final = Toy.load_final_version()
    assert final.attrs["title"] == "Toy"
    # a new build belongs to the version after the latest published one
    assert final.attrs["data_version"] == next_data_version() == "data-v3"
    assert final["split_default"].values.tolist() == ["train", "test"]
    np.testing.assert_array_equal(final.data.todense(), da.data.todense())
    # the registry of the new version lists the netCDF files only
    assert list(new_registry_from_data_folder(tmp_path)) == ["Toy.nc"]


# --- epoch seconds without float noise; Physionet2019 reader -------------------


def test_read_csv_float_epoch_seconds_have_no_float_noise(tmp_path):
    """1243433005.127 is 25.127 s, not 25.127000093 s; integers stay exact."""
    from pyrregular.io_utils import _epoch_seconds_to_datetime

    rows = [("a", "s", 1243433005.127, 1.0), ("a", "s", 1243433006.0, 2.0)]
    path = tmp_path / "epoch.csv"
    pd.DataFrame(rows, columns=["ts_id", "signal_id", "time_id", "value_id"]).to_csv(
        path, index=False
    )
    da = read_csv(path)
    expected = np.array(
        ["2009-05-27T14:03:25.127", "2009-05-27T14:03:26"], dtype="datetime64[ns]"
    )
    assert np.array_equal(da["time_id"].values, expected)
    # small numbers keep the nanoseconds, so distinct times stay distinct
    small = _epoch_seconds_to_datetime(np.array([1e-9, 2e-9, 12.123456789]))
    assert small.asi8.tolist() == [1, 2, 12_123_456_789]
    assert _epoch_seconds_to_datetime(np.array([-1.5])).asi8.tolist() == [
        -1_500_000_000
    ]
    assert _epoch_seconds_to_datetime(np.array([0, 4])).asi8.tolist() == [0, 4 * 10**9]


def test_physionet2019_reader_yields_long_tables_and_skips_hidden_files(tmp_path):
    from pyrregular.datasets.physionet2019 import STATIC_COLUMNS, _dataset_physionet2019

    header = "HR|Temp|" + "|".join(STATIC_COLUMNS) + "|ICULOS|SepsisLabel"
    folders = {}
    for set_name, record in (("set-a", "p000001"), ("set-b", "p100001")):
        folder = tmp_path / set_name
        folder.mkdir()
        (folder / f"{record}.psv").write_text(
            header + "\n80|NaN|60|1|NaN|NaN|-0.5|1|0\nNaN|37.5|60|1|NaN|NaN|-0.5|2|1\n"
        )
        (folder / f"._{record}.psv").write_bytes(b"\x00\x05\x16\x07")
        folders[set_name] = folder
    frames = list(_dataset_physionet2019(folders))
    table = pd.concat(frames, ignore_index=True)
    assert sorted(table["tid"].unique()) == ["p000001", "p100001"]
    assert table.groupby("tid")["set"].first().to_dict() == {
        "p000001": "a",
        "p100001": "b",
    }
    # one row per observed value: HR, Temp and the two sepsis labels of each record
    assert len(table) == 8 and table["value"].notna().all()
    assert sorted(table["variable"].unique()) == ["HR", "SepsisLabel", "Temp"]


def test_removed_datasets_say_where_they_still_are(monkeypatch):
    from pyrregular import data_versions
    from pyrregular.data_utils import (
        PAPER_DATASETS,
        list_metadata_files,
        metadata_folder,
    )

    registries = {
        "data-v1": {"Geolife.h5": "x", "Garment.h5": "x"},
        "data-v2": {"Garment.nc": "x"},
    }
    monkeypatch.setitem(data_versions.DATA_VERSIONS, "data-v2", "c" * 40)
    monkeypatch.setattr(
        data_versions,
        "read_registry",
        lambda version=None: registries[data_versions.resolve_data_version(version)],
    )
    assert data_versions.dataset_file("Geolife", "data-v1") == "Geolife.h5"
    with pytest.raises(ValueError, match='removed in data-v2.*data_version="data-v1"'):
        data_versions.dataset_file("Geolife", "data-v2")
    with pytest.raises(ValueError, match="No dataset named 'Nope'"):
        data_versions.dataset_file("Nope", "data-v2")
    # a removed dataset has no builder, no task config, and is not a paper dataset
    configs = {file.stem for file in list_metadata_files()}
    builders = (metadata_folder().parent / "pyrregular" / "datasets").glob("*.py")
    code = "".join(file.read_text() for file in builders)
    for names in data_versions.REMOVED.values():
        for name in names:
            assert name not in configs and name not in PAPER_DATASETS
            assert f"class {name}(ReaderInterface)" not in code


def test_t_drive_times_do_not_depend_on_the_machine_timezone(tmp_path, monkeypatch):
    """The times are the ones written in the files, whatever the local timezone."""
    import time

    from pyrregular.datasets.t_drive import _read_t_drive

    if not hasattr(time, "tzset"):
        pytest.skip("needs time.tzset (Unix)")
    (tmp_path / "1.txt").write_text(
        "1,2008-02-02 15:36:08,116.51172,39.92123\n"
        "1,2008-02-02 15:46:08,116.51135,39.93883\n"
    )
    (tmp_path / "2.txt").write_text("")  # some taxis have no points
    monkeypatch.setenv("TZ", "Asia/Shanghai")
    time.tzset()
    try:
        table = pd.concat(_read_t_drive([tmp_path / "*.txt"]), ignore_index=True)
    finally:
        monkeypatch.undo()
        time.tzset()
    seconds = sorted(table["timestamp"].unique())
    assert pd.to_datetime(seconds, unit="s").astype(str).tolist() == [
        "2008-02-02 15:36:08",
        "2008-02-02 15:46:08",
    ]
    assert sorted(table["variable"].unique()) == ["latitude", "longitude"]
    assert len(table) == 4


def test_netcdf_stores_times_in_the_coarsest_exact_unit(tmp_path):
    """Whole seconds are written as seconds (smaller files); nothing is rounded."""
    import h5py

    from pyrregular.ragged import _exact_time_unit, save_netcdf

    def unit_of(times):
        rows = [("a", "s", t, float(i)) for i, t in enumerate(times)]
        frame = pd.DataFrame(
            rows, columns=["ts_id", "signal_id", "time_id", "value_id"]
        )
        csv = tmp_path / "t.csv"
        frame.to_csv(csv, index=False)
        da = read_csv(csv)
        path = tmp_path / "t.nc"
        save_netcdf(da, path)
        with h5py.File(path) as h:
            unit = h["time"].attrs["units"]
        back = load_from_file(path)
        assert back["time_id"].dtype == np.dtype("datetime64[ns]")
        assert np.array_equal(back["time_id"].values, da["time_id"].values)
        return (unit.decode() if isinstance(unit, bytes) else unit).split()[0]

    assert unit_of(["2020-01-01 00:00:00", "2020-01-01 00:00:07"]) == "seconds"
    assert (
        unit_of(["2020-01-01 00:00:00.250", "2020-01-01 00:00:07.000"])
        == "milliseconds"
    )
    assert (
        unit_of(["2020-01-01 00:00:00.000250", "2020-01-01 00:00:07.000000"])
        == "microseconds"
    )
    stamps = np.array(["2020-01-01T00:00:00.000000001"], dtype="datetime64[ns]")
    assert _exact_time_unit(stamps) == "nanoseconds"
    assert _exact_time_unit(np.array([], dtype="datetime64[ns]")) == "seconds"


def test_summary_statistics_features():
    from pyrregular.models.summary_stats import SummaryStatistics

    X = np.array(
        [
            [[1.0, 3.0, nan, nan], [nan, nan, nan, nan]],  # channel 2 never observed
            [[2.0, 2.0, 2.0, 8.0], [0.0, 1.0, nan, nan]],
        ]
    )
    F = SummaryStatistics().fit(X).transform(X)
    # columns: mean x2, std x2, min x2, max x2
    np.testing.assert_allclose(
        F,
        [
            [2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 3.0, 0.0],
            [3.5, 0.5, np.std([2, 2, 2, 8]), 0.5, 2.0, 0.0, 8.0, 1.0],
        ],
    )


def test_summary_statistics_with_time_as_a_channel():
    # same values in both classes, different sampling times: the values alone
    # cannot tell the classes apart, the time given as one more channel can
    from sklearn.base import clone

    from pyrregular.models.summary_stats import summary_stats_rf_pipeline

    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 40)
    times = np.sort(
        rng.uniform(0, 1, (80, 20)) ** np.where(y == 0, 1, 3)[:, None], axis=1
    )
    values = np.ones((80, 1, 20))
    X = np.concatenate([values, times[:, None, :]], axis=1)
    train = np.arange(80) % 2 == 0

    with_time = clone(summary_stats_rf_pipeline).set_params(
        randomforestclassifier__n_estimators=50, randomforestclassifier__random_state=0
    )
    assert with_time.fit(X[train], y[train]).score(X[~train], y[~train]) > 0.9
    values_only = clone(with_time).fit(values[train], y[train])
    assert values_only.score(values[~train], y[~train]) <= 0.6


def test_sampling_statistics_features():
    from pyrregular.models.sampling_stats import SamplingStatistics

    X = np.array(
        [
            # signal 1 at t = 0, 1, 4; signal 2 at t = 1; times 0, 1, 4 and padding
            [[5.0, 7.0, 9.0, nan], [nan, 2.0, nan, nan], [0.0, 1.0, 4.0, nan]],
            # both signals observed at the same two times
            [[1.0, 1.0, nan, nan], [3.0, 3.0, nan, nan], [10.0, 20.0, nan, nan]],
        ]
    )
    F = SamplingStatistics().fit(X).transform(X)
    assert F.shape == (2, 11 * 2 + 4)
    count, fraction = F[:, 0:2], F[:, 2:4]
    gap_mean, gap_std, gap_min, gap_max = F[:, 4:6], F[:, 6:8], F[:, 8:10], F[:, 10:12]
    where_mean, where_median = F[:, 12:14], F[:, 18:20]
    np.testing.assert_allclose(count, [[3, 1], [2, 2]])
    np.testing.assert_allclose(fraction, [[1, 1 / 3], [1, 1]])
    np.testing.assert_allclose(gap_mean, [[2.0, 0.0], [10.0, 10.0]])  # one obs: no gap
    np.testing.assert_allclose(gap_std, [[1.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(gap_min, [[1.0, 0.0], [10.0, 10.0]])
    np.testing.assert_allclose(gap_max, [[3.0, 0.0], [10.0, 10.0]])
    # times on the series' own span: 0, 0.25, 1 for the first series
    np.testing.assert_allclose(where_mean, [[1.25 / 3, 0.25], [0.5, 0.5]])
    np.testing.assert_allclose(where_median, [[0.25, 0.25], [0.5, 0.5]])
    # series: timestamps, duration, mean and std of the gaps between timestamps
    np.testing.assert_allclose(F[:, -4:], [[3, 4, 2, 1], [2, 10, 10, 0]])
    # the values are never used
    Y = X.copy()
    Y[:, :2] = np.where(np.isnan(X[:, :2]), nan, 123.0)
    np.testing.assert_array_equal(SamplingStatistics().fit(Y).transform(Y), F)
    with pytest.raises(ValueError, match="concatenate_time"):
        SamplingStatistics().fit(X[:, :1])


def test_validate_configs_warns_about_missing_targets(da_tasks):
    from pyrregular.task_configs import validate_configs

    configs = da_tasks.attrs["configs"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # complete targets: no warning
        validate_configs(configs, da_tasks)
    target = da_tasks["y"].values.astype(float)
    target[0] = nan
    broken = da_tasks.assign_coords(y=("ts_id", target))
    with pytest.warns(UserWarning, match="'default'.*'y' is missing for 1 of 4"):
        validate_configs(configs, broken)
