import ast
import warnings
from datetime import datetime, timedelta, timezone
from os import PathLike
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import sparse
import xarray as xr
import yaml
from tqdm.auto import tqdm
from xarray import DataArray


def save_to_file(
    data_array: xr.DataArray, filename: str, compression="gzip", compression_opts=1
):
    with h5py.File(filename, "w") as f:
        # Save sparse data and coordinates
        f.create_dataset(
            "data",
            data=data_array.data.data,
            compression=compression,
            compression_opts=compression_opts,
        )
        f.create_dataset(
            "coords",
            data=data_array.data.coords,
            compression=compression,
            compression_opts=compression_opts,
        )
        f.attrs["__shape"] = data_array.data.shape

        # Save xarray dimensions
        f.create_dataset("dims", data=np.array(data_array.dims, dtype="S"))

        # Save xarray coordinates
        for coord, values in data_array.coords.items():
            dims = data_array[coord].dims
            values = data_array[coord].values
            if values.dtype.kind == "M":  # Check for datetime dtype
                f.attrs[f"__{coord}/unit"] = np.datetime_data(values.dtype)[0]
                values = values.astype("int64")  # Convert to Unix timestamp
                f.attrs[f"__{coord}/type"] = "M"
            elif values.dtype.kind == "U":  # Check for Unicode dtype
                values = values.astype("S")  # Convert to byte string
                f.attrs[f"__{coord}/type"] = "U"
            else:
                f.attrs[f"__{coord}/type"] = values.dtype.kind
            f.create_dataset(f"coords_xarray/{coord}", data=values)
            f.create_dataset(
                f"coords_xarray_dims/{coord}", data=np.array(dims, dtype="S")
            )

        # Save metadata
        for key, value in data_array.attrs.items():
            f.attrs[key] = str(value)


def load_from_file(filename: str) -> xr.DataArray:
    """Load a dataset file: the ragged netCDF format or the older HDF5 layout."""
    from pyrregular.ragged import is_ragged_file, load_netcdf

    if is_ragged_file(filename):
        return load_netcdf(filename)
    with h5py.File(filename, "r") as f:
        # Load sparse data and coordinates
        data = f["data"][:]
        coords = f["coords"][:]
        shape = tuple(f.attrs["__shape"])
        s = sparse.COO(coords, data, shape=shape, fill_value=np.nan)
        dims = f["dims"][:].astype("U")

        # Load metadata (except for development metadata)
        attrs = {}
        for key in f.attrs.keys():
            if key[:2] == "__":
                continue  # Skip special attributes
            value = f.attrs[key]
            try:
                deserialized_value = ast.literal_eval(
                    value
                )  # Try to interpret the string as a Python literal
                attrs[key] = deserialized_value
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                attrs[key] = value  # not a literal: keep the original string

        # Load xarray dimension coordinates
        coords_xarray = {}
        for coord in f["coords_xarray"].keys():
            values = f[f"coords_xarray/{coord}"][:]
            kind = f.attrs[f"__{coord}/type"]
            if kind == "M":
                # files saved before the unit was stored are always in ns
                unit = f.attrs.get(f"__{coord}/unit", "ns")
                values = values.astype(f"datetime64[{unit}]").astype("datetime64[ns]")
            elif kind in ("U", "O"):
                try:
                    values = values.astype("U")
                except ValueError:
                    pass
            # numeric coords: h5py already returns the dtype they were saved with
            coords_xarray[coord] = (
                tuple(f[f"coords_xarray_dims/{coord}"][:].astype("U")),
                values,
            )
    da = xr.DataArray(data=s, dims=dims, coords=coords_xarray, attrs=attrs)
    return da


def load_yaml(filename: str):
    with open(filename, "r") as f:
        return yaml.safe_load(f)


def _read_csvs(filenames: list, chunksize=1000, reader_fun=None, **kwargs):
    for filename in filenames:
        # round_trip: correctly rounded floats, identical on every platform
        for df in pd.read_csv(
            filename, chunksize=chunksize, float_precision="round_trip"
        ):
            if reader_fun is None:
                for row in df.to_dict(orient="records"):
                    yield row
            else:
                reader_fun(df, **kwargs)


def _parse_filenames(filenames):
    if isinstance(filenames, str):
        filenames = [filenames]
    elif isinstance(filenames, PathLike):
        filenames = [str(filenames)]
    elif isinstance(filenames, dict):
        pass
    return filenames


def _key(row, columns):
    """The id tuple of a row. NaN is not equal to itself, and each chunk of the CSV
    reader creates its own NaN objects: use a single one, so that equal keys compare
    (and hash) equal instead of splitting an id or failing the static check."""
    return tuple(
        np.nan if isinstance(v, float) and v != v else v
        for v in (row[c] for c in columns)
    )


def _get_metadata(
    filenames: str | list | dict,
    ts_ids: list,
    time_ids: list,
    signal_ids: list,
    reader_fun=_read_csvs,
    verbose=False,
    **kwargs,
):
    dates = set()
    ids = set()
    signals = set()
    n_records = 0

    for row in tqdm(
        reader_fun(filenames=_parse_filenames(filenames), **kwargs),
        disable=not verbose,
        desc="Getting dataset metadata",
    ):
        dates.add(_key(row, time_ids))
        ids.add(_key(row, ts_ids))
        signals.add(_key(row, signal_ids))
        n_records += 1

    return dates, ids, signals, n_records


def _check_static(keys, id_name, static_names, hint):
    """Raise if an id has more than one value for a static column.

    read_csv identifies an id by the tuple (id, *static values), so a column that
    is not really static would silently split the id into several ones.
    """
    first = {}
    for key in keys:
        other = first.setdefault(key[0], key)
        if other != key:
            columns = [
                n
                for n, a, b in zip(static_names, other[1:], key[1:])
                if a is not b and a != b
            ]
            names = ", ".join(repr(c) for c in columns)
            verb = "is" if len(columns) == 1 else "are"
            raise ValueError(
                f"{names} {verb} not static for {id_name} {key[0]!r} (values "
                f"{other[1:]} and {key[1:]}). A static column must have one value "
                f"per id. {hint}"
            )


def read_csv_legacy(
    filenames: str | list | dict,
    ts_id: str = "ts_id",
    signal_id="signal_id",
    time_id="time_id",
    value_id="value_id",
    dims=None,  # {dim1: [coords...], dim2: [coords...], ...}
    reader_fun=_read_csvs,
    time_index_as_datetime=True,
    verbose=False,
    attrs=None,
    **kwargs,
):
    """The original row-by-row implementation of `read_csv` (two passes over the
    input, one Python step per row). Deprecated: same result as `read_csv`, much
    slower; kept for comparison and will be removed in a later release."""
    warnings.warn(
        "read_csv_legacy is deprecated and will be removed; use read_csv, which "
        "gives the same result.",
        DeprecationWarning,
        stacklevel=2,
    )
    if attrs is None:
        attrs = {}

    if dims is None:  # there are no static variables
        dims = {
            "ts_id": [],
            "signal_id": [],
            "time_id": [],
        }

    # get metadata
    dates, ids, signals, n_records = _get_metadata(
        filenames=_parse_filenames(filenames),
        ts_ids=[ts_id] + dims["ts_id"],
        signal_ids=[signal_id] + dims["signal_id"],
        time_ids=[time_id] + dims["time_id"],
        reader_fun=reader_fun,
        verbose=verbose,
        **kwargs,
    )

    # a static column must have one value per id, otherwise the id would be split
    _check_static(
        ids,
        ts_id,
        dims["ts_id"],
        hint='If it changes over time, move it to dims["time_id"] or use it as a '
        "signal; if each value should be its own series, include it in the series id.",
    )
    _check_static(
        signals,
        signal_id,
        dims["signal_id"],
        hint="If it differs between series, move it to dims['ts_id'].",
    )
    _check_static(
        dates,
        time_id,
        dims["time_id"],
        hint="If it differs between series, move it to dims['ts_id'] or use it as a signal.",
    )

    # date strings are parsed before sorting, so the time axis follows real time
    parsed_dates = None
    if time_index_as_datetime and all(isinstance(d[0], str) for d in dates):
        dates = list(dates)
        parsed_dates = dict(zip(dates, pd.to_datetime([d[0] for d in dates])))
        sorted_dates = sorted(dates, key=lambda d: (parsed_dates[d], d[1:]))
    else:
        sorted_dates = sorted(dates)

    # create mapping from idx to id for each dimension
    dims_mapping = dict(
        time_id=dict([(k, v) for v, k in enumerate(sorted_dates)]),
        ts_id=dict([(k, v) for v, k in enumerate(sorted(ids))]),
        signal_id=dict([(k, v) for v, k in enumerate(sorted(signals))]),
    )

    sparse_matrix = sparse.DOK(
        shape=(len(ids), len(signals), len(dates)), fill_value=np.nan
    )

    for row in tqdm(
        reader_fun(filenames=_parse_filenames(filenames), **kwargs),
        total=n_records,
        disable=not verbose,
        desc="Reading dataset",
    ):
        date = _key(row, [time_id] + dims["time_id"])
        signal = _key(row, [signal_id] + dims["signal_id"])
        id = _key(row, [ts_id] + dims["ts_id"])
        value = row[value_id]

        # these should not happen because a nan value should be omitted in the long format but just in case
        if value == "":
            value = np.nan
        elif pd.isna(value):
            value = np.nan

        sparse_matrix[
            dims_mapping["ts_id"][id],
            dims_mapping["signal_id"][signal],
            dims_mapping["time_id"][date],
        ] = value

    if parsed_dates is not None:
        date = [parsed_dates[d] for d in dims_mapping["time_id"].keys()]
    elif time_index_as_datetime:
        # epoch seconds as UTC, so the result does not depend on the machine's timezone
        date = pd.to_datetime(
            [float(d[0]) for d in dims_mapping["time_id"].keys()], unit="s"
        )
    else:
        date = [d[0] for d in dims_mapping["time_id"].keys()]

    xarr = DataArray(
        sparse_matrix.to_coo(),
        dims=("ts_id", "signal_id", "time_id"),
        coords=dict(
            [
                ("ts_id", [id[0] for id in dims_mapping["ts_id"]]),
                ("signal_id", [id[0] for id in dims_mapping["signal_id"]]),
                ("time_id", date),
            ]
            + [
                (ts_some, ("ts_id", [k[i + 1] for k in dims_mapping["ts_id"]]))
                for i, ts_some in enumerate(dims["ts_id"])
            ]
            + [
                (
                    signal_some,
                    ("signal_id", [k[i + 1] for k in dims_mapping["signal_id"]]),
                )
                for i, signal_some in enumerate(dims["signal_id"])
            ]
            + [
                (time_some, ("time_id", [k[i + 1] for k in dims_mapping["time_id"]]))
                for i, time_some in enumerate(dims["time_id"])
            ]
        ),
        attrs=attrs,
    )
    xarr["ts_id"] = xarr["ts_id"].astype("str")
    xarr["signal_id"] = xarr["signal_id"].astype("str")
    if xarr["time_id"].dtype.kind == "M":
        # one unit everywhere (pandas >= 3 parses to [us]): to_dense's default
        # index_scale=1e-9 and load_from_file both assume nanoseconds
        xarr["time_id"] = xarr["time_id"].values.astype("datetime64[ns]")

    # Replace None with np.nan
    for coord in xarr.coords:
        if coord in ["ts_id", "signal_id", "time_id"]:
            continue
        else:
            xarr[coord].values = np.array(
                [np.nan if v is None else v for v in xarr[coord].values]
            )

    return xarr


_ROWS_PER_FRAME = 100_000


def _read_csv_frames(filenames, chunksize=_ROWS_PER_FRAME, **kwargs):
    """Default reader: the CSV files in chunks, as DataFrames."""
    for filename in filenames:
        # round_trip: correctly rounded floats, identical on every platform
        yield from pd.read_csv(
            filename, chunksize=chunksize, float_precision="round_trip", **kwargs
        )


def _frames(items, columns):
    """Long-format DataFrames from a reader that yields DataFrames or dict rows."""
    rows = []
    for item in items:
        if isinstance(item, pd.DataFrame):
            if rows:
                yield pd.DataFrame.from_records(rows, columns=columns)
                rows = []
            yield item[columns]
        else:
            rows.append(item)
            if len(rows) >= _ROWS_PER_FRAME:
                yield pd.DataFrame.from_records(rows, columns=columns)
                rows = []
    if rows:
        yield pd.DataFrame.from_records(rows, columns=columns)


class _Dimension:
    """Labels of one dimension (series, signals or times), built chunk by chunk.

    Each chunk is numbered locally (pd.factorize on the id column); finalize merges
    the label tables, checks that the static columns have one value per id, sorts
    the ids and gives each chunk the map from its local codes to the final ones.
    """

    def __init__(self, id_name, static_names):
        self.id_name = id_name
        self.static_names = list(static_names)
        # a static column may be the id column itself (Pamap2: the time in seconds)
        self.columns = list(dict.fromkeys([id_name] + self.static_names))
        self.tables = []  # per chunk: the distinct (id, *statics) rows

    def add(self, df):
        codes, _ = pd.factorize(df[self.id_name], use_na_sentinel=False)
        # distinct rows, in order of first appearance; codes are in the same order
        self.tables.append(df[self.columns].drop_duplicates(ignore_index=True))
        return codes

    def finalize(self, hint, parse_dates=False):
        table = pd.concat(self.tables, ignore_index=True).drop_duplicates(
            ignore_index=True
        )
        self._check_static(table, hint)
        ids = table[self.id_name]
        self.is_date_string = parse_dates and bool(
            len(ids) and ids.map(lambda v: isinstance(v, str)).all()
        )
        if self.is_date_string:
            # date strings are parsed before sorting, so the axis follows real time
            self.parsed = pd.to_datetime(list(ids))
            order = np.argsort(self.parsed.values, kind="stable")
        elif ids.dtype.kind in "iufb":
            order = np.argsort(ids.to_numpy(), kind="stable")
        else:
            values = ids.tolist()
            order = np.array(sorted(range(len(values)), key=values.__getitem__))
        order = order.astype(np.int64)
        self.table = table.iloc[order].reset_index(drop=True)
        if self.is_date_string:
            self.parsed = self.parsed[order]
        self.size = len(self.table)
        # final code of every id
        self._index = pd.Index(self.table[self.id_name])

    def local_to_final(self, chunk):
        """Final code of each local code of a chunk (local code = first appearance)."""
        local_ids = self.tables[chunk][self.id_name].drop_duplicates()
        return self._index.get_indexer(local_ids)

    def _check_static(self, table, hint):
        """Raise if an id has more than one value for a static column.

        An id with two static values would otherwise be split into two ids.
        """
        if not self.static_names:
            return
        dup = table[self.id_name].duplicated(keep=False)
        if not dup.any():
            return
        first_id = table.loc[dup, self.id_name].iloc[0]
        rows = table[dup & (table[self.id_name] == first_id)].head(2)
        a, b = (tuple(r) for r in rows[self.static_names].astype(object).values)
        columns = [n for n, x, y in zip(self.static_names, a, b) if not _same(x, y)]
        names = ", ".join(repr(c) for c in columns)
        verb = "is" if len(columns) == 1 else "are"
        raise ValueError(
            f"{names} {verb} not static for {self.id_name} {_py(first_id)!r} "
            f"(values {tuple(map(_py, a))} and {tuple(map(_py, b))}). A static "
            f"column must have one value per id. {hint}"
        )


def _epoch_seconds_to_datetime(seconds):
    """Epoch seconds (UTC) as a nanosecond DatetimeIndex, without float noise.

    A float holds about 16 significant digits, so today's epoch seconds
    (1e9) are exact to the microsecond, not to the nanosecond: converting
    them directly turns 1243433005.127 into ...05.127000093. The fraction is
    rounded to the decimals a float can hold at that magnitude (at most 9).
    """
    seconds = np.asarray(seconds)
    if seconds.dtype.kind in "iub":
        return pd.to_datetime(seconds.astype(np.int64), unit="s").as_unit("ns")
    seconds = seconds.astype(float)
    if not len(seconds):
        return pd.to_datetime(seconds, unit="s").as_unit("ns")
    largest = max(float(np.max(np.abs(seconds))), 1.0)
    digits = int(np.clip(np.floor(-np.log10(np.spacing(largest))), 0, 9))
    whole = np.floor(seconds)
    fraction = np.round((seconds - whole) * 10**digits).astype(np.int64)
    nanoseconds = whole.astype(np.int64) * 10**9 + fraction * 10 ** (9 - digits)
    return pd.to_datetime(nanoseconds, unit="ns").as_unit("ns")


def _py(v):
    return v.item() if isinstance(v, np.generic) else v


def _same(x, y):
    return x is y or x == y or (pd.isna(x) and pd.isna(y))


def read_csv(
    filenames: str | list | dict,
    ts_id: str = "ts_id",
    signal_id="signal_id",
    time_id="time_id",
    value_id="value_id",
    dims=None,  # {dim1: [coords...], dim2: [coords...], ...}
    reader_fun=None,
    time_index_as_datetime=True,
    verbose=False,
    attrs=None,
    keep_missing=False,
    **kwargs,
):
    """Build the sparse DataArray from long-format rows (one row per observation).

    keep_missing: what a row with an empty or NaN value means. False (default):
    nothing, the cell stays empty, as if the row were not there. True: a value
    was expected at that time but is missing; the cell is stored with an explicit
    NaN, so it keeps its place in the series (``to_dense(return_mask=True)`` then
    tells it apart from padding) and ``attrs["explicit_missing"]`` is set to True.
    """
    if attrs is None:
        attrs = {}
    if keep_missing:
        attrs = {**attrs, "explicit_missing": True}
    if dims is None:  # there are no static variables
        dims = {"ts_id": [], "signal_id": [], "time_id": []}
    if reader_fun is None:
        reader_fun = _read_csv_frames

    series = _Dimension(ts_id, dims["ts_id"])
    signals = _Dimension(signal_id, dims["signal_id"])
    times = _Dimension(time_id, dims["time_id"])
    columns = list(
        dict.fromkeys(series.columns + signals.columns + times.columns + [value_id])
    )

    # one pass over the input: local codes and values per chunk
    chunks = []
    for df in tqdm(
        _frames(reader_fun(filenames=_parse_filenames(filenames), **kwargs), columns),
        disable=not verbose,
        desc="Reading dataset",
    ):
        values = df[value_id]
        if values.dtype.kind not in "iufb":
            values = values.replace("", np.nan)
        chunks.append(
            (
                series.add(df),
                signals.add(df),
                times.add(df),
                values.to_numpy(dtype=np.float64, na_value=np.nan),
            )
        )

    series.finalize(
        hint='If it changes over time, move it to dims["time_id"] or use it as a '
        "signal; if each value should be its own series, include it in the series id."
    )
    signals.finalize(hint="If it differs between series, move it to dims['ts_id'].")
    times.finalize(
        hint="If it differs between series, move it to dims['ts_id'] or use it as a signal.",
        parse_dates=time_index_as_datetime,
    )

    # final codes, rows in input order
    coords = [[], [], []]
    data = []
    for i, (*local, values) in enumerate(chunks):
        for k, (dim, codes) in enumerate(zip((series, signals, times), local)):
            coords[k].append(dim.local_to_final(i)[codes])
        data.append(values)
    coords = np.array(
        [np.concatenate(c) if c else np.zeros(0, np.int64) for c in coords]
    )
    data = np.concatenate(data) if data else np.zeros(0)

    # one value per cell: the last row wins. A missing value (NaN) leaves the cell
    # empty, as when assigning into a sparse.DOK, unless keep_missing: then it is
    # stored as an explicit NaN (expected but missing)
    order = np.lexsort(coords[::-1])  # stable: rows of a cell stay in input order
    coords, data = coords[:, order], data[order]
    if data.size:
        last = np.ones(data.size, dtype=bool)
        last[:-1] = (coords[:, 1:] != coords[:, :-1]).any(axis=0)
        coords, data = coords[:, last], data[last]
    keep = np.ones(data.size, dtype=bool) if keep_missing else ~np.isnan(data)
    shape = (series.size, signals.size, times.size)
    matrix = sparse.COO(
        coords[:, keep],
        data[keep],
        shape=shape,
        fill_value=np.nan,
        has_duplicates=False,
        sorted=True,
    )

    time_ids = times.table[time_id]
    if times.is_date_string:
        date = times.parsed
    elif time_index_as_datetime:
        # epoch seconds as UTC, so the result does not depend on the machine's timezone
        date = _epoch_seconds_to_datetime(time_ids.to_numpy())
    else:
        date = time_ids.tolist()

    xarr = DataArray(
        matrix,
        dims=("ts_id", "signal_id", "time_id"),
        coords=dict(
            [
                ("ts_id", series.table[ts_id].tolist()),
                ("signal_id", signals.table[signal_id].tolist()),
                ("time_id", date),
            ]
            + [(n, ("ts_id", series.table[n].tolist())) for n in dims["ts_id"]]
            + [(n, ("signal_id", signals.table[n].tolist())) for n in dims["signal_id"]]
            + [(n, ("time_id", times.table[n].tolist())) for n in dims["time_id"]]
        ),
        attrs=attrs,
    )
    xarr["ts_id"] = xarr["ts_id"].astype("str")
    xarr["signal_id"] = xarr["signal_id"].astype("str")
    if xarr["time_id"].dtype.kind == "M":
        # one unit everywhere (pandas >= 3 parses to [us]): to_dense's default
        # index_scale=1e-9 and load_from_file both assume nanoseconds
        xarr["time_id"] = xarr["time_id"].values.astype("datetime64[ns]")

    # Replace None with np.nan
    for coord in xarr.coords:
        if coord in ["ts_id", "signal_id", "time_id"]:
            continue
        xarr[coord].values = np.array(
            [np.nan if v is None else v for v in xarr[coord].values]
        )

    return xarr


def get_current_aoe_time():
    aoe_tz = timezone(timedelta(hours=-12))
    current_time_aoe = datetime.now(timezone.utc).astimezone(aoe_tz)
    return current_time_aoe.isoformat()
