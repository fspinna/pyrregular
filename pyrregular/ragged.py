"""The ragged file format ("ragged-1"): one netCDF file per dataset.

The sparse array is stored as an ordinary xarray Dataset with one row per
observation, laid out as the CF conventions' contiguous ragged array
representation of time series, so plain xarray writes and reads the file::

    value(obs)          the value; NaN = expected but missing
    signal_index(obs)   position of the signal in signal_id
    time(obs)           the observation's own time
    row_size(ts_id)     number of observations of each series
    ts_id, signal_id    labels, with their per-series and per-signal coordinates

Observations are sorted by (series, signal, time). The time axis is not stored:
it is rebuilt on load from the times of the observations. Only a dataset with
time-level coordinates (``read_csv(dims={"time_id": [...]})``) also stores a
``time_id`` dimension, with those coordinates.

Attributes: ``pyrregular_format``; strings as they are, everything else (the
task configs, lists, numbers) as JSON, listed in ``pyrregular_json_attrs``; and
the CF attributes ``featureType`` (file), ``cf_role`` (ts_id) and
``sample_dimension`` (row_size).

In memory nothing changes: ``from_ragged`` returns the usual sparse DataArray.
"""

import json

import h5py
import numpy as np
import sparse
import xarray as xr

FORMAT = "ragged-1"
DIMS = ("ts_id", "signal_id", "time_id")
_VARIABLES = ("value", "signal_index", "time", "row_size")
_RESERVED_ATTRS = ("pyrregular_format", "pyrregular_json_attrs", "featureType")


def to_ragged(da):
    """The sparse DataArray as a plain Dataset in the ragged layout."""
    if set(da.dims) != set(DIMS):
        raise ValueError(f"the array must have dimensions {DIMS}, not {da.dims}")
    da = da.transpose(*DIMS)
    arr = da.data
    if not isinstance(arr, sparse.COO):
        raise TypeError("the array must hold a sparse.COO array")
    if not np.isnan(arr.fill_value):
        raise ValueError(f"the fill value must be NaN, not {arr.fill_value!r}")
    for dim in DIMS:
        _check_unique_labels(da, dim)
    for name in da.coords:
        if name in _VARIABLES or name == "obs":
            raise ValueError(f"a coordinate cannot be named {name!r} (reserved)")
    for name in da.attrs:
        if name in _RESERVED_ATTRS:
            raise ValueError(f"an attribute cannot be named {name!r} (reserved)")

    coords, values = arr.coords, arr.data
    if not _is_sorted(coords):
        order = np.lexsort(coords[::-1])
        coords, values = coords[:, order], values[order]
    if coords.shape[1] > 1 and (coords[:, 1:] == coords[:, :-1]).all(axis=0).any():
        raise ValueError("the array stores a cell (series, signal, time) twice")
    ts, signal, time = coords
    n_ts, n_signals, _ = arr.shape

    time_axis = da["time_id"].values
    if time_axis.dtype.kind == "M":
        time_axis = time_axis.astype("datetime64[ns]")
    data_vars = {
        "value": ("obs", values),
        "signal_index": ("obs", signal.astype(_smallest_int(n_signals))),
        "time": ("obs", time_axis[time]),
        "row_size": (
            "ts_id",
            np.bincount(ts, minlength=n_ts).astype(_smallest_int(arr.nnz)),
            {
                "long_name": "number of observations of each series",
                "sample_dimension": "obs",
            },
        ),
    }
    time_level = [
        name
        for name, coord in da.coords.items()
        if "time_id" in coord.dims and name != "time_id"
    ]
    if time_level:
        # time-level coordinates need the axis: keep it, for the times in use
        used = np.unique(time)
        kept = da.coords.to_dataset().isel(time_id=used)  # coordinates only
        new_coords = {name: kept[name].variable for name in da.coords}
        new_coords["time_id"] = ("time_id", time_axis[used])
    else:
        new_coords = {
            name: coord.variable
            for name, coord in da.coords.items()
            if name != "time_id"
        }
    attrs, as_json = {"pyrregular_format": FORMAT, "featureType": "timeSeries"}, []
    for name, value in da.attrs.items():
        if isinstance(value, str):
            attrs[name] = value
        else:
            attrs[name] = json.dumps(value, default=_json_default)
            as_json.append(name)
    attrs["pyrregular_json_attrs"] = json.dumps(as_json)
    ds = xr.Dataset(data_vars, coords=new_coords, attrs=attrs)
    ds["ts_id"].attrs["cf_role"] = "timeseries_id"
    return ds


def from_ragged(ds):
    """The sparse DataArray from a Dataset in the ragged layout."""
    version = ds.attrs.get("pyrregular_format")
    if version != FORMAT:
        raise ValueError(
            f"unknown pyrregular_format {version!r}: this version of pyrregular "
            f"reads {FORMAT!r}; the file may need a newer pyrregular"
        )
    n_ts, n_signals = ds.sizes["ts_id"], ds.sizes["signal_id"]
    ts = np.repeat(np.arange(n_ts), ds["row_size"].values)
    times = ds["time"].values
    if "time_id" in ds.dims:
        axis = ds["time_id"].values
        time = np.searchsorted(axis, times)
        if time.size and (time.max() >= axis.size or (axis[time] != times).any()):
            raise ValueError("an observation's time is not in the stored time_id")
    else:
        axis, time = np.unique(times, return_inverse=True)
    arr = sparse.COO(
        np.stack([ts, ds["signal_index"].values.astype(np.int64), time]),
        ds["value"].values,
        shape=(n_ts, n_signals, axis.size),
        fill_value=np.nan,
        has_duplicates=False,
        sorted=True,
    )
    coords = {"time_id": ("time_id", axis)}
    for name, variable in ds.variables.items():
        # every other variable is a coordinate (netCDF's `coordinates` attribute
        # is not used: it cannot name coordinates with spaces)
        if name in _VARIABLES:
            continue
        values = variable.values
        if values.dtype.kind == "O":
            values = values.astype(str)
        coords[name] = (variable.dims, values)
    as_json = set(json.loads(ds.attrs.get("pyrregular_json_attrs", "[]")))
    attrs = {
        name: json.loads(value) if name in as_json else value
        for name, value in ds.attrs.items()
        if name not in _RESERVED_ATTRS
    }
    return xr.DataArray(arr, dims=DIMS, coords=coords, attrs=attrs)


def save_netcdf(da, path, complevel=1):
    """Write the sparse DataArray to a netCDF file in the ragged layout."""
    ds = to_ragged(da)
    encoding = {}
    for name, variable in ds.variables.items():
        kind = variable.dtype.kind
        if kind in "iuf":
            # Byte shuffling helps integers (indices, counts, times) and hurts
            # measured floats, so it is on for integers only.
            encoding[name] = {
                "zlib": True,
                "complevel": complevel,
                "shuffle": kind != "f",
            }
        elif kind == "M":  # exact: integers in the coarsest unit that loses nothing
            encoding[name] = {
                "units": f"{_exact_time_unit(variable.values)} since 1970-01-01",
                "dtype": "int64",
                "zlib": True,
                "complevel": complevel,
                "shuffle": True,
            }
    ds.to_netcdf(path, engine="h5netcdf", encoding=encoding)


def load_netcdf(path):
    """Read a netCDF file in the ragged layout as the sparse DataArray."""
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        return from_ragged(ds.load())


def is_ragged_file(path):
    """Whether an HDF5 file is in the ragged layout (a netCDF4 file is also an
    HDF5 file, so the signature cannot tell it from the old custom layout)."""
    with h5py.File(path, "r") as f:
        return "pyrregular_format" in f.attrs


def _check_unique_labels(da, dim):
    labels = da[dim].values
    unique, counts = np.unique(labels, return_counts=True)
    if unique.size != labels.size:
        repeated = unique[counts > 1]
        examples = ", ".join(repr(v) for v in repeated[:5].tolist())
        raise ValueError(
            f"{dim} has {repeated.size} repeated label(s) (e.g. {examples}); "
            "the labels of a dimension must be unique"
        )


def _exact_time_unit(times):
    """Coarsest of seconds, milliseconds, microseconds, nanoseconds that stores
    the datetimes exactly. Whole seconds written as seconds compress about three
    times better than the same instants written as nanoseconds."""
    nanoseconds = np.asarray(times).astype("datetime64[ns]").astype(np.int64)
    for unit, size in (
        ("seconds", 10**9),
        ("milliseconds", 10**6),
        ("microseconds", 10**3),
    ):
        if not (nanoseconds % size).any():
            return unit
    return "nanoseconds"


def _is_sorted(coords):
    """Whether COO coordinates are in lexicographic (canonical) order."""
    if coords.shape[1] < 2:
        return True
    later = np.zeros(coords.shape[1] - 1, dtype=bool)  # strictly after the previous
    equal = np.ones(coords.shape[1] - 1, dtype=bool)
    for row in coords:
        later |= equal & (row[1:] > row[:-1])
        equal &= row[1:] == row[:-1]
    return bool((later | equal).all())


def _smallest_int(n):
    for dtype in (np.int16, np.int32, np.int64):
        if n <= np.iinfo(dtype).max:
            return dtype


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"attribute value {value!r} cannot be stored as JSON")
