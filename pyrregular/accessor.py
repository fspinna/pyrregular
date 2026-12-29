import warnings

import numpy as np
import pandas as pd
import sparse
import xarray as xr

from pyrregular.conversion_utils import _reset_time_index
from pyrregular.io_utils import save_to_file


@xr.register_dataarray_accessor("irr")
class IrregularAccessor:
    def __init__(self, da):
        self._da = da
        self.dims = {dim: i for i, dim in enumerate(da.dims)}

    def __getitem__(self, key):
        out = self._da.__getitem__(key)
        if out["time_id"].size == 1:
            return out
        # keep only the timestamps where the selection has at least one value,
        # renumbering the time coordinates (sparse fancy indexing is slow)
        time_idx = out.dims.index("time_id")
        coords = out.data.coords
        times, new_time = np.unique(coords[time_idx], return_inverse=True)
        if times.size == out.sizes["time_id"]:
            return out
        coords = coords.copy()
        coords[time_idx] = new_time
        shape = list(out.shape)
        shape[time_idx] = times.size
        data = sparse.COO(
            coords, out.data.data, shape=tuple(shape), fill_value=out.data.fill_value
        )
        res = out.isel(time_id=slice(0, times.size)).copy(data=data)
        return res.assign_coords(
            {
                name: c.isel(time_id=times)
                for name, c in out.coords.items()
                if "time_id" in c.dims
            }
        )

    def sel(self, indexers=None, **indexers_kwargs):
        """Select by label, like ``DataArray.sel``, and drop the timestamps where
        the selection has no value, like ``.irr[...]``.

        Same result as ``da.sel(...).irr[:]``, in one step and without sparse
        fancy indexing (slow on large arrays, and compiled on its first call).
        Each indexer is a label, a list of labels or a label slice (e.g. a time
        range ``slice("2020-01-01", "2020-02-01")``) on a dimension of the array.
        A single label drops its dimension, as in ``DataArray.sel``.
        """
        indexers = {**(indexers or {}), **indexers_kwargs}
        positions = {}
        for dim, labels in indexers.items():
            if dim not in self.dims:
                raise ValueError(
                    f"{dim!r} is not a dimension of the array; dimensions are "
                    f"{tuple(self.dims)}"
                )
            positions[dim] = _label_positions(self._da.indexes[dim], labels)
        return self._isel(positions)

    def _isel(self, positions):
        """Positional selection on the COO coordinates with numpy (int, slice or
        array of positions per dimension), then drop the empty timestamps."""
        arr = self._da.data
        coords, data = arr.coords, arr.data
        keep = np.ones(arr.nnz, dtype=bool)
        new_coords, new_shape, new_dims, coord_index = [], [], [], {}
        for dim, axis in self.dims.items():
            n = arr.shape[axis]
            pos = positions.get(dim, slice(None))
            if isinstance(pos, slice):
                pos = np.arange(n)[pos]  # positions of a slice are distinct
                if pos.size == n:  # whole dimension: nothing to remap
                    new_coords.append(coords[axis])
                    new_shape.append(n)
                    new_dims.append(dim)
                    coord_index[dim] = slice(None)
                    continue
            elif np.ndim(pos) == 0:  # a single position drops the dimension
                keep &= coords[axis] == pos
                coord_index[dim] = int(pos)
                continue
            else:
                pos = np.asarray(pos, dtype=np.int64)
                if np.unique(pos).size != pos.size:
                    # repeated labels: let xarray do it
                    return self._da.isel(positions).irr[:]
            lookup = np.full(n, -1, dtype=np.int64)
            lookup[pos] = np.arange(pos.size)
            mapped = lookup[coords[axis]]
            keep &= mapped >= 0
            new_coords.append(mapped)
            new_shape.append(pos.size)
            new_dims.append(dim)
            coord_index[dim] = pos

        new_coords = [c[keep] for c in new_coords]
        data = data[keep]
        if "time_id" in new_dims and new_shape[new_dims.index("time_id")] != 1:
            # keep only the timestamps where the selection has at least one value
            # (a single timestamp is kept as is, as in .irr[...])
            t = new_dims.index("time_id")
            times, new_coords[t] = np.unique(new_coords[t], return_inverse=True)
            new_shape[t] = times.size
            before = coord_index["time_id"]
            coord_index["time_id"] = (
                times if isinstance(before, slice) else before[times]
            )
        out = sparse.COO(
            np.array(new_coords, dtype=np.int64).reshape(len(new_dims), -1),
            data,
            shape=tuple(new_shape),
            fill_value=arr.fill_value,
        )
        return xr.DataArray(
            out,
            dims=tuple(new_dims),
            coords={
                name: c.isel({d: coord_index[d] for d in c.dims})
                for name, c in self._da.coords.items()
            },
            attrs=self._da.attrs,
            name=self._da.name,
        )

    def get_task(self, task="default"):
        return self._da.attrs["configs"][task]

    def get_task_target_and_split(self, task="default"):
        task = self.get_task(task)
        return self._da[task["target"]].data, self._da[task["split"]].data

    def get_static_features(self, task="default"):
        """Per-series columns that are safe to use as features for a task.

        A DataFrame with one row per series (index ``ts_id``) and one column per
        per-series coordinate, without the task's target, the split columns and
        the columns in the task's ``exclude_from_features`` (the target in another
        form, or information that reveals it). The columns stay available as
        coordinates of the array.

        Files built before ``exclude_from_features`` existed (data-v1) carry no
        such list: a warning says so, and only target and splits are removed.
        """
        configs = self._da.attrs["configs"]
        config = configs[task]
        if "exclude_from_features" not in config:
            warnings.warn(
                f"the {task!r} task of this dataset has no exclude_from_features "
                "list (the file predates it), so columns that give the target away "
                "may be among the returned features: check them before use.",
                UserWarning,
                stacklevel=2,
            )
        excluded = set(config.get("exclude_from_features", []))
        excluded.add(config.get("target"))
        excluded.update(c.get("split") for c in configs.values())
        columns = {
            name: coord.values
            for name, coord in self._da.coords.items()
            if coord.dims == ("ts_id",) and name != "ts_id" and name not in excluded
        }
        index = pd.Index(self._da["ts_id"].values, name="ts_id")
        return pd.DataFrame(columns, index=index)

    def reset_time_index(
        self,
        ts_level=True,
        index_scale=None,
        absolute_time=True,
        concatenate_time=False,
        normalize_time=False,
    ):
        return _reset_time_index(
            arr=self._da.data,
            time_id=self._da["time_id"].data,
            ts_level=ts_level,
            ts_idx=self.dims["ts_id"],
            signal_idx=self.dims["signal_id"],
            time_idx=self.dims["time_id"],
            index_scale=index_scale,
            absolute_time=absolute_time,
            concatenate_time=concatenate_time,
            normalize_time=normalize_time,
        )

    def to_dense(
        self,
        reset_time_index=True,
        ts_level=True,
        index_scale=None,
        absolute_time=True,
        concatenate_time=False,
        normalize_time=False,
        return_mask=False,
    ):
        """Dense arrays ``X`` (values) and ``T`` (times), NaN where there is no value.

        return_mask: if True, return ``X, T, observed, expected``: two boolean
        arrays with the shape of ``X``. ``expected`` is True where the series has
        a cell (a value, or an explicit NaN: a value that was expected but is
        missing, see ``read_csv(keep_missing=True)``); ``observed`` is True where
        it has a value. Both are False on padding. Without explicit NaNs they are
        equal. With ``concatenate_time=True`` they also cover the time channels,
        where both are True wherever the step exists (its time is not NaN).
        """
        if reset_time_index:
            X, T = self.reset_time_index(
                ts_level=ts_level,
                index_scale=index_scale,
                absolute_time=absolute_time,
                concatenate_time=concatenate_time,
                normalize_time=normalize_time,
            )
            X, T = X.todense(), T.todense()
        else:
            # the global time axis is shared by all series: T is returned as is
            if concatenate_time:
                raise ValueError("concatenate_time=True requires reset_time_index=True")
            X, T = self._da.data.todense(), self._da["time_id"].data.reshape(1, 1, -1)
        if not return_mask:
            return X, T

        # stored cells, laid out like the values of X
        arr = self._da.data
        cells = sparse.COO(
            arr.coords, np.ones(arr.nnz), shape=arr.shape, fill_value=np.nan
        )
        if reset_time_index:
            cells, _ = _reset_time_index(
                arr=cells,
                time_id=self._da["time_id"].data,
                ts_level=ts_level,
                ts_idx=self.dims["ts_id"],
                signal_idx=self.dims["signal_id"],
                time_idx=self.dims["time_id"],
                index_scale=1,  # times are not used here
            )
        expected = ~np.isnan(cells.todense())
        axis = self.dims["signal_id"]
        # the value channels of X (a view: with concatenate_time X also has times)
        values = X[(slice(None),) * axis + (slice(0, expected.shape[axis]),)]
        observed = expected & ~np.isnan(values)
        if concatenate_time:
            exists = ~np.isnan(T)  # a step has a time exactly where it exists
            expected = np.concatenate([expected, exists], axis=axis)
            observed = np.concatenate([observed, exists], axis=axis)
        return X, T, observed, expected

    def to_tslearn(
        self,
        reset_time_index=True,
        ts_level=True,
        index_scale=None,
        absolute_time=True,
        concatenate_time=False,
    ):
        X, T = self.to_dense(
            reset_time_index=reset_time_index,
            ts_level=ts_level,
            index_scale=index_scale,
            absolute_time=absolute_time,
            concatenate_time=concatenate_time,
        )
        return np.swapaxes(X, 1, 2), np.swapaxes(T, 1, 2)

    def to_aeon(
        self,
        reset_time_index=True,
        ts_level=True,
        index_scale=None,
        absolute_time=True,
        concatenate_time=False,
    ):
        X, T = self.to_dense(
            reset_time_index=reset_time_index,
            ts_level=ts_level,
            index_scale=index_scale,
            absolute_time=absolute_time,
            concatenate_time=concatenate_time,
        )
        return X, T

    def to_sktime(
        self,
        reset_time_index=True,
        ts_level=True,
        index_scale=None,
        absolute_time=True,
        concatenate_time=False,
    ):
        X, T = self.to_dense(
            reset_time_index=reset_time_index,
            ts_level=ts_level,
            index_scale=index_scale,
            absolute_time=absolute_time,
            concatenate_time=concatenate_time,
        )
        return X, T

    def to_awkward(
        self,
        reset_time_index=True,
        ts_level=True,
        index_scale=None,
        absolute_time=True,
        concatenate_time=False,
        dropna=True,
    ):
        """Return ``to_list`` as awkward arrays (needs ``pip install awkward``)."""
        try:
            import awkward as ak
        except ImportError as e:
            raise ImportError("to_awkward needs awkward: pip install awkward") from e

        X, T = self.to_list(
            reset_time_index=reset_time_index,
            ts_level=ts_level,
            index_scale=index_scale,
            absolute_time=absolute_time,
            concatenate_time=concatenate_time,
            dropna=dropna,
        )
        return ak.Array(X), ak.Array(T)

    def to_list(
        self,
        reset_time_index=True,
        ts_level=True,
        index_scale=None,
        absolute_time=True,
        concatenate_time=False,
        dropna=True,
    ):
        """Return X and T as nested lists, X[i][j] being signal j of series i.

        dropna=True removes the padding. With ts_level=True each series has one
        timeline, T[i][0]: the timestamps where at least one signal has a value;
        X[i][j] keeps a NaN where signal j has no value at one of them, so
        X[i][j][k] is observed at T[i][0][k]. With ts_level=False each signal
        has its own timeline, T[i][j], and X[i][j] has no NaNs.
        """
        X, T = self.to_dense(
            reset_time_index=reset_time_index,
            ts_level=ts_level,
            index_scale=index_scale,
            absolute_time=absolute_time,
            concatenate_time=concatenate_time,
        )
        if not dropna:
            return X.tolist(), T.tolist()
        if len(T) != len(X):  # reset_time_index=False: one time axis for all series
            T = np.broadcast_to(T, (len(X),) + T.shape[1:])
        X_out, T_out = [], []
        for x, t in zip(X, T):
            if ts_level:
                keep = ~pd.isna(t[0]) & ~np.isnan(x).all(axis=0)
                X_out.append(x[:, keep].tolist())
                T_out.append(t[:, keep].tolist())
            else:
                X_out.append([row[~np.isnan(row)].tolist() for row in x])
                if len(t) == 1:  # one time axis shared by the signals
                    T_out.append([t[0][~np.isnan(row)].tolist() for row in x])
                else:
                    T_out.append([row[~pd.isna(row)].tolist() for row in t])
        return X_out, T_out

    def to_long(
        self,
        reset_time_index=True,
        ts_level=True,
        index_scale=None,
        absolute_time=True,
        static=False,
    ):
        """Return the data in long format: one row per observation.

        Columns are ts_id, signal_id, time_id and value_id, as read by read_csv.
        Ids are categoricals with the original labels. Times are the original
        values unless index_scale is given (then float, scaled like to_dense).
        absolute_time=False makes times relative to the first one of each series
        (or of each series/signal pair if ts_level=False). static=True adds every
        other coordinate as a column, repeated on each row.
        reset_time_index has no effect and is kept for backward compatibility.
        """
        arr = self._da.data
        idx = {dim: arr.coords[i] for dim, i in self.dims.items()}

        time = self._da["time_id"].values
        if index_scale is not None:
            time = time.astype(np.float64) * index_scale
        time = time[idx["time_id"]]
        if not absolute_time:
            group = [idx["ts_id"]] if ts_level else [idx["ts_id"], idx["signal_id"]]
            time = time - pd.Series(time).groupby(group).transform("min").to_numpy()

        columns = {
            "ts_id": _repeat(self._da["ts_id"].values, idx["ts_id"]),
            "signal_id": _repeat(self._da["signal_id"].values, idx["signal_id"]),
            "time_id": time,
            "value_id": arr.data,
        }
        if static:
            for name, coord in self._da.coords.items():
                if name in self.dims:
                    continue
                if coord.ndim == 0:
                    columns[name] = np.repeat(coord.values, arr.nnz)
                else:
                    columns[name] = _repeat(coord.values, idx[coord.dims[0]])
        return pd.DataFrame(columns)

    def to_netcdf(self, filename, complevel=1):
        """Write the dataset to a netCDF file in the ragged format: one row per
        observation, readable with plain xarray (see ``pyrregular.ragged``).
        ``load_from_file`` and ``xr.open_dataset(..., engine="pyrregular")`` read
        it back as the same sparse DataArray."""
        from pyrregular.ragged import save_netcdf

        save_netcdf(self._da, filename, complevel=complevel)

    def to_hdf5(self, filename, compression="gzip", compression_opts=1):
        save_to_file(
            data_array=self._da,
            filename=filename,
            compression=compression,
            compression_opts=compression_opts,
        )


def _label_positions(index, labels):
    """Positions in a pandas index of a label, a list of labels or a label slice."""
    if isinstance(labels, slice):
        return index.slice_indexer(labels.start, labels.stop, labels.step)
    if isinstance(labels, xr.DataArray):
        labels = labels.values
    if np.ndim(labels) == 0:
        pos = index.get_loc(labels)
        if not isinstance(pos, (int, np.integer)):
            raise KeyError(f"{labels!r} is not a unique label of {index.name!r}")
        return pos
    labels = np.asarray(labels)
    if labels.dtype.kind == "M" or index.dtype.kind == "M":
        labels = pd.DatetimeIndex(labels)
    pos = index.get_indexer(labels)
    if (pos < 0).any():
        raise KeyError(f"not all values found in index {index.name!r}")
    return pos


def _repeat(values, codes):
    """values[codes], as a categorical when values are strings or objects."""
    if values.dtype.kind in "OUS":
        cat = pd.Categorical(values)
        return pd.Categorical.from_codes(cat.codes[codes], cat.categories)
    return values[codes]
