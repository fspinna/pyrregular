import sys
import warnings
from copy import deepcopy
from pathlib import Path

import numba as nb
import numpy as np
import sparse


@nb.njit(cache=True)
def _dense_rank(a):
    unique_values = np.unique(a)
    ranks = np.searchsorted(unique_values, a)
    return ranks


@nb.njit(cache=True)
def _find_breakpoints(a):
    return np.hstack(
        (np.array([0]), np.argwhere(np.diff(a)).ravel() + 1, np.array([len(a)]))
    )


@nb.njit(cache=True)
def _find_2d_breakpoints(a, b):
    return np.hstack(
        (
            np.array([0]),
            np.argwhere(np.diff(a) | np.diff(b)).ravel() + 1,
            np.array([len(a)]),
        )
    )


@nb.njit(parallel=True, cache=True)
def remove_fill_values_from_time_idx(
    coords, ts_level=True, ts_idx=0, signal_idx=1, time_idx=-1
):
    if ts_level:
        breakpoints = _find_breakpoints(coords[ts_idx, :])
    else:
        breakpoints = _find_2d_breakpoints(coords[ts_idx, :], coords[signal_idx, :])
    out = coords.copy()
    for i in nb.prange(len(breakpoints) - 1):
        start = breakpoints[i]
        end = breakpoints[i + 1]
        dense_time = _dense_rank(coords[time_idx, start:end])
        out[time_idx, start:end] = dense_time
    return out


_PACKAGE_DIR = str(Path(__file__).resolve().parent)


def _user_stacklevel():
    """stacklevel of the first caller outside pyrregular, so a warning points to
    the user's line and not to pyrregular's internals."""
    frame, level = sys._getframe(1), 1
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE_DIR):
        frame, level = frame.f_back, level + 1
    return level


def _time_scale(time_id, index_scale=None, normalize_time=False):
    """Factor that turns time_id into the float times returned by to_dense.

    An explicit index_scale is used as given. Otherwise datetimes become seconds,
    whatever their unit. Numeric times are still multiplied by 1e-9 (a factor meant
    for nanosecond datetimes), with a FutureWarning: from 0.6 they will be returned
    unchanged. normalize_time rescales the times anyway, so it does not warn.
    """
    if index_scale is not None:
        return index_scale
    dtype = np.asarray(time_id).dtype
    if dtype.kind == "M":
        unit, count = np.datetime_data(dtype)
        return count * (np.timedelta64(1, unit) / np.timedelta64(1, "s"))
    if not normalize_time:
        warnings.warn(
            "time_id is numeric, and the default index_scale multiplies it by 1e-9 "
            "(a conversion meant for nanosecond datetimes). From pyrregular 0.6 "
            "numeric times will be returned unchanged. Pass index_scale=1 to get "
            "them unchanged now, or index_scale=1e-9 to keep the current values; "
            "either silences this warning.",
            FutureWarning,
            stacklevel=_user_stacklevel(),
        )
    return 1e-9


def _reset_time_index(
    arr: sparse.COO,
    time_id: np.ndarray,
    ts_level=True,
    ts_idx=0,
    signal_idx=1,
    time_idx=-1,
    index_scale=None,
    absolute_time=True,
    concatenate_time=False,
    normalize_time=False,
):
    index_scale = _time_scale(time_id, index_scale, normalize_time)
    new_coords = remove_fill_values_from_time_idx(
        np.ascontiguousarray(arr.coords),
        ts_level=ts_level,
        ts_idx=ts_idx,
        signal_idx=signal_idx,
        time_idx=time_idx,
    )
    # time is now the position within each series: its length is the longest
    # series, not the number of global timestamps
    shape = list(arr.shape)
    shape[time_idx] = new_coords[time_idx].max() + 1 if arr.nnz else 0
    shape = tuple(shape)
    new_time_idx = sparse.COO(
        coords=new_coords,
        data=time_id.astype(np.float64)[arr.coords[time_idx]] * index_scale,
        shape=shape,
        fill_value=arr.fill_value,
    )
    if ts_level:
        new_time_idx = sparse.nanmax(new_time_idx, axis=signal_idx, keepdims=True)
    if not absolute_time:
        new_time_idx = new_time_idx - new_time_idx[:, :, 0:1]
    if normalize_time:
        abs_mean = sparse.nanmean(new_time_idx)
        new_time_idx = new_time_idx - sparse.nanmin(new_time_idx, axis=2, keepdims=True)
        new_time_idx = new_time_idx / (
            sparse.nanmax(new_time_idx, axis=2, keepdims=True) + (abs_mean * 1e-8)
        )  # avoids divisions by 0 when there is only 1 timestamp
    if concatenate_time:
        return (
            sparse.concatenate(
                [
                    sparse.COO(
                        coords=new_coords,
                        data=arr.data,
                        shape=shape,
                        fill_value=arr.fill_value,
                    ),
                    new_time_idx,
                ],
                axis=1,
            ),
            new_time_idx,
        )
    else:
        return (
            sparse.COO(
                coords=new_coords, data=arr.data, shape=shape, fill_value=arr.fill_value
            ),
            new_time_idx,
        )


def _to_pypots(X, y=None):
    if y is None:
        return dict(
            X=np.swapaxes(X, 1, 2),
        )
    else:
        return dict(
            X=np.swapaxes(X, 1, 2),
            y=y,
        )


def _to_tslearn(X):
    return X.swapaxes(1, 2)


def _fill_time_index(arr, nan_delta=1):
    T = deepcopy(arr)

    # time delta
    a_diff = T[:, :, 1:] - T[:, :, :-1]

    # mean time delta
    delta_mean = np.nanmean(a_diff, axis=2, keepdims=True)

    nans = np.isnan(delta_mean)
    if np.any(
        nans
    ):  # this can happen if there is only 1 valid value in the time series
        delta_mean[nans] = nan_delta

    # last timestep
    last_valid_t = np.nanmax(T, axis=2, keepdims=True)

    # find where the nans are
    nan_mask = np.isnan(T)

    # where nans are there is an increasing value from 1 to the last nan
    nan_indices = np.cumsum(nan_mask, axis=2)

    replacement = (last_valid_t + delta_mean * nan_indices)[nan_mask]
    T[nan_mask] = replacement
    return T
