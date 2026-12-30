import numpy as np
import sparse
import xarray as xr
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from pyrregular.data_utils import (
    data_final_folder,
    data_original_folder,
    metadata_folder,
)
from pyrregular.data_versions import build_provenance
from pyrregular.io_utils import load_yaml
from pyrregular.ragged import save_netcdf

univariate_variable_length = [
    "AllGestureWiimoteX",
    "AllGestureWiimoteY",
    "AllGestureWiimoteZ",
    "GestureMidAirD1",
    "GestureMidAirD2",
    "GestureMidAirD3",
    "GesturePebbleZ1",
    "GesturePebbleZ2",
    "PickupGestureWiimoteZ",
    "PLAID",
    "ShakeGestureWiimoteZ",
]

# 4 fixed length univariate time series classification problems with missing values"""
univariate_missing_values = [
    "DodgerLoopDay",
    "DodgerLoopGame",
    "DodgerLoopWeekend",
    "MelbournePedestrian",
]

# 7 variable length multivariate time series classification problems [4]"""
multivariate_unequal_length = [
    "AsphaltObstaclesCoordinates",
    "AsphaltPavementTypeCoordinates",
    "AsphaltRegularityCoordinates",
    "CharacterTrajectories",
    "InsectWingbeat",
    "JapaneseVowels",
    "SpokenArabicDigits",
]


UEA_UCR_DATASETS = (
    univariate_variable_length + univariate_missing_values + multivariate_unequal_length
)


def save_fixed_dataset(dataset_name, allow_dirty=False):
    X_coo = sparse.load_npz(
        data_original_folder() / dataset_name / f"{dataset_name}.npz"
    )
    split = np.load(data_original_folder() / dataset_name / f"{dataset_name}_split.npy")
    target = np.load(
        data_original_folder() / dataset_name / f"{dataset_name}_target.npy"
    )
    le = LabelEncoder()
    target_num = le.fit_transform(target)
    # title, license, citation and task configs come from metadata/<name>.yml, as
    # for the other builders (data-v1 files carried placeholders instead). The
    # underscore keys of those files are build stamps of data-v1.
    metadata = load_yaml(str(metadata_folder() / f"{dataset_name}.yml"))
    metadata = {k: v for k, v in metadata.items() if not k.startswith("_")}
    metadata = {**build_provenance(allow_dirty=allow_dirty), **metadata}
    df = xr.DataArray(
        X_coo,
        dims=["ts_id", "signal_id", "time_id"],
        coords={
            "ts_id": np.arange(X_coo.shape[0]),
            "signal_id": np.arange(X_coo.shape[1]),
            "time_id": np.arange(X_coo.shape[2]),
        },
    )
    df = df.assign_coords(
        split_default=("ts_id", split),
        class_default=("ts_id", target_num),
        label=("ts_id", target),
    )
    df.attrs = metadata
    save_netcdf(df, data_final_folder() / (dataset_name + ".nc"))


def save_fixed_datasets():
    for dataset_name in tqdm(UEA_UCR_DATASETS):
        save_fixed_dataset(dataset_name)


if __name__ == "__main__":
    save_fixed_datasets()
