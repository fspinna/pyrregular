import pathlib

import numpy as np
import pandas as pd

HUGGINGFACE_REPO_NAME = "pyrregular"
DATA_ORIGINAL_FOLDER = "data" + "/" + HUGGINGFACE_REPO_NAME + "/" + "data_original"
DATA_INTERMEDIATE_FOLDER = (
    "data" + "/" + HUGGINGFACE_REPO_NAME + "/" + "data_intermediate"
)
DATA_FINAL_FOLDER = "data" + "/" + HUGGINGFACE_REPO_NAME + "/" + "data_final"
METADATA_FOLDER = "metadata"


def get_project_root() -> pathlib.Path:
    return pathlib.Path(__file__).parent


def data_original_folder():
    return get_project_root() / ".." / DATA_ORIGINAL_FOLDER


def data_intermediate_folder():
    return get_project_root() / ".." / DATA_INTERMEDIATE_FOLDER


def data_final_folder():
    return get_project_root() / ".." / DATA_FINAL_FOLDER


def metadata_folder():
    return get_project_root() / ".." / METADATA_FOLDER


def list_final_datasets():
    """The final files built for the next data version (netCDF, ragged layout)."""
    return sorted(list(data_final_folder().glob("*.nc")))


def list_metadata_files():
    return sorted(list(metadata_folder().glob("*.yml")))


def list_registry_datasets(data_version=None):
    """The dataset names of a data version (``None``: the default one), as
    `load_dataset` takes them: without the file extension."""
    from pyrregular.data_versions import read_registry

    return sorted(_dataset_name(file) for file in read_registry(data_version))


def _dataset_name(file):
    return file.rsplit(".", 1)[0]


# the 34 datasets used in the pyrregular paper
PAPER_DATASETS = [
    # introduced in the paper
    "Abf",
    "Animals",
    "Garment",
    "GeolifeSupervised",
    "Ldfpa",
    "Mimic3Demo",
    "Pamap2",
    "Physionet2012",
    "Physionet2019",
    "Seabirds",
    "PortoTaxi",
    "Vehicles",
    # UEA/UCR: variable-length univariate
    "AllGestureWiimoteX",
    "AllGestureWiimoteY",
    "AllGestureWiimoteZ",
    "GestureMidAirD1",
    "GestureMidAirD2",
    "GestureMidAirD3",
    "GesturePebbleZ1",
    "GesturePebbleZ2",
    "PickupGestureWiimoteZ",
    "ShakeGestureWiimoteZ",
    "PLAID",
    # UEA/UCR: fixed-length univariate with missing values
    "DodgerLoopDay",
    "DodgerLoopGame",
    "DodgerLoopWeekend",
    "MelbournePedestrian",
    # UEA/UCR: variable-length multivariate
    "AsphaltObstaclesCoordinates",
    "AsphaltPavementTypeCoordinates",
    "AsphaltRegularityCoordinates",
    "CharacterTrajectories",
    "InsectWingbeat",
    "JapaneseVowels",
    "SpokenArabicDigits",
]


def list_paper_datasets(data_version=None):
    """The names of the paper's datasets in a data version (``None``: the default).

    ``PAPER_DATASETS`` holds today's names; a renamed dataset resolves to the
    name it has in the requested version (``Mimic3Demo`` is ``Mimic3`` in
    data-v1).
    """
    from pyrregular.data_versions import dataset_file

    return sorted(
        _dataset_name(dataset_file(name, data_version)) for name in PAPER_DATASETS
    )


def infer_static_columns(df, id_column, dropna=False):
    df_grouped = df.groupby(id_column).nunique(dropna=dropna)
    return [
        c
        for c in df_grouped.columns
        if np.array_equal(df_grouped[c].to_numpy(), np.ones(len(df_grouped[c])))
        and c != id_column
    ]


if __name__ == "__main__":
    out = list_registry_datasets()
