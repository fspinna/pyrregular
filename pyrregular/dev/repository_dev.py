import pathlib

import pooch

from pyrregular.data_utils import data_final_folder
from pyrregular.data_versions import _PACKAGE_DIR, next_data_version


def new_registry_from_data_folder(folder=data_final_folder()):
    folder = pathlib.Path(folder)
    new_registry = {}
    # the final files of data-v2 on are netCDF; the .h5 files of data-v1 may sit
    # in the same folder and are not part of the new registry
    for file in sorted(pathlib.Path(folder).glob("*.nc")):
        new_registry[file.name] = pooch.file_hash(str(folder / file.name))
    return new_registry


def save_registry(folder=data_final_folder(), data_version=None):
    # the registry of the version being built: registry/<version>.txt
    data_version = data_version or next_data_version()
    with open(_PACKAGE_DIR / "registry" / f"{data_version}.txt", "w") as f:
        for name, hash in new_registry_from_data_folder(folder=folder).items():
            f.write(f"{name} {hash}\n")


if __name__ == "__main__":
    save_registry()
