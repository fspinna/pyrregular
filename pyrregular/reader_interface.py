import os.path
from abc import ABC, abstractmethod
from pathlib import Path

from xarray import DataArray

from pyrregular.data_utils import (
    data_final_folder,
    data_intermediate_folder,
    metadata_folder,
)
from pyrregular.data_versions import build_provenance
from pyrregular.io_utils import load_from_file, load_yaml, save_to_file
from pyrregular.ragged import save_netcdf
from pyrregular.task_configs import validate_configs


class ReaderInterface(ABC):
    """
    Abstract base class defining the interface for reading, fixing, and
    saving datasets as xarray DataArray objects in a consistent pipeline.

    Subclasses must implement:
      - read_original_version(verbose: bool) -> DataArray
      - _fix_intermediate_version(data: DataArray, verbose: bool) -> DataArray

    Public methods handle:
      - writing the “intermediate” and “final” HDF5 files
      - enriching metadata (timestamps, YAML metadata)
      - loading back intermediate and final versions
    """

    fast_to_test = False

    @staticmethod
    @abstractmethod
    def read_original_version(verbose) -> DataArray:
        pass

    @classmethod
    def save_final_version(cls, verbose=True, allow_dirty=False):
        data = cls.load_intermediate_version()
        data = cls.fix_intermediate_version(data, verbose, allow_dirty=allow_dirty)
        # final files are netCDF in the ragged layout (data-v2); intermediate
        # files stay in the old HDF5 layout
        save_netcdf(
            data, data_final_folder() / (str(cls.__get_name_from_classname()) + ".nc")
        )

    @classmethod
    def save_intermediate_version(cls, verbose=True):
        save_to_file(
            data_array=cls.read_original_version(verbose=verbose),
            filename=data_intermediate_folder()
            / (str(cls.__get_name_from_classname()) + ".h5"),
        )

    @staticmethod
    @abstractmethod
    def _fix_intermediate_version(data: DataArray, verbose=True) -> DataArray:
        return data

    @classmethod
    def fix_intermediate_version(
        cls, data: DataArray, verbose=True, allow_dirty=False
    ) -> DataArray:
        data = cls._fix_intermediate_version(data, verbose)
        metadata = cls._get_metadata()
        data.attrs = dict()  # shouldn't be necessary, but just to be sure
        # which code built the file, and when (refuses uncommitted builder code)
        data.attrs.update(build_provenance(allow_dirty=allow_dirty))
        data.attrs.update(metadata)
        # a config that names a missing column, or a split with other values than
        # train/test, stops the build here instead of reaching the published file
        validate_configs(data.attrs["configs"], data)
        return data

    @classmethod
    def load_intermediate_version(cls) -> DataArray:
        data = load_from_file(
            f"{data_intermediate_folder() / cls.__get_name_from_classname()}.h5"
        )
        return data

    @classmethod
    def load_final_version(cls) -> DataArray:
        data = load_from_file(
            f"{data_final_folder() / cls.__get_name_from_classname()}.nc"
        )
        return data

    @classmethod
    def _get_metadata(cls):
        metadata_file = f"{metadata_folder() / cls.__get_name_from_classname()}.yml"

        return load_yaml(metadata_file) if os.path.exists(metadata_file) else None

    @classmethod
    def __get_name_from_classname(cls):
        return Path(cls.__name__)
