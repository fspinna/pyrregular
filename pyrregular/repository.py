import os
from typing import Optional

import pooch
import xarray as xr

from pyrregular.data_versions import (
    DATA_VERSIONS,
    DEFAULT_DATA_VERSION,
    dataset_file,
    registry_path,
    resolve_data_version,
)
from pyrregular.io_utils import load_from_file

# Each data version is a fixed commit of the Hugging Face repo, tagged data-vN,
# so that a pyrregular release always downloads the files it was made for.
DATA_VERSION = DEFAULT_DATA_VERSION
DATA_REVISION = DATA_VERSIONS[DATA_VERSION]

_REPOSITORIES = {}


def _cache_path(data_version):
    # data-v1 keeps the original cache folder; later versions get their own
    # subfolder, so that different versions never overwrite each other
    path = pooch.os_cache("pyrregular")
    return path if data_version == "data-v1" else path / data_version


def get_repository(data_version=None):
    """The download repository of a data version (``None``: the default)."""
    data_version = resolve_data_version(data_version)
    if data_version not in _REPOSITORIES:
        repository = pooch.create(
            path=_cache_path(data_version),
            base_url=(
                "https://huggingface.co/datasets/splandi/pyrregular/resolve/"
                f"{DATA_VERSIONS[data_version]}/data_final/"
            ),
            registry=None,
        )
        repository.load_registry(registry_path(data_version))
        _REPOSITORIES[data_version] = repository
    return _REPOSITORIES[data_version]


REPOSITORY = get_repository()  # the default version


def download_dataset_from_huggingface(
    name, use_api_token=False, api_token=None, progressbar=True, data_version=None
):
    if use_api_token:
        if api_token is None:
            api_token = os.getenv("HF_TOKEN")
        if api_token is None:
            raise ValueError("You need to provide an API token to download the dataset")
        downloader = pooch.HTTPDownloader(
            progressbar=progressbar,
            headers={"Authorization": f"Bearer {api_token}"},
        )
    else:
        downloader = pooch.HTTPDownloader(progressbar=progressbar)
    return get_repository(data_version).fetch(name, downloader=downloader)


def load_dataset_from_file(name, api_token=None, data_version=None):
    """Download a dataset (if needed) and return the path of its file."""
    return download_dataset_from_huggingface(
        dataset_file(name, data_version),
        use_api_token=api_token is not None,
        api_token=api_token,
        data_version=data_version,
    )


def load_dataset_from_huggingface(name, api_token=None, data_version=None):
    return load_from_file(load_dataset_from_file(name, api_token, data_version))


def load_dataset_from_huggingface_via_xarray(
    name: str, api_token: Optional[str] = None, data_version: Optional[str] = None
) -> xr.Dataset:
    """Load a dataset from the online repository.

    Args:
        name (str): The name of the dataset, for example "Garment". An
            extension (".h5", ".nc") is accepted and ignored.
        api_token (Optional[str]): The API token to use for authentication.
        data_version (Optional[str]): The data version, for example "data-v1".
            By default, the latest version known to the installed release.

    Returns:
        xr.Dataset: A dataset loaded from Hugging Face.
    """
    file = load_dataset_from_file(name, api_token, data_version)
    return xr.load_dataset(file, engine="pyrregular")
