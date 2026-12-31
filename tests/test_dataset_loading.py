import pytest

from pyrregular import load_dataset
from pyrregular.data_versions import DATA_VERSIONS
from tests.constants import TEST_CASES_FAST as TEST_CASES

pytestmark = pytest.mark.network


@pytest.fixture(params=TEST_CASES)
def loaded_dataset(request):
    dataset = request.param
    try:
        df = load_dataset(dataset)["data"]
    except Exception as e:
        pytest.fail(f"Failed to load dataset {dataset}: {e}")
    return dataset, df


def test_dataset_dense_conversion(loaded_dataset):
    dataset, df = loaded_dataset
    try:
        X, _ = df.irr.to_dense()
    except Exception as e:
        pytest.fail(f"Failed to convert dataset {dataset} to dense: {e}")


@pytest.mark.parametrize("data_version", list(DATA_VERSIONS))
def test_registry_matches_files_at_data_revision(data_version):
    # a registry and the commit of its data version must change together: the
    # hashes must be those of the files at the pinned Hugging Face commit
    import requests

    from pyrregular.data_versions import read_registry

    url = (
        "https://huggingface.co/api/datasets/splandi/pyrregular/tree/"
        f"{DATA_VERSIONS[data_version]}/data_final"
    )
    tree = requests.get(url, timeout=60).json()
    remote = {
        entry["path"].split("/")[-1]: entry["lfs"]["oid"]
        for entry in tree
        if entry["type"] == "file" and "lfs" in entry
    }
    # the files of the other data versions sit in the same folder
    registry = read_registry(data_version)
    assert {name: remote.get(name) for name in registry} == registry
