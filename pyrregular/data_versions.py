"""Data versions and build provenance.

A data version is a fixed commit of the Hugging Face repo, tagged ``data-vN``.
Each version has its registry (file names and sha256) in
``pyrregular/registry/<version>.txt``, so that a pyrregular release can load
every version it knows: ``load_dataset(name, data_version="data-v1")``.
"""

import pathlib
import re
import subprocess
import warnings
from datetime import datetime, timezone

# Oldest first; the last one is the default of this release.
DATA_VERSIONS = {
    "data-v1": "f416b1b432f248a73323222f2378d0e8433ca6d2",
    "data-v2": "d1ec098b30f9b7d81e84407ebb76b680e1f9e8eb",
}
DEFAULT_DATA_VERSION = list(DATA_VERSIONS)[-1]

# Datasets renamed in a data version: {version: {old name: new name}}.
# A new name also loads from the older versions; an old name still loads from
# the newer ones, with a warning.
RENAMED = {
    "data-v2": {
        "Mimic3": "Mimic3Demo",  # it is the MIMIC-III demo, not MIMIC-III
        "Ais": "AisVessels",
        "Taxi": "PortoTaxi",  # not to be confused with TDrive
    },
}

# Datasets removed in a data version: {version: {name: reason}}. They stay
# available in the versions before it.
REMOVED = {
    "data-v2": {
        "CombinedTrajectories": (
            "it is a copy of the GeoLife trajectories with altered dates "
            "(see GeolifeSupervised)"
        ),
        "Geolife": (
            "in data-v1 almost every series is a single point "
            "(see GeolifeSupervised)"
        ),
    },
}

_PACKAGE_DIR = pathlib.Path(__file__).parent


def _number(data_version):
    return int(data_version.rsplit("-v", 1)[1])


def resolve_data_version(data_version=None):
    """The name of a known data version (``None``: the default one)."""
    if data_version is None:
        return DEFAULT_DATA_VERSION
    if data_version not in DATA_VERSIONS:
        raise ValueError(
            f"Unknown data version {data_version!r}; "
            f"this release knows: {', '.join(DATA_VERSIONS)}."
        )
    return data_version


def registry_path(data_version=None):
    return _PACKAGE_DIR / "registry" / f"{resolve_data_version(data_version)}.txt"


def read_registry(data_version=None):
    """``{file name: sha256}`` of a data version."""
    lines = registry_path(data_version).read_text().splitlines()
    return dict(line.split() for line in lines if line.strip())


def dataset_file(name, data_version=None):
    """The file of a dataset in a data version.

    ``name`` is the dataset name; an extension, if given, is ignored, because
    the file format depends on the data version ("Garment", "Garment.h5" and
    "Garment.nc" are the same dataset). A renamed dataset loads under both
    names from every version (see ``RENAMED``).
    """
    from pyrregular.conversion_utils import _user_stacklevel

    data_version = resolve_data_version(data_version)
    registry = read_registry(data_version)
    stem = re.sub(r"\.(h5|nc)$", "", str(name))
    for renamed_in, names in RENAMED.items():
        if _number(renamed_in) <= _number(data_version):
            if stem in names:
                warnings.warn(
                    f"{stem} is called {names[stem]} since {renamed_in}; "
                    "the old name will stop working in a future release.",
                    FutureWarning,
                    stacklevel=_user_stacklevel(),
                )
                stem = names[stem]
        else:  # renamed later: this version still has the old name
            stem = {new: old for old, new in names.items()}.get(stem, stem)
    files = [file for file in registry if file.rsplit(".", 1)[0] == stem]
    if not files:
        for removed_in, names in REMOVED.items():
            if stem in names and _number(removed_in) <= _number(data_version):
                last = f"data-v{_number(removed_in) - 1}"
                raise ValueError(
                    f"{stem} was removed in {removed_in}: {names[stem]}. It is "
                    f'still available with data_version="{last}".'
                )
        raise ValueError(f"No dataset named {stem!r} in {data_version}.")
    return files[0]


def next_data_version():
    """The version that files built by this code belong to.

    Published versions are frozen, so a build is always for the one after the
    latest published version.
    """
    latest = max(_number(version) for version in DATA_VERSIONS)
    return f"data-v{latest + 1}"


def _git(*args):
    return subprocess.run(
        ["git", *args],
        cwd=_PACKAGE_DIR.parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def builder_commit(allow_dirty=False):
    """The git commit of the builder code.

    A file is stamped only by committed code: with uncommitted changes in
    ``pyrregular/`` or ``metadata/`` this raises, unless ``allow_dirty`` is
    set (for experiments), and then the commit carries the suffix ``-dirty``.
    Outside a git checkout the commit is unknown, which also needs
    ``allow_dirty``.
    """
    try:
        commit = _git("rev-parse", "HEAD")
        changed = _git("status", "--porcelain", "--", "pyrregular", "metadata")
    except (OSError, subprocess.CalledProcessError):
        commit, changed = "unknown", ""
        if not allow_dirty:
            raise RuntimeError(
                "Cannot find the git commit of pyrregular: datasets are built "
                "from a git checkout. Pass allow_dirty=True for an experiment."
            ) from None
    if changed:
        if not allow_dirty:
            raise RuntimeError(
                "Uncommitted changes in the builder code or metadata:\n"
                f"{changed}\n"
                "Commit them before building a dataset, or pass "
                "allow_dirty=True for an experiment."
            )
        commit += "-dirty"
    return commit


def build_provenance(allow_dirty=False):
    """Attributes that say which code built a dataset file, and when."""
    from pyrregular import __version__

    return {
        "data_version": next_data_version(),
        "pyrregular_version": __version__,
        "pyrregular_commit": builder_commit(allow_dirty=allow_dirty),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
