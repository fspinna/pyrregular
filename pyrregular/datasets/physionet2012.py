import numpy as np
import pandas as pd
from xarray import DataArray

from pyrregular.data_utils import data_original_folder
from pyrregular.io_utils import (
    load_yaml,
    read_csv,
)
from pyrregular.reader_interface import ReaderInterface


class Physionet2012(ReaderInterface):
    @staticmethod
    def read_original_version(verbose=False):
        return read_physionet2012(verbose=verbose)

    @staticmethod
    def _fix_intermediate_version(data: DataArray, verbose=True) -> DataArray:
        # the protocol of the challenge: sets a and b for training, set c (the final
        # hidden test set, whose outcomes were released afterwards) for testing.
        # data-v1 had sets a (train) and b (test) only; the set of each record is in
        # the `set` coordinate.
        mapping = {"a": "train", "b": "train", "c": "test"}
        split = data["set"].to_numpy()
        split = [mapping[split[i]] for i in range(len(split))]
        data = data.assign_coords(split_default=("ts_id", split))
        return data


GENERAL_DESCRIPTORS = ["RecordID", "Age", "Gender", "Height", "ICUType"]
OUTCOMES = ["SAPS-I", "SOFA", "Length_of_stay", "Survival", "In-hospital_death"]


def _read_set(folder, set_name):
    """The records of one challenge set, in long format (one row per measurement)."""
    records = []
    # hidden files (the "._name" entries of archives made on macOS) are not records
    files = sorted(f for f in folder.glob("*.txt") if not f.name.startswith("."))
    for i, file in enumerate(files):
        df = pd.read_csv(file)
        df["record"] = i
        records.append(df)
    df = pd.concat(records, ignore_index=True)
    # set c has 2,403 rows with no parameter name (values between 1.6 and 4.2, 1,029
    # of them equal to the albumin measured at the same time). Which measurement
    # they are is not known: they are dropped.
    df = df[df["Parameter"].notna()]

    # the general descriptors are the first rows of a record (time 00:00): one
    # value per record. -1 means unknown.
    is_descriptor = df["Parameter"].isin(GENERAL_DESCRIPTORS)
    descriptors = (
        df[is_descriptor]
        .groupby(["record", "Parameter"])["Value"]
        .first()
        .unstack()
        .reindex(columns=GENERAL_DESCRIPTORS)
    )
    unknown = ["Gender", "Height"]
    descriptors[unknown] = descriptors[unknown].replace(-1, np.nan)

    # everything else is a measurement
    values = df[~is_descriptor & df["Value"].notna()]
    # 12 records (3 in set a, 7 in b, 2 in c) have no time series: after the
    # descriptors they only have the weight at admission. They are dropped.
    admission_weight = (values["Parameter"] == "Weight") & (values["Time"] == "00:00")
    has_series = set(values.loc[~admission_weight, "record"])
    values = values[values["record"].isin(has_series)]
    # a weight of -1 means unknown
    values = values[~((values["Parameter"] == "Weight") & (values["Value"] == -1))]
    values = values.join(descriptors, on="record")

    hours_minutes = values["Time"].str.split(":", expand=True).astype(int)
    values["Time_ID"] = hours_minutes[0] * 3600 + hours_minutes[1] * 60
    values["set"] = set_name
    return values.rename(columns={"Parameter": "variable", "Value": "value"}).drop(
        columns="record"
    )


def _dataset_physionet2012(filenames: dict):
    for set_name in SETS:
        outcomes = pd.read_csv(filenames[f"Outcomes-{set_name}"])
        # -1 means unknown. Survival (days from ICU admission to death) is left as
        # it is: there -1 means that no death was recorded.
        unknown = ["SAPS-I", "SOFA", "Length_of_stay"]
        outcomes[unknown] = outcomes[unknown].replace(-1, np.nan)
        values = _read_set(filenames[f"set-{set_name}"], set_name)
        yield values.join(outcomes.set_index("RecordID"), on="RecordID")


SETS = ("a", "b", "c")


def read_physionet2012(verbose=False, folder=None):
    if folder is None:
        folder = data_original_folder() / "physionet2012"
    attrs = load_yaml(str(folder / "attrs.yml"))
    return read_csv(
        filenames={
            **{f"set-{s}": folder / f"set-{s}" for s in SETS},
            **{f"Outcomes-{s}": folder / f"Outcomes-{s}.txt" for s in SETS},
        },
        ts_id="RecordID",
        time_id="Time_ID",
        signal_id="variable",
        value_id="value",
        dims={
            "ts_id": [
                "Age",
                "Gender",
                "Height",
                "ICUType",
                "SAPS-I",
                "SOFA",
                "Length_of_stay",
                "Survival",
                "In-hospital_death",
                "set",
            ],
            "signal_id": [],
            "time_id": ["Time"],
        },
        reader_fun=_dataset_physionet2012,
        attrs=attrs,
        verbose=verbose,
        time_index_as_datetime=False,
    )


if __name__ == "__main__":
    # Physionet2012.save_fixed()
    df = Physionet2012.load_final_version()
