import glob

import numpy as np
import pandas as pd
import sparse
from sklearn.preprocessing import LabelEncoder
from tqdm.auto import tqdm
from xarray import DataArray

from pyrregular.data_utils import data_original_folder
from pyrregular.io_utils import read_csv
from pyrregular.reader_interface import ReaderInterface


class Pamap2(ReaderInterface):

    @staticmethod
    def read_original_version(verbose) -> DataArray:
        return read_pamap(verbose=verbose)

    @staticmethod
    def _fix_intermediate_version(data: DataArray, verbose) -> DataArray:
        activity, activity_count = np.unique(data["activity_name"], return_counts=True)
        activity = activity[activity_count > 1]

        # as suggested by the authors, the transient activity (0) is discarded.
        # Selecting by position (not `where`) keeps the explicit NaNs.
        keep = data.activity_name.isin(activity) & (data.activity_name != "transient")
        data = data.isel(ts_id=np.flatnonzero(keep.to_numpy()))

        le = LabelEncoder()
        y = le.fit_transform(data["activity_id"].values)

        # split by subject: the test subjects are never seen in training. 106 and
        # 108 are the pair that leaves at least two test series for each of the 16
        # activities (playing_soccer was recorded for subjects 108 and 109 only).
        # data-v1 split the series at random, so every subject was on both sides.
        subjects = [s[1:] for s in data["subject_id"].values]  # "P106" -> "106"
        train_or_test = ["test" if s in TEST_SUBJECTS else "train" for s in subjects]
        data = data.assign_coords(
            split_default=("ts_id", train_or_test), class_default=("ts_id", y)
        )

        return data


TEST_SUBJECTS = {"106", "108"}

activity_names = {
    0: "transient",
    1: "lying",
    2: "sitting",
    3: "standing",
    4: "walking",
    5: "running",
    6: "cycling",
    7: "Nordic_walking",
    9: "watching_TV",
    10: "computer_work",
    11: "car driving",
    12: "ascending_stairs",
    13: "descending_stairs",
    16: "vacuum_cleaning",
    17: "ironing",
    18: "folding_laundry",
    19: "house_cleaning",
    20: "playing_soccer",
    24: "rope_jumping",
}


def get_column_names():
    column_names = ["timestamp_s", "activity_id", "heart_rate"]
    IMU = [
        "temperature",
        "acceleration_16g_0",
        "acceleration_16g_1",
        "acceleration_16g_2",
        "acceleration_6g_0",
        "acceleration_6g_1",
        "acceleration_6g_2",
        "gyroscope_0",
        "gyroscope_1",
        "gyroscope_2",
        "magnetometer_0",
        "magnetometer_1",
        "magnetometer_2",
        "orientation_0",
        "orientation_1",
        "orientation_2",
        "orientation_3",
    ]
    for imu_position in ["hand", "chest", "ankle"]:
        column_names += [f"{imu_position}_{signal_name}" for signal_name in IMU]

    return column_names


def _read_pamap(filenames, verbose=True):
    """Long-format DataFrames of the PAMAP2 files, a few signals at a time.

    A series is a stretch of rows with the same activity in one file. Transient
    rows (activity 0) are not read: the authors say to discard them.

    Missing values: the IMUs sample at 100 Hz, so a NaN is a value that was
    expected and lost (a sensor dropping out): it is kept as an explicit NaN.
    The heart rate is sampled at about 9 Hz: a NaN means "not sampled at this
    instant" and no cell is stored.
    """
    count = -1
    signals = get_column_names()[2:]
    id_vars = ["ts_id", "timestamp_s", "activity_id", "activity_name", "subject_id"]
    for file in tqdm(
        filenames,
        disable=not verbose,
        desc="reading PAMAP2 files",
        position=0,
        leave=False,
    ):
        subject_id = file.split("/")[-2][0] + file[:-4].split("subject")[-1]

        df_subject = pd.read_table(
            file, sep=r"\s+", header=None, names=get_column_names()
        )
        df_subject["activity_name"] = df_subject.activity_id.astype(int).map(
            activity_names
        )
        df_subject["subject_id"] = subject_id

        # a new series starts at each file and whenever the activity changes
        new_series = df_subject.activity_id.ne(df_subject.activity_id.shift())
        df_subject["ts_id"] = count + np.cumsum(new_series.to_numpy())
        count = int(df_subject["ts_id"].iloc[-1])

        df_subject = df_subject[df_subject.activity_id != 0]
        for start in range(0, len(signals), _SIGNALS_PER_FRAME):
            melted = df_subject.melt(
                id_vars=id_vars,
                value_vars=signals[start : start + _SIGNALS_PER_FRAME],
            )
            not_sampled = (melted["variable"] == "heart_rate") & melted["value"].isna()
            yield melted[~not_sampled]


_SIGNALS_PER_FRAME = 13


def read_pamap(verbose=True, filenames=None):
    if filenames is None:
        # sorted, so the numbering of the series does not depend on the machine
        # (data-v1 used the order of the file system)
        filenames = sorted(
            glob.glob(str(data_original_folder()) + "/pamap2/PAMAP2_Dataset/*/*.dat")
        )
    return read_csv(
        filenames=filenames,
        ts_id="ts_id",
        time_id="timestamp_s",
        signal_id="variable",
        value_id="value",
        dims={
            "ts_id": ["activity_id", "activity_name", "subject_id"],
            "signal_id": [],
            "time_id": ["timestamp_s"],
        },
        reader_fun=_read_pamap,
        verbose=verbose,
        keep_missing=True,
    )


if __name__ == "__main__":
    # Pamap2.save_unfixed(verbose=True)

    # Pamap2.save_fixed(verbose=True)
    dataset = Pamap2.load_final_version()
    print()

    # print(PAMAP2.read(False))
    # print(PAMAP2.load_unfixed())
    # print(PAMAP2.load_fixed())
