import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xarray import DataArray

from pyrregular.data_utils import data_original_folder
from pyrregular.io_utils import read_csv
from pyrregular.reader_interface import ReaderInterface


class PortoTaxi(ReaderInterface):
    """Taxi trips in Porto, classified by how the taxi was called.

    Built from train.csv of the ECML/PKDD 2015 challenge (UCI dataset 339), one
    row per trip. A trip is kept when it has no missing data (MISSING_DATA is
    False), has 20 to 119 points and starts in the first 30 days of the file (from
    2013-07-01 00:00:53 UTC). The points after those 30 days are dropped, so 19
    trips at the end are shorter (down to 1 point).

    The series id is TRIP_ID, the class is CALL_TYPE (A: called through the
    central, B: taken at a taxi stand, C: other, e.g. hailed on the street), the
    signals are the longitude and latitude of POLYLINE, one point every 15 seconds
    from TIMESTAMP.

    data-v1 was built from a prepared file made elsewhere; these rules were
    worked out by comparing that file with the original, and give the same data.
    """

    fast_to_test = False

    @staticmethod
    def read_original_version(verbose=False):
        return read_taxi(verbose=verbose)

    @staticmethod
    def _fix_intermediate_version(data: DataArray, verbose) -> DataArray:
        ts_id_train, _, _, _ = train_test_split(
            data["ts_id"],
            data["class"],
            test_size=0.3,
            stratify=data["class"],
            random_state=42,
        )
        ts_id_train = set(ts_id_train.values)
        train_or_test = [
            "train" if i in ts_id_train else "test" for i in data["ts_id"].values
        ]
        data = data.assign_coords(split_default=("ts_id", train_or_test))

        data = data.assign_coords(
            class_default=("ts_id", LabelEncoder().fit_transform(data["class"])),
        )

        return data


FIRST_DAYS = 30
MIN_POINTS, MAX_POINTS = 20, 119
SECONDS_PER_POINT = 15


def _read_taxi(filenames: list):
    trips = pd.read_csv(
        filenames[0],
        usecols=["TRIP_ID", "CALL_TYPE", "TIMESTAMP", "MISSING_DATA", "POLYLINE"],
    )
    end = trips["TIMESTAMP"].min() + FIRST_DAYS * 24 * 3600
    # POLYLINE is "[[lon,lat],[lon,lat],...]", or "[]" for a trip with no point
    n_points = trips["POLYLINE"].str.count(r"\[") - 1
    n_points[trips["POLYLINE"] == "[]"] = 0
    trips = trips[
        ~trips["MISSING_DATA"]
        & n_points.between(MIN_POINTS, MAX_POINTS)
        & (trips["TIMESTAMP"] < end)
    ]

    points = [np.array(json.loads(polyline)) for polyline in trips["POLYLINE"]]
    lengths = np.array([len(p) for p in points])
    position = np.concatenate([np.arange(n) for n in lengths])
    df = pd.DataFrame(
        {
            "tid": np.repeat(trips["TRIP_ID"].to_numpy(), lengths),
            "class": np.repeat(trips["CALL_TYPE"].to_numpy(), lengths),
            "t": np.repeat(trips["TIMESTAMP"].to_numpy(), lengths)
            + SECONDS_PER_POINT * position,
            "longitude": np.concatenate(points)[:, 0],
            "latitude": np.concatenate(points)[:, 1],
        }
    )
    df = df[df["t"] < end]  # the points after the first 30 days are dropped
    yield df.melt(id_vars=["tid", "class", "t"], value_vars=["longitude", "latitude"])


def read_taxi(verbose=False):
    return read_csv(
        filenames=data_original_folder() / "taxi/taxi.csv",
        ts_id="tid",
        time_id="t",
        signal_id="variable",
        value_id="value",
        dims={
            "ts_id": ["class"],
            "signal_id": [],
            "time_id": [],
        },
        reader_fun=_read_taxi,
        verbose=verbose,
    )


if __name__ == "__main__":
    # PortoTaxi.save_unfixed(False)
    # PortoTaxi.save_fixed(True)

    # print(PortoTaxi.read(False))
    # print(PortoTaxi.load_unfixed())
    # print(PortoTaxi.load_fixed())
    PortoTaxi.save_final_version()
    df = PortoTaxi.load_final_version()
