from glob import glob

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xarray import DataArray

from pyrregular.data_utils import data_original_folder
from pyrregular.io_utils import read_csv
from pyrregular.reader_interface import ReaderInterface


class TDrive(ReaderInterface):
    @staticmethod
    def read_original_version(verbose=False):
        attrs = super(TDrive, TDrive)._get_metadata()

        return read_csv(
            filenames=data_original_folder() / "t-drive/*.txt",
            ts_id="tid",
            time_id="timestamp",
            signal_id="variable",
            value_id="value",
            dims={
                "ts_id": [],
                "signal_id": [],
                "time_id": [],
            },
            reader_fun=_read_t_drive,
            attrs=attrs,
            verbose=verbose,
        )

    @staticmethod
    def _fix_intermediate_version(data: DataArray, verbose) -> DataArray:
        return data


_FILES_PER_FRAME = 500


def _read_t_drive(filenames: list):
    """Long tables of the taxi files, a few hundred taxis at a time.

    The times of the files are kept as they are written (no timezone is applied:
    data-v1 read them in the local time of the machine that built it).
    """
    files = sorted(glob(str(filenames[0])))
    for start in range(0, len(files), _FILES_PER_FRAME):
        tables = []
        for file in files[start : start + _FILES_PER_FRAME]:
            table = pd.read_csv(
                file, names=["tid", "timestamp", "longitude", "latitude"]
            )
            if len(table):
                tables.append(table)
        if not tables:
            continue
        table = pd.concat(tables, ignore_index=True)
        times = pd.to_datetime(table["timestamp"], format="%Y-%m-%d %H:%M:%S")
        # whole seconds since the epoch
        table["timestamp"] = (times - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
        yield table.melt(
            id_vars=["tid", "timestamp"], value_vars=["longitude", "latitude"]
        )


if __name__ == "__main__":
    TDrive.save_intermediate_version(False)
    TDrive.save_final_version(True)

    print(TDrive.read_original_version(False))
    print(TDrive.load_intermediate_version())
    print(TDrive.load_final_version())
