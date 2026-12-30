import glob

from sklearn.preprocessing import LabelEncoder
from xarray import DataArray

from pyrregular.data_utils import data_original_folder
from pyrregular.datasets.pamap2 import read_pamap
from pyrregular.reader_interface import ReaderInterface

# the test subjects of fold 0 of the MONSTER archive (the split used by the
# Multiverse archive)
TEST_SUBJECTS = {"102", "104"}


class Pamap2Protocol(ReaderInterface):
    """PAMAP2 with the protocol of the MONSTER archive, a variant of Pamap2.

    Only the Protocol files (12 activities, 9 subjects) and a split by subject:
    the test subjects are never seen in training. Pamap2 also has the Optional
    files (16 activities) and splits the series at random, so its subjects are in
    both train and test. The series are the same stretches of one activity, with
    the same handling of missing values.
    """

    @staticmethod
    def read_original_version(verbose) -> DataArray:
        files = sorted(
            glob.glob(str(data_original_folder()) + "/PAMAP2/Protocol/*.dat")
        )
        return read_pamap(verbose=verbose, filenames=files)

    @staticmethod
    def _fix_intermediate_version(data: DataArray, verbose) -> DataArray:
        y = LabelEncoder().fit_transform(data["activity_id"].values)
        subjects = [s[1:] for s in data["subject_id"].values]  # "P102" -> "102"
        split = ["test" if s in TEST_SUBJECTS else "train" for s in subjects]
        return data.assign_coords(
            split_default=("ts_id", split), class_default=("ts_id", y)
        )


if __name__ == "__main__":
    Pamap2Protocol.save_intermediate_version(verbose=True)
    Pamap2Protocol.save_final_version()
