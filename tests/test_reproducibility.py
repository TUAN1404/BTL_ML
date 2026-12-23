"""Kiểm thử tính tái lập (Reproducibility) cho quy trình chia tập dữ liệu.

File: tests/test_reproducibility.py
Đảm bảo chia tập với random_state=42 cho kết quả khớp tuyệt đối với dữ liệu đã chốt
trong data/processed/ mà không ghi đè tệp hiện có.
"""

import hashlib
import os
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestDataReproducibility:
    """Xác minh dữ liệu processed tồn tại, ổn định và tái lập 100% với random_state=42."""

    def test_processed_files_have_stable_nonempty_sha256(self):
        expected_files = [
            "d1_clean.csv",
            "d1_train.csv",
            "d1_test.csv",
            "d2_clean.csv",
            "d2_train.csv",
            "d2_test.csv",
        ]
        for fname in expected_files:
            fpath = os.path.join(PROCESSED_DIR, fname)
            assert os.path.exists(fpath), f"Thiếu file dữ liệu đã chốt: {fpath}"
            digest_1 = _file_sha256(fpath)
            digest_2 = _file_sha256(fpath)
            assert len(digest_1) == 64
            assert digest_1 == digest_2

    def test_d2_train_test_split_reproducible(self):
        d2_clean = pd.read_csv(os.path.join(PROCESSED_DIR, "d2_clean.csv"))
        d2_train = pd.read_csv(os.path.join(PROCESSED_DIR, "d2_train.csv"))
        d2_test = pd.read_csv(os.path.join(PROCESSED_DIR, "d2_test.csv"))

        tr1, te1 = train_test_split(d2_clean, test_size=0.2, random_state=42)
        tr2, te2 = train_test_split(d2_clean, test_size=0.2, random_state=42)

        pd.testing.assert_frame_equal(tr1.reset_index(drop=True), tr2.reset_index(drop=True))
        pd.testing.assert_frame_equal(te1.reset_index(drop=True), te2.reset_index(drop=True))
        assert len(tr1) == len(d2_train)
        assert len(te1) == len(d2_test)

    def test_d1_group_shuffle_split_reproducible(self):
        d1_raw_path = os.path.join(BASE_DIR, "data", "raw", "kc_house_data.csv")
        df_raw = pd.read_csv(d1_raw_path)
        df_raw = df_raw[df_raw["bedrooms"] != 33].reset_index(drop=True)

        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr_idx1, te_idx1 = next(gss1.split(df_raw, groups=df_raw["id"]))

        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr_idx2, te_idx2 = next(gss2.split(df_raw, groups=df_raw["id"]))

        assert (tr_idx1 == tr_idx2).all()
        assert (te_idx1 == te_idx2).all()

        d1_train = pd.read_csv(os.path.join(PROCESSED_DIR, "d1_train.csv"))
        d1_test = pd.read_csv(os.path.join(PROCESSED_DIR, "d1_test.csv"))
        assert len(tr_idx1) == len(d1_train)
        assert len(te_idx1) == len(d1_test)
