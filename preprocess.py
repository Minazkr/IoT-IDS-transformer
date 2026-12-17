
"""
Zero-Leakage Preprocessing Pipeline for FCHAM
---------------------------------------------
Implements Algorithm 2 from Section 4.1 of the paper:
1. Resolves duplicate feature vectors with conflicting targets.
2. Performs stratified 60/10/10/20 data partitioning.
3. Fits imputation, scaling, and one-hot encoding STRICTLY on the training fold.
4. Transforms validation, calibration, and test folds using frozen training parameters.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer


class DataCurator:
    """Handles whole-dataset deduplication and conflict resolution (Algorithm 2, Step 4)."""

    @staticmethod
    def remove_conflicting_and_duplicates(df: pd.DataFrame, feature_cols: list, target_col: str) -> pd.DataFrame:
        # ۱. شناسایی و حذف رکوردهایی که ویژگی‌های یکسان ولی برچسب‌های متناقض دارند
        conflicting_mask = df.duplicated(subset=feature_cols, keep=False) & ~df.duplicated(
            subset=feature_cols + [target_col], keep=False
        )
        df_clean = df[~conflicting_mask].copy()

        # ۲. حذف داده‌های دقیقاً تکراری (نگه‌داشتن اولین نمونه)
        df_clean = df_clean.drop_duplicates(subset=feature_cols + [target_col], keep='first')
        return df_clean


class ZeroLeakagePreprocessor:
    """Data processing pipeline ensuring zero information leakage from held-out splits."""

    def __init__(self, num_cols: list, cat_cols: list = None):
        self.num_cols = num_cols
        self.cat_cols = cat_cols if cat_cols else []

        # ترنسفورمرهای لایه آموزش (Strictly fitted on Train)
        self.num_imputer = SimpleImputer(strategy='median')
        self.scaler = StandardScaler()
        self.cat_imputer = SimpleImputer(strategy='most_frequent')
        self.encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        self.is_fitted = False

    def fit_train(self, df_train: pd.DataFrame) -> np.ndarray:
        """Fits all preprocessing models ONLY on training data."""
        processed_parts = []

        # پردازش ویژگی‌های عددی
        if self.num_cols:
            num_data = self.num_imputer.fit_transform(df_train[self.num_cols])
            num_scaled = self.scaler.fit_transform(num_data)
            processed_parts.append(num_scaled)

        # پردازش ویژگی‌های متنی/دسته‌ای (مانند KDD Cup 99)
        if self.cat_cols:
            cat_data = self.cat_imputer.fit_transform(df_train[self.cat_cols])
            cat_encoded = self.encoder.fit_transform(cat_data)
            processed_parts.append(cat_encoded)

        self.is_fitted = True
        return np.hstack(processed_parts)

    def transform_heldout(self, df_heldout: pd.DataFrame) -> np.ndarray:
        """Transforms validation/calibration/test data using frozen parameters."""
        assert self.is_fitted, "Pipeline must be fitted on training fold first!"
        processed_parts = []

        if self.num_cols:
            num_data = self.num_imputer.transform(df_heldout[self.num_cols])
            num_scaled = self.scaler.transform(num_data)
            processed_parts.append(num_scaled)

        if self.cat_cols:
            cat_data = self.cat_imputer.transform(df_heldout[self.cat_cols])
            cat_encoded = self.encoder.transform(cat_data)
            processed_parts.append(cat_encoded)

        return np.hstack(processed_parts)


def partition_dataset(df: pd.DataFrame, target_col: str, seed: int = 42):
    """
    Performs 60/10/10/20 train/val/calib/test split with class stratification (Section 4.1.2).
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # ۶۰٪ برای آموزش، ۴۰٪ برای بقیه بخش‌ها
    X_train, X_rem, y_train, y_rem = train_test_split(
        X, y, test_size=0.40, random_state=seed, stratify=y
    )

    # تقسیم ۴۰٪ باقی‌مانده به ۲۰٪ تست و ۲۰٪ (۱۰٪ val + ۱۰٪ calib)
    X_test, X_pool, y_test, y_pool = train_test_split(
        X_rem, y_rem, test_size=0.50, random_state=seed, stratify=y_rem
    )

    # تقسیم ۱۰٪ validation و ۱۰٪ calibration
    X_val, X_calib, y_val, y_calib = train_test_split(
        X_pool, y_pool, test_size=0.50, random_state=seed + 1, stratify=y_pool
    )

    return (X_train, y_train), (X_val, y_val), (X_calib, y_calib), (X_test, y_test)
