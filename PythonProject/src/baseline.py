import numpy as np
import pandas as pd


def baseline_minutes_remaining(remaining_mAh: pd.Series, avg_current_mA: pd.Series) -> pd.Series:
	"""Tính thời gian còn lại: 60 * remaining_mAh / avg_current_mA"""
	remaining = remaining_mAh.astype(float)
	current = avg_current_mA.astype(float)
	with np.errstate(divide="ignore", invalid="ignore"):
		minutes = 60.0 * remaining / current
		minutes = minutes.where(current > 0, np.inf)
	return minutes


def add_baseline_prediction(df: pd.DataFrame) -> pd.Series:
	"""Thêm baseline prediction vào DataFrame"""
	return baseline_minutes_remaining(df["remaining_mAh_start"], df["avg_current_mA"])


