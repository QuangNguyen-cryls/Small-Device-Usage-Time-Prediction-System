from typing import Dict
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
	"""Tính MAE, RMSE, R²"""
	return {
		"MAE": float(mean_absolute_error(y_true, y_pred)),
		"RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
		"R2": float(r2_score(y_true, y_pred))
	}


def interval_coverage(y_true: np.ndarray, y_lo: np.ndarray, y_hi: np.ndarray) -> float:
	"""Tính tỷ lệ y_true nằm trong [y_lo, y_hi]"""
	return float(np.mean((y_true >= y_lo) & (y_true <= y_hi)))


def group_mae(df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, by: str) -> pd.DataFrame:
	"""Tính MAE theo group"""
	tmp = df.copy()
	tmp["_y_true"], tmp["_y_pred"] = y_true, y_pred
	res = tmp.groupby(by).apply(lambda g: mean_absolute_error(g["_y_true"], g["_y_pred"])).reset_index()
	res.columns = [by, "MAE"]
	return res


