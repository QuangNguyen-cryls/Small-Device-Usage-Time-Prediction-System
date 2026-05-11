"""
Unit tests cho metrics
"""
import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.metrics import regression_metrics, interval_coverage, group_mae


def test_regression_metrics():
	"""Test tính toán regression metrics"""
	y_true = np.array([10.0, 20.0, 30.0])
	y_pred = np.array([11.0, 19.0, 31.0])
	
	result = regression_metrics(y_true, y_pred)
	
	# MAE = mean(|10-11|, |20-19|, |30-31|) = mean(1, 1, 1) = 1.0
	assert abs(result['MAE'] - 1.0) < 0.01
	
	# RMSE = sqrt(mean((10-11)^2, (20-19)^2, (30-31)^2)) = sqrt(mean(1, 1, 1)) = 1.0
	assert abs(result['RMSE'] - 1.0) < 0.01
	
	# R² phải gần 1 (dự đoán tốt)
	assert result['R2'] > 0.9


def test_regression_metrics_perfect():
	"""Test với dự đoán hoàn hảo"""
	y_true = np.array([10.0, 20.0, 30.0])
	y_pred = np.array([10.0, 20.0, 30.0])
	
	result = regression_metrics(y_true, y_pred)
	
	assert result['MAE'] == 0.0
	assert result['RMSE'] == 0.0
	assert result['R2'] == 1.0


def test_interval_coverage():
	"""Test tính coverage của interval"""
	y_true = np.array([10.0, 20.0, 30.0, 40.0])
	y_lo = np.array([8.0, 18.0, 28.0, 38.0])
	y_hi = np.array([12.0, 22.0, 32.0, 42.0])
	
	# Tất cả đều nằm trong interval
	coverage = interval_coverage(y_true, y_lo, y_hi)
	assert coverage == 1.0


def test_interval_coverage_partial():
	"""Test coverage khi một số giá trị nằm ngoài interval"""
	y_true = np.array([10.0, 20.0, 30.0, 40.0])
	# Đặt khoảng cho phần tử thứ 3 sao cho 30.0 NẰM NGOÀI khoảng [31, 32]
	y_lo = np.array([8.0, 18.0, 31.0, 38.0])
	y_hi = np.array([12.0, 22.0, 32.0, 42.0])
	
	# 3/4 giá trị nằm trong interval
	coverage = interval_coverage(y_true, y_lo, y_hi)
	assert abs(coverage - 0.75) < 0.01


def test_group_mae():
	"""Test tính group MAE"""
	df = pd.DataFrame({
		'device_type': ['fan', 'fan', 'flashlight', 'flashlight'],
		'y_true': [10.0, 12.0, 20.0, 22.0],
		'y_pred': [11.0, 13.0, 19.0, 21.0],
	})
	
	result = group_mae(df, df['y_true'].values, df['y_pred'].values, 'device_type')
	
	# MAE cho fan: mean(|10-11|, |12-13|) = 1.0
	# MAE cho flashlight: mean(|20-19|, |22-21|) = 1.0
	assert len(result) == 2
	assert 'device_type' in result.columns
	assert 'MAE' in result.columns


if __name__ == "__main__":
	pytest.main([__file__, "-v"])

