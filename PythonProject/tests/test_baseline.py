"""
Unit tests cho baseline prediction
"""
import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baseline import baseline_minutes_remaining, add_baseline_prediction


def test_baseline_minutes_remaining():
	"""Test hàm baseline_minutes_remaining"""
	remaining_mAh = pd.Series([1000, 500, 2000])
	avg_current_mA = pd.Series([100, 50, 200])
	
	result = baseline_minutes_remaining(remaining_mAh, avg_current_mA)
	
	# Kiểm tra kết quả: remaining_mAh / avg_current_mA * 60
	expected = pd.Series([1000/100*60, 500/50*60, 2000/200*60])
	np.testing.assert_array_almost_equal(result.values, expected.values, decimal=2)


def test_baseline_minutes_remaining_zero_current():
	"""Test với dòng điện = 0 (phải xử lý division by zero)"""
	remaining_mAh = pd.Series([1000, 500])
	avg_current_mA = pd.Series([0, 50])
	
	result = baseline_minutes_remaining(remaining_mAh, avg_current_mA)
	
	# Với current = 0, kết quả phải là inf hoặc NaN
	assert np.isinf(result.iloc[0]) or np.isnan(result.iloc[0])
	assert result.iloc[1] == 500/50*60


def test_add_baseline_prediction():
	"""Test hàm add_baseline_prediction với DataFrame"""
	df = pd.DataFrame({
		'remaining_mAh_start': [1000, 500, 2000],
		'avg_current_mA': [100, 50, 200],
		'time_until_empty_min': [600, 600, 1200]  # Target (không dùng trong baseline)
	})
	
	result = add_baseline_prediction(df)
	
	# Kiểm tra kết quả
	expected = pd.Series([1000/100*60, 500/50*60, 2000/200*60])
	np.testing.assert_array_almost_equal(result.values, expected.values, decimal=2)
	assert len(result) == len(df)


if __name__ == "__main__":
	pytest.main([__file__, "-v"])

