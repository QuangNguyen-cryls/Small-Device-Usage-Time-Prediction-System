"""
Unit tests cho schema validation và feature engineering
"""
import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.schema import validate_schema, add_engineered_features, REQUIRED_COLUMNS


def create_valid_df():
	"""Tạo DataFrame hợp lệ để test"""
	return pd.DataFrame({
		'timestamp': ['2024-01-01 10:00:00', '2024-01-01 11:00:00'],
		'device_id': ['dev_001', 'dev_002'],
		'device_type': ['fan', 'flashlight'],
		'capacity_mAh': [2000.0, 1200.0],
		'age_months': [12, 6],
		'cycles': [50, 30],
		'soc_start_pct': [80.0, 60.0],
		'avg_current_mA': [500.0, 300.0],
		'avg_voltage_V': [3.7, 3.6],
		'temperature_C': [25.0, 30.0],
		'duration_sec': [3600.0, 1800.0],
		'soc_end_pct': [60.0, 40.0],
		'effective_capacity_mAh': [1900.0, 1150.0],
		'remaining_mAh_start': [1600.0, 720.0],
		'time_until_empty_min': [192.0, 144.0],
	})


def test_validate_schema_valid():
	"""Test validation với dữ liệu hợp lệ"""
	df = create_valid_df()
	# Không nên raise exception
	validate_schema(df)


def test_validate_schema_missing_columns():
	"""Test validation với thiếu cột"""
	df = create_valid_df()
	df = df.drop(columns=['capacity_mAh'])
	
	with pytest.raises(ValueError, match="Thiếu các cột bắt buộc"):
		validate_schema(df)


def test_validate_schema_invalid_device_type():
	"""Test validation với device_type không hợp lệ"""
	df = create_valid_df()
	df.loc[0, 'device_type'] = 'invalid_type'
	
	with pytest.raises(ValueError, match="device_type chứa giá trị không hợp lệ"):
		validate_schema(df)


def test_validate_schema_invalid_soc():
	"""Test validation với SOC ngoài [0,100]"""
	df = create_valid_df()
	df.loc[0, 'soc_start_pct'] = 150.0
	
	with pytest.raises(ValueError, match="soc_start_pct ngoài khoảng"):
		validate_schema(df)


def test_validate_schema_empty_df():
	"""Test validation với DataFrame rỗng"""
	df = pd.DataFrame()
	
	with pytest.raises(ValueError, match="DataFrame rỗng"):
		validate_schema(df)


def test_add_engineered_features():
	"""Test tạo engineered features"""
	df = create_valid_df()
	result = add_engineered_features(df)
	
	# Kiểm tra các feature mới được tạo
	assert 'duration_min' in result.columns
	assert 'current_mA_per_capacity_pct' in result.columns
	assert 'energy_remaining_Wh' in result.columns
	assert 'power_W' in result.columns
	
	# Kiểm tra one-hot encoding
	assert 'device_type_fan' in result.columns
	assert 'device_type_flashlight' in result.columns
	
	# Kiểm tra giá trị
	assert abs(result.loc[0, 'duration_min'] - 3600/60) < 0.01
	assert abs(result.loc[0, 'energy_remaining_Wh'] - (1600 * 3.7 / 1000)) < 0.01


def test_add_engineered_features_empty():
	"""Test với DataFrame rỗng"""
	df = pd.DataFrame()
	
	with pytest.raises(ValueError, match="DataFrame rỗng"):
		add_engineered_features(df)


def test_add_engineered_features_already_has_features():
	"""Test khi đã có sẵn một số features"""
	df = create_valid_df()
	df['duration_min'] = [60.0, 30.0]  # Đã có sẵn
	
	result = add_engineered_features(df)
	
	# Không nên tạo lại duration_min, nhưng vẫn tạo các feature khác
	assert 'energy_remaining_Wh' in result.columns
	assert 'power_W' in result.columns


if __name__ == "__main__":
	pytest.main([__file__, "-v"])

