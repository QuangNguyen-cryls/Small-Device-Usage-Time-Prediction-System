from typing import List

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: List[str] = [
	"timestamp", "device_id", "device_type",
	"capacity_mAh", "age_months", "cycles",
	"soc_start_pct", "avg_current_mA", "avg_voltage_V",
	"temperature_C", "duration_sec", "soc_end_pct",
	"effective_capacity_mAh", "remaining_mAh_start",
	"time_until_empty_min",
]


def validate_schema(df: pd.DataFrame) -> None:
	"""
	Validate schema và giá trị của DataFrame. Báo lỗi chi tiết nếu có vấn đề.
	"""
	if df.empty:
		raise ValueError("DataFrame rỗng")
	
	missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
	if missing:
		raise ValueError(f"Thiếu các cột bắt buộc: {missing}")

	# Kiểm tra giá trị hợp lệ cho device_type
	valid_types = {"fan", "flashlight", "speaker"}
	invalid_types = set(df["device_type"].unique()) - valid_types
	if invalid_types:
		raise ValueError(f"device_type chứa giá trị không hợp lệ: {invalid_types}. Chỉ cho phép: {valid_types}")

	# Xác thực SOC trong khoảng [0,100]
	invalid_soc_start = df[(df["soc_start_pct"] < 0) | (df["soc_start_pct"] > 100)]
	if not invalid_soc_start.empty:
		raise ValueError(f"soc_start_pct ngoài khoảng [0,100]. Số dòng lỗi: {len(invalid_soc_start)}")
	
	invalid_soc_end = df[(df["soc_end_pct"] < 0) | (df["soc_end_pct"] > 100)]
	if not invalid_soc_end.empty:
		raise ValueError(f"soc_end_pct ngoài khoảng [0,100]. Số dòng lỗi: {len(invalid_soc_end)}")

	# Nhiệt độ hợp lý (mở rộng range để cho phép OOD tests)
	if ((df["temperature_C"] < -50) | (df["temperature_C"] > 100)).any():
		invalid_temp = df[(df["temperature_C"] < -50) | (df["temperature_C"] > 100)]
		raise ValueError(f"temperature_C ngoài khoảng hợp lý [-50, 100]°C. Số dòng lỗi: {len(invalid_temp)}")

	# Không âm
	for c in ["capacity_mAh", "avg_current_mA", "avg_voltage_V", "duration_sec",
	          "effective_capacity_mAh", "remaining_mAh_start"]:
		negative = df[df[c] < 0]
		if not negative.empty:
			raise ValueError(f"{c} chứa giá trị âm. Số dòng lỗi: {len(negative)}")
	
	# Kiểm tra logic: remaining_mAh không thể lớn hơn capacity
	invalid_remaining = df[df["remaining_mAh_start"] > df["capacity_mAh"] * 1.1]  # Cho phép 10% sai số
	if not invalid_remaining.empty:
		raise ValueError(f"remaining_mAh_start lớn hơn capacity_mAh. Số dòng lỗi: {len(invalid_remaining)}")


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
	"""
	Tạo các feature engineered từ dữ liệu gốc.
	Xử lý an toàn với division by zero và missing values.
	"""
	if df.empty:
		raise ValueError("DataFrame rỗng, không thể tạo features")
	
	out = df.copy()
	
	def _safe_add(col_name: str, value_func):
		"""Helper: Chỉ thêm feature nếu chưa tồn tại"""
		if col_name not in out.columns:
			out[col_name] = value_func()
	
	# Tránh chia cho 0
	_safe_add("current_mA_per_capacity_pct", lambda: out["avg_current_mA"] / np.maximum(out["capacity_mAh"], 1e-6) * 100.0)
	_safe_add("duration_min", lambda: out["duration_sec"] / 60.0)
	
	# Đặc trưng năng lượng (xử lý missing values)
	out["energy_remaining_Wh"] = (out["remaining_mAh_start"] * out["avg_voltage_V"]) / 1000.0
	out["power_W"] = (out["avg_current_mA"] * out["avg_voltage_V"]) / 1000.0
	
	# Interaction features (quan trọng cho model)
	_safe_add("current_temperature", lambda: out["avg_current_mA"] * out["temperature_C"])
	_safe_add("soc_capacity", lambda: out["soc_start_pct"] * out["capacity_mAh"] / 100.0)
	_safe_add("current_voltage_ratio", lambda: out["avg_current_mA"] / np.maximum(out["avg_voltage_V"], 1e-6))
	
	# Ratio features
	_safe_add("remaining_capacity_ratio", lambda: out["remaining_mAh_start"] / np.maximum(out["capacity_mAh"], 1e-6))
	_safe_add("effective_capacity_ratio", lambda: out["effective_capacity_mAh"] / np.maximum(out["capacity_mAh"], 1e-6))
	
	# Polynomial features cho SOC (quan trọng)
	_safe_add("soc_squared", lambda: out["soc_start_pct"] ** 2)
	_safe_add("soc_sqrt", lambda: np.sqrt(np.maximum(out["soc_start_pct"], 0)))
	
	# Age degradation features
	_safe_add("capacity_fade", lambda: 1.0 - (out["effective_capacity_mAh"] / np.maximum(out["capacity_mAh"], 1e-6)))
	_safe_add("age_cycles_interaction", lambda: out["age_months"] * out["cycles"])
	
	# ===== EXTREME CASES FEATURES (Cải thiện cho dataset khó) =====
	
	# Extreme temperature features
	_safe_add("is_cold", lambda: (out["temperature_C"] < 0).astype(float))
	_safe_add("is_hot", lambda: (out["temperature_C"] >= 50).astype(float))
	_safe_add("is_extreme_temp", lambda: np.logical_or(out["is_cold"], out["is_hot"]).astype(float))
	
	# Temperature bins
	_safe_add("temp_bin_cold", lambda: (out["temperature_C"] < 0).astype(float))
	_safe_add("temp_bin_normal", lambda: ((out["temperature_C"] >= 0) & (out["temperature_C"] < 40)).astype(float))
	_safe_add("temp_bin_warm", lambda: ((out["temperature_C"] >= 40) & (out["temperature_C"] < 50)).astype(float))
	_safe_add("temp_bin_hot", lambda: (out["temperature_C"] >= 50).astype(float))
	
	# Age degradation features
	_safe_add("is_old", lambda: (out["age_months"] >= 24).astype(float))
	_safe_add("is_very_old", lambda: (out["age_months"] >= 48).astype(float))
	_safe_add("high_cycles", lambda: (out["cycles"] >= 300).astype(float))
	
	# SOC features
	_safe_add("is_high_soc", lambda: (out["soc_start_pct"] >= 80).astype(float))
	_safe_add("is_low_soc", lambda: (out["soc_start_pct"] < 20).astype(float))
	_safe_add("is_medium_soc", lambda: ((out["soc_start_pct"] >= 20) & (out["soc_start_pct"] < 50)).astype(float))
	
	# Advanced interaction features cho extreme cases
	_safe_add("temp_age_interaction", lambda: out["temperature_C"] * out["age_months"])
	_safe_add("soc_temp_interaction", lambda: out["soc_start_pct"] * out["temperature_C"])
	_safe_add("temp_cycles_interaction", lambda: out["temperature_C"] * out["cycles"])
	
	# Temperature effects (non-linear)
	_safe_add("temp_squared", lambda: out["temperature_C"] ** 2)
	_safe_add("temp_cold_effect", lambda: out["is_cold"] * np.maximum(0, -(out["temperature_C"] + 10)))
	_safe_add("temp_hot_effect", lambda: out["is_hot"] * np.maximum(0, out["temperature_C"] - 50))
	
	# Degradation features (non-linear, log scale)
	_safe_add("degradation_rate", lambda: out["capacity_fade"] / np.maximum(out["age_months"] + 1, 1))
	_safe_add("cycles_degradation", lambda: np.log1p(out["cycles"] / 100.0))
	_safe_add("age_degradation", lambda: np.log1p(out["age_months"] / 12.0))
	
	# One-hot cho device_type (chỉ nếu cột tồn tại và chưa được one-hot)
	if "device_type" in out.columns:
		# Kiểm tra xem đã one-hot chưa
		device_cols = [c for c in out.columns if c.startswith("device_type_")]
		if not device_cols:
			out = pd.get_dummies(out, columns=["device_type"], drop_first=False, prefix="device_type")
	
	return out


