"""
Utility functions và constants dùng chung trong dự án
"""
import os
from pathlib import Path
from typing import List


# ============================================================================
# CONSTANTS - Tránh code duplication
# ============================================================================

# Danh sách numeric features dùng cho model (đã thêm advanced features và extreme cases features)
NUMERIC_FEATURES: List[str] = [
	# Base features
	"capacity_mAh", "age_months", "cycles",
	"soc_start_pct", "avg_current_mA", "avg_voltage_V",
	"temperature_C", "duration_min", "soc_end_pct",
	"effective_capacity_mAh", "remaining_mAh_start",
	# Engineered features (basic)
	"current_mA_per_capacity_pct", "energy_remaining_Wh", "power_W",
	# Advanced interaction features
	"current_temperature", "soc_capacity", "current_voltage_ratio",
	"remaining_capacity_ratio", "effective_capacity_ratio",
	"soc_squared", "soc_sqrt",
	"capacity_fade", "age_cycles_interaction",
	# Extreme cases features (MỚI - để xử lý dataset khó)
	"is_cold", "is_hot", "is_extreme_temp",
	"temp_bin_cold", "temp_bin_normal", "temp_bin_warm", "temp_bin_hot",
	"is_old", "is_very_old", "high_cycles",
	"is_high_soc", "is_low_soc", "is_medium_soc",
	"temp_age_interaction", "soc_temp_interaction", "temp_cycles_interaction",
	"temp_squared", "temp_cold_effect", "temp_hot_effect",
	"degradation_rate", "cycles_degradation", "age_degradation",
	# one-hots added by add_engineered_features:
	"device_type_fan", "device_type_flashlight", "device_type_speaker",
]

# Device type one-hot columns
DEVICE_TYPE_COLS: List[str] = [
	"device_type_fan", 
	"device_type_flashlight", 
	"device_type_speaker"
]

# Valid device types
VALID_DEVICE_TYPES: List[str] = ["fan", "flashlight", "speaker"]


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def ensure_device_type_onehot(df) -> None:
	"""
	Đảm bảo các cột one-hot cho device_type tồn tại trong DataFrame.
	Nếu thiếu thì tạo với giá trị 0.0.
	
	Args:
		df: DataFrame cần kiểm tra (sẽ được modify in-place)
	"""
	for col in DEVICE_TYPE_COLS:
		if col not in df.columns:
			df[col] = 0.0


def get_project_root() -> Path:
	"""
	Lấy đường dẫn root của project.
	
	Returns:
		Path object trỏ đến project root
	"""
	current_file = Path(__file__).resolve()
	# src/utils.py -> project root
	return current_file.parent.parent

