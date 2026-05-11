"""
Module quản lý cấu hình từ file config.yaml
"""
import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from src.utils import get_project_root


class Config:
	"""
	Class quản lý cấu hình tập trung.
	Load từ config.yaml và cung cấp access dễ dàng.
	"""
	
	_instance: Optional['Config'] = None
	_config: Dict[str, Any] = {}
	
	def __new__(cls):
		if cls._instance is None:
			cls._instance = super().__new__(cls)
			cls._instance._load_config()
		return cls._instance
	
	def _load_config(self) -> None:
		"""Load cấu hình từ file config.yaml"""
		project_root = get_project_root()
		config_path = project_root / "config.yaml"
		
		if not config_path.exists():
			self._config = self._get_default_config()
			return
		
		try:
			with open(config_path, 'r', encoding='utf-8') as f:
				self._config = yaml.safe_load(f) or {}
		except Exception as e:
			print(f"Warning: Không load được config.yaml: {e}. Dùng default config.")
			self._config = self._get_default_config()
	
	def _get_default_config(self) -> Dict[str, Any]:
		"""Trả về cấu hình mặc định nếu không có file config"""
		return {
			"model": {"lightgbm": {"n_estimators": 1000, "learning_rate": 0.03, "num_leaves": 128, "random_state": 42}},
			"evaluation": {"cv_n_splits": 5, "random_seed": 42},
			"paths": {"artifacts": "artifacts/", "reports": "reports/"}
		}
	
	def get(self, key_path: str, default: Any = None) -> Any:
		"""
		Lấy giá trị config theo đường dẫn (dùng dấu chấm).
		
		Ví dụ: config.get("model.lightgbm.n_estimators")
		
		Args:
			key_path: Đường dẫn đến key (dùng dấu chấm)
			default: Giá trị mặc định nếu không tìm thấy
		
		Returns:
			Giá trị config hoặc default
		"""
		keys = key_path.split('.')
		value = self._config
		
		for key in keys:
			if isinstance(value, dict) and key in value:
				value = value[key]
			else:
				return default
		
		return value
	
	def get_model_config(self, model_type: str = "lightgbm") -> Dict[str, Any]:
		"""
		Lấy cấu hình cho model.
		
		Args:
			model_type: Loại model (lightgbm, gradient_boosting, quantile, quantile_gb)
		
		Returns:
			Dict chứa hyperparameters
		"""
		return self.get(f"model.{model_type}", {})
	
	def get_path(self, path_key: str) -> str:
		"""
		Lấy đường dẫn từ config.
		
		Args:
			path_key: Key trong paths (artifacts, reports, logs, data)
		
		Returns:
			Đường dẫn (string)
		"""
		return self.get(f"paths.{path_key}", "")
	
	@property
	def random_seed(self) -> int:
		"""Random seed cho reproducibility"""
		return self.get("evaluation.random_seed", 42)
	
	@property
	def cv_n_splits(self) -> int:
		"""Số folds cho cross-validation"""
		return self.get("evaluation.cv_n_splits", 5)


# Singleton instance
config = Config()

