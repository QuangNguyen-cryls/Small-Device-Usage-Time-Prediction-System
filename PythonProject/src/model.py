from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
	import lightgbm as lgb
	HAS_LGBM = True
except Exception:  # pragma: no cover
	lgb = None
	HAS_LGBM = False

from src.config import config

TARGET = "time_until_empty_min"


@dataclass
class ModelArtifacts:
	model_path: str
	q_lo_path: str
	q_hi_path: str
	config_path: str


def build_feature_pipeline(numeric_features: List[str]) -> Pipeline:
	"""
	Tạo pipeline cho model chính (point prediction).
	
	Args:
		numeric_features: Danh sách tên các feature số
	
	Returns:
		Pipeline với preprocessing và regressor
	"""
	preprocess = ColumnTransformer(
		transformers=[
			("num", StandardScaler(), numeric_features),
		],
		remainder="drop",
	)

	# Bộ học chính (hồi quy) - Load hyperparameters từ config
	if HAS_LGBM:
		lg_params = config.get_model_config("lightgbm")
		base = lgb.LGBMRegressor(
			n_estimators=lg_params.get("n_estimators", 1000),
			learning_rate=lg_params.get("learning_rate", 0.03),
			num_leaves=lg_params.get("num_leaves", 128),
			subsample=lg_params.get("subsample", 0.8),
			colsample_bytree=lg_params.get("colsample_bytree", 0.8),
			max_depth=lg_params.get("max_depth", 8),
			min_child_samples=lg_params.get("min_child_samples", 20),
			reg_alpha=lg_params.get("reg_alpha", 0.1),
			reg_lambda=lg_params.get("reg_lambda", 0.1),
			random_state=config.random_seed,
			force_col_wise=True,
			verbosity=-1
		)
	else:
		gb_params = config.get_model_config("gradient_boosting")
		base = GradientBoostingRegressor(
			n_estimators=gb_params.get("n_estimators", 200),
			learning_rate=gb_params.get("learning_rate", 0.05),
			max_depth=gb_params.get("max_depth", 5),
			subsample=gb_params.get("subsample", 0.8),
			random_state=config.random_seed
		)

	pipeline = Pipeline([("pre", preprocess), ("reg", base)])
	return pipeline


def build_quantile_model(numeric_features: List[str], alpha: float) -> Pipeline:
	"""
	Tạo mô hình quantile regression để ước lượng khoảng tin cậy.
	
	Args:
		numeric_features: Danh sách tên các feature số
		alpha: Quantile level (0.05 cho lower, 0.95 cho upper)
	
	Returns:
		Pipeline với preprocessing và quantile regressor
	"""
	pre = ColumnTransformer([("num", StandardScaler(), numeric_features)], remainder="drop")
	
	if HAS_LGBM:
		q_params = config.get_model_config("quantile")
		q = lgb.LGBMRegressor(
			objective="quantile",
			alpha=alpha,
			n_estimators=q_params.get("n_estimators", 1200),
			learning_rate=q_params.get("learning_rate", 0.02),
			num_leaves=q_params.get("num_leaves", 128),
			max_depth=q_params.get("max_depth", 8),
			subsample=q_params.get("subsample", 0.8),
			colsample_bytree=q_params.get("colsample_bytree", 0.8),
			min_child_samples=q_params.get("min_child_samples", 20),
			reg_alpha=q_params.get("reg_alpha", 0.1),
			reg_lambda=q_params.get("reg_lambda", 0.1),
			random_state=config.random_seed,
			force_col_wise=True,
			verbosity=-1
		)
	else:
		q_gb_params = config.get_model_config("quantile_gb")
		q = GradientBoostingRegressor(
			loss="quantile",
			alpha=alpha,
			n_estimators=q_gb_params.get("n_estimators", 300),
			learning_rate=q_gb_params.get("learning_rate", 0.03),
			max_depth=q_gb_params.get("max_depth", 5),
			subsample=q_gb_params.get("subsample", 0.8),
			random_state=config.random_seed
		)
	
	return Pipeline([("pre", pre), ("reg", q)])


def train_models(df: pd.DataFrame, numeric_features: List[str], groups: Optional[np.ndarray] = None,
                 use_validation: bool = True, validation_split: float = 0.2):
	"""
	Train các models: point prediction và quantile models.
	Có thể sử dụng validation set và early stopping.
	
	Args:
		df: DataFrame chứa dữ liệu training
		numeric_features: Danh sách tên các feature số
		groups: Optional group labels (chưa dùng trong hàm này)
		use_validation: Có dùng validation set không
		validation_split: Tỷ lệ validation set
	
	Returns:
		Tuple (model, q_lo, q_hi) - point model và 2 quantile models
	"""
	from sklearn.model_selection import train_test_split
	
	X = df[numeric_features]
	y = df[TARGET].values

	# Split train/validation nếu cần
	if use_validation and len(df) > 100:  # Chỉ split nếu đủ dữ liệu
		X_train, X_val, y_train, y_val = train_test_split(
			X, y, test_size=validation_split, random_state=config.random_seed
		)
	else:
		X_train, X_val, y_train, y_val = X, X, y, y
		use_validation = False

	# Train point prediction model
	model = build_feature_pipeline(numeric_features)
	
	if HAS_LGBM and use_validation:
		# LightGBM có thể dùng early stopping
		lg_params = config.get_model_config("lightgbm")
		early_stopping = lg_params.get("early_stopping_rounds", None)
		
		if early_stopping:
			import lightgbm as lgb
			preprocess = model.named_steps['pre']
			regressor = model.named_steps['reg']
			X_train_scaled = preprocess.fit_transform(X_train)
			X_val_scaled = preprocess.transform(X_val)
			regressor.fit(X_train_scaled, y_train, eval_set=[(X_val_scaled, y_val)],
			              callbacks=[lgb.early_stopping(early_stopping, verbose=False)])
			model.named_steps['pre'] = preprocess
			model.named_steps['reg'] = regressor
		else:
			model.fit(X_train, y_train)
	else:
		model.fit(X_train, y_train)

	# Train quantile models
	alpha_lo = config.get("evaluation.quantile_alpha_lo", 0.05)
	alpha_hi = config.get("evaluation.quantile_alpha_hi", 0.95)
	
	lo = build_quantile_model(numeric_features, alpha=alpha_lo)
	hi = build_quantile_model(numeric_features, alpha=alpha_hi)
	
	if HAS_LGBM and use_validation:
		# Early stopping cho quantile models
		q_params = config.get_model_config("quantile")
		early_stopping = q_params.get("early_stopping_rounds", None)
		
		if early_stopping:
			import lightgbm as lgb
			
			def _fit_with_early_stopping(pipeline, X_tr, X_vl, y_tr, y_vl):
				"""Helper function để fit pipeline với early stopping"""
				pre = pipeline.named_steps['pre']
				reg = pipeline.named_steps['reg']
				X_tr_scaled = pre.fit_transform(X_tr)
				X_vl_scaled = pre.transform(X_vl)
				reg.fit(X_tr_scaled, y_tr, eval_set=[(X_vl_scaled, y_vl)],
				        callbacks=[lgb.early_stopping(early_stopping, verbose=False)])
				pipeline.named_steps['pre'] = pre
				pipeline.named_steps['reg'] = reg
				return pipeline
			
			lo = _fit_with_early_stopping(lo, X_train, X_val, y_train, y_val)
			hi = _fit_with_early_stopping(hi, X_train, X_val, y_train, y_val)
		else:
			lo.fit(X_train, y_train)
			hi.fit(X_train, y_train)
	else:
		lo.fit(X_train, y_train)
		hi.fit(X_train, y_train)
	
	return model, lo, hi


def predict_with_interval(model: Pipeline, q_lo: Pipeline, q_hi: Pipeline, X: pd.DataFrame):
	y_hat = model.predict(X)
	y_lo = q_lo.predict(X)
	y_hi = q_hi.predict(X)
	return y_hat, y_lo, y_hi


def export_artifacts(model: Pipeline, q_lo: Pipeline, q_hi: Pipeline, numeric_features: List[str], out_dir: str) -> ModelArtifacts:
	"""
	Export models và metadata ra artifacts directory.
	Có thêm versioning và metadata.
	
	Args:
		model: Point prediction model
		q_lo: Lower quantile model
		q_hi: Upper quantile model
		numeric_features: Danh sách features
		out_dir: Thư mục output
	
	Returns:
		ModelArtifacts dataclass chứa các đường dẫn
	"""
	import json
	import os
	
	os.makedirs(out_dir, exist_ok=True)
	
	# Tạo version từ timestamp
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	version = f"v{timestamp}"
	
	# File paths
	model_path = os.path.join(out_dir, "model.pkl")
	q_lo_path = os.path.join(out_dir, "quantile_lo.pkl")
	q_hi_path = os.path.join(out_dir, "quantile_hi.pkl")
	config_path = os.path.join(out_dir, "feature_config.json")
	metadata_path = os.path.join(out_dir, "model_metadata.json")
	
	# Save models
	joblib.dump(model, model_path)
	joblib.dump(q_lo, q_lo_path)
	joblib.dump(q_hi, q_hi_path)
	
	# Save feature config
	feature_config = {
		"numeric_features": numeric_features,
		"target": TARGET,
		"version": version,
		"created_at": datetime.now().isoformat()
	}
	with open(config_path, "w", encoding="utf-8") as f:
		json.dump(feature_config, f, indent=2)
	
	# Save metadata
	metadata = {
		"version": version,
		"created_at": datetime.now().isoformat(),
		"model_type": "LightGBM" if HAS_LGBM else "GradientBoosting",
		"has_quantile": True,
		"quantile_alpha_lo": config.get("evaluation.quantile_alpha_lo", 0.05),
		"quantile_alpha_hi": config.get("evaluation.quantile_alpha_hi", 0.95),
		"n_features": len(numeric_features),
		"features": numeric_features
	}
	with open(metadata_path, "w", encoding="utf-8") as f:
		json.dump(metadata, f, indent=2)
	
	return ModelArtifacts(model_path, q_lo_path, q_hi_path, config_path)


def load_artifacts(out_dir: str):
	"""
	Load model artifacts từ thư mục. Có error handling và logging.
	
	Args:
		out_dir: Thư mục chứa artifacts
	
	Returns:
		Tuple (model, q_lo, q_hi, config_dict)
	
	Raises:
		FileNotFoundError: Nếu thiếu file cần thiết
		RuntimeError: Nếu có lỗi khi load
	"""
	import json
	import os
	
	if not os.path.exists(out_dir):
		raise FileNotFoundError(f"Thư mục artifacts không tồn tại: {out_dir}. Hãy chạy train trước.")
	
	model_path = os.path.join(out_dir, "model.pkl")
	q_lo_path = os.path.join(out_dir, "quantile_lo.pkl")
	q_hi_path = os.path.join(out_dir, "quantile_hi.pkl")
	config_path = os.path.join(out_dir, "feature_config.json")
	metadata_path = os.path.join(out_dir, "model_metadata.json")
	
	# Kiểm tra các file cần thiết
	missing_files = []
	for path, name in [(model_path, "model"), (q_lo_path, "quantile_lo"), 
	                    (q_hi_path, "quantile_hi"), (config_path, "config")]:
		if not os.path.exists(path):
			missing_files.append(f"{name}: {path}")
	
	if missing_files:
		raise FileNotFoundError(f"Thiếu các file: {', '.join(missing_files)}")
	
	try:
		model = joblib.load(model_path)
		q_lo = joblib.load(q_lo_path)
		q_hi = joblib.load(q_hi_path)
		
		with open(config_path, "r", encoding="utf-8") as f:
			feature_config = json.load(f)
		
		# Load metadata nếu có
		if os.path.exists(metadata_path):
			with open(metadata_path, "r", encoding="utf-8") as f:
				metadata = json.load(f)
		
		return model, q_lo, q_hi, feature_config
	except Exception as e:
		raise RuntimeError(f"Lỗi khi load artifacts: {e}") from e


