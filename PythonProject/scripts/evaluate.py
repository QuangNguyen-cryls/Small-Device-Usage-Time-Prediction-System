"""
Script danh gia model voi cross-validation, robustness tests, va cac metrics.
Co logging va error handling day du.
"""
import argparse
import json
import os
import sys
import io
import numpy as np
import pandas as pd
from tabulate import tabulate

# Fix encoding for Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Thêm project root vào sys.path để import 'src' khi chạy trực tiếp
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
	sys.path.insert(0, PROJECT_ROOT)

from src.schema import validate_schema, add_engineered_features
from src.baseline import add_baseline_prediction
from src.metrics import regression_metrics, interval_coverage, group_mae
from src.model import build_feature_pipeline, build_quantile_model
from src.utils import NUMERIC_FEATURES, ensure_device_type_onehot
from src.config import config


def grouped_cv(df: pd.DataFrame, n_splits: int = None, seed: int = None) -> pd.DataFrame:
	"""
	Thực hiện grouped cross-validation theo device_id.
	
	Args:
		df: DataFrame chứa dữ liệu
		n_splits: Số folds (mặc định từ config)
		seed: Random seed (mặc định từ config)
	
	Returns:
		DataFrame chứa metrics cho mỗi fold
	"""
	from sklearn.model_selection import GroupKFold
	
	n_splits = n_splits or config.cv_n_splits
	seed = seed or config.random_seed
	
	print(f"Bat dau grouped CV voi {n_splits} folds, seed={seed}")
	
	gkf = GroupKFold(n_splits=n_splits)
	X = df[NUMERIC_FEATURES]
	y = df["time_until_empty_min"].values
	groups = df["device_id"].values

	alpha_lo = config.get("evaluation.quantile_alpha_lo", 0.05)
	alpha_hi = config.get("evaluation.quantile_alpha_hi", 0.95)

	model = build_feature_pipeline(NUMERIC_FEATURES)
	q_lo = build_quantile_model(NUMERIC_FEATURES, alpha_lo)
	q_hi = build_quantile_model(NUMERIC_FEATURES, alpha_hi)

	all_metrics = []
	for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
		print(f"Fold {fold + 1}/{n_splits}: train={len(tr)}, test={len(te)}")
		Xtr, Xte = X.iloc[tr], X.iloc[te]
		ytr, yte = y[tr], y[te]

		model.fit(Xtr, ytr)
		q_lo.fit(Xtr, ytr)
		q_hi.fit(Xtr, ytr)

		y_pred = model.predict(Xte)
		y_lo = q_lo.predict(Xte)
		y_hi = q_hi.predict(Xte)

		m = regression_metrics(yte, y_pred)
		m["Coverage90"] = interval_coverage(yte, y_lo, y_hi)
		m["fold"] = fold
		all_metrics.append(m)

	metrics_df = pd.DataFrame(all_metrics)
	print(f"CV hoàn tất. MAE trung bình: {metrics_df['MAE'].mean():.3f}")
	return metrics_df


def device_leave_out(df: pd.DataFrame) -> pd.DataFrame:
	"""
	Test tổng quát hóa bằng cách train trên tất cả devices trừ một, test trên device đó.
	
	Args:
		df: DataFrame chứa dữ liệu
	
	Returns:
		DataFrame chứa metrics cho mỗi device
	"""
	devices = df["device_id"].unique()
	limit = config.get("evaluation.device_leave_out_limit", 10)
	devices_to_test = devices[:min(limit, len(devices))]
	
	print(f"Testing leave-one-device-out trên {len(devices_to_test)} devices")
	
	alpha_lo = config.get("evaluation.quantile_alpha_lo", 0.05)
	alpha_hi = config.get("evaluation.quantile_alpha_hi", 0.95)
	
	results = []
	for i, dev in enumerate(devices_to_test):
		print(f"Device {i+1}/{len(devices_to_test)}: {dev}")
		train = df[df["device_id"] != dev]
		test = df[df["device_id"] == dev]
		
		if len(test) == 0:
			print(f"CANH BAO: Device {dev} khong co du lieu test, bo qua")
			continue
		
		model = build_feature_pipeline(NUMERIC_FEATURES)
		q_lo = build_quantile_model(NUMERIC_FEATURES, alpha_lo)
		q_hi = build_quantile_model(NUMERIC_FEATURES, alpha_hi)
		
		model.fit(train[NUMERIC_FEATURES], train["time_until_empty_min"])
		q_lo.fit(train[NUMERIC_FEATURES], train["time_until_empty_min"])
		q_hi.fit(train[NUMERIC_FEATURES], train["time_until_empty_min"])
		
		y_pred = model.predict(test[NUMERIC_FEATURES])
		y_lo = q_lo.predict(test[NUMERIC_FEATURES])
		y_hi = q_hi.predict(test[NUMERIC_FEATURES])
		
		m = regression_metrics(test["time_until_empty_min"].values, y_pred)
		m["Coverage90"] = interval_coverage(test["time_until_empty_min"].values, y_lo, y_hi)
		m["device_id"] = dev
		results.append(m)
	
	return pd.DataFrame(results)


def robustness_tests(df: pd.DataFrame):
	"""Chạy các test robustness: noise, missing features, OOD temperatures"""
	results = []
	y = df["time_until_empty_min"].values
	X = df[NUMERIC_FEATURES]

	def fit_and_eval(X_mod: pd.DataFrame, tag: str):
		model = build_feature_pipeline(NUMERIC_FEATURES)
		model.fit(X, y)
		y_pred = model.predict(X_mod)
		m = regression_metrics(y, y_pred)
		m["scenario"] = tag
		return m

	# Noise tests
	X_noise = X.copy()
	X_noise["avg_current_mA"] *= 1.10
	results.append(fit_and_eval(X_noise, "current+10%"))
	X_noise2 = X.copy()
	X_noise2["avg_voltage_V"] += 0.05
	results.append(fit_and_eval(X_noise2, "voltage+0.05V"))

	# Missing features
	X_missing_temp = X.copy()
	if "temperature_C" in X_missing_temp.columns:
		X_missing_temp["temperature_C"] = X_missing_temp["temperature_C"].median()
	results.append(fit_and_eval(X_missing_temp, "missing_temperature"))

	# OOD temperatures
	for temp, tag in [(-10.0, "temp_-10C"), (60.0, "temp_60C")]:
		X_temp = X.copy()
		X_temp["temperature_C"] = temp
		results.append(fit_and_eval(X_temp, tag))

	return pd.DataFrame(results)


def main():
	"""Main function cho evaluation script."""
	parser = argparse.ArgumentParser(description="Evaluate Battery TTE prediction model")
	parser.add_argument("--data", type=str, required=True, help="Đường dẫn đến file CSV dữ liệu")
	parser.add_argument("--artifacts", type=str, default=None, help="Thư mục artifacts (mặc định từ config)")
	parser.add_argument("--report", type=str, default=None, help="Thư mục reports (mặc định từ config)")
	args = parser.parse_args()
	
	# Xác định directories
	artifacts_dir = args.artifacts or config.get_path("artifacts") or "artifacts/"
	report_dir = args.report or config.get_path("reports") or "reports/"
	os.makedirs(report_dir, exist_ok=True)
	
	print("="*70)
	print("BAT DAU DANH GIA MODEL")
	print("="*70)
	print(f"Data file: {args.data}")
	print(f"Reports directory: {report_dir}")
	
	try:
		# Load data
		print(f"Dang doc du lieu tu {args.data}...")
		if not os.path.exists(args.data):
			raise FileNotFoundError(f"File khong ton tai: {args.data}")
		
		df = pd.read_csv(args.data)
		print(f"Da load {len(df)} rows")
		
		# Validate schema
		print("Validating schema...")
		validate_schema(df)
		print("OK: Schema hop le")
		
		# Lưu bản gốc device_type cho mục đích group-by sau khi one-hot
		df["device_type_orig"] = df["device_type"]
		
		# Feature engineering
		print("Thuc hien feature engineering...")
		df = add_engineered_features(df)
		
		# Xu ly missing values
		missing_strategy = config.get("data.missing_value_strategy", "median")
		df = df.fillna(df.mean(numeric_only=True) if missing_strategy == "mean" else df.median(numeric_only=True))
		
		# Dam bao one-hot columns ton tai
		ensure_device_type_onehot(df)
		
		# Baseline vat ly
		print("Tinh baseline predictions...")
		df["baseline_pred"] = add_baseline_prediction(df)

		# Grouped CV theo thiet bi cho mo hinh
		print("Thuc hien grouped cross-validation...")
		cv_metrics = grouped_cv(df)
		cv_path = os.path.join(report_dir, "cv_metrics.csv")
		cv_metrics.to_csv(cv_path, index=False)
		print(f"OK: CV metrics saved to {cv_path}")

		# Chi so baseline (khong CV, kieu train-set) de so sanh tong quan
		print("Tinh baseline metrics...")
		base_metrics = regression_metrics(df["time_until_empty_min"].values, df["baseline_pred"].values)
		base_metrics_path = os.path.join(report_dir, "baseline_metrics.json")
		with open(base_metrics_path, "w", encoding="utf-8") as f:
			json.dump(base_metrics, f, indent=2)
		print(f"OK: Baseline metrics saved")

		# So sanh Model vs Baseline: % giam MAE (dung MAE trung binh CV cua model)
		model_mae_cv = float(cv_metrics["MAE"].mean())
		base_mae = float(base_metrics["MAE"])
		delta_pct = float(100.0 * (base_mae - model_mae_cv) / max(base_mae, 1e-9))
		comp = {"baseline_MAE": base_mae, "model_MAE_CV_mean": model_mae_cv, "MAE_reduction_pct": delta_pct}
		comp_path = os.path.join(report_dir, "baseline_vs_model.json")
		with open(comp_path, "w", encoding="utf-8") as f:
			json.dump(comp, f, indent=2)
		print(f"OK: MAE reduction: {delta_pct:.2f}%")
		
		# Phan ra loi
		print("Phan tich loi theo groups...")
		df["soc_bin"] = pd.cut(df["soc_start_pct"], bins=[0, 20, 50, 100], right=False).astype(str)

		# Huan luyen tren toan bo de tinh du doan phuc vu phan ra
		print("Training full model cho group analysis...")
		model = build_feature_pipeline(NUMERIC_FEATURES).fit(df[NUMERIC_FEATURES], df["time_until_empty_min"])
		y_pred_all = model.predict(df[NUMERIC_FEATURES])

		# Chuan bi cot device_type de group an toan
		df_group = df.copy()
		if "device_type_orig" in df_group.columns:
			df_group["device_type"] = df_group["device_type_orig"]
		else:
			one_hot_cols = [c for c in df_group.columns if c.startswith("device_type_")]
			if one_hot_cols:
				# Khoi phuc ten loai thiet bi tu one-hot
				def _backmap(row):
					sub = row[one_hot_cols]
					if sub.empty:
						return "unknown"
					max_col = sub.idxmax()
					return max_col.replace("device_type_", "")
				df_group["device_type"] = df_group.apply(_backmap, axis=1)
			else:
				df_group["device_type"] = "unknown"

		by_type = group_mae(df_group, df["time_until_empty_min"].values, y_pred_all, "device_type")
		by_soc = group_mae(df, df["time_until_empty_min"].values, y_pred_all, "soc_bin")
		by_type.to_csv(os.path.join(report_dir, "group_mae_device_type.csv"), index=False)
		by_soc.to_csv(os.path.join(report_dir, "group_mae_soc_bins.csv"), index=False)
		print("OK: Group MAE analysis saved")

		# Kiem tra tong quat hoa leave-one-device-out
		print("Testing leave-one-device-out...")
		leave_out = device_leave_out(df)
		leave_out.to_csv(os.path.join(report_dir, "device_leave_out.csv"), index=False)
		print("OK: Device leave-out test saved")

		# Thu nghiem do ben (robustness)
		print("Running robustness tests...")
		rob = robustness_tests(df)
		rob.to_csv(os.path.join(report_dir, "robustness.csv"), index=False)
		print("OK: Robustness tests saved")

		# Print summary
		print("="*70)
		print("KET QUA DANH GIA")
		print("="*70)
		print(f"Baseline metrics: {base_metrics}")
		print("CV metrics (fold-wise):")
		print(tabulate(cv_metrics, headers="keys", tablefmt="github", floatfmt=".3f"))
		print(f"Baseline vs Model: {comp}")
		print(f"Reports written to {report_dir}")
		print("="*70)
		
	except FileNotFoundError as e:
		print(f"LOI: Loi file: {e}")
		sys.exit(1)
	except ValueError as e:
		print(f"LOI: Loi validation: {e}")
		sys.exit(1)
	except Exception as e:
		print(f"LOI: Loi khong mong doi: {e}")
		import traceback
		traceback.print_exc()
		sys.exit(1)


if __name__ == "__main__":
	main()


