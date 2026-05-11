"""
Script training model cho Battery TTE prediction.
Co logging, error handling va su dung config tap trung.
"""
import argparse
import os
import sys
import io
import pandas as pd

# Fix encoding for Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Thêm project root vào sys.path để import được gói 'src' khi chạy trực tiếp
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
	sys.path.insert(0, PROJECT_ROOT)

from src.schema import validate_schema, add_engineered_features
from src.model import train_models, export_artifacts
from src.baseline import add_baseline_prediction
from src.utils import NUMERIC_FEATURES, ensure_device_type_onehot
from src.config import config


def main():
	"""Main function cho training script."""
	parser = argparse.ArgumentParser(description="Train Battery TTE prediction model")
	parser.add_argument("--data", type=str, required=True, help="Duong dan den file CSV du lieu")
	parser.add_argument("--artifacts", type=str, default=None, help="Thu muc luu artifacts (mac dinh tu config)")
	args = parser.parse_args()
	
	# Xác định artifacts directory
	artifacts_dir = args.artifacts or config.get_path("artifacts") or "artifacts/"
	os.makedirs(artifacts_dir, exist_ok=True)
	
	print("="*70)
	print("BAT DAU TRAINING MODEL")
	print("="*70)
	print(f"Data file: {args.data}")
	print(f"Artifacts directory: {artifacts_dir}")
	
	try:
		# Load va validate data
		print(f"Dang doc du lieu tu {args.data}...")
		if not os.path.exists(args.data):
			raise FileNotFoundError(f"File khong ton tai: {args.data}")
		
		# Kiem tra kich thuoc file
		file_size_mb = os.path.getsize(args.data) / (1024 * 1024)
		max_size_mb = config.get("data.max_file_size_mb", 100)
		if file_size_mb > max_size_mb:
			print(f"CANH BAO: File size ({file_size_mb:.2f} MB) lon hon gioi han ({max_size_mb} MB)")
		
		df = pd.read_csv(args.data)
		print(f"Da load {len(df)} rows, {len(df.columns)} columns")
		
		# Validate schema
		print("Validating schema...")
		validate_schema(df)
		print("OK: Schema hop le")
		
		# Feature engineering
		print("Thuc hien feature engineering...")
		df = add_engineered_features(df)
		print(f"Da tao {len([c for c in df.columns if c in NUMERIC_FEATURES])} features cho model")
		
		# Xu ly missing values
		missing_strategy = config.get("data.missing_value_strategy", "median")
		print(f"Xu ly missing values bang {missing_strategy}...")
		df = df.fillna(df.mean(numeric_only=True) if missing_strategy == "mean" else df.median(numeric_only=True))
		
		# Dam bao one-hot columns ton tai
		ensure_device_type_onehot(df)
		
		# Train models
		print("Bat dau training...")
		print(f"Su dung {len(NUMERIC_FEATURES)} features")
		model, q_lo, q_hi = train_models(df, NUMERIC_FEATURES)
		
		# Export artifacts
		print("Exporting artifacts...")
		export_artifacts(model, q_lo, q_hi, NUMERIC_FEATURES, artifacts_dir)
		
		# Tao snapshot de so sanh baseline vs model
		print("Tao train snapshot...")
		df["baseline_min"] = add_baseline_prediction(df)
		df["model_min"] = model.predict(df[NUMERIC_FEATURES])
		
		out_sample = os.path.join(artifacts_dir, "train_snapshot.csv")
		df[["time_until_empty_min", "baseline_min", "model_min"]].to_csv(out_sample, index=False)
		
		print("="*70)
		print("OK: TRAINING HOAN TAT THANH CONG")
		print(f"Artifacts saved to: {artifacts_dir}")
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


