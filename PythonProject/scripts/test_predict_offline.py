"""
Script test dự đoán offline (không cần API server)
Dùng để kiểm tra nhanh model đã train
Có logging và error handling
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from src.model import load_artifacts, predict_with_interval
from src.schema import add_engineered_features
from src.utils import ensure_device_type_onehot, NUMERIC_FEATURES
from src.config import config

def test_offline(csv_path: str, row_idx: int = 0):
	"""
	Load model và dự đoán trực tiếp từ CSV.
	
	Args:
		csv_path: Đường dẫn đến file CSV
		row_idx: Chỉ số dòng cần test
	
	Returns:
		Dictionary chứa kết quả prediction
	"""
	artifacts_dir = config.get_path("artifacts") or "artifacts"
	
	print(f"📂 Đang load model từ {artifacts_dir}...")
	try:
		model, q_lo, q_hi, model_config = load_artifacts(artifacts_dir)
	except Exception as e:
		print(f"❌ Lỗi: {e}")
		return None
	
	print(f"📊 Đang đọc dữ liệu từ {csv_path}...")
	try:
		if not os.path.exists(csv_path):
			raise FileNotFoundError(f"File không tồn tại: {csv_path}")
		df = pd.read_csv(csv_path)
		if len(df) == 0:
			raise ValueError("File CSV rỗng")
		if row_idx >= len(df):
			raise ValueError(f"row_idx {row_idx} vượt quá số dòng ({len(df)})")
	except Exception as e:
		print(f"❌ Lỗi: {e}")
		return None
	
	df = add_engineered_features(df)
	ensure_device_type_onehot(df)
	
	# Lấy dòng test
	row = df.iloc[row_idx]
	required_features = model_config.get('numeric_features', NUMERIC_FEATURES)
	X = df[required_features].iloc[[row_idx]]
	
	print(f"\n🔍 Dữ liệu đầu vào (dòng {row_idx}):")
	print(f"   Device: {row.get('device_type', 'N/A')}")
	print(f"   SOC start: {row['soc_start_pct']:.2f}%")
	print(f"   Current: {row['avg_current_mA']:.2f} mA")
	print(f"   Remaining: {row['remaining_mAh_start']:.2f} mAh")
	
	# Dự đoán
	try:
		y_pred, y_lo, y_hi = predict_with_interval(model, q_lo, q_hi, X)
		
		minutes = float(y_pred[0])
		ci_low = float(y_lo[0])
		ci_high = float(y_hi[0])
		actual = float(row['time_until_empty_min'])
		
		print(f"\n✅ Kết quả dự đoán:")
		print(f"   Dự đoán: {minutes:.2f} phút")
		print(f"   CI 90%: [{ci_low:.2f}, {ci_high:.2f}] phút")
		print(f"   Giá trị thực tế: {actual:.2f} phút")
		print(f"   Lỗi tuyệt đối: {abs(minutes - actual):.2f} phút")
		
		# Kiểm tra coverage
		in_interval = ci_low <= actual <= ci_high
		print(f"   Nằm trong CI 90%: {'✅ Có' if in_interval else '❌ Không'}")
		
		return {
			"predicted": minutes,
			"ci90": {"low": ci_low, "high": ci_high},
			"actual": actual,
			"error": abs(minutes - actual)
		}
	except Exception as e:
		print(f"❌ Lỗi khi dự đoán: {e}")
		return None

if __name__ == "__main__":
	import argparse
	parser = argparse.ArgumentParser()
	parser.add_argument("--data", type=str, default="src/data/synthetic_battery_data.csv")
	parser.add_argument("--row", type=int, default=0)
	args = parser.parse_args()
	test_offline(args.data, args.row)

