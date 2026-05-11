import argparse
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

DEVICE_TYPES = ["fan", "flashlight", "speaker"]


def generate_dataset(n_devices: int, n_sessions: int, seed: int = 42) -> pd.DataFrame:
	"""
	Tạo bộ dữ liệu tổng hợp (synthetic) theo đúng schema yêu cầu.
	Lõi sinh dữ liệu dựa trên các ràng buộc vật lý đơn giản để nhất quán giữa mAh, dòng điện, thời lượng và SOC.
	"""
	rng = np.random.default_rng(seed)
	device_ids = [f"dev_{i:03d}" for i in range(n_devices)]

	rows = []
	start_time = datetime(2024, 1, 1, 8, 0, 0)

	for s in range(n_sessions):
		device_id = rng.choice(device_ids)
		device_type = rng.choice(DEVICE_TYPES, p=[0.4, 0.3, 0.3])

		# Dung lượng danh định theo loại thiết bị
		if device_type == "fan":
			capacity_mAh = rng.uniform(1200, 2500)
		elif device_type == "flashlight":
			capacity_mAh = rng.uniform(800, 2000)
		else:  # speaker
			capacity_mAh = rng.uniform(1800, 4000)

		age_months = int(rng.integers(0, 36))
		cycles = int(rng.integers(10, 600))

		# Suy giảm dung lượng (mô hình đơn giản)
		fade = 1.0 - min(0.4, 0.0015 * cycles + 0.004 * (age_months / 12.0))
		effective_capacity_mAh = capacity_mAh * fade

		temperature_C = float(rng.normal(25, 8))

		# Điện áp hoạt động (biến thiên nhẹ theo loại và nhiệt độ)
		avg_voltage_V = float(np.clip(rng.normal(3.8, 0.1) + 0.001 * (25 - temperature_C), 3.4, 4.2))

		# Dòng tiêu thụ theo loại thiết bị, có nhiễu và ảnh hưởng nhiệt độ
		type_current_base = {"fan": 350, "flashlight": 500, "speaker": 700}[device_type]
		avg_current_mA = float(np.clip(
			rng.normal(type_current_base, 80) * (1 + 0.002 * (temperature_C - 25)), 100, 2000
		))

		# SOC lúc bắt đầu (để có cả phiên ngắn và dài)
		soc_start_pct = float(np.clip(rng.normal(60, 25), 5, 100))
		remaining_mAh_start = effective_capacity_mAh * (soc_start_pct / 100.0)

		# Thời lượng phiên phụ thuộc dòng và điện tích còn lại; đôi khi kết thúc trước khi cạn
		theoretical_minutes_to_empty = 60.0 * remaining_mAh_start / max(avg_current_mA, 1e-6)

		# Phiên chỉ sử dụng một phần lý thuyết
		use_fraction = np.clip(rng.normal(0.4, 0.25), 0.05, 1.2)
		duration_min = float(np.clip(use_fraction * theoretical_minutes_to_empty, 1, 240))
		duration_sec = duration_min * 60.0

		# SOC lúc kết thúc
		consumed_mAh = (avg_current_mA / 60.0) * duration_min
		soc_end_pct = float(np.clip(100.0 * (remaining_mAh_start - consumed_mAh) / max(effective_capacity_mAh, 1e-6), 0, 100))

		# Nhãn mục tiêu: số phút còn lại đến khi cạn tại thời điểm bắt đầu
		time_until_empty_min = float(np.clip(theoretical_minutes_to_empty, 1, 600))

		timestamp = start_time + timedelta(minutes=int(rng.integers(0, 60 * 24 * 180)))

		rows.append({
			"timestamp": timestamp.isoformat(),
			"device_id": device_id,
			"device_type": device_type,
			"capacity_mAh": capacity_mAh,
			"age_months": age_months,
			"cycles": cycles,
			"soc_start_pct": soc_start_pct,
			"avg_current_mA": avg_current_mA,
			"avg_voltage_V": avg_voltage_V,
			"temperature_C": temperature_C,
			"duration_sec": duration_sec,
			"soc_end_pct": soc_end_pct,
			"effective_capacity_mAh": effective_capacity_mAh,
			"remaining_mAh_start": remaining_mAh_start,
			"time_until_empty_min": time_until_empty_min,
		})

	df = pd.DataFrame(rows)
	# Các đặc trưng sinh thêm (engineered)
	df["current_mA_per_capacity_pct"] = df["avg_current_mA"] / np.maximum(df["capacity_mAh"], 1e-6) * 100.0
	df["duration_min"] = df["duration_sec"] / 60.0
	return df


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--out", type=str, default="data/sessions.csv")
	parser.add_argument("--n-devices", type=int, default=50)
	parser.add_argument("--n-sessions", type=int, default=5000)
	parser.add_argument("--seed", type=int, default=42)
	args = parser.parse_args()

	df = generate_dataset(args.n_devices, args.n_sessions, args.seed)
	df.to_csv(args.out, index=False)
	print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
	main()


