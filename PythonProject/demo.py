"""
Script DEMO tổng hợp - Chạy toàn bộ pipeline và hiển thị kết quả
Dùng để trình bày cho giảng viên

Chạy: python demo.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import json
from tabulate import tabulate
from src.schema import validate_schema, add_engineered_features
from src.baseline import add_baseline_prediction
from src.model import load_artifacts, predict_with_interval
from src.metrics import regression_metrics, interval_coverage

def print_header(text):
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70)

def demo():
    print_header("DEMO: HỆ THỐNG DỰ BÁO THỜI GIAN PIN CẠN (Time-To-Empty)")
    print("\n📋 Mô tả: Dự đoán số phút còn lại trước khi pin cạn cho thiết bị nhỏ")
    print("   (quạt mini, đèn pin, loa di động) dựa trên ML")
    
    # 1. Load dữ liệu
    print_header("BƯỚC 1: Load và kiểm tra dữ liệu")
    data_path = "src/data/synthetic_battery_data.csv"
    if not os.path.exists(data_path):
        print(f"❌ Không tìm thấy file: {data_path}")
        print("   Hãy đảm bảo dataset đã có sẵn hoặc chạy:")
        print("   python src/data/synthetic_generator.py --out src/data/synthetic_battery_data.csv")
        return
    
    df = pd.read_csv(data_path)
    print(f"✅ Đã load {len(df)} bản ghi từ {data_path}")
    print(f"   Số thiết bị: {df['device_id'].nunique()}")
    print(f"   Loại thiết bị: {', '.join(df['device_type'].unique())}")
    
    try:
        validate_schema(df)
        print("✅ Schema hợp lệ")
    except Exception as e:
        print(f"⚠️  Schema có vấn đề: {e}")
    
    # 2. Feature engineering
    print_header("BƯỚC 2: Feature Engineering")
    df = add_engineered_features(df)
    print("✅ Đã tạo các feature:")
    print("   - duration_min (từ duration_sec)")
    print("   - current_mA_per_capacity_pct")
    print("   - energy_remaining_Wh = remaining_mAh * voltage / 1000")
    print("   - power_W = avg_current_mA * avg_voltage_V / 1000")
    print("   - One-hot encoding cho device_type")
    
    # 3. Baseline
    print_header("BƯỚC 3: Baseline (Rule-based)")
    print("📐 Công thức: remaining_mAh / avg_current_mA → phút")
    df['baseline_pred'] = add_baseline_prediction(df)
    baseline_metrics = regression_metrics(
        df['time_until_empty_min'].values,
        df['baseline_pred'].values
    )
    print(f"\n📊 Kết quả Baseline:")
    print(f"   MAE: {baseline_metrics['MAE']:.2f} phút")
    print(f"   RMSE: {baseline_metrics['RMSE']:.2f} phút")
    print(f"   R²: {baseline_metrics['R2']:.3f}")
    
    # 4. Load model
    print_header("BƯỚC 4: Load mô hình ML đã train")
    artifacts_dir = "artifacts"
    if not os.path.exists(f"{artifacts_dir}/model.pkl"):
        print(f"❌ Chưa có model. Hãy chạy train trước:")
        print(f"   python scripts/train.py --data {data_path} --artifacts {artifacts_dir}/")
        return
    
    model, q_lo, q_hi, config = load_artifacts(artifacts_dir)
    print("✅ Đã load model (LightGBM/GradientBoosting)")
    print("✅ Đã load quantile models cho CI 90%")
    
    # 5. Prediction demo
    print_header("BƯỚC 5: Demo dự đoán trên một số mẫu")
    
    # Đảm bảo có one-hot
    for col in ['device_type_fan', 'device_type_flashlight', 'device_type_speaker']:
        if col not in df.columns:
            df[col] = 0.0
    
    # Lấy 5 mẫu ngẫu nhiên
    samples = df.sample(5, random_state=42)
    X_samples = samples[config['numeric_features']]
    y_true = samples['time_until_empty_min'].values
    
    y_pred, y_lo, y_hi = predict_with_interval(model, q_lo, q_hi, X_samples)
    
    results = []
    for i, (idx, row) in enumerate(samples.iterrows()):
        in_ci = y_lo[i] <= y_true[i] <= y_hi[i]
        results.append([
            row['device_type'],
            f"{y_true[i]:.1f}",
            f"{y_pred[i]:.1f}",
            f"[{y_lo[i]:.1f}, {y_hi[i]:.1f}]",
            "✅" if in_ci else "❌",
            f"{abs(y_pred[i] - y_true[i]):.1f}"
        ])
    
    print(tabulate(
        results,
        headers=["Device", "Thực tế", "Dự đoán", "CI 90%", "Trong CI?", "Lỗi (phút)"],
        tablefmt="grid",
        floatfmt=".1f"
    ))
    
    # 6. So sánh với baseline
    print_header("BƯỚC 6: So sánh Model vs Baseline")
    
    # Dự đoán toàn bộ dataset (mẫu nhỏ để nhanh)
    df_sample = df.sample(min(1000, len(df)), random_state=42)
    X_all = df_sample[config['numeric_features']]
    y_pred_all, _, _ = predict_with_interval(model, q_lo, q_hi, X_all)
    
    model_metrics = regression_metrics(
        df_sample['time_until_empty_min'].values,
        y_pred_all
    )
    
    baseline_sample = add_baseline_prediction(df_sample)
    baseline_sample_metrics = regression_metrics(
        df_sample['time_until_empty_min'].values,
        baseline_sample.values
    )
    
    mae_reduction = 100 * (baseline_sample_metrics['MAE'] - model_metrics['MAE']) / baseline_sample_metrics['MAE']
    
    print("\n📊 So sánh trên tập mẫu (1000 bản ghi):")
    comp_table = [
        ["Metric", "Baseline", "Model (ML)", "Cải thiện"],
        ["MAE (phút)", f"{baseline_sample_metrics['MAE']:.2f}", f"{model_metrics['MAE']:.2f}", f"-{mae_reduction:.1f}%"],
        ["RMSE (phút)", f"{baseline_sample_metrics['RMSE']:.2f}", f"{model_metrics['RMSE']:.2f}", ""],
        ["R²", f"{baseline_sample_metrics['R2']:.3f}", f"{model_metrics['R2']:.3f}", ""],
    ]
    print(tabulate(comp_table[1:], headers=comp_table[0], tablefmt="grid"))
    
    # 7. Load reports nếu có
    print_header("BƯỚC 7: Xem báo cáo đánh giá chi tiết")
    reports_dir = "reports"
    
    if os.path.exists(f"{reports_dir}/baseline_vs_model.json"):
        with open(f"{reports_dir}/baseline_vs_model.json", "r") as f:
            comp = json.load(f)
        print(f"\n📈 Kết quả từ Cross-Validation (grouped by device_id):")
        print(f"   Baseline MAE: {comp['baseline_MAE']:.2f} phút")
        print(f"   Model MAE (CV mean): {comp['model_MAE_CV_mean']:.2f} phút")
        print(f"   Giảm MAE: {comp['MAE_reduction_pct']:.1f}%")
    
    if os.path.exists(f"{reports_dir}/cv_metrics.csv"):
        cv_df = pd.read_csv(f"{reports_dir}/cv_metrics.csv")
        print(f"\n📊 CV Metrics (5 folds):")
        print(tabulate(
            cv_df[['fold', 'MAE', 'RMSE', 'R2', 'Coverage90']],
            headers=['Fold', 'MAE', 'RMSE', 'R²', 'Coverage 90%'],
            tablefmt="grid",
            floatfmt=".3f",
            showindex=False
        ))
    
    if os.path.exists(f"{reports_dir}/group_mae_device_type.csv"):
        print(f"\n📱 MAE theo loại thiết bị:")
        device_mae = pd.read_csv(f"{reports_dir}/group_mae_device_type.csv")
        print(tabulate(device_mae, headers="keys", tablefmt="grid", floatfmt=".2f", showindex=False))
    
    if os.path.exists(f"{reports_dir}/robustness.csv"):
        print(f"\n🛡️  Robustness Tests:")
        rob = pd.read_csv(f"{reports_dir}/robustness.csv")
        print(tabulate(rob[['scenario', 'MAE', 'RMSE']], headers=['Test', 'MAE', 'RMSE'], 
                      tablefmt="grid", floatfmt=".2f", showindex=False))
    
    # 8. Kết luận
    print_header("KẾT LUẬN")
    print("✅ Hệ thống đã hoàn thành các yêu cầu:")
    print("   1. ✅ Dự đoán định lượng (số phút) + khoảng tin cậy (CI 90%)")
    print("   2. ✅ So sánh với baseline vật lý (remaining_mAh/avg_current)")
    print("   3. ✅ Đánh giá tổng quát hoá (device-grouped CV, leave-one-device-out)")
    print("   4. ✅ Robustness tests (noise, missing features, OOD temperatures)")
    print("   5. ✅ Explainability (SHAP - xem trong notebook)")
    print("\n📁 Các file báo cáo chi tiết trong thư mục 'reports/':")
    print("   - cv_metrics.csv: Cross-validation metrics")
    print("   - baseline_vs_model.json: So sánh baseline vs model")
    print("   - group_mae_device_type.csv: MAE theo loại thiết bị")
    print("   - group_mae_soc_bins.csv: MAE theo mức SOC")
    print("   - device_leave_out.csv: Test tổng quát hoá")
    print("   - robustness.csv: Các test độ bền")
    print("\n📓 Notebook demo đầy đủ: notebooks/demo.ipynb")
    print("\n" + "="*70)

if __name__ == "__main__":
    demo()

