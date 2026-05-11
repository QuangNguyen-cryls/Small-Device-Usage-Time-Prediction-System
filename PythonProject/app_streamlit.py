"""
Ứng dụng Streamlit - Giả lập real-time monitoring pin thiết bị IoT
Mỗi 10 giây cập nhật mức pin, dòng điện, nhiệt độ và dự báo TTE
Có input validation và error handling đầy đủ
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

from src.model import load_artifacts, predict_with_interval
from src.schema import add_engineered_features
from src.utils import ensure_device_type_onehot, NUMERIC_FEATURES
from src.config import config

# Cấu hình trang
st.set_page_config(
    page_title="Battery TTE Real-time Monitor",
    page_icon="🔋",
    layout="wide"
)

# Load model một lần
@st.cache_resource
def load_model_cached():
    """Load model và cache để tránh load lại nhiều lần"""
    artifacts_dir = config.get_path("artifacts") or "artifacts"
    try:
        return load_artifacts(artifacts_dir)
    except FileNotFoundError as e:
        st.error(f"❌ Không tìm thấy model. Hãy chạy train trước: {e}")
        return None, None, None, None
    except Exception as e:
        st.error(f"❌ Lỗi khi load model: {e}")
        return None, None, None, None


def validate_input(config_dict: dict) -> tuple[bool, str]:
    """
    Validate user inputs từ Streamlit.
    
    Args:
        config_dict: Dictionary chứa các giá trị input
    
    Returns:
        Tuple (is_valid, error_message)
    """
    validation_config = config.get("streamlit.validation", {})
    
    # Validate capacity
    cap_min = validation_config.get("capacity_mAh", {}).get("min", 100)
    cap_max = validation_config.get("capacity_mAh", {}).get("max", 10000)
    if not (cap_min <= config_dict['capacity_mAh'] <= cap_max):
        return False, f"Dung lượng phải trong khoảng [{cap_min}, {cap_max}] mAh"
    
    # Validate age
    age_min = validation_config.get("age_months", {}).get("min", 0)
    age_max = validation_config.get("age_months", {}).get("max", 120)
    if not (age_min <= config_dict['age_months'] <= age_max):
        return False, f"Tuổi thiết bị phải trong khoảng [{age_min}, {age_max}] tháng"
    
    # Validate cycles
    cycles_min = validation_config.get("cycles", {}).get("min", 0)
    cycles_max = validation_config.get("cycles", {}).get("max", 2000)
    if not (cycles_min <= config_dict['cycles'] <= cycles_max):
        return False, f"Số chu trình phải trong khoảng [{cycles_min}, {cycles_max}]"
    
    # Validate SOC
    soc_min = validation_config.get("soc_pct", {}).get("min", 0)
    soc_max = validation_config.get("soc_pct", {}).get("max", 100)
    if not (soc_min <= config_dict['initial_soc'] <= soc_max):
        return False, f"SOC phải trong khoảng [{soc_min}, {soc_max}]%"
    
    # Validate current
    current_min = validation_config.get("current_mA", {}).get("min", 10)
    current_max = validation_config.get("current_mA", {}).get("max", 5000)
    if not (current_min <= config_dict['avg_current_mA'] <= current_max):
        return False, f"Dòng điện phải trong khoảng [{current_min}, {current_max}] mA"
    
    # Validate temperature
    temp_min = validation_config.get("temperature_C", {}).get("min", -20)
    temp_max = validation_config.get("temperature_C", {}).get("max", 80)
    if not (temp_min <= config_dict['temperature_C'] <= temp_max):
        return False, f"Nhiệt độ phải trong khoảng [{temp_min}, {temp_max}]°C"
    
    return True, ""

# Khởi tạo session state
if 'data_history' not in st.session_state:
    st.session_state.data_history = []
    st.session_state.start_time = datetime.now()
    st.session_state.device_config = {
        'device_type': 'fan',
        'capacity_mAh': 2000.0,
        'age_months': 12,
        'cycles': 50,
        'initial_soc': 80.0,  # SOC ban đầu
        'avg_current_mA': 500.0,  # Dòng tiêu thụ trung bình
        'avg_voltage_V': 3.7,
        'temperature_C': 25.0,
    }
    st.session_state.last_device_config = st.session_state.device_config.copy()
elif 'last_device_config' not in st.session_state:
    st.session_state.last_device_config = st.session_state.device_config.copy()

def simulate_battery_drain(config, elapsed_seconds):
    """
    Giả lập pin giảm dần theo thời gian
    SOC giảm dựa trên current và capacity
    """
    # Tính SOC hiện tại (giảm theo thời gian)
    # SOC = SOC_ban_dau - (current * time / capacity) * 100
    current_soc = config['initial_soc'] - (config['avg_current_mA'] * elapsed_seconds / 60.0 / config['capacity_mAh']) * 100
    current_soc = max(0, min(100, current_soc))  # Giới hạn 0-100%
    
    # Tính remaining_mAh
    remaining_mAh = (current_soc / 100.0) * config['capacity_mAh']
    
    # Nhiệt độ có thể dao động nhẹ
    temp_variation = np.sin(elapsed_seconds / 30.0) * 2  # Dao động ±2°C
    current_temp = config['temperature_C'] + temp_variation
    
    # Dòng điện có thể dao động nhẹ
    current_variation = np.sin(elapsed_seconds / 20.0) * 50  # Dao động ±50mA
    current_mA = config['avg_current_mA'] + current_variation
    current_mA = max(100, min(1000, current_mA))  # Giới hạn hợp lý
    
    return {
        'timestamp': datetime.now(),
        'soc_pct': current_soc,
        'remaining_mAh': remaining_mAh,
        'avg_current_mA': current_mA,
        'avg_voltage_V': config['avg_voltage_V'],
        'temperature_C': current_temp,
    }

def create_data_row(sim_data, config):
    """Tạo một dòng dữ liệu đầy đủ để predict, bao gồm tất cả advanced features"""
    # Tính các giá trị cần thiết
    effective_capacity = config['capacity_mAh'] * (1 - config['age_months'] * 0.01)  # Giảm theo tuổi
    effective_capacity = max(config['capacity_mAh'] * 0.5, effective_capacity)  # Tối thiểu 50%
    
    duration_min = 0.0  # Session mới bắt đầu
    soc_end_pct = sim_data['soc_pct']  # Tạm thời giống start (session mới)
    
    # Basic engineered features
    current_per_capacity = (sim_data['avg_current_mA'] / config['capacity_mAh']) * 100
    energy_remaining_Wh = (sim_data['remaining_mAh'] * sim_data['avg_voltage_V']) / 1000.0
    power_W = (sim_data['avg_current_mA'] * sim_data['avg_voltage_V']) / 1000.0
    
    # One-hot device_type
    device_type_fan = 1.0 if config['device_type'] == 'fan' else 0.0
    device_type_flashlight = 1.0 if config['device_type'] == 'flashlight' else 0.0
    device_type_speaker = 1.0 if config['device_type'] == 'speaker' else 0.0
    
    # Advanced interaction features (cần thiết cho model mới)
    current_temperature = sim_data['avg_current_mA'] * sim_data['temperature_C']
    soc_capacity = sim_data['soc_pct'] * config['capacity_mAh'] / 100.0
    current_voltage_ratio = sim_data['avg_current_mA'] / max(sim_data['avg_voltage_V'], 1e-6)
    remaining_capacity_ratio = sim_data['remaining_mAh'] / max(config['capacity_mAh'], 1e-6)
    effective_capacity_ratio = effective_capacity / max(config['capacity_mAh'], 1e-6)
    soc_squared = sim_data['soc_pct'] ** 2
    soc_sqrt = np.sqrt(max(sim_data['soc_pct'], 0))
    capacity_fade = 1.0 - (effective_capacity / max(config['capacity_mAh'], 1e-6))
    age_cycles_interaction = config['age_months'] * config['cycles']
    
    row = {
        'device_id': 'sim_device_001',
        'device_type': config['device_type'],
        'capacity_mAh': config['capacity_mAh'],
        'age_months': config['age_months'],
        'cycles': config['cycles'],
        'soc_start_pct': sim_data['soc_pct'],
        'avg_current_mA': sim_data['avg_current_mA'],
        'avg_voltage_V': sim_data['avg_voltage_V'],
        'temperature_C': sim_data['temperature_C'],
        'duration_sec': 0.0,
        'duration_min': duration_min,
        'soc_end_pct': soc_end_pct,
        'effective_capacity_mAh': effective_capacity,
        'remaining_mAh_start': sim_data['remaining_mAh'],
        # Basic engineered features
        'current_mA_per_capacity_pct': current_per_capacity,
        'energy_remaining_Wh': energy_remaining_Wh,
        'power_W': power_W,
        # Advanced interaction features
        'current_temperature': current_temperature,
        'soc_capacity': soc_capacity,
        'current_voltage_ratio': current_voltage_ratio,
        'remaining_capacity_ratio': remaining_capacity_ratio,
        'effective_capacity_ratio': effective_capacity_ratio,
        'soc_squared': soc_squared,
        'soc_sqrt': soc_sqrt,
        'capacity_fade': capacity_fade,
        'age_cycles_interaction': age_cycles_interaction,
        # One-hot device_type
        'device_type_fan': device_type_fan,
        'device_type_flashlight': device_type_flashlight,
        'device_type_speaker': device_type_speaker,
    }
    return row

def predict_tte(model, q_lo, q_hi, model_config, data_row):
    """
    Dự đoán TTE từ dữ liệu hiện tại.
    
    Args:
        model: Point prediction model
        q_lo: Lower quantile model
        q_hi: Upper quantile model
        model_config: Config từ model artifacts
        data_row: Dictionary chứa dữ liệu input
    
    Returns:
        Tuple (predicted_minutes, ci_low, ci_high)
    """
    try:
        df = pd.DataFrame([data_row])
        
        # Quan trọng: Gọi add_engineered_features để tạo tất cả advanced features
        # (bao gồm cả các features mới: current_temperature, soc_capacity, etc.)
        df = add_engineered_features(df)
        
        # Đảm bảo có đủ features
        ensure_device_type_onehot(df)
        
        # Kiểm tra xem có đủ features không
        required_features = model_config.get('numeric_features', NUMERIC_FEATURES)
        missing_features = [f for f in required_features if f not in df.columns]
        if missing_features:
            st.error(f"Lỗi: Thiếu features {missing_features}")
            return 0.0, 0.0, 0.0
        
        X = df[required_features]
        y_pred, y_lo, y_hi = predict_with_interval(model, q_lo, q_hi, X)
        
        # Đảm bảo kết quả hợp lệ (không âm)
        pred = max(0.0, float(y_pred[0]))
        ci_low = max(0.0, float(y_lo[0]))
        ci_high = max(0.0, float(y_hi[0]))
        
        # Đảm bảo ci_low <= pred <= ci_high
        if ci_low > pred:
            ci_low = pred * 0.9
        if ci_high < pred:
            ci_high = pred * 1.1
        
        return pred, ci_low, ci_high
    except Exception as e:
        st.error(f"Lỗi khi dự đoán: {e}")
        return 0.0, 0.0, 0.0

# UI
st.title("🔋 Battery Time-To-Empty Real-time Monitor")
st.markdown("**Giả lập monitoring pin thiết bị IoT theo thời gian thực**")

# Sidebar - Cấu hình thiết bị
with st.sidebar:
    st.header("⚙️ Cấu hình thiết bị")
    
    # Lấy validation ranges từ config
    validation_config = config.get("streamlit.validation", {})
    cap_range = validation_config.get("capacity_mAh", {"min": 100, "max": 10000})
    age_range = validation_config.get("age_months", {"min": 0, "max": 120})
    cycles_range = validation_config.get("cycles", {"min": 0, "max": 2000})
    soc_range = validation_config.get("soc_pct", {"min": 0, "max": 100})
    current_range = validation_config.get("current_mA", {"min": 10, "max": 5000})
    temp_range = validation_config.get("temperature_C", {"min": -20, "max": 80})
    
    device_type = st.selectbox("Loại thiết bị", ['fan', 'flashlight', 'speaker'], 
                               index=0 if st.session_state.device_config['device_type'] == 'fan' else 
                                     1 if st.session_state.device_config['device_type'] == 'flashlight' else 2)
    capacity = st.slider("Dung lượng (mAh)", 
                        int(cap_range["min"]), int(cap_range["max"]), 
                        int(st.session_state.device_config['capacity_mAh']))
    age = st.slider("Tuổi thiết bị (tháng)", 
                   int(age_range["min"]), int(age_range["max"]), 
                   st.session_state.device_config['age_months'])
    cycles = st.slider("Số chu trình sạc", 
                      int(cycles_range["min"]), int(cycles_range["max"]), 
                      st.session_state.device_config['cycles'])
    initial_soc = st.slider("SOC ban đầu (%)", 
                           int(soc_range["min"]), int(soc_range["max"]), 
                           int(st.session_state.device_config['initial_soc']))
    avg_current = st.slider("Dòng tiêu thụ TB (mA)", 
                            int(current_range["min"]), int(current_range["max"]), 
                            int(st.session_state.device_config['avg_current_mA']))
    temperature = st.slider("Nhiệt độ môi trường (°C)", 
                            int(temp_range["min"]), int(temp_range["max"]), 
                            int(st.session_state.device_config['temperature_C']))
    
    # Cập nhật config + validate
    new_config = {
        'device_type': device_type,
        'capacity_mAh': float(capacity),
        'age_months': age,
        'cycles': cycles,
        'initial_soc': float(initial_soc),
        'avg_current_mA': float(avg_current),
        'temperature_C': float(temperature),
    }
    
    # Validate inputs
    is_valid, error_msg = validate_input(new_config)
    if not is_valid:
        st.error(f"⚠️ {error_msg}")
    else:
        st.session_state.device_config.update(new_config)

    # Nếu đổi loại thiết bị hoặc các thông số chính → reset simulation để tránh lẫn dữ liệu
    keys_trigger_reset = ['device_type', 'capacity_mAh', 'initial_soc', 'avg_current_mA', 'temperature_C']
    changed = any(
        st.session_state.last_device_config.get(k) != st.session_state.device_config.get(k)
        for k in keys_trigger_reset
    )
    if changed:
        st.session_state.data_history = []
        st.session_state.start_time = datetime.now()
        st.session_state.last_device_config = st.session_state.device_config.copy()
    
    st.divider()
    
    if st.button("🔄 Reset simulation"):
        st.session_state.data_history = []
        st.session_state.start_time = datetime.now()
        st.rerun()
    
    if st.button("⏸️ Pause/Resume"):
        if 'paused' not in st.session_state:
            st.session_state.paused = False
        st.session_state.paused = not st.session_state.paused

# Load model
model, q_lo, q_hi, model_config = load_model_cached()

if model is None:
    st.stop()

# Main area
col1, col2, col3, col4 = st.columns(4)

# Tính toán dữ liệu hiện tại
elapsed = (datetime.now() - st.session_state.start_time).total_seconds()
sim_data = simulate_battery_drain(st.session_state.device_config, elapsed)
data_row = create_data_row(sim_data, st.session_state.device_config)

# Dự đoán
minutes_pred, minutes_lo, minutes_hi = predict_tte(model, q_lo, q_hi, model_config, data_row)

# Hiển thị metrics
with col1:
    st.metric("🔋 SOC", f"{sim_data['soc_pct']:.1f}%", delta=None)
with col2:
    st.metric("⚡ Dòng điện", f"{sim_data['avg_current_mA']:.0f} mA", 
              delta=f"{sim_data['avg_current_mA'] - st.session_state.device_config['avg_current_mA']:.0f} mA" if len(st.session_state.data_history) > 0 else None)
with col3:
    st.metric("🌡️ Nhiệt độ", f"{sim_data['temperature_C']:.1f}°C", 
              delta=f"{sim_data['temperature_C'] - st.session_state.device_config['temperature_C']:.1f}°C" if len(st.session_state.data_history) > 0 else None)
with col4:
    st.metric("⏱️ TTE dự đoán", f"{minutes_pred:.1f} phút", 
              delta=f"CI: [{minutes_lo:.1f}, {minutes_hi:.1f}]")

# Thêm vào history
if 'paused' not in st.session_state or not st.session_state.paused:
    st.session_state.data_history.append({
        'timestamp': sim_data['timestamp'],
        'soc': sim_data['soc_pct'],
        'current': sim_data['avg_current_mA'],
        'temp': sim_data['temperature_C'],
        'tte_pred': minutes_pred,
        'tte_lo': minutes_lo,
        'tte_hi': minutes_hi,
        'remaining_mAh': sim_data['remaining_mAh'],
    })

# Giới hạn history (giữ 100 điểm gần nhất)
if len(st.session_state.data_history) > 100:
    st.session_state.data_history = st.session_state.data_history[-100:]

# Biểu đồ
if len(st.session_state.data_history) > 0:
    df_hist = pd.DataFrame(st.session_state.data_history)
    
    # Tạo subplot với 2 biểu đồ
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('SOC (%) và Remaining mAh theo thời gian', 'TTE dự đoán (phút) và CI 90%'),
        vertical_spacing=0.15,
        row_heights=[0.5, 0.5]
    )
    
    # Biểu đồ 1: SOC và Remaining mAh
    fig.add_trace(
        go.Scatter(
            x=df_hist['timestamp'],
            y=df_hist['soc'],
            name='SOC (%)',
            line=dict(color='#1f77b4', width=2),
            mode='lines+markers',
            marker=dict(size=4)
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=df_hist['timestamp'],
            y=df_hist['remaining_mAh'],
            name='Remaining (mAh)',
            line=dict(color='#ff7f0e', width=2),
            mode='lines',
            yaxis='y2'
        ),
        row=1, col=1
    )
    
    # Biểu đồ 2: TTE prediction với CI
    fig.add_trace(
        go.Scatter(
            x=df_hist['timestamp'],
            y=df_hist['tte_pred'],
            name='TTE dự đoán',
            line=dict(color='#2ca02c', width=2),
            mode='lines+markers',
            marker=dict(size=4)
        ),
        row=2, col=1
    )
    
    # CI band
    fig.add_trace(
        go.Scatter(
            x=df_hist['timestamp'],
            y=df_hist['tte_hi'],
            name='CI 90% Upper',
            line=dict(color='rgba(44,160,44,0.3)', width=1, dash='dash'),
            mode='lines',
            showlegend=False
        ),
        row=2, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=df_hist['timestamp'],
            y=df_hist['tte_lo'],
            name='CI 90% Lower',
            line=dict(color='rgba(44,160,44,0.3)', width=1, dash='dash'),
            fill='tonexty',
            fillcolor='rgba(44,160,44,0.1)',
            mode='lines',
            showlegend=True
        ),
        row=2, col=1
    )
    
    # Cấu hình layout
    fig.update_xaxes(title_text="Thời gian", row=2, col=1)
    fig.update_yaxes(title_text="SOC (%)", row=1, col=1)
    fig.update_yaxes(title_text="Remaining (mAh)", row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="TTE (phút)", row=2, col=1)
    
    fig.update_layout(
        height=700,
        title_text="Real-time Battery Monitoring",
        hovermode='x unified',
        showlegend=True
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Bảng dữ liệu gần nhất
    st.subheader("📊 Dữ liệu gần nhất")
    df_display = df_hist.tail(10)[['timestamp', 'soc', 'current', 'temp', 'tte_pred', 'tte_lo', 'tte_hi']].copy()
    df_display.columns = ['Thời gian', 'SOC (%)', 'Dòng (mA)', 'Nhiệt độ (°C)', 'TTE (phút)', 'CI Low', 'CI High']
    df_display['Thời gian'] = df_display['Thời gian'].dt.strftime('%H:%M:%S')
    st.dataframe(df_display, use_container_width=True, hide_index=True)
else:
    st.info("⏳ Đang chờ dữ liệu... Simulation sẽ bắt đầu khi bạn chạy app.")

# Auto-refresh với interval từ config
refresh_interval = config.get("streamlit.refresh_interval_seconds", 10)
if 'paused' not in st.session_state or not st.session_state.paused:
    time.sleep(refresh_interval)
    st.rerun()

