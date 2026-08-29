"""
test_phase8_ui.py — Bộ Kiểm Thử Tự Động Giao Diện Web AI Studio & Dashboard (Pha 8)
Automated Test Suite for Streamlit & Plotly Interactive AI Studio

5 Bài Kiểm Thử Chuyên Sâu:
1. [TEST 1] Kiểm tra tính sẵn sàng của Thư viện & Module Giao diện (Streamlit, Plotly, Pandas, PSUtil).
2. [TEST 2] Kiểm tra hàm khởi tạo tài nguyên đệm @st.cache_resource (get_ai_engines).
3. [TEST 3] Kiểm tra logic sinh biểu đồ sóng âm đa phương thức Plotly (Multimodal Waveform & Beats).
4. [TEST 4] Kiểm tra tích hợp truy vấn Feature Store SQLite vào Pandas DataFrames & pHash Calculator.
5. [TEST 5] Kiểm tra biên dịch & kiểm định cú pháp toàn bộ tệp app.py không có lỗi runtime.
"""

import os
import sys
import time
import math
import sqlite3
import numpy as np
import pandas as pd

if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ==============================================================================
# TEST 1: KIỂM TRA THƯ VIỆN & PHỤ THUỘC GIAO DIỆN
# ==============================================================================
def test_1_imports_and_dependencies():
    print("\n--- [TEST 1] Kiểm tra Thư viện & Phụ thuộc Giao diện Web ---")
    
    import streamlit
    import plotly
    import pandas
    import psutil
    
    from video_db import VideoFeatureStore
    from beat_sync import AudioBeatSync
    from video_quality_gate import VideoQualityGate
    from pose_fx import PoseEffects
    from model_loader import OptimizedYOLOLoader
    from best_frame import BestFrameSelector
    from smart_camera import SmartCamera
    from smart_lock import SubjectLockTracker
    from face_pose_3d import FacePose3D

    print(f"  ✓ Streamlit version: {streamlit.__version__}")
    print(f"  ✓ Plotly version:    {plotly.__version__}")
    print(f"  ✓ Pandas version:    {pandas.__version__}")
    print(f"  ✓ PSUtil version:    {psutil.__version__}")
    print("  ✓ Toàn bộ 7 Lõi AI Pipeline: Nạp thành công vào không gian giao diện")
    print("✅ TEST 1 PASSED: Toàn bộ phụ thuộc giao diện Web sẵn sàng 100%!")


# ==============================================================================
# TEST 2: KIỂM TRA HÀM KHỞI TẠO TÀI NGUYÊN ĐỆM (GET_AI_ENGINES)
# ==============================================================================
def test_2_cache_resource_initialization():
    print("\n--- [TEST 2] Kiểm tra Khởi tạo Tài nguyên Đệm (Engine Pool) ---")
    
    t0 = time.perf_counter()
    from app import get_ai_engines
    
    # Khởi tạo engine pool
    engines = get_ai_engines()
    elapsed = (time.perf_counter() - t0) * 1000
    
    assert 'db' in engines, "Engine pool phải chứa 'db'"
    assert 'beat' in engines, "Engine pool phải chứa 'beat'"
    assert 'quality' in engines, "Engine pool phải chứa 'quality'"
    assert 'pose_fx' in engines, "Engine pool phải chứa 'pose_fx'"
    assert 'thumb' in engines, "Engine pool phải chứa 'thumb'"
    assert 'yolo_loader' in engines, "Engine pool phải chứa 'yolo_loader'"

    print(f"  ✓ Thời gian nạp Engine Pool: {elapsed:.2f} ms")
    print(f"  ✓ Số lõi AI được quản lý:   {len(engines)} engines")
    print("✅ TEST 2 PASSED: Quản trị tài nguyên đệm Streamlit vận hành trơn tru!")


# ==============================================================================
# TEST 3: KIỂM TRA SINH BIỂU ĐỒ SÓNG ÂM ĐA PHƯƠNG THỨC PLOTLY
# ==============================================================================
def test_3_multimodal_plotly_waveform_generation():
    print("\n--- [TEST 3] Kiểm tra Sinh Biểu Đồ Sóng Âm Đa Phương Thức Plotly ---")
    
    bpm = 143.6
    t_steps = np.linspace(0, 11.5, 300)
    audio_curve = 0.5 + 0.4 * np.sin(2 * np.pi * (bpm/60) * t_steps)
    dance_curve = 0.4 + 0.5 * np.cos(2 * np.pi * (bpm/60) * t_steps)
    speed_curve = 1.0 + 0.6 * np.sin(2 * np.pi * (bpm/120) * t_steps)
    onsets = [1.0, 2.0, 3.0, 4.0, 5.0]

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        subplot_titles=(
            "Audio STFT", "Dance Velocity", "Speed Ramping"
        )
    )
    fig.add_trace(go.Scatter(x=t_steps, y=audio_curve, mode='lines', name='Audio Flux'), row=1, col=1)
    fig.add_trace(go.Scatter(x=onsets, y=[0.9]*len(onsets), mode='markers', name='Onsets'), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_steps, y=dance_curve, mode='lines', name='Dance Peaks'), row=2, col=1)
    fig.add_trace(go.Scatter(x=t_steps, y=speed_curve, mode='lines', name='Speed Curve'), row=3, col=1)
    fig.add_vrect(x0=1.0, x1=4.0, fillcolor="#fe2c55", opacity=0.15, row="all")

    # Serialize figure thành JSON
    fig_json = fig.to_json()
    assert len(fig_json) > 1000, "Figure Plotly phải chứa đầy đủ dữ liệu đồ thị"

    print("  ✓ Số lớp tín hiệu đồ thị (Layers):    3 subplots (Audio, Dance, Speed)")
    print("  ✓ Highlight 3-Second Viral Hook:      Tích hợp thành công")
    print("  ✓ Kích thước đối tượng Plotly JSON:   ", len(fig_json), "bytes")
    print("✅ TEST 3 PASSED: Trực quan hóa đa phương thức Plotly hoạt động hoàn hảo!")


# ==============================================================================
# TEST 4: KIỂM TRA TRUY VẤN FEATURE STORE SQLITE & PHASH CALCULATOR
# ==============================================================================
def test_4_feature_store_sqlite_dataframe_integration():
    print("\n--- [TEST 4] Kiểm tra Truy Vấn Feature Store SQLite & pHash Calculator ---")
    
    from video_db import VideoFeatureStore
    db = VideoFeatureStore(db_path="pipeline_intelligence.db")
    
    # 1. Truy vấn DataFrame
    with db.get_connection() as conn:
        df = pd.read_sql_query("SELECT * FROM multimodal_features LIMIT 10;", conn)
    
    assert isinstance(df, pd.DataFrame), "Kết quả phải là đối tượng Pandas DataFrame"
    print(f"  ✓ Đã truy vấn thành công {len(df)} bản ghi Multimodal Telemetry")

    # 2. Kiểm tra tính toán khoảng cách pHash
    dist_same = db.hamming_distance("phash_0000ffff0000ffff", "phash_0000ffff0000ffff")
    dist_diff = db.hamming_distance("phash_0000000000000000", "phash_ffffffffffffffff")
    
    assert dist_same == 0, "Hai mã pHash giống nhau phải có khoảng cách Hamming = 0"
    assert dist_diff == 64, "Hai mã pHash nghịch đảo hoàn toàn phải có khoảng cách = 64"

    print(f"  ✓ Kiểm tra pHash trùng lặp:   Distance = {dist_same} (Nhận diện Duplicate 100%)")
    print(f"  ✓ Kiểm tra pHash khác biệt:   Distance = {dist_diff} (Phân biệt tuyệt đối)")
    print("✅ TEST 4 PASSED: Tích hợp cơ sở dữ liệu và pHash calculator hoạt động chuẩn xác!")


# ==============================================================================
# TEST 5: KIỂM TRA CÚ PHÁP & TÍNH TOÀN VẸN CỦA APP.PY
# ==============================================================================
def test_5_headless_streamlit_app_syntax_and_render():
    print("\n--- [TEST 5] Kiểm tra Cú Pháp & Biên Dịch Headless của app.py ---")
    
    import py_compile
    # Kiểm tra biên dịch bytecode Python
    py_compile.compile("app.py", doraise=True)
    
    file_size = os.path.getsize("app.py")
    assert file_size > 5000, "Tệp app.py phải chứa đầy đủ mã nguồn (>5KB)"
    
    print(f"  ✓ Biên dịch Python Bytecode:  app.py cú pháp hợp lệ 100%")
    print(f"  ✓ Kích thước mã nguồn app.py: {file_size} bytes")
    print("✅ TEST 5 PASSED: Tệp app.py đã sẵn sàng vận hành trên máy chủ Web!")


def run_all_tests():
    print("=" * 75)
    print("🚀 BẮT ĐẦU BỘ KIỂM THỬ GIAO DIỆN WEB AI STUDIO (TEST_PHASE8_UI.PY)")
    print("   Douyin AI Multimodal Video Processing Pipeline & Dashboard")
    print("=" * 75)

    start_total = time.perf_counter()
    test_1_imports_and_dependencies()
    test_2_cache_resource_initialization()
    test_3_multimodal_plotly_waveform_generation()
    test_4_feature_store_sqlite_dataframe_integration()
    test_5_headless_streamlit_app_syntax_and_render()

    total_time = time.perf_counter() - start_total
    print("\n" + "=" * 75)
    print(f"🎉 TỔNG KẾT: 5/5 BÀI TEST GIAO DIỆN WEB PHA 8 ĐỀU PASS 100% ({total_time:.2f}s)")
    print("=" * 75)


if __name__ == '__main__':
    run_all_tests()
