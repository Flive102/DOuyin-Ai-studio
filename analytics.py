"""
analytics.py — Bảng Điều Khiển Phân Tích Dữ Liệu & Báo Cáo Tri Thức Video (Pha 7)
Executive CLI Analytics Dashboard & MLOps Feature Store Management

Sử dụng:
  python analytics.py --dashboard       # Hiển thị Dashboard tổng quan toàn bộ hệ thống
  python analytics.py --top-viral 5     # Liệt kê Top 5 video có tiềm năng viral cao nhất
  python analytics.py --dedup-check     # Quét và phát hiện các video trùng lặp bằng pHash
  python analytics.py --export-csv      # Xuất toàn bộ dữ liệu Feature Store ra CSV
  python analytics.py --channel <id>    # Xem hồ sơ phong cách & thống kê của Creator
"""

import os
import sys
import argparse
from typing import Dict, List, Any

if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from video_db import VideoFeatureStore


def print_banner():
    print("=" * 75)
    print(" 🚀 DOUYIN AI PIPELINE — EXECUTIVE ANALYTICS & FEATURE STORE DASHBOARD")
    print("    AI Multimodal Beat-Sync, Kinematics & Video Intelligence Warehouse")
    print("=" * 75)


def show_dashboard(store: VideoFeatureStore):
    print_banner()
    stats = store.get_overall_summary_stats()

    print("\n📊 [1] THỐNG KÊ TỔNG QUAN HỆ THỐNG:")
    print("-" * 50)
    print(f"  📁 Tổng số video trong Feature Store:   {stats['total_videos_registered']} videos")
    print(f"  ✅ Số video đạt chuẩn AI Quality Gate: {stats['passed_quality_gate']} videos ({stats['pass_rate_pct']:.1f}%)")
    print(f"  🏆 Điểm chất lượng trung bình (Pha 5): {stats['avg_quality_score']} / 100")
    print(f"  🔥 Điểm Virality Score trung bình:     {stats['avg_virality_score']} / 100")
    print(f"  🎵 Nhịp độ âm nhạc trung bình (BPM):   {stats['avg_bpm']} BPM")
    print(f"  👤 Tổng số hồ sơ Creator đã ghi nhớ:  {stats['total_creator_profiles']} channels")
    print("-" * 50)

    # Hiển thị Top 3 Video Viral
    top_v = store.query_top_viral_videos(limit=3)
    if top_v:
        print("\n🔥 [2] TOP 3 VIDEO CÓ TIỀM NĂNG VIRAL CAO NHẤT:")
        print(f"  {'#':<3} {'Video File':<35} {'Quality':<10} {'BPM':<8} {'Virality Score':<15}")
        print("  " + "-" * 70)
        for idx, v in enumerate(top_v, 1):
            fname = os.path.basename(v.get('file_path', 'N/A'))
            if len(fname) > 33: fname = fname[:30] + "..."
            q_sc = v.get('total_quality_score', 0.0)
            bpm = v.get('bpm', 0.0)
            v_sc = v.get('virality_score', 0.0)
            print(f"  {idx:<3} {fname:<35} {q_sc:<10.1f} {bpm:<8.1f} 🌟 {v_sc:.1f} / 100")
    else:
        print("\nℹ️ Chưa có dữ liệu video nào trong Feature Store. Hãy chạy render video trước!")

    print("\n" + "=" * 75)


def show_top_viral(store: VideoFeatureStore, limit: int = 10):
    print_banner()
    top_videos = store.query_top_viral_videos(limit=limit)

    print(f"\n🏆 BẢNG XẾP HẠNG TOP {limit} VIDEO TIỀM NĂNG TRIỆU VIEW:")
    print("-" * 75)
    if not top_videos:
        print("  Chưa có dữ liệu video trong Feature Store.")
        return

    print(f"  {'#':<3} {'Tên tệp video':<32} {'Chất lượng':<12} {'BPM':<8} {'Đồng bộ':<10} {'Điểm Viral':<12}")
    print("  " + "-" * 72)
    for i, v in enumerate(top_videos, 1):
        fname = os.path.basename(v.get('file_path', ''))
        if len(fname) > 30: fname = fname[:27] + "..."
        q_sc = v.get('total_quality_score', 0.0)
        bpm = v.get('bpm', 0.0)
        sync = f"{v.get('beat_sync_ratio', 0.8)*100:.0f}%"
        v_sc = v.get('virality_score', 0.0)
        print(f"  {i:<3} {fname:<32} {q_sc:<12.1f} {bpm:<8.1f} {sync:<10} 🔥 {v_sc:.1f}/100")
    print("-" * 75)


def check_deduplication(store: VideoFeatureStore):
    print_banner()
    print("\n🔍 ĐANG QUÉT TOÀN BỘ KHO DỮ LIỆU ĐỂ TÌM VIDEO TRÙNG LẶP (pHash Deduplication)...")
    print("-" * 75)

    with store.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT video_id, file_path, phash, duration FROM video_fingerprints;")
        videos = cursor.fetchall()

    if len(videos) < 2:
        print(f"  Tổng cộng {len(videos)} video trong kho. Không phát hiện trùng lặp.")
        return

    dup_pairs = []
    for i in range(len(videos)):
        for j in range(i + 1, len(videos)):
            h1 = videos[i]['phash']
            h2 = videos[j]['phash']
            dist = store.hamming_distance(h1, h2)
            if dist <= 5:
                dup_pairs.append((videos[i], videos[j], dist))

    if dup_pairs:
        print(f"  ⚠️ CẢNH BÁO: Phát hiện {len(dup_pairs)} cặp video tương đồng / trùng lặp (Hamming Distance <= 5):")
        for v1, v2, dist in dup_pairs:
            sim_pct = (1.0 - dist / 64.0) * 100.0
            print(f"  - [{sim_pct:.1f}% giống]: {os.path.basename(v1['file_path'])} <===> {os.path.basename(v2['file_path'])}")
    else:
        print(f"  ✅ Hoàn tất kiểm tra: 100% trong số {len(videos)} video là duy nhất, không trùng lặp!")
    print("-" * 75)


def export_csv_report(store: VideoFeatureStore, filename: str = "pipeline_analytics_export.csv"):
    print_banner()
    print(f"\n💾 ĐANG XUẤT TOÀN BỘ FEATURE STORE RA FILE CSV: {filename}...")
    success = store.export_to_csv(filename)
    if success:
        print(f"  ✅ Đã xuất thành công báo cáo: {os.path.abspath(filename)}")
    else:
        print("  ⚠️ Không có dữ liệu để xuất hoặc xảy ra lỗi.")


def show_channel_profile(store: VideoFeatureStore, channel_id: str):
    print_banner()
    profile = store.get_or_create_creator_profile(channel_id)
    print(f"\n👤 HỒ SƠ PHONG CÁCH CREATOR: {profile.get('channel_name')}")
    print("-" * 50)
    print(f"  🆔 Channel ID:             {profile.get('channel_id')}")
    print(f"  🎨 Style Preset:           {profile.get('style_preset')}")
    print(f"  ⚡ Speed Ramp Intensity:   {profile.get('speed_ramp_intensity')}x")
    print(f"  ✨ Preferred FX:           {profile.get('preferred_fx')}")
    print(f"  🎬 Tổng số video đã xử lý: {profile.get('total_videos_processed')}")
    print(f"  🏆 Điểm chất lượng TB:     {profile.get('avg_quality_score'):.1f} / 100")
    print(f"  🔥 Điểm Virality TB:       {profile.get('avg_virality_score'):.1f} / 100")
    print(f"  ⏱️ Hoạt động gần nhất:     {profile.get('last_active_at')}")
    print("-" * 50)


def main():
    parser = argparse.ArgumentParser(description="Douyin AI Pipeline — Executive Analytics Dashboard")
    parser.add_argument('--dashboard', action='store_true', help="Hiển thị tổng quan Feature Store Dashboard")
    parser.add_argument('--top-viral', type=int, nargs='?', const=10, help="Hiển thị Top N video có điểm Viral cao nhất")
    parser.add_argument('--dedup-check', action='store_true', help="Kiểm tra video trùng lặp bằng pHash")
    parser.add_argument('--export-csv', type=str, nargs='?', const="pipeline_analytics_export.csv", help="Xuất dữ liệu ra file CSV")
    parser.add_argument('--channel', type=str, help="Xem thông tin hồ sơ của Creator theo ID")
    parser.add_argument('--db', type=str, default="pipeline_intelligence.db", help="Đường dẫn file database SQLite")

    args = parser.parse_args()
    store = VideoFeatureStore(db_path=args.db)

    if args.top_viral is not None:
        show_top_viral(store, limit=args.top_viral)
    elif args.dedup_check:
        check_deduplication(store)
    elif args.export_csv is not None:
        export_csv_report(store, filename=args.export_csv)
    elif args.channel:
        show_channel_profile(store, channel_id=args.channel)
    else:
        show_dashboard(store)


if __name__ == '__main__':
    main()
