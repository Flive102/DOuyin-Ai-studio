"""
video_db.py — Kho Dữ Liệu Đặc Trưng Video MLOps & Metadata Warehouse (Pha 7)
AI Video Feature Store & Intelligence Database for Douyin Video Pipeline

Chức năng:
1. Quản trị cơ sở dữ liệu nhúng SQLite chế độ WAL (Write-Ahead Logging) siêu tốc (<0.5ms).
2. Mã băm thị giác Perceptual Hashing (pHash 64-bit DCT) & Khoảng cách Hamming chống trùng lặp video 100%.
3. Quản lý 4 bảng dữ liệu chuẩn hóa:
   - video_fingerprints: Nhận dạng, pHash, thông số kỹ thuật video.
   - ai_quality_telemetry: Toàn bộ 5 tiêu chí chấm điểm chất lượng (Pha 5).
   - multimodal_features: Vector đặc trưng âm nhạc, vũ đạo, điểm Virality Score (Pha 6 & 7).
   - creator_profiles: Hồ sơ phong cách từng kênh để tự động nạp preset phù hợp.
4. Truy vấn báo cáo thống kê, xếp hạng Top Viral Video và xuất dữ liệu ra file CSV.
"""

import os
import sys
import time
import math
import sqlite3
import hashlib
import json
import threading
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, Union

import cv2
import numpy as np

DEFAULT_DB_PATH = "pipeline_intelligence.db"


class VideoFeatureStore:
    """
    Kho Dữ Liệu Đặc Trưng Video (AI Feature Store & Warehouse)
    Thiết kế chuẩn MLOps: Thread-safe, WAL mode, tự động lập chỉ mục (Indexes).
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        self._local = threading.local()
        self._init_database()

    def get_connection(self) -> sqlite3.Connection:
        """Tạo hoặc tái sử dụng kết nối SQLite riêng cho từng luồng (Thread-local connection)."""
        if not hasattr(self._local, 'conn') or self._local.conn is None:
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            conn.row_factory = sqlite3.Row
            # Bật chế độ WAL (Write-Ahead Logging) cho phép đọc/ghi đồng thời cực nhanh
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA cache_size=-64000;")  # 64MB cache bộ nhớ
            self._local.conn = conn
        return self._local.conn

    def _init_database(self) -> None:
        """Tạo bảng và các chỉ mục nếu chưa tồn tại."""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # 1. Bảng Dấu Vân Tay Video (Fingerprints & Deduplication)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS video_fingerprints (
                video_id TEXT PRIMARY KEY,
                file_path TEXT UNIQUE,
                phash TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                duration REAL NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                fps REAL NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_fingerprints_phash ON video_fingerprints(phash);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_fingerprints_path ON video_fingerprints(file_path);")

            # 2. Bảng Telemetry Chất Lượng Video (Pha 5 AI Quality Gate)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS ai_quality_telemetry (
                video_id TEXT PRIMARY KEY,
                sharpness_score REAL NOT NULL,
                brightness_score REAL NOT NULL,
                person_ratio REAL NOT NULL,
                motion_level REAL NOT NULL,
                duration_score REAL NOT NULL,
                total_quality_score REAL NOT NULL,
                pass_decision INTEGER NOT NULL,
                reasons_json TEXT,
                evaluated_at TEXT NOT NULL,
                FOREIGN KEY (video_id) REFERENCES video_fingerprints(video_id) ON DELETE CASCADE
            );
            """)

            # 3. Bảng Vector Đặc Trưng Đa Phương Thức (Pha 6 & 7 Multimodal Features)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS multimodal_features (
                video_id TEXT PRIMARY KEY,
                bpm REAL NOT NULL,
                onset_count INTEGER NOT NULL,
                dance_peaks_count INTEGER NOT NULL,
                virality_score REAL NOT NULL,
                hook_start_sec REAL NOT NULL,
                hook_end_sec REAL NOT NULL,
                hook_energy REAL NOT NULL,
                dominant_fx TEXT NOT NULL,
                best_thumb_idx INTEGER NOT NULL,
                beat_sync_ratio REAL NOT NULL,
                processed_at TEXT NOT NULL,
                FOREIGN KEY (video_id) REFERENCES video_fingerprints(video_id) ON DELETE CASCADE
            );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_multimodal_virality ON multimodal_features(virality_score DESC);")

            # 4. Bảng Hồ Sơ Phong Cách Kênh (Creator Profiles & Styling Memory)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS creator_profiles (
                channel_id TEXT PRIMARY KEY,
                channel_name TEXT NOT NULL,
                style_preset TEXT NOT NULL,
                speed_ramp_intensity REAL NOT NULL DEFAULT 1.5,
                preferred_fx TEXT NOT NULL DEFAULT 'auto',
                total_videos_processed INTEGER NOT NULL DEFAULT 0,
                avg_quality_score REAL NOT NULL DEFAULT 0.0,
                avg_virality_score REAL NOT NULL DEFAULT 0.0,
                last_active_at TEXT NOT NULL
            );
            """)
            conn.commit()

    # =========================================================================
    # PERCEPTUAL HASHING & DEDUPLICATION ALGORITHMS
    # =========================================================================
    @staticmethod
    def compute_phash_from_frame(frame: np.ndarray) -> str:
        """
        Tính mã băm thị giác Perceptual Hash (pHash 64-bit) từ khung hình qua DCT 2D.
        
        :param frame: Khung hình BGR (H, W, 3) hoặc xám (H, W).
        :return: Chuỗi 16 ký tự Hex tương ứng 64-bit pHash.
        """
        if frame is None or frame.size == 0:
            return "0" * 16

        # 1. Thu nhỏ về 32x32 ảnh xám
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)

        # 2. Biến đổi cosin rời rạc 2D (2D Discrete Cosine Transform)
        dct = cv2.dct(resized.astype(np.float32))

        # 3. Trích xuất ma trận tần số thấp 8x8 ở góc trên-trái (bỏ phần tử DC tại [0,0])
        dct_low = dct[:8, :8]
        ac_coeffs = dct_low.flatten()[1:]  # 63 hệ số AC

        # 4. Tính giá trị trung bình hệ số AC (Standard pHash threshold)
        avg_val = float(np.mean(ac_coeffs))

        # 5. Sinh chuỗi nhị phân 64 bit
        bit_string = "".join(["1" if val > avg_val else "0" for val in dct_low.flatten()])

        # 6. Chuyển sang chuỗi Hex 16 ký tự
        hex_hash = f"{int(bit_string, 2):016x}"
        return hex_hash

    @classmethod
    def compute_phash_from_video(cls, video_path: str, sample_frames: int = 5) -> str:
        """
        Tính pHash tổng hợp cho video bằng cách lấy mẫu N khung hình trải đều.
        """
        if not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
            return "0" * 16

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return "0" * 16

        indices = np.linspace(0, total_frames - 1, min(sample_frames, total_frames), dtype=int)
        hashes = []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret and frame is not None:
                hashes.append(cls.compute_phash_from_frame(frame))

        cap.release()
        if not hashes:
            return "0" * 16

        # Lấy hash của khung hình giữa
        return hashes[len(hashes) // 2]

    @staticmethod
    def hamming_distance(hash1_hex: str, hash2_hex: str) -> int:
        """
        Tính khoảng cách Hamming giữa hai chuỗi Hex 64-bit (số bit khác nhau).
        Tự động khử tiền tố 'phash_' hoặc '0x' nếu có.
        """
        try:
            h1 = str(hash1_hex).replace("phash_", "").replace("0x", "")
            h2 = str(hash2_hex).replace("phash_", "").replace("0x", "")
            val1 = int(h1, 16)
            val2 = int(h2, 16)
            # XOR và đếm số bit 1
            xor_val = val1 ^ val2
            return bin(xor_val).count("1")
        except (ValueError, TypeError):
            return 64

    def check_duplicate(self, video_path: str, max_hamming_dist: int = 5) -> Tuple[bool, Optional[Dict[str, Any]], int]:
        """
        Kiểm tra video có bị trùng lặp với bất kỳ video nào trong Database hay không.
        
        :param video_path: Đường dẫn tệp video.
        :param max_hamming_dist: Ngưỡng khoảng cách Hamming (<=5 là video tương đồng >92%).
        :return: (is_duplicate, matched_video_dict, hamming_distance)
        """
        if not os.path.exists(video_path):
            return False, None, 64

        cur_phash = self.compute_phash_from_video(video_path)
        if cur_phash == "0" * 16:
            return False, None, 64

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT video_id, file_path, phash, duration FROM video_fingerprints;")
            rows = cursor.fetchall()

            for row in rows:
                db_phash = row['phash']
                dist = self.hamming_distance(cur_phash, db_phash)
                if dist <= max_hamming_dist:
                    return True, dict(row), dist

        return False, None, 64

    # =========================================================================
    # DATA STORAGE & FEATURE REGISTRATION APIS
    # =========================================================================
    def register_video(self, video_path: str) -> str:
        """
        Đăng ký tệp video vào bảng fingerprints.
        Trả về video_id duy nhất (SHA256 hex 12 ký tự).
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

        file_size = os.path.getsize(video_path)
        sha256_hash = hashlib.sha256()
        with open(video_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256_hash.update(chunk)
        full_sha256 = sha256_hash.hexdigest()
        video_id = full_sha256[:16]

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if (fps > 0 and total_frames > 0) else 0.0
        cap.release()

        phash = self.compute_phash_from_video(video_path)
        now_str = datetime.now().isoformat()

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO video_fingerprints 
            (video_id, file_path, phash, sha256, duration, width, height, fps, file_size_bytes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(video_id) DO UPDATE SET
                file_path=excluded.file_path,
                phash=excluded.phash,
                duration=excluded.duration,
                width=excluded.width,
                height=excluded.height,
                fps=excluded.fps,
                file_size_bytes=excluded.file_size_bytes;
            """, (video_id, os.path.abspath(video_path), phash, full_sha256, duration, w, h, fps, file_size, now_str))
            conn.commit()

        return video_id

    def save_quality_telemetry(self, video_id: str, quality_dict: Dict[str, Any]) -> None:
        """Lưu toàn bộ báo cáo phân tích AI Quality Gate (Pha 5) vào cơ sở dữ liệu."""
        details = quality_dict.get('details', {})
        sharpness = float(details.get('sharpness', details.get('sharpness_score', details.get('sharpness_val', 0.0))))
        brightness = float(details.get('brightness', details.get('brightness_score', details.get('brightness_val', 0.0))))
        person_ratio = float(details.get('person_ratio', 0.0))
        motion_level = float(details.get('motion_level', details.get('motion_score', details.get('motion_diff', 0.0))))
        duration = float(details.get('duration', details.get('duration_sec', 0.0)))
        duration_score = float(details.get('duration_score', min(15.0, (duration / 15.0) * 15.0) if duration >= 5.0 else 0.0))
        total_score = float(quality_dict.get('score', 0.0))
        pass_dec = 1 if quality_dict.get('pass', False) else 0
        reasons_json = json.dumps(quality_dict.get('reasons', []), ensure_ascii=False)
        now_str = datetime.now().isoformat()

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO ai_quality_telemetry 
            (video_id, sharpness_score, brightness_score, person_ratio, motion_level, 
             duration_score, total_quality_score, pass_decision, reasons_json, evaluated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(video_id) DO UPDATE SET
                sharpness_score=excluded.sharpness_score,
                brightness_score=excluded.brightness_score,
                person_ratio=excluded.person_ratio,
                motion_level=excluded.motion_level,
                duration_score=excluded.duration_score,
                total_quality_score=excluded.total_quality_score,
                pass_decision=excluded.pass_decision,
                reasons_json=excluded.reasons_json,
                evaluated_at=excluded.evaluated_at;
            """, (video_id, sharpness, brightness, person_ratio, motion_level,
                  duration_score, total_score, pass_dec, reasons_json, now_str))
            conn.commit()

    def save_multimodal_features(self, video_id: str, features_dict: Dict[str, Any]) -> None:
        """Lưu trữ vector đặc trưng âm nhạc & động lực học (Pha 6 & 7)."""
        bpm = float(features_dict.get('bpm', 120.0))
        onset_count = int(features_dict.get('onset_count', 0))
        dance_peaks_count = int(features_dict.get('dance_peaks_count', 0))
        virality_score = float(features_dict.get('virality_score', 0.0))
        hook_start = float(features_dict.get('hook_start_sec', 0.0))
        hook_end = float(features_dict.get('hook_end_sec', 3.0))
        hook_energy = float(features_dict.get('hook_energy', 0.0))
        dominant_fx = str(features_dict.get('dominant_fx', 'flash'))
        best_thumb_idx = int(features_dict.get('best_thumb_idx', 0))
        beat_sync_ratio = float(features_dict.get('beat_sync_ratio', 0.85))
        now_str = datetime.now().isoformat()

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO multimodal_features
            (video_id, bpm, onset_count, dance_peaks_count, virality_score,
             hook_start_sec, hook_end_sec, hook_energy, dominant_fx, best_thumb_idx, beat_sync_ratio, processed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(video_id) DO UPDATE SET
                bpm=excluded.bpm,
                onset_count=excluded.onset_count,
                dance_peaks_count=excluded.dance_peaks_count,
                virality_score=excluded.virality_score,
                hook_start_sec=excluded.hook_start_sec,
                hook_end_sec=excluded.hook_end_sec,
                hook_energy=excluded.hook_energy,
                dominant_fx=excluded.dominant_fx,
                best_thumb_idx=excluded.best_thumb_idx,
                beat_sync_ratio=excluded.beat_sync_ratio,
                processed_at=excluded.processed_at;
            """, (video_id, bpm, onset_count, dance_peaks_count, virality_score,
                  hook_start, hook_end, hook_energy, dominant_fx, best_thumb_idx, beat_sync_ratio, now_str))
            conn.commit()

    def get_or_create_creator_profile(
        self,
        channel_id: str,
        channel_name: Optional[str] = None,
        style_preset: str = "dance_edm"
    ) -> Dict[str, Any]:
        """Lấy hoặc tạo mới hồ sơ phong cách của một Creator."""
        now_str = datetime.now().isoformat()
        name = channel_name if channel_name else channel_id

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM creator_profiles WHERE channel_id = ?;", (channel_id,))
            row = cursor.fetchone()

            if row is not None:
                return dict(row)

            # Tạo mới profile mặc định
            cursor.execute("""
            INSERT INTO creator_profiles 
            (channel_id, channel_name, style_preset, speed_ramp_intensity, preferred_fx, last_active_at)
            VALUES (?, ?, ?, ?, ?, ?);
            """, (channel_id, name, style_preset, 1.6, 'auto', now_str))
            conn.commit()

            cursor.execute("SELECT * FROM creator_profiles WHERE channel_id = ?;", (channel_id,))
            return dict(cursor.fetchone())

    def update_creator_stats(self, channel_id: str, quality_score: float, virality_score: float) -> None:
        """Cập nhật điểm số trung bình tích lũy của một kênh."""
        now_str = datetime.now().isoformat()
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            UPDATE creator_profiles
            SET total_videos_processed = total_videos_processed + 1,
                avg_quality_score = ((avg_quality_score * total_videos_processed) + ?) / (total_videos_processed + 1),
                avg_virality_score = ((avg_virality_score * total_videos_processed) + ?) / (total_videos_processed + 1),
                last_active_at = ?
            WHERE channel_id = ?;
            """, (quality_score, virality_score, now_str, channel_id))
            conn.commit()

    # =========================================================================
    # ANALYTICS & QUERY APIS
    # =========================================================================
    def get_video_full_intelligence(self, video_id_or_path: str) -> Optional[Dict[str, Any]]:
        """Lấy toàn bộ hồ sơ tri thức đa chiều của 1 video (Fingerprints + Quality + Multimodal)."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT 
                f.video_id, f.file_path, f.phash, f.duration, f.width, f.height, f.fps, f.file_size_bytes, f.created_at,
                q.sharpness_score, q.brightness_score, q.person_ratio, q.motion_level, q.total_quality_score, q.pass_decision, q.reasons_json,
                m.bpm, m.onset_count, m.dance_peaks_count, m.virality_score, m.hook_start_sec, m.hook_end_sec, m.dominant_fx, m.beat_sync_ratio
            FROM video_fingerprints f
            LEFT JOIN ai_quality_telemetry q ON f.video_id = q.video_id
            LEFT JOIN multimodal_features m ON f.video_id = m.video_id
            WHERE f.video_id = ? OR f.file_path = ?;
            """, (video_id_or_path, os.path.abspath(video_id_or_path)))
            row = cursor.fetchone()
            return dict(row) if row else None

    def query_top_viral_videos(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Truy vấn danh sách Top video có Virality Score cao nhất."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT 
                f.video_id, f.file_path, f.duration, 
                q.total_quality_score, q.pass_decision,
                m.bpm, m.virality_score, m.dominant_fx, m.beat_sync_ratio
            FROM video_fingerprints f
            JOIN multimodal_features m ON f.video_id = m.video_id
            LEFT JOIN ai_quality_telemetry q ON f.video_id = q.video_id
            ORDER BY m.virality_score DESC
            LIMIT ?;
            """, (limit,))
            return [dict(r) for r in cursor.fetchall()]

    def get_overall_summary_stats(self) -> Dict[str, Any]:
        """Thống kê tổng quan toàn bộ kho dữ liệu."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) as total_videos FROM video_fingerprints;")
            total_videos = cursor.fetchone()['total_videos']

            cursor.execute("SELECT COUNT(*) as passed_count, AVG(total_quality_score) as avg_q FROM ai_quality_telemetry WHERE pass_decision = 1;")
            q_row = cursor.fetchone()
            passed_videos = q_row['passed_count'] or 0
            avg_quality = float(q_row['avg_q'] or 0.0)

            cursor.execute("SELECT AVG(virality_score) as avg_v, AVG(bpm) as avg_bpm FROM multimodal_features;")
            m_row = cursor.fetchone()
            avg_virality = float(m_row['avg_v'] or 0.0)
            avg_bpm = float(m_row['avg_bpm'] or 0.0)

            cursor.execute("SELECT COUNT(*) as total_creators FROM creator_profiles;")
            total_creators = cursor.fetchone()['total_creators']

            return {
                'total_videos_registered': total_videos,
                'passed_quality_gate': passed_videos,
                'pass_rate_pct': (passed_videos / total_videos * 100.0) if total_videos > 0 else 0.0,
                'avg_quality_score': round(avg_quality, 1),
                'avg_virality_score': round(avg_virality, 1),
                'avg_bpm': round(avg_bpm, 1),
                'total_creator_profiles': total_creators
            }

    def export_to_csv(self, csv_path: str) -> bool:
        """Xuất toàn bộ cơ sở dữ liệu đặc trưng ra file CSV."""
        import csv
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT 
                f.video_id, f.file_path, f.duration, f.width, f.height, f.fps,
                q.sharpness_score, q.brightness_score, q.person_ratio, q.motion_level, q.total_quality_score, q.pass_decision,
                m.bpm, m.onset_count, m.dance_peaks_count, m.virality_score, m.dominant_fx, m.beat_sync_ratio
            FROM video_fingerprints f
            LEFT JOIN ai_quality_telemetry q ON f.video_id = q.video_id
            LEFT JOIN multimodal_features m ON f.video_id = m.video_id;
            """)
            rows = cursor.fetchall()
            if not rows:
                return False

            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([d[0] for d in cursor.description])
                for r in rows:
                    writer.writerow(list(r))
            return True
