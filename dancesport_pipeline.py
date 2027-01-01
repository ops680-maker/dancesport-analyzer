#!/usr/bin/env python3
"""
Dancesport Automated Analysis Pipeline (6-Stage End-to-End)
-----------------------------------------------------------
Stage 1: YOLOv8-Pose + ByteTrack + Costume Color Re-ID -> 1_raw_keypoints.csv
Stage 2: Bone-Length Constraints + Cubic Spline + 2D Kalman Filter -> 2_restored_keypoints.csv
Stage 3: Biomechanical Metrics Computation -> 3_biomechanics.csv
Stage 4: Skeleton & Real-Time Graph Dashboard Rendering -> 4_dancesport_dashboard_no_audio.mp4
Stage 5: FFmpeg Audio Muxing (Safe Fallback for Silent / Missing FFmpeg) -> 5_dancesport_dashboard_with_audio.mp4
Stage 6: Single-Page A4 Korean Coaching Feedback PDF Report with Mini Graphs -> 6_coaching_report.pdf
"""

from __future__ import annotations

import argparse
import io
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pandas as pd
import yaml
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from wdsf_judging import DANCE_RULES, build_wdsf_judging_sheet

# =============================================================================
# Constants & COCO-17 Skeleton Definitions
# =============================================================================
NUM_KEYPOINTS = 17
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# Drawing edges (COCO-17)
SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

# Hierarchical bone constraints (parent, child, max_scale, min_scale_optional)
# Focus on shoulders, arms, torso, and legs
BONE_CONSTRAINTS = [
    (5, 6, 1.25, 0.30),   # Shoulder width
    (5, 7, 1.22, 0.25),   # Left upper arm
    (7, 9, 1.22, 0.25),   # Left forearm
    (6, 8, 1.22, 0.25),   # Right upper arm
    (8, 10, 1.22, 0.25),  # Right forearm
    (5, 11, 1.20, 0.35),  # Left torso
    (6, 12, 1.20, 0.35),  # Right torso
    (11, 12, 1.25, 0.30), # Hip width
    (11, 13, 1.22, 0.25), # Left thigh
    (13, 15, 1.22, 0.25), # Left shin
    (12, 14, 1.22, 0.25), # Right thigh
    (14, 16, 1.22, 0.25), # Right shin
]

DANCER_COLORS_BGR = {
    1: (245, 195, 55),   # Leader: Bright Cyan/Sky (BGR)
    2: (140, 105, 255),  # Follower: Coral/Rose (BGR)
}
DANCER_ROLES = {
    1: "Leader",
    2: "Follower",
}


# =============================================================================
# Utility Functions: OS Korean Font Detection, Math & Geometry
# =============================================================================
def find_korean_font() -> Tuple[Optional[str], Optional[str]]:
    """
    Auto-detect OS-specific Korean TrueType fonts for ReportLab & Matplotlib.
    Returns (regular_font_path, bold_font_path).
    """
    system = platform.system().lower()
    candidates: List[Tuple[str, Optional[str]]] = []

    if system == "windows":
        win_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        candidates.extend([
            (str(win_dir / "malgun.ttf"), str(win_dir / "malgunbd.ttf")),
            (str(win_dir / "NanumGothic.ttf"), str(win_dir / "NanumGothicBold.ttf")),
            (str(win_dir / "batang.ttc"), None),
        ])
    elif system == "darwin":
        candidates.extend([
            ("/Library/Fonts/NanumGothic.ttf", "/Library/Fonts/NanumGothicBold.ttf"),
            (os.path.expanduser("~/Library/Fonts/NanumGothic.ttf"), os.path.expanduser("~/Library/Fonts/NanumGothicBold.ttf")),
            ("/System/Library/Fonts/Supplemental/AppleGothic.ttf", None),
            ("/System/Library/Fonts/AppleSDGothicNeo.ttc", None),
        ])
    else:
        # Linux
        candidates.extend([
            ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"),
            ("/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf", "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf"),
            ("/usr/share/fonts/truetype/nanum/NanumSquareR.ttf", "/usr/share/fonts/truetype/nanum/NanumSquareB.ttf"),
            ("/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf", "/usr/share/fonts/truetype/unfonts-core/UnDotumBold.ttf"),
            ("/usr/share/fonts/truetype/noto/NotoSansKR-Regular.ttf", "/usr/share/fonts/truetype/noto/NotoSansKR-Bold.ttf"),
        ])

    def _is_reportlab_compatible(font_path: str) -> bool:
        if not os.path.isfile(font_path):
            return False
        try:
            test_name = "_rl_font_probe"
            if font_path.lower().endswith(".ttc"):
                TTFont(test_name, font_path, subfontIndex=0)
            else:
                TTFont(test_name, font_path)
            return True
        except Exception:
            return False

    for reg_path, bold_path in candidates:
        if _is_reportlab_compatible(reg_path):
            valid_bold = bold_path if (bold_path and _is_reportlab_compatible(bold_path)) else None
            return reg_path, valid_bold

    # Fallback recursive search on Linux/macOS font directories
    search_roots = ["/usr/share/fonts", os.path.expanduser("~/.local/share/fonts"), "/Library/Fonts"]
    keywords = ("nanumgothic", "nanumbarun", "malgun", "applegothic", "notosanskr", "undotum", "baekmuk")
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fname in sorted(filenames):
                low = fname.lower()
                if low.endswith(".ttf") and any(k in low for k in keywords) and "bold" not in low:
                    fpath = os.path.join(dirpath, fname)
                    if _is_reportlab_compatible(fpath):
                        return fpath, None

    return None, None


def compute_angle_deg(p1: np.ndarray, vertex: np.ndarray, p2: np.ndarray) -> float:
    """Compute interior angle at vertex (in degrees, 0..180)."""
    if np.any(np.isnan(p1)) or np.any(np.isnan(vertex)) or np.any(np.isnan(p2)):
        return float("nan")
    v1 = p1 - vertex
    v2 = p2 - vertex
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return float("nan")
    cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_val))


def create_bytetrack_config(out_dir: Path) -> Path:
    """Generate a dancesport-tuned ByteTrack YAML configuration file using PyYAML."""
    cfg = {
        "tracker_type": "bytetrack",
        "track_high_thresh": 0.45,
        "track_low_thresh": 0.10,
        "new_track_thresh": 0.50,
        "track_buffer": 60,
        "match_thresh": 0.85,
        "fuse_score": True,
    }
    cfg_path = out_dir / "bytetrack_dancesport.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return cfg_path


# =============================================================================
# Stage 1: YOLOv8-Pose + ByteTrack + Costume Color Re-ID
# =============================================================================
class CostumeColorReID:
    """
    Maintains stable canonical dancer IDs (1=Leader, 2=Follower) across
    ByteTrack ID switches/occlusions using HSV torso costume histograms
    combined with spatial continuity and Hungarian matching.
    """

    def __init__(self, max_dancers: int = 2, ema_alpha: float = 0.08):
        self.max_dancers = max_dancers
        self.ema_alpha = ema_alpha
        self.gallery_hist: Dict[int, np.ndarray] = {}
        self.gallery_pos: Dict[int, np.ndarray] = {}
        self.gallery_v_mean: Dict[int, float] = {}
        self.track_to_dancer: Dict[int, int] = {}

    @staticmethod
    def extract_torso_features(
        frame_bgr: np.ndarray, bbox: np.ndarray, kpts: np.ndarray
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        """Extract normalized HSV histogram + mean brightness of the dancer's torso."""
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox]

        # Prefer torso polygon bounded by shoulders (5,6) and hips (11,12)
        torso_idxs = [5, 6, 11, 12]
        valid_pts = [kpts[i, :2] for i in torso_idxs if kpts[i, 2] > 0.25 and kpts[i, 0] > 0 and kpts[i, 1] > 0]

        if len(valid_pts) >= 3:
            pts_arr = np.array(valid_pts)
            tx1 = int(max(0, np.min(pts_arr[:, 0]) - 6))
            ty1 = int(max(0, np.min(pts_arr[:, 1]) - 6))
            tx2 = int(min(w_img, np.max(pts_arr[:, 0]) + 6))
            ty2 = int(min(h_img, np.max(pts_arr[:, 1]) + 6))
            center = np.mean(pts_arr, axis=0)
        else:
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            tx1 = int(max(0, x1 + 0.22 * bw))
            tx2 = int(min(w_img, x2 - 0.22 * bw))
            ty1 = int(max(0, y1 + 0.20 * bh))
            ty2 = int(min(h_img, y1 + 0.62 * bh))
            center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float64)

        if tx2 <= tx1 + 2 or ty2 <= ty1 + 2:
            tx1, ty1 = int(max(0, x1)), int(max(0, y1))
            tx2, ty2 = int(min(w_img, max(tx1 + 2, x2))), int(min(h_img, max(ty1 + 2, y2)))

        roi = frame_bgr[ty1:ty2, tx1:tx2]
        if roi.size == 0:
            return np.ones(28, dtype=np.float32) / 28.0, 128.0, center

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
        feat = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if norm > 1e-6:
            feat /= norm
        v_mean = float(np.mean(hsv[:, :, 2]))
        return feat, v_mean, center

    def assign_dancer_ids(
        self,
        frame_bgr: np.ndarray,
        detections: List[Dict],
        frame_diag: float,
    ) -> List[Dict]:
        """Assign stable dancer_id (1=Leader, 2=Follower) to up to max_dancers detections."""
        if not detections:
            return []

        # Keep top detections by bounding-box area * confidence (focus on main couple)
        if len(detections) > self.max_dancers:
            detections = sorted(
                detections,
                key=lambda d: (
                    (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]) * max(0.2, d["bbox_conf"])
                ),
                reverse=True,
            )[: self.max_dancers]

        # Extract costume features for each detection
        feats = []
        for det in detections:
            hist, v_mean, center = self.extract_torso_features(frame_bgr, det["bbox"], det["kpts"])
            det["torso_v_mean"] = v_mean
            feats.append((hist, v_mean, center))

        # Cold start: initialize gallery when empty
        if not self.gallery_hist:
            if len(detections) == 2:
                # Convention in ballroom: darker costume (lower V) -> Leader (1), brighter/vivid -> Follower (2)
                order = [0, 1] if feats[0][1] <= feats[1][1] else [1, 0]
                for slot_idx, det_idx in enumerate(order, start=1):
                    det = detections[det_idx]
                    hist, v_mean, center = feats[det_idx]
                    det["dancer_id"] = slot_idx
                    self.gallery_hist[slot_idx] = hist.copy()
                    self.gallery_pos[slot_idx] = center.copy()
                    self.gallery_v_mean[slot_idx] = v_mean
                    if det["raw_track_id"] >= 0:
                        self.track_to_dancer[det["raw_track_id"]] = slot_idx
            else:
                det = detections[0]
                hist, v_mean, center = feats[0]
                det["dancer_id"] = 1
                self.gallery_hist[1] = hist.copy()
                self.gallery_pos[1] = center.copy()
                self.gallery_v_mean[1] = v_mean
                if det["raw_track_id"] >= 0:
                    self.track_to_dancer[det["raw_track_id"]] = 1
            return detections

        # If gallery has only 1 dancer and now 2 appear, seed dancer 2 with the less-matching detection
        if len(self.gallery_hist) == 1 and len(detections) == 2:
            existing_id = next(iter(self.gallery_hist.keys()))
            other_id = 2 if existing_id == 1 else 1
            costs = []
            for idx, (hist, _, center) in enumerate(feats):
                color_dist = 1.0 - float(np.dot(hist, self.gallery_hist[existing_id]))
                pos_dist = float(np.linalg.norm(center - self.gallery_pos[existing_id])) / max(1.0, frame_diag)
                costs.append(0.65 * color_dist + 0.35 * pos_dist)
            best_existing = int(np.argmin(costs))
            new_det_idx = 1 - best_existing
            # Register second dancer
            self.gallery_hist[other_id] = feats[new_det_idx][0].copy()
            self.gallery_pos[other_id] = feats[new_det_idx][2].copy()
            self.gallery_v_mean[other_id] = feats[new_det_idx][1]

        # Build cost matrix between current detections and gallery dancer IDs
        gallery_ids = sorted(self.gallery_hist.keys())
        n_det = len(detections)
        n_gal = len(gallery_ids)
        cost_matrix = np.zeros((n_det, n_gal), dtype=np.float64)

        for i, det in enumerate(detections):
            hist, _, center = feats[i]
            tid = det["raw_track_id"]
            for j, gid in enumerate(gallery_ids):
                color_sim = float(np.clip(np.dot(hist, self.gallery_hist[gid]), 0.0, 1.0))
                color_cost = 1.0 - color_sim
                spatial_cost = float(np.linalg.norm(center - self.gallery_pos[gid])) / max(1.0, frame_diag)
                # Slight bonus if ByteTrack track_id already maps to this canonical dancer
                track_bonus = -0.15 if (tid >= 0 and self.track_to_dancer.get(tid) == gid) else 0.0
                cost_matrix[i, j] = 0.55 * color_cost + 0.45 * spatial_cost + track_bonus

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        assigned_dets = set()
        for r, c in zip(row_ind, col_ind):
            gid = gallery_ids[c]
            det = detections[r]
            hist, v_mean, center = feats[r]
            det["dancer_id"] = gid
            assigned_dets.add(r)

            # EMA update of costume color gallery & last known position
            updated_hist = (1.0 - self.ema_alpha) * self.gallery_hist[gid] + self.ema_alpha * hist
            norm = float(np.linalg.norm(updated_hist))
            if norm > 1e-6:
                updated_hist /= norm
            self.gallery_hist[gid] = updated_hist
            self.gallery_pos[gid] = center.copy()
            self.gallery_v_mean[gid] = (1.0 - self.ema_alpha) * self.gallery_v_mean[gid] + self.ema_alpha * v_mean
            if det["raw_track_id"] >= 0:
                self.track_to_dancer[det["raw_track_id"]] = gid

        # Handle any unassigned detection if gallery had space
        for i in range(n_det):
            if i not in assigned_dets:
                used = {d.get("dancer_id") for d in detections if "dancer_id" in d}
                free_id = next((k for k in range(1, self.max_dancers + 1) if k not in used), None)
                if free_id is not None:
                    hist, v_mean, center = feats[i]
                    detections[i]["dancer_id"] = free_id
                    self.gallery_hist[free_id] = hist.copy()
                    self.gallery_pos[free_id] = center.copy()
                    self.gallery_v_mean[free_id] = v_mean

        return [d for d in detections if "dancer_id" in d]


def run_stage1_tracking(
    video_path: Path,
    model_path: str,
    out_dir: Path,
    conf_thresh: float = 0.25,
) -> Tuple[pd.DataFrame, Dict]:
    """Stage 1: Run YOLOv8-Pose + ByteTrack + Costume Color Re-ID."""
    print(f"\n[Stage 1/6] YOLOv8-Pose + ByteTrack + 의상 색상 Re-ID 추적 시작: {video_path.name}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"영상 파일을 열 수 없습니다: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or math.isnan(fps):
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_diag = math.hypot(width, height)

    tracker_yaml = create_bytetrack_config(out_dir)
    model = YOLO(model_path)
    reid = CostumeColorReID(max_dancers=2, ema_alpha=0.08)

    rows = []
    frame_idx = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            tracker=str(tracker_yaml),
            classes=[0],
            conf=conf_thresh,
            verbose=False,
        )

        detections = []
        if results and len(results) > 0:
            res = results[0]
            if res.boxes is not None and res.keypoints is not None and len(res.boxes) > 0:
                boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                boxes_conf = res.boxes.conf.cpu().numpy()
                track_ids = (
                    res.boxes.id.int().cpu().numpy()
                    if res.boxes.id is not None
                    else np.full(len(boxes_xyxy), -1, dtype=int)
                )
                kpts_data = res.keypoints.data.cpu().numpy()  # (N, 17, 3)

                for i in range(len(boxes_xyxy)):
                    detections.append({
                        "bbox": boxes_xyxy[i],
                        "bbox_conf": float(boxes_conf[i]),
                        "raw_track_id": int(track_ids[i]),
                        "kpts": kpts_data[i],
                    })

        assigned = reid.assign_dancer_ids(frame, detections, frame_diag)
        time_sec = frame_idx / fps

        for det in assigned:
            did = int(det["dancer_id"])
            row = {
                "frame": frame_idx,
                "time_sec": round(time_sec, 4),
                "dancer_id": did,
                "role": DANCER_ROLES.get(did, f"Dancer_{did}"),
                "raw_track_id": det["raw_track_id"],
                "bbox_x1": round(float(det["bbox"][0]), 2),
                "bbox_y1": round(float(det["bbox"][1]), 2),
                "bbox_x2": round(float(det["bbox"][2]), 2),
                "bbox_y2": round(float(det["bbox"][3]), 2),
                "bbox_conf": round(float(det["bbox_conf"]), 4),
                "torso_v_mean": round(float(det["torso_v_mean"]), 2),
            }
            kpts = det["kpts"]
            for k in range(NUM_KEYPOINTS):
                row[f"kp{k}_x"] = round(float(kpts[k, 0]), 2)
                row[f"kp{k}_y"] = round(float(kpts[k, 1]), 2)
                row[f"kp{k}_conf"] = round(float(kpts[k, 2]), 4)
            rows.append(row)

        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"  - 추적 진행: {frame_idx}/{max(frame_idx, total_frames_est)} 프레임 ({time.time() - t0:.1f}s)")

    cap.release()

    columns = [
        "frame", "time_sec", "dancer_id", "role", "raw_track_id",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_conf", "torso_v_mean",
    ]
    for k in range(NUM_KEYPOINTS):
        columns.extend([f"kp{k}_x", f"kp{k}_y", f"kp{k}_conf"])

    df_raw = pd.DataFrame(rows, columns=columns)
    csv_path = out_dir / "1_raw_keypoints.csv"
    df_raw.to_csv(csv_path, index=False)

    meta = {
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": frame_idx,
        "duration_sec": frame_idx / fps,
        "detected_rows": len(df_raw),
        "dancer_ids": sorted(df_raw["dancer_id"].unique().tolist()) if len(df_raw) > 0 else [],
    }
    print(
        f"  [완료] 총 {frame_idx} 프레임 처리, 검출 레코드 {len(df_raw)}건, "
        f"추적 댄서 ID={meta['dancer_ids']} -> {csv_path.name}"
    )
    return df_raw, meta


# =============================================================================
# Stage 2: Bone-Length Constraints + Cubic Spline + 2D Kalman Filter
# =============================================================================
def kalman_smooth_2d(
    xs: np.ndarray,
    ys: np.ndarray,
    confs: np.ndarray,
    dt: float,
    process_noise: float = 25.0,
    meas_noise_base: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    2D Constant-Velocity Kalman Filter + Rauch-Tung-Striebel (RTS) Smoother.
    State vector: [x, y, vx, vy]^T.
    """
    n = len(xs)
    if n < 2:
        return xs.copy(), ys.copy()

    F = np.array([
        [1.0, 0.0, dt, 0.0],
        [0.0, 1.0, 0.0, dt],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)

    H = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ], dtype=np.float64)

    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt3 * dt
    Q = process_noise * np.array([
        [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
        [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
        [0.5 * dt3, 0.0, dt2, 0.0],
        [0.0, 0.5 * dt3, 0.0, dt2],
    ], dtype=np.float64)

    x_filt = np.zeros((n, 4), dtype=np.float64)
    P_filt = np.zeros((n, 4, 4), dtype=np.float64)
    x_pred = np.zeros((n, 4), dtype=np.float64)
    P_pred = np.zeros((n, 4, 4), dtype=np.float64)

    # Initial state
    x_curr = np.array([xs[0], ys[0], 0.0, 0.0], dtype=np.float64)
    P_curr = np.diag([25.0, 25.0, 100.0, 100.0])

    eye4 = np.eye(4, dtype=np.float64)

    for t in range(n):
        if t == 0:
            x_p = x_curr.copy()
            P_p = P_curr.copy()
        else:
            x_p = F @ x_filt[t - 1]
            P_p = F @ P_filt[t - 1] @ F.T + Q

        x_pred[t] = x_p
        P_pred[t] = P_p

        z = np.array([xs[t], ys[t]], dtype=np.float64)
        c = float(np.clip(confs[t], 0.05, 1.0))
        # Interpolated/low-confidence points receive higher measurement noise
        r_scale = meas_noise_base / (c * c)
        R = np.diag([r_scale, r_scale])

        y_innov = z - H @ x_p
        S = H @ P_p @ H.T + R
        K = P_p @ H.T @ np.linalg.inv(S)

        x_filt[t] = x_p + K @ y_innov
        P_filt[t] = (eye4 - K @ H) @ P_p

    # RTS Backward Smoother (zero-phase lag)
    x_smooth = x_filt.copy()
    P_smooth = P_filt.copy()
    for t in range(n - 2, -1, -1):
        P_p_next = P_pred[t + 1]
        G = P_filt[t] @ F.T @ np.linalg.pinv(P_p_next)
        x_smooth[t] = x_filt[t] + G @ (x_smooth[t + 1] - x_pred[t + 1])
        P_smooth[t] = P_filt[t] + G @ (P_smooth[t + 1] - P_p_next) @ G.T

    return x_smooth[:, 0], x_smooth[:, 1]


def interpolate_trajectory_cubic(
    vals: np.ndarray, valid_mask: np.ndarray, min_bound: float, max_bound: float
) -> np.ndarray:
    """
    Interpolate missing values using Cubic Spline (with PCHIP safeguard on large gaps
    and boundary clamping to prevent spline overshoot).
    """
    n = len(vals)
    idx_valid = np.where(valid_mask)[0]
    out = vals.copy()

    if len(idx_valid) == 0:
        return np.full(n, np.nan, dtype=np.float64)
    if len(idx_valid) == 1:
        return np.full(n, float(vals[idx_valid[0]]), dtype=np.float64)

    all_idx = np.arange(n, dtype=np.float64)
    y_valid = vals[idx_valid].astype(np.float64)

    # Start with clamped cubic spline or linear
    if len(idx_valid) >= 4:
        cs = CubicSpline(idx_valid.astype(np.float64), y_valid, bc_type="natural", extrapolate=False)
        pchip = PchipInterpolator(idx_valid.astype(np.float64), y_valid, extrapolate=False)
        interp_cs = cs(all_idx)
        interp_pchip = pchip(all_idx)

        # Blend: use CubicSpline for short gaps (<= 15 frames), PCHIP for wider gaps to prevent ringing
        out = interp_cs.copy()
        for g_idx in range(len(idx_valid) - 1):
            a, b = idx_valid[g_idx], idx_valid[g_idx + 1]
            if (b - a) > 15:
                out[a:b] = interp_pchip[a:b]
    else:
        out = np.interp(all_idx, idx_valid.astype(np.float64), y_valid)

    # Boundary hold (avoid unstable spline extrapolation outside [first_valid, last_valid])
    first_v, last_v = idx_valid[0], idx_valid[-1]
    out[:first_v] = y_valid[0]
    out[last_v + 1 :] = y_valid[-1]
    out = np.clip(out, min_bound, max_bound)
    return out


def apply_bone_length_constraints(
    coords: np.ndarray,
    ref_lengths: Dict[Tuple[int, int], float],
    width: int,
    height: int,
    iterations: int = 2,
) -> np.ndarray:
    """
    Enforce anatomical bone-length upper/lower constraints for arms, legs, torso,
    and shoulders on restored 2D keypoints (T, 17, 2).
    """
    out = coords.copy()
    T = out.shape[0]

    for _ in range(iterations):
        for p_idx, c_idx, max_scale, min_scale in BONE_CONSTRAINTS:
            ref_len = ref_lengths.get((p_idx, c_idx))
            if ref_len is None or ref_len < 4.0:
                continue

            max_len = ref_len * max_scale
            min_len = ref_len * min_scale

            p_pts = out[:, p_idx, :]
            c_pts = out[:, c_idx, :]
            valid = ~np.isnan(p_pts[:, 0]) & ~np.isnan(c_pts[:, 0])
            if not np.any(valid):
                continue

            diff = c_pts[valid] - p_pts[valid]
            dist = np.linalg.norm(diff, axis=1)

            # Symmetric adjustment for shoulder/hip width; child projection for limbs
            is_symmetric = (p_idx, c_idx) in ((5, 6), (11, 12))

            over_mask = dist > max_len
            if np.any(over_mask):
                valid_indices = np.where(valid)[0][over_mask]
                unit = diff[over_mask] / np.maximum(dist[over_mask, None], 1e-6)
                if is_symmetric:
                    mid = 0.5 * (out[valid_indices, p_idx, :] + out[valid_indices, c_idx, :])
                    out[valid_indices, p_idx, :] = mid - 0.5 * max_len * unit
                    out[valid_indices, c_idx, :] = mid + 0.5 * max_len * unit
                else:
                    out[valid_indices, c_idx, :] = out[valid_indices, p_idx, :] + max_len * unit

            # Only enforce soft min_len on shoulders & hips to prevent degenerate collapse
            if is_symmetric:
                under_mask = (dist < min_len) & (dist > 1e-3)
                if np.any(under_mask):
                    valid_indices = np.where(valid)[0][under_mask]
                    unit = diff[under_mask] / np.maximum(dist[under_mask, None], 1e-6)
                    mid = 0.5 * (out[valid_indices, p_idx, :] + out[valid_indices, c_idx, :])
                    out[valid_indices, p_idx, :] = mid - 0.5 * min_len * unit
                    out[valid_indices, c_idx, :] = mid + 0.5 * min_len * unit

    out[:, :, 0] = np.clip(out[:, :, 0], 0.0, float(width - 1))
    out[:, :, 1] = np.clip(out[:, :, 1], 0.0, float(height - 1))
    return out


def run_stage2_restoration(
    df_raw: pd.DataFrame,
    meta: Dict,
    out_dir: Path,
    kpt_conf_thresh: float = 0.30,
) -> pd.DataFrame:
    """Stage 2: Anatomical Bone-Length Constraint + Cubic Spline + 2D Kalman Filter."""
    print("\n[Stage 2/6] 키포인트 복원 (뼈 길이 제약 + 3차 스플라인 + 2D 칼만 필터) 시작")
    total_frames = meta["total_frames"]
    fps = meta["fps"]
    width = meta["width"]
    height = meta["height"]
    dt = 1.0 / fps

    columns = ["frame", "time_sec", "dancer_id", "role", "interpolated_kpts"]
    for k in range(NUM_KEYPOINTS):
        columns.extend([f"kp{k}_x", f"kp{k}_y", f"kp{k}_conf"])

    if df_raw.empty or total_frames == 0:
        df_empty = pd.DataFrame(columns=columns)
        csv_path = out_dir / "2_restored_keypoints.csv"
        df_empty.to_csv(csv_path, index=False)
        print(f"  [경고] 추적된 키포인트가 없어 빈 복원 CSV를 저장했습니다 -> {csv_path.name}")
        return df_empty

    restored_rows = []
    dancer_ids = sorted(df_raw["dancer_id"].unique().tolist())

    for did in dancer_ids:
        sub = df_raw[df_raw["dancer_id"] == did].drop_duplicates(subset=["frame"]).set_index("frame")
        coords = np.full((total_frames, NUM_KEYPOINTS, 2), np.nan, dtype=np.float64)
        confs = np.zeros((total_frames, NUM_KEYPOINTS), dtype=np.float64)

        for f_idx in sub.index:
            if 0 <= f_idx < total_frames:
                row = sub.loc[f_idx]
                for k in range(NUM_KEYPOINTS):
                    x_val = float(row[f"kp{k}_x"])
                    y_val = float(row[f"kp{k}_y"])
                    c_val = float(row[f"kp{k}_conf"])
                    if c_val >= kpt_conf_thresh and (x_val > 1.0 or y_val > 1.0):
                        coords[f_idx, k, 0] = x_val
                        coords[f_idx, k, 1] = y_val
                        confs[f_idx, k] = c_val

        # Estimate reference bone lengths from high-confidence frames
        ref_lengths: Dict[Tuple[int, int], float] = {}
        for p_idx, c_idx, _, _ in BONE_CONSTRAINTS:
            p_ok = confs[:, p_idx] >= max(0.45, kpt_conf_thresh)
            c_ok = confs[:, c_idx] >= max(0.45, kpt_conf_thresh)
            both_ok = p_ok & c_ok & ~np.isnan(coords[:, p_idx, 0]) & ~np.isnan(coords[:, c_idx, 0])
            if np.sum(both_ok) >= 3:
                dists = np.linalg.norm(coords[both_ok, c_idx] - coords[both_ok, p_idx], axis=1)
                ref_lengths[(p_idx, c_idx)] = float(np.median(dists))

        # Pre-interpolation bone-length outlier rejection (remove impossible limb stretches)
        rejected_count = 0
        for p_idx, c_idx, max_scale, _ in BONE_CONSTRAINTS:
            ref_len = ref_lengths.get((p_idx, c_idx))
            if ref_len is None or ref_len < 4.0:
                continue
            valid = ~np.isnan(coords[:, p_idx, 0]) & ~np.isnan(coords[:, c_idx, 0])
            if not np.any(valid):
                continue
            dists = np.linalg.norm(coords[valid, c_idx] - coords[valid, p_idx], axis=1)
            bad = dists > (ref_len * (max_scale + 0.35))
            if np.any(bad):
                bad_frames = np.where(valid)[0][bad]
                for bf in bad_frames:
                    # Drop the lower-confidence endpoint
                    drop_k = c_idx if confs[bf, c_idx] <= confs[bf, p_idx] else p_idx
                    coords[bf, drop_k, :] = np.nan
                    confs[bf, drop_k] = 0.0
                    rejected_count += 1

        # Track how many keypoints were interpolated per frame
        orig_valid_mask = ~np.isnan(coords[:, :, 0])
        interp_counts = NUM_KEYPOINTS - np.sum(orig_valid_mask, axis=1)

        # Cubic Spline Interpolation + 2D Kalman Smoothing per keypoint
        smoothed = np.full_like(coords, np.nan)
        for k in range(NUM_KEYPOINTS):
            valid_k = ~np.isnan(coords[:, k, 0])
            if not np.any(valid_k):
                continue
            xs_interp = interpolate_trajectory_cubic(coords[:, k, 0], valid_k, 0.0, float(width - 1))
            ys_interp = interpolate_trajectory_cubic(coords[:, k, 1], valid_k, 0.0, float(height - 1))

            # Effective confidence for Kalman R scaling (lower weight on interpolated frames)
            eff_conf = np.where(valid_k, np.clip(confs[:, k], 0.3, 1.0), 0.15)
            xs_kf, ys_kf = kalman_smooth_2d(xs_interp, ys_interp, eff_conf, dt=dt)

            smoothed[:, k, 0] = np.clip(xs_kf, 0.0, float(width - 1))
            smoothed[:, k, 1] = np.clip(ys_kf, 0.0, float(height - 1))

        # Post-Kalman anatomical bone-length projection constraint
        smoothed = apply_bone_length_constraints(smoothed, ref_lengths, width, height, iterations=2)

        role = DANCER_ROLES.get(int(did), f"Dancer_{did}")
        for f_idx in range(total_frames):
            row = {
                "frame": f_idx,
                "time_sec": round(f_idx / fps, 4),
                "dancer_id": int(did),
                "role": role,
                "interpolated_kpts": int(interp_counts[f_idx]),
            }
            for k in range(NUM_KEYPOINTS):
                x_v = smoothed[f_idx, k, 0]
                y_v = smoothed[f_idx, k, 1]
                row[f"kp{k}_x"] = round(float(x_v), 2) if not np.isnan(x_v) else np.nan
                row[f"kp{k}_y"] = round(float(y_v), 2) if not np.isnan(y_v) else np.nan
                row[f"kp{k}_conf"] = round(float(confs[f_idx, k]), 4)
            restored_rows.append(row)

        print(
            f"  - Dancer {did} ({role}): 기준 뼈대 {len(ref_lengths)}개 산출, "
            f"이상치 제거 {rejected_count}건, {total_frames}프레임 복원 완료"
        )

    df_restored = pd.DataFrame(restored_rows, columns=columns)
    csv_path = out_dir / "2_restored_keypoints.csv"
    df_restored.to_csv(csv_path, index=False)
    print(f"  [완료] 복원 키포인트 저장 -> {csv_path.name} ({len(df_restored)}행)")
    return df_restored


# =============================================================================
# Stage 3: Biomechanical Metrics Computation
# =============================================================================
def _extract_dancer_biomech(df_d: pd.DataFrame, height: int, fps: float) -> pd.DataFrame:
    """Compute per-frame biomechanics for a single dancer."""
    n = len(df_d)
    arr_x = np.column_stack([df_d[f"kp{k}_x"].to_numpy(dtype=np.float64) for k in range(NUM_KEYPOINTS)])
    arr_y = np.column_stack([df_d[f"kp{k}_y"].to_numpy(dtype=np.float64) for k in range(NUM_KEYPOINTS)])
    pts = np.stack([arr_x, arr_y], axis=2)  # (N, 17, 2)

    sh_mid = 0.5 * (pts[:, 5] + pts[:, 6])
    hip_mid = 0.5 * (pts[:, 11] + pts[:, 12])
    # Weighted Center of Mass (pelvis 60% + upper torso 40%)
    com = 0.6 * hip_mid + 0.4 * sh_mid

    # Normalized height from floor (0=bottom, 1=top)
    com_y_norm = 1.0 - (com[:, 1] / max(1.0, float(height)))
    baseline = np.nanmedian(com_y_norm) if not np.all(np.isnan(com_y_norm)) else 0.5
    rise_fall_pct = (com_y_norm - baseline) * 100.0

    # Shoulder horizontal tilt (degrees; 0 = perfectly level)
    sh_vec = pts[:, 6] - pts[:, 5]  # L_shoulder -> R_shoulder
    sh_tilt = np.degrees(np.arctan2(sh_vec[:, 1], np.where(np.abs(sh_vec[:, 0]) < 1e-6, 1e-6, np.abs(sh_vec[:, 0]))))

    # Spine vertical alignment (degrees from vertical upward vector (0, -1))
    torso_vec = sh_mid - hip_mid
    torso_norm = np.linalg.norm(torso_vec, axis=1)
    spine_lean = np.full(n, np.nan, dtype=np.float64)
    valid_t = ~np.isnan(torso_norm) & (torso_norm > 1e-3)
    # Upward direction in image coordinates is (0, -1)
    spine_lean[valid_t] = np.degrees(
        np.arctan2(np.abs(torso_vec[valid_t, 0]), np.maximum(1e-6, -torso_vec[valid_t, 1]))
    )

    # Knee & Elbow interior angles
    l_knee = np.array([compute_angle_deg(pts[i, 11], pts[i, 13], pts[i, 15]) for i in range(n)])
    r_knee = np.array([compute_angle_deg(pts[i, 12], pts[i, 14], pts[i, 16]) for i in range(n)])
    avg_knee = np.nanmean(np.column_stack([l_knee, r_knee]), axis=1)

    l_elbow = np.array([compute_angle_deg(pts[i, 5], pts[i, 7], pts[i, 9]) for i in range(n)])
    r_elbow = np.array([compute_angle_deg(pts[i, 6], pts[i, 8], pts[i, 10]) for i in range(n)])
    avg_elbow = np.nanmean(np.column_stack([l_elbow, r_elbow]), axis=1)

    # Frame openness ratio: wrist-to-wrist span / shoulder width
    sh_w = np.linalg.norm(pts[:, 6] - pts[:, 5], axis=1)
    wrist_w = np.linalg.norm(pts[:, 10] - pts[:, 9], axis=1)
    frame_open = np.where(sh_w > 5.0, wrist_w / sh_w, np.nan)

    # CoM 2D translational speed (px/s)
    speed = np.zeros(n, dtype=np.float64)
    if n > 1:
        disp = np.linalg.norm(np.diff(com, axis=0), axis=1)
        speed[1:] = disp * fps
        speed[0] = speed[1]

    # Torso height in pixels (scale reference)
    torso_h = np.where(valid_t, torso_norm, np.nan)

    return pd.DataFrame({
        "frame": df_d["frame"].to_numpy(),
        "com_x": np.round(com[:, 0], 2),
        "com_y": np.round(com[:, 1], 2),
        "com_y_norm": np.round(com_y_norm, 4),
        "rise_fall_pct": np.round(rise_fall_pct, 3),
        "shoulder_tilt_deg": np.round(sh_tilt, 2),
        "spine_lean_deg": np.round(spine_lean, 2),
        "left_knee_deg": np.round(l_knee, 2),
        "right_knee_deg": np.round(r_knee, 2),
        "avg_knee_deg": np.round(avg_knee, 2),
        "left_elbow_deg": np.round(l_elbow, 2),
        "right_elbow_deg": np.round(r_elbow, 2),
        "avg_elbow_deg": np.round(avg_elbow, 2),
        "frame_open_ratio": np.round(frame_open, 3),
        "com_speed_px_s": np.round(speed, 2),
        "torso_h_px": np.round(torso_h, 2),
    })


def run_stage3_biomechanics(
    df_restored: pd.DataFrame, meta: Dict, out_dir: Path
) -> pd.DataFrame:
    """Stage 3: Compute biomechanical & couple synchronization metrics."""
    print("\n[Stage 3/6] 생체역학 지표 계산 시작")
    total_frames = meta["total_frames"]
    fps = meta["fps"]
    height = meta["height"]

    frames = np.arange(total_frames, dtype=int)
    df_bio = pd.DataFrame({
        "frame": frames,
        "time_sec": np.round(frames / fps, 4),
    })

    per_dancer: Dict[int, pd.DataFrame] = {}
    if not df_restored.empty:
        for did in sorted(df_restored["dancer_id"].unique().tolist()):
            sub = df_restored[df_restored["dancer_id"] == did].sort_values("frame").reset_index(drop=True)
            if len(sub) == total_frames:
                per_dancer[int(did)] = _extract_dancer_biomech(sub, height, fps)

    for did, prefix in ((1, "leader"), (2, "follower")):
        if did in per_dancer:
            d_df = per_dancer[did]
            for col in [
                "com_x", "com_y", "com_y_norm", "rise_fall_pct",
                "shoulder_tilt_deg", "spine_lean_deg", "avg_knee_deg",
                "left_elbow_deg", "right_elbow_deg", "avg_elbow_deg",
                "frame_open_ratio", "com_speed_px_s",
            ]:
                df_bio[f"{prefix}_{col}"] = d_df[col].to_numpy()
        else:
            for col in [
                "com_x", "com_y", "com_y_norm", "rise_fall_pct",
                "shoulder_tilt_deg", "spine_lean_deg", "avg_knee_deg",
                "left_elbow_deg", "right_elbow_deg", "avg_elbow_deg",
                "frame_open_ratio", "com_speed_px_s",
            ]:
                df_bio[f"{prefix}_{col}"] = np.nan

    # Couple metrics
    if 1 in per_dancer and 2 in per_dancer:
        l_df, f_df = per_dancer[1], per_dancer[2]
        dx = l_df["com_x"].to_numpy() - f_df["com_x"].to_numpy()
        dy = l_df["com_y"].to_numpy() - f_df["com_y"].to_numpy()
        dist_px = np.hypot(dx, dy)
        avg_torso = np.nanmean(np.column_stack([l_df["torso_h_px"].to_numpy(), f_df["torso_h_px"].to_numpy()]), axis=1)
        dist_norm = np.where(avg_torso > 5.0, dist_px / avg_torso, np.nan)
        rise_sync_diff = np.abs(l_df["rise_fall_pct"].to_numpy() - f_df["rise_fall_pct"].to_numpy())
        df_bio["couple_distance_px"] = np.round(dist_px, 2)
        df_bio["couple_distance_norm"] = np.round(dist_norm, 3)
        df_bio["rise_sync_diff_pct"] = np.round(rise_sync_diff, 3)
    else:
        df_bio["couple_distance_px"] = np.nan
        df_bio["couple_distance_norm"] = np.nan
        df_bio["rise_sync_diff_pct"] = np.nan

    # Composite Frame Stability Score (0 - 100)
    tilt_vals = np.nanmean(
        np.column_stack([
            np.abs(df_bio["leader_shoulder_tilt_deg"].to_numpy()),
            np.abs(df_bio["follower_shoulder_tilt_deg"].to_numpy()),
        ]),
        axis=1,
    )
    spine_vals = np.nanmean(
        np.column_stack([
            np.abs(df_bio["leader_spine_lean_deg"].to_numpy()),
            np.abs(df_bio["follower_spine_lean_deg"].to_numpy()),
        ]),
        axis=1,
    )
    sync_vals = df_bio["rise_sync_diff_pct"].to_numpy()

    tilt_pen = np.nan_to_num(np.clip(tilt_vals * 1.8, 0.0, 35.0), nan=10.0)
    spine_pen = np.nan_to_num(np.clip(np.maximum(0.0, spine_vals - 5.0) * 1.5, 0.0, 35.0), nan=10.0)
    sync_pen = np.nan_to_num(np.clip(sync_vals * 2.0, 0.0, 25.0), nan=0.0)

    has_any = ~np.isnan(tilt_vals) | ~np.isnan(spine_vals)
    stability = np.where(has_any, np.clip(100.0 - tilt_pen - spine_pen - sync_pen, 0.0, 100.0), np.nan)
    df_bio["frame_stability_score"] = np.round(stability, 2)

    csv_path = out_dir / "3_biomechanics.csv"
    df_bio.to_csv(csv_path, index=False)

    mean_stab = float(np.nanmean(stability)) if np.any(~np.isnan(stability)) else 0.0
    print(f"  [완료] 생체역학 지표 {len(df_bio)}프레임 계산 완료 (평균 프레임 안정성: {mean_stab:.1f}/100) -> {csv_path.name}")
    return df_bio


# =============================================================================
# Stage 4: Skeleton & Real-Time Graph Dashboard Rendering
# =============================================================================
def _draw_realtime_chart(
    canvas_img: np.ndarray,
    rect: Tuple[int, int, int, int],
    title: str,
    series_list: List[Tuple[str, np.ndarray, Tuple[int, int, int]]],
    current_idx: int,
    y_min: float,
    y_max: float,
    unit: str = "",
) -> None:
    """Render an antialiased real-time scrolling telemetry graph directly on the HUD canvas."""
    x0, y0, w, h = rect
    # Card background & border
    cv2.rectangle(canvas_img, (x0, y0), (x0 + w, y0 + h), (30, 41, 59), -1)
    cv2.rectangle(canvas_img, (x0, y0), (x0 + w, y0 + h), (71, 85, 105), 1)

    # Header bar
    cv2.putText(
        canvas_img, title, (x0 + 12, y0 + 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (226, 232, 240), 1, cv2.LINE_AA
    )

    # Plot area
    px0, py0 = x0 + 48, y0 + 34
    pw, ph = w - 62, h - 48
    cv2.rectangle(canvas_img, (px0, py0), (px0 + pw, py0 + ph), (15, 23, 42), -1)

    # Horizontal gridlines & Y ticks
    for frac in (0.0, 0.5, 1.0):
        gy = int(py0 + ph * (1.0 - frac))
        cv2.line(canvas_img, (px0, gy), (px0 + pw, gy), (45, 58, 78), 1)
        val = y_min + frac * (y_max - y_min)
        cv2.putText(
            canvas_img, f"{val:.0f}", (x0 + 6, gy + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (148, 163, 184), 1, cv2.LINE_AA
        )

    total_n = max(1, len(series_list[0][1]) if series_list else 1)
    y_span = max(1e-6, y_max - y_min)

    # Legend + current readout on top right
    legend_x = x0 + w - 12
    for label, arr, color_bgr in reversed(series_list):
        cur_val = arr[current_idx] if current_idx < len(arr) else np.nan
        val_txt = f"{label}:{cur_val:.1f}{unit}" if not np.isnan(cur_val) else f"{label}:--"
        (tw, _), _ = cv2.getTextSize(val_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        legend_x -= tw + 14
        cv2.putText(
            canvas_img, val_txt, (max(x0 + 170, legend_x), y0 + 21),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, color_bgr, 1, cv2.LINE_AA
        )

    # Draw series curves (faded future, bright past up to current_idx)
    for _, arr, color_bgr in series_list:
        n = len(arr)
        if n < 2:
            continue
        pts_past = []
        pts_future = []
        for i in range(n):
            v = arr[i]
            if np.isnan(v):
                if len(pts_past) >= 2:
                    cv2.polylines(canvas_img, [np.array(pts_past, dtype=np.int32)], False, color_bgr, 2, cv2.LINE_AA)
                pts_past = []
                if len(pts_future) >= 2:
                    faded = tuple(int(c * 0.35) for c in color_bgr)
                    cv2.polylines(canvas_img, [np.array(pts_future, dtype=np.int32)], False, faded, 1, cv2.LINE_AA)
                pts_future = []
                continue
            cx = int(px0 + (i / max(1, total_n - 1)) * pw)
            cy = int(py0 + ph - np.clip((v - y_min) / y_span, 0.0, 1.0) * ph)
            if i <= current_idx:
                pts_past.append((cx, cy))
            else:
                pts_future.append((cx, cy))
        if len(pts_future) >= 2:
            faded = tuple(int(c * 0.35) for c in color_bgr)
            cv2.polylines(canvas_img, [np.array(pts_future, dtype=np.int32)], False, faded, 1, cv2.LINE_AA)
        if len(pts_past) >= 2:
            cv2.polylines(canvas_img, [np.array(pts_past, dtype=np.int32)], False, color_bgr, 2, cv2.LINE_AA)
        if pts_past:
            cv2.circle(canvas_img, pts_past[-1], 4, color_bgr, -1, cv2.LINE_AA)

    # Playhead vertical cursor
    play_x = int(px0 + (current_idx / max(1, total_n - 1)) * pw)
    cv2.line(canvas_img, (play_x, py0), (play_x, py0 + ph), (248, 250, 252), 1, cv2.LINE_AA)


def run_stage4_dashboard(
    video_path: Path,
    df_restored: pd.DataFrame,
    df_bio: pd.DataFrame,
    meta: Dict,
    out_dir: Path,
) -> Tuple[Path, Optional[Path]]:
    """Stage 4: Render skeleton overlay + real-time telemetry dashboard MP4."""
    print("\n[Stage 4/6] 스켈레톤 및 실시간 그래프 대시보드 렌더링 시작")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"대시보드 렌더링을 위해 영상을 열 수 없습니다: {video_path}")

    fps = meta["fps"]
    total_frames = meta["total_frames"]
    src_w, src_h = meta["width"], meta["height"]

    # Output 1280x720 HD dashboard (Left: 760x640 video stage, Right: 500x640 graphs, Top: 56px header)
    out_w, out_h = 1280, 720
    video_panel_w, video_panel_h = 750, 640
    scale = min(video_panel_w / max(1, src_w), video_panel_h / max(1, src_h))
    disp_w, disp_h = int(src_w * scale), int(src_h * scale)
    off_x = 14 + (video_panel_w - disp_w) // 2
    off_y = 66 + (video_panel_h - disp_h) // 2

    out_mp4 = out_dir / "4_dancesport_dashboard_no_audio.mp4"
    writer = None
    for codec in ("mp4v", "avc1", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        cand = cv2.VideoWriter(str(out_mp4), fourcc, fps, (out_w, out_h))
        if cand.isOpened():
            writer = cand
            print(f"  - VideoWriter 코덱 선택: {codec} ({out_w}x{out_h} @ {fps:.2f}fps)")
            break
    if writer is None:
        cap.release()
        raise RuntimeError("사용 가능한 OpenCV VideoWriter 코덱을 찾지 못했습니다.")

    # Index restored keypoints by (frame, dancer_id) for fast lookup
    kpt_lookup: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    if not df_restored.empty:
        for _, row in df_restored.iterrows():
            f_i = int(row["frame"])
            d_i = int(row["dancer_id"])
            pts = np.array([[row[f"kp{k}_x"], row[f"kp{k}_y"]] for k in range(NUM_KEYPOINTS)], dtype=np.float64)
            kpt_lookup.setdefault(f_i, []).append((d_i, pts))

    # Extract biomech series arrays
    l_rise = df_bio["leader_rise_fall_pct"].to_numpy(dtype=np.float64)
    f_rise = df_bio["follower_rise_fall_pct"].to_numpy(dtype=np.float64)
    l_tilt = df_bio["leader_shoulder_tilt_deg"].to_numpy(dtype=np.float64)
    f_tilt = df_bio["follower_shoulder_tilt_deg"].to_numpy(dtype=np.float64)
    l_knee = df_bio["leader_avg_knee_deg"].to_numpy(dtype=np.float64)
    f_knee = df_bio["follower_avg_knee_deg"].to_numpy(dtype=np.float64)
    stab_arr = df_bio["frame_stability_score"].to_numpy(dtype=np.float64)

    # Dynamic safe Y ranges
    rise_all = np.concatenate([l_rise, f_rise])
    rise_max = float(np.nanmax(np.abs(rise_all))) if np.any(~np.isnan(rise_all)) else 10.0
    rise_lim = max(10.0, math.ceil(rise_max / 5.0) * 5.0 + 2.0)

    tilt_all = np.concatenate([l_tilt, f_tilt])
    tilt_max = float(np.nanmax(np.abs(tilt_all))) if np.any(~np.isnan(tilt_all)) else 20.0
    tilt_lim = max(20.0, min(60.0, math.ceil(tilt_max / 5.0) * 5.0 + 5.0))

    com_trails: Dict[int, List[Tuple[int, int]]] = {1: [], 2: []}
    snapshot_path: Optional[Path] = None
    snapshot_frame_target = max(0, total_frames // 2)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Draw restored skeleton onto resized video frame
        resized = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
        frame_dancers = kpt_lookup.get(frame_idx, [])
        frame_coms: Dict[int, Tuple[int, int]] = {}

        for did, pts in frame_dancers:
            color = DANCER_COLORS_BGR.get(did, (0, 255, 255))
            scaled_pts = pts * scale

            # Draw skeleton limbs
            for a, b in SKELETON_EDGES:
                pa, pb = scaled_pts[a], scaled_pts[b]
                if not (np.any(np.isnan(pa)) or np.any(np.isnan(pb))):
                    cv2.line(
                        resized,
                        (int(pa[0]), int(pa[1])),
                        (int(pb[0]), int(pb[1])),
                        color, 2, cv2.LINE_AA,
                    )
            # Draw joints
            for k in range(NUM_KEYPOINTS):
                pk = scaled_pts[k]
                if not np.any(np.isnan(pk)):
                    cv2.circle(resized, (int(pk[0]), int(pk[1])), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(resized, (int(pk[0]), int(pk[1])), 4, color, 1, cv2.LINE_AA)

            # Compute and draw CoM + trail
            if not (
                np.any(np.isnan(scaled_pts[5])) or np.any(np.isnan(scaled_pts[6]))
                or np.any(np.isnan(scaled_pts[11])) or np.any(np.isnan(scaled_pts[12]))
            ):
                sh_m = 0.5 * (scaled_pts[5] + scaled_pts[6])
                hp_m = 0.5 * (scaled_pts[11] + scaled_pts[12])
                com_pt = 0.6 * hp_m + 0.4 * sh_m
                cx, cy = int(com_pt[0]), int(com_pt[1])
                frame_coms[did] = (cx, cy)
                com_trails.setdefault(did, []).append((cx, cy))
                if len(com_trails[did]) > 25:
                    com_trails[did].pop(0)
                if len(com_trails[did]) >= 2:
                    cv2.polylines(
                        resized, [np.array(com_trails[did], dtype=np.int32)],
                        False, color, 2, cv2.LINE_AA
                    )
                cv2.circle(resized, (cx, cy), 6, (0, 255, 255), -1, cv2.LINE_AA)

            # Dancer tag near head/shoulder
            anchor = scaled_pts[0] if not np.any(np.isnan(scaled_pts[0])) else scaled_pts[5]
            if not np.any(np.isnan(anchor)):
                tag = f"ID {did} ({DANCER_ROLES.get(did, 'Dancer')})"
                tx, ty = int(np.clip(anchor[0] - 35, 6, disp_w - 130)), int(np.clip(anchor[1] - 18, 20, disp_h - 8))
                cv2.rectangle(resized, (tx - 4, ty - 14), (tx + 126, ty + 4), (15, 23, 42), -1)
                cv2.putText(resized, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)

        # Draw couple connection line
        if 1 in frame_coms and 2 in frame_coms:
            cv2.line(resized, frame_coms[1], frame_coms[2], (94, 234, 212), 2, cv2.LINE_AA)

        # Compose Dashboard Canvas
        board = np.full((out_h, out_w, 3), (15, 23, 42), dtype=np.uint8)

        # Header Bar
        cv2.rectangle(board, (0, 0), (out_w, 54), (30, 41, 59), -1)
        cv2.line(board, (0, 54), (out_w, 54), (56, 189, 248), 2)
        cv2.putText(
            board, "DANCESPORT BIOMECHANICS DASHBOARD", (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (248, 250, 252), 2, cv2.LINE_AA
        )

        time_s = frame_idx / fps
        stab_cur = stab_arr[frame_idx] if frame_idx < len(stab_arr) else np.nan
        stab_str = f"Stability: {stab_cur:.1f}/100" if not np.isnan(stab_cur) else "Stability: N/A"
        hud_right = f"Frame {frame_idx + 1}/{total_frames}  |  {time_s:05.2f}s  |  {stab_str}"
        cv2.putText(
            board, hud_right, (out_w - 470, 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (186, 230, 253), 1, cv2.LINE_AA
        )

        # Left Video Stage Panel
        cv2.rectangle(board, (12, 64), (12 + video_panel_w + 4, 64 + video_panel_h + 4), (51, 65, 85), 2)
        board[off_y : off_y + disp_h, off_x : off_x + disp_w] = resized

        # Right Telemetry Graphs (3 stacked)
        rx = 778
        rw = out_w - rx - 14
        rh = 204
        gap = 14

        _draw_realtime_chart(
            board, (rx, 66, rw, rh),
            "1. Rise & Fall (CoM %)",
            [("L", l_rise, DANCER_COLORS_BGR[1]), ("F", f_rise, DANCER_COLORS_BGR[2])],
            frame_idx, -rise_lim, rise_lim, unit="%",
        )
        _draw_realtime_chart(
            board, (rx, 66 + rh + gap, rw, rh),
            "2. Shoulder Tilt (deg)",
            [("L", l_tilt, DANCER_COLORS_BGR[1]), ("F", f_tilt, DANCER_COLORS_BGR[2])],
            frame_idx, -tilt_lim, tilt_lim, unit="d",
        )
        _draw_realtime_chart(
            board, (rx, 66 + 2 * (rh + gap), rw, rh),
            "3. Knee Flexion (deg) & Score",
            [
                ("L-Kn", l_knee, DANCER_COLORS_BGR[1]),
                ("F-Kn", f_knee, DANCER_COLORS_BGR[2]),
                ("Score", stab_arr, (74, 222, 128)),
            ],
            frame_idx, 40.0, 185.0, unit="",
        )

        writer.write(board)

        if frame_idx == snapshot_frame_target:
            snapshot_path = out_dir / "_snapshot_frame.png"
            cv2.imwrite(str(snapshot_path), resized)

        frame_idx += 1

    cap.release()
    writer.release()
    print(f"  [완료] 대시보드 영상 렌더링 완료 ({frame_idx} 프레임) -> {out_mp4.name}")
    return out_mp4, snapshot_path


def _letterbox_resize(
    frame: np.ndarray,
    target_w: int,
    target_h: int,
    bg_color: Tuple[int, int, int] = (42, 23, 15),
) -> np.ndarray:
    """원본 비율을 유지하면서 target_w x target_h 캔버스 중앙에 배치 (BGR 다크 네이비 여백 #0F172A)."""
    h, w = frame.shape[:2]
    scale = min(target_w / max(1, w), target_h / max(1, h))
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas_img = np.full((target_h, target_w, 3), bg_color, dtype=np.uint8)
    y_off = (target_h - new_h) // 2
    x_off = (target_w - new_w) // 2
    canvas_img[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas_img


def _pick_bio_series(df_bio: pd.DataFrame, candidates: Tuple[str, ...]) -> np.ndarray:
    """Return the first matching biomechanics column as a float64 array, or NaNs."""
    for col in candidates:
        if col in df_bio.columns:
            return df_bio[col].to_numpy(dtype=np.float64)
    return np.full(len(df_bio), np.nan, dtype=np.float64)


def run_stage4_dashboard_shorts(
    video_path: Path,
    df_restored: pd.DataFrame,
    df_bio: pd.DataFrame,
    meta: Dict,
    out_dir: Path,
) -> Tuple[Path, Optional[Path]]:
    """
    Stage 4 (Shorts): 유튜브 쇼츠/릴스용 9:16 (1080 x 1920) 세로 레이아웃 대시보드 렌더링
    - 상단(1080 x 1060): 스켈레톤 오버레이 영상 (비율 유지 레터박스)
    - 중단(1080 x 100):  타이틀 & 실시간 KPI 수치 배너
    - 하단(1080 x 680):  실시간 2단 그래프 (상체 기울기 / 팔꿈치 각도)
    - 최하단(1080 x 80): RealDance AI 브랜딩 푸터
    """
    print("\n[Stage 4/6] 유튜브 쇼츠용 9:16(1080x1920) 세로 대시보드 영상 렌더링 시작")
    W, H = 1080, 1920
    VIDEO_H = 1060
    KPI_H = 100
    CHART_H = 680
    FOOTER_H = 80

    # Tailwind Slate/Accent palette in OpenCV BGR
    BG_NAVY_BGR = (42, 23, 15)      # #0F172A
    BG_SLATE_BGR = (59, 41, 30)     # #1E293B
    LEADER_BGR = (246, 130, 59)     # #3B82F6
    FOLLOWER_BGR = (68, 68, 239)    # #EF4444
    EMERALD_BGR = (129, 185, 16)    # #10B981
    TEXT_MUTED_BGR = (225, 213, 203)  # #CBD5E1

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"쇼츠 대시보드 렌더링을 위해 영상을 열 수 없습니다: {video_path}")

    fps = float(meta.get("fps") or cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(meta.get("total_frames") or cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    out_mp4 = out_dir / "4_dancesport_dashboard_shorts_no_audio.mp4"
    writer = None
    for codec in ("mp4v", "avc1", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        cand = cv2.VideoWriter(str(out_mp4), fourcc, fps, (W, H))
        if cand.isOpened():
            writer = cand
            print(f"  - VideoWriter 코덱 선택: {codec} ({W}x{H} @ {fps:.2f}fps)")
            break
    if writer is None:
        cap.release()
        raise RuntimeError("사용 가능한 OpenCV VideoWriter 코덱을 찾지 못했습니다.")

    # Index restored keypoints by frame for fast lookup (supports pipeline long format)
    kpt_lookup: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    if not df_restored.empty and {"frame", "dancer_id", "kp0_x"}.issubset(df_restored.columns):
        for _, row in df_restored.iterrows():
            f_i = int(row["frame"])
            d_i = int(row["dancer_id"])
            pts = np.array(
                [[row[f"kp{k}_x"], row[f"kp{k}_y"]] for k in range(NUM_KEYPOINTS)],
                dtype=np.float64,
            )
            kpt_lookup.setdefault(f_i, []).append((d_i, pts))

    t = df_bio["time_sec"].to_numpy(dtype=np.float64) if "time_sec" in df_bio.columns and len(df_bio) > 0 else np.array([0.0])
    l_tilt = _pick_bio_series(df_bio, ("leader_spine_lean_deg", "Leader_torso_tilt_deg", "leader_shoulder_tilt_deg"))
    f_tilt = _pick_bio_series(df_bio, ("follower_spine_lean_deg", "Follower_torso_tilt_deg", "follower_shoulder_tilt_deg"))
    l_elbow = _pick_bio_series(df_bio, ("leader_right_elbow_deg", "Leader_right_elbow_deg", "leader_avg_elbow_deg"))
    f_elbow = _pick_bio_series(df_bio, ("follower_left_elbow_deg", "Follower_left_elbow_deg", "follower_avg_elbow_deg"))
    c_dist = _pick_bio_series(df_bio, ("couple_distance_px", "couple_center_dist_px"))

    # Matplotlib 다크 테마 기본 그래프 객체 1회 생성 (성능 최적화)
    with plt.style.context("dark_background"):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.8, 6.8), dpi=100, sharex=True)
        fig.patch.set_facecolor("#0F172A")
        for ax in (ax1, ax2):
            ax.set_facecolor("#1E293B")
            ax.grid(True, linestyle="--", alpha=0.25, color="#94A3B8")
            ax.tick_params(colors="#CBD5E1", labelsize=10)

        ax1.plot(t, l_tilt, color="#3B82F6", lw=2.2, label="Leader Tilt")
        ax1.plot(t, f_tilt, color="#EF4444", lw=2.2, label="Follower Tilt")
        ax1.set_title("Torso Tilt (deg)", color="#F8FAFC", fontsize=13, fontweight="bold", pad=6)
        ax1.legend(loc="upper right", frameon=False, fontsize=10, ncol=2)

        ax2.plot(t, l_elbow, color="#3B82F6", lw=2.2, label="Leader R-Elbow")
        ax2.plot(t, f_elbow, color="#EF4444", lw=2.2, label="Follower L-Elbow")
        ax2.set_title("Frame Elbow Angle (deg)", color="#F8FAFC", fontsize=13, fontweight="bold", pad=6)
        ax2.set_xlabel("Time (sec)", color="#CBD5E1", fontsize=11)
        ax2.legend(loc="upper right", frameon=False, fontsize=10, ncol=2)

        # 실시간 세로 기준선(Cursor)
        cursor1 = ax1.axvline(x=t[0], color="#10B981", lw=2.5, linestyle="-")
        cursor2 = ax2.axvline(x=t[0], color="#10B981", lw=2.5, linestyle="-")
        fig.tight_layout(pad=1.6)
        canvas_agg = FigureCanvasAgg(fig)

    # 스켈레톤 연결선 (COCO 17 키포인트 기준 주요 뼈대)
    shorts_edges = [
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    ]

    snapshot_frame_target = max(0, total_frames // 2)
    snapshot_path: Optional[Path] = None

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1) 스켈레톤 오버레이
        for d_i, pts_arr in kpt_lookup.get(frame_idx, []):
            color_bgr = LEADER_BGR if d_i == 1 else FOLLOWER_BGR
            pts: Dict[int, Tuple[int, int]] = {}
            for k in range(NUM_KEYPOINTS):
                xk, yk = pts_arr[k, 0], pts_arr[k, 1]
                if not np.isnan(xk) and not np.isnan(yk):
                    pts[k] = (int(round(xk)), int(round(yk)))
            for a, b in shorts_edges:
                if a in pts and b in pts:
                    cv2.line(frame, pts[a], pts[b], color_bgr, 3, cv2.LINE_AA)
            for pt in pts.values():
                cv2.circle(frame, pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 3, color_bgr, -1, cv2.LINE_AA)

        # 2) 상단 영상 영역 (1080 x 1060)
        video_panel = _letterbox_resize(frame, W, VIDEO_H, bg_color=BG_NAVY_BGR)

        # 3) 중단 KPI 배너 (1080 x 100)
        kpi_panel = np.full((KPI_H, W, 3), BG_SLATE_BGR, dtype=np.uint8)
        cv2.line(kpi_panel, (0, 0), (W, 0), EMERALD_BGR, 3)
        if frame_idx < len(t):
            cur_t = float(t[frame_idx])
            lt_val = l_tilt[frame_idx] if frame_idx < len(l_tilt) else np.nan
            ft_val = f_tilt[frame_idx] if frame_idx < len(f_tilt) else np.nan
            dist_val = c_dist[frame_idx] if frame_idx < len(c_dist) else np.nan

            lt_str = f"{lt_val:+.1f} deg" if not np.isnan(lt_val) else "--"
            ft_str = f"{ft_val:+.1f} deg" if not np.isnan(ft_val) else "--"
            dist_str = f"{dist_val:.0f} px" if not np.isnan(dist_val) else "--"

            cv2.putText(kpi_panel, f"L-Tilt: {lt_str}", (45, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.05, LEADER_BGR, 3, cv2.LINE_AA)
            cv2.putText(kpi_panel, f"F-Tilt: {ft_str}", (390, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.05, FOLLOWER_BGR, 3, cv2.LINE_AA)
            cv2.putText(kpi_panel, f"Dist: {dist_str}", (745, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.05, EMERALD_BGR, 3, cv2.LINE_AA)
        else:
            cur_t = float(t[-1])

        # 4) 하단 2단 실시간 그래프 (1080 x 680)
        cursor1.set_xdata([cur_t, cur_t])
        cursor2.set_xdata([cur_t, cur_t])
        canvas_agg.draw()
        buf = np.asarray(canvas_agg.buffer_rgba())
        chart_bgr = cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
        chart_panel = cv2.resize(chart_bgr, (W, CHART_H), interpolation=cv2.INTER_AREA)

        # 5) 최하단 브랜딩 푸터 (1080 x 80)
        footer_panel = np.full((FOOTER_H, W, 3), BG_NAVY_BGR, dtype=np.uint8)
        cv2.putText(footer_panel, "RealDance AI  |  Biomechanics & WDSF Judging", (215, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, TEXT_MUTED_BGR, 2, cv2.LINE_AA)

        # 세로 병합 후 프레임 기록
        full_frame = np.vstack([video_panel, kpi_panel, chart_panel, footer_panel])
        writer.write(full_frame)

        if frame_idx == snapshot_frame_target:
            snapshot_path = out_dir / "_snapshot_frame.png"
            cv2.imwrite(str(snapshot_path), video_panel)

        frame_idx += 1

    cap.release()
    writer.release()
    plt.close(fig)
    print(f"  [완료] 쇼츠용 9:16 대시보드 영상 렌더링 완료 ({frame_idx} 프레임) -> {out_mp4.name}")
    return out_mp4, snapshot_path


# =============================================================================
# Stage 5: FFmpeg Audio Muxing (Graceful Fallback)
# =============================================================================
def _has_audio_stream(video_path: Path) -> bool:
    """Check via ffprobe (or ffmpeg) whether input video has an audio track."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        cmd = [
            ffprobe, "-v", "error", "-select_streams", "a",
            "-show_entries", "stream=index", "-of", "csv=p=0", str(video_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return bool(proc.stdout.strip())
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run([ffmpeg, "-i", str(video_path)], capture_output=True, text=True)
        return "Audio:" in proc.stderr
    return False


def run_stage5_audio_merge(
    original_video: Path,
    dashboard_no_audio: Path,
    out_dir: Path,
    shorts: bool = False,
) -> Tuple[Path, bool, str]:
    """
    Stage 5: Merge audio from original video into the dashboard MP4 using FFmpeg.
    Gracefully preserves the silent dashboard video if FFmpeg is missing or input is silent.
    Returns (final_video_path, merged_audio_bool, status_message).
    """
    print("\n[Stage 5/6] FFmpeg 오디오 병합 시작")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        os_name = platform.system()
        hint = (
            "winget install Gyan.FFmpeg"
            if os_name == "Windows"
            else ("brew install ffmpeg" if os_name == "Darwin" else "sudo apt-get install -y ffmpeg")
        )
        msg = f"FFmpeg 미설치로 무음 대시보드 영상을 유지합니다. (설치 권장: {hint})"
        print(f"  [경고] {msg}")
        return dashboard_no_audio, False, msg

    if not _has_audio_stream(original_video):
        msg = f"원본 영상에 오디오 트랙이 없어 무음 대시보드 영상({dashboard_no_audio.name})을 유지합니다."
        print(f"  [안내] {msg}")
        return dashboard_no_audio, False, msg

    suffix = "_shorts" if shorts else ""
    out_with_audio = out_dir / f"5_dancesport_dashboard{suffix}_with_audio.mp4"
    # Re-encode video to H.264 (yuv420p) for broad player compatibility while copying/encoding AAC audio
    cmd_h264 = [
        ffmpeg_bin, "-y",
        "-i", str(dashboard_no_audio),
        "-i", str(original_video),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", "-movflags", "+faststart",
        str(out_with_audio),
    ]
    proc = subprocess.run(cmd_h264, capture_output=True, text=True)
    if proc.returncode != 0:
        # Fallback: copy video stream directly if libx264 is unavailable
        cmd_copy = [
            ffmpeg_bin, "-y",
            "-i", str(dashboard_no_audio),
            "-i", str(original_video),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-shortest",
            str(out_with_audio),
        ]
        proc = subprocess.run(cmd_copy, capture_output=True, text=True)

    if proc.returncode == 0 and out_with_audio.exists() and out_with_audio.stat().st_size > 0:
        msg = f"오디오 병합 성공 -> {out_with_audio.name}"
        print(f"  [완료] {msg}")
        return out_with_audio, True, msg

    msg = f"FFmpeg 오디오 병합 실패(무음본 유지): {proc.stderr[-200:].strip()}"
    print(f"  [경고] {msg}")
    return dashboard_no_audio, False, msg


# =============================================================================
# Stage 6: Single-Page A4 Korean Coaching Feedback PDF Report
# =============================================================================
def _build_mini_charts_png(
    df_bio: pd.DataFrame, font_path: Optional[str], bold_font_path: Optional[str] = None
) -> bytes:
    """Create a crisp 3-panel horizontal mini-chart figure as PNG bytes."""
    if font_path and os.path.isfile(font_path):
        fm.fontManager.addfont(font_path)
        if bold_font_path and os.path.isfile(bold_font_path):
            fm.fontManager.addfont(bold_font_path)
        prop = fm.FontProperties(fname=font_path)
        plt.rcParams["font.family"] = prop.get_name()
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.55), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    t = df_bio["time_sec"].to_numpy(dtype=np.float64)

    # Panel 1: Rise & Fall
    ax = axes[0]
    ax.set_facecolor("#F8FAFC")
    ax.plot(t, df_bio["leader_rise_fall_pct"], color="#0284C7", lw=1.6, label="Leader")
    ax.plot(t, df_bio["follower_rise_fall_pct"], color="#E11D48", lw=1.6, label="Follower")
    ax.axhline(0, color="#94A3B8", lw=0.7, ls="--")
    ax.set_title("Rise & Fall (무게중심 변동 %)", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("시간 (초)", fontsize=7.5, color="#475569")
    ax.set_ylabel("변동 (%)", fontsize=7.5, color="#475569")
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.35, lw=0.5)
    ax.legend(fontsize=6.8, frameon=False, loc="upper right")

    # Panel 2: Shoulder Tilt & Spine Lean
    ax = axes[1]
    ax.set_facecolor("#F8FAFC")
    ax.plot(t, df_bio["leader_shoulder_tilt_deg"], color="#0284C7", lw=1.5, label="L 어깨기울기")
    ax.plot(t, df_bio["follower_shoulder_tilt_deg"], color="#E11D48", lw=1.5, label="F 어깨기울기")
    ax.axhline(0, color="#94A3B8", lw=0.7, ls="--")
    ax.set_title("프레임 어깨 수평 기울기 (°)", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("시간 (초)", fontsize=7.5, color="#475569")
    ax.set_ylabel("각도 (°)", fontsize=7.5, color="#475569")
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.35, lw=0.5)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")

    # Panel 3: Knee Flexion & Frame Stability
    ax = axes[2]
    ax.set_facecolor("#F8FAFC")
    ax.plot(t, df_bio["leader_avg_knee_deg"], color="#0284C7", lw=1.4, label="L 무릎(°)")
    ax.plot(t, df_bio["follower_avg_knee_deg"], color="#E11D48", lw=1.4, label="F 무릎(°)")
    ax2 = ax.twinx()
    ax2.plot(t, df_bio["frame_stability_score"], color="#16A34A", lw=1.4, ls="--", label="안정성점수")
    ax2.set_ylim(0, 105)
    ax2.tick_params(labelsize=6.5, colors="#16A34A")
    ax.set_title("무릎 굴곡(°) & 안정성 점수", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("시간 (초)", fontsize=7.5, color="#475569")
    ax.set_ylabel("무릎 각도 (°)", fontsize=7.5, color="#475569")
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.35, lw=0.5)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=6.2, frameon=False, loc="lower right")

    fig.tight_layout(pad=1.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def evaluate_torso_tilt(series: pd.Series, role_label: str = "") -> Tuple[Tuple[str, str, str], List[str]]:
    """상체 축 기울기(표준편차·범위·좌우 편향) 심층 진단 및 교정 드릴 생성."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return ("N/A", "N/A", "N/A"), []
    mean_v, std_v = float(clean.mean()), float(clean.std(ddof=0) if len(clean) == 1 else clean.std())
    min_v, max_v = float(clean.min()), float(clean.max())
    abs_max = max(abs(min_v), abs(max_v))
    prefix = f"{role_label} " if role_label else ""

    comments: List[str] = []
    if std_v < 3.5:
        comments.append(
            f"<b>[{prefix}축 안정성 우수]</b> 상체 기울기 변동 폭(표준편차 {std_v:.1f}°, 범위 {min_v:+.1f}°~{max_v:+.1f}°)이 "
            f"매우 안정적입니다. 회전과 이동 중에도 척추 중립(Vertical Alignment)과 코어 중심축이 흔들리지 않고 유지되고 있습니다. "
            f"이 안정감을 기반으로 다음 단계에서는 음악의 강약에 맞춰 상체를 조금 더 입체적으로 여는 표현(Shape)과 "
            f"자연스러운 스웨이(Sway)를 더해 보시면 우아함이 한층 살아납니다."
        )
    elif std_v < 7.0:
        comments.append(
            f"<b>[{prefix}자연스러운 스웨이와 리듬]</b> 적절한 기울기 변화({min_v:+.1f}°~{max_v:+.1f}°, 표준편차 {std_v:.1f}°)가 나타나고 있어 "
            f"동작에 역동성과 흐름이 잘 느껴집니다. 다만 기울기가 최대치({abs_max:.1f}°)에 도달할 때 목과 어깨만 따로 꺾이지 않고, "
            f"골반과 갈비뼈가 하나의 라인으로 길게 늘어나며(Stretch) 이동하는지 대시보드 영상에서 함께 점검해 보세요."
        )
    else:
        comments.append(
            f"<b>[{prefix}상체 흔들림 집중 교정]</b> 기울기 변동 폭(표준편차 {std_v:.1f}°, 최대 {abs_max:.1f}°)이 다소 크게 측정되었습니다. "
            f"일반적으로 회전 시 하체 추진력이 부족하거나 코어(복압)가 풀릴 때 상체를 과하게 젖히며 균형을 잡는 보상 작용이 나타납니다. "
            f"<i>추천 연습:</i> 거울 앞에서 파트너 없이 두 발을 어깨너비로 벌리고, 정수리가 천장으로 당겨지는 느낌(Axial Elongation)을 유지한 채 "
            f"제자리에서 천천히 1/4턴씩 도는 '코어 축 고정 드릴'을 10회 반복해 보세요."
        )

    if abs(mean_v) > 4.0:
        side = "오른쪽" if mean_v > 0 else "왼쪽"
        opp_side = "왼쪽" if mean_v > 0 else "오른쪽"
        comments.append(
            f"<b>[{prefix}좌우 중심 편향 체크]</b> 분석 구간 전체에서 평균적으로 <b>{side}</b>으로 {abs(mean_v):.1f}° 기울어진 경향이 관찰됩니다. "
            f"촬영 각도의 영향일 수도 있으나, 평소 {side} 옆구리가 수축되거나 {side} 발에 체중이 더 오래 머무는 습관이 있을 수 있습니다. "
            f"홀드를 잡기 전 어드레스 단계에서 양발의 볼(Ball)에 체중이 50:50으로 균등하게 실렸는지 확인하고, {opp_side} 옆구리를 길게 세우는 감각을 의식해 보세요."
        )

    return (f"{mean_v:+.1f}°", f"{min_v:+.1f}° ~ {max_v:+.1f}°", f"{std_v:.1f}°"), comments


def evaluate_elbow(series: pd.Series, side_label: str) -> Tuple[Tuple[str, str, str], List[str]]:
    """팔꿈치 프레임 유지 안정성 및 평균 각도(굽힘/펴짐) 심층 진단."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return ("N/A", "N/A", "N/A"), []
    mean_v, std_v = float(clean.mean()), float(clean.std(ddof=0) if len(clean) == 1 else clean.std())
    min_v, max_v = float(clean.min()), float(clean.max())

    comments: List[str] = []
    if std_v < 8.0:
        comments.append(
            f"<b>[{side_label} 프레임 고정 양호]</b> 각도 변동(표준편차 {std_v:.1f}°)이 적어 회전과 전환 과정에서도 팔의 프레임이 매우 탄탄하게 유지됩니다. "
            f"손끝의 힘에 의존하지 않고 등 근육(광배근)과 견갑골을 통해 상체와 팔이 하나로 연결되어 움직이는 좋은 패턴입니다. "
            f"현재의 안정적인 텐션을 유지하면서 호흡이 굳거나 승모근이 올라가지 않도록 이완감을 함께 챙겨 주세요."
        )
    elif std_v < 15.0:
        comments.append(
            f"<b>[{side_label} 프레임 소폭 흔들림]</b> 동작 전환 시 {side_label} 팔꿈치 각도가 {min_v:.1f}°~{max_v:.1f}° 범위(표준편차 {std_v:.1f}°)로 소폭 변합니다. "
            f"회전 초입이나 마무리 구간에서 팔꿈치 높이가 살짝 내려가면서 홀드가 느슨해질 수 있습니다. "
            f"<i>교정 팁:</i> 팔꿈치를 억지로 들어 올리기보다 겨드랑이 아래에 커다란 공을 끼운 듯한 공간을 유지하며 등 뒤로 넓게 펼쳐 주세요."
        )
    else:
        comments.append(
            f"<b>[{side_label} 프레임 풀림 주의]</b> {side_label} 팔꿈치의 각도 변화(표준편차 {std_v:.1f}°, 범위 {min_v:.1f}°~{max_v:.1f}°)가 큰 편입니다. "
            f"리드나 팔로우를 할 때 몸통(센터)보다 팔이 먼저 움직이거나, 손으로 파트너를 당기고 미는 습관이 있을 때 흔히 나타납니다. "
            f"<i>추천 연습:</i> 밴드나 수건을 양손으로 가볍게 잡고 팔꿈치 각도를 고정한 채, 오직 가슴과 골반의 회전으로만 방향을 바꾸는 연습을 해 보시면 개선에 큰 도움이 됩니다."
        )

    if mean_v < 80.0:
        comments.append(
            f"<b>[{side_label} 팔꿈치 과도한 굽힘]</b> 평균 각도({mean_v:.1f}°)가 다소 좁게 형성되어 있어 상체 라인이 답답해 보이거나 파트너와의 호흡 공간이 좁아질 수 있습니다. "
            f"어깨의 긴장을 풀어 아래로 내리고, 팔꿈치를 몸통 바깥쪽 및 앞쪽으로 조금 더 넓게 열어 부드러운 아치형 프레임을 만들어 보세요."
        )
    elif mean_v > 145.0:
        comments.append(
            f"<b>[{side_label} 팔꿈치 과도한 펴짐]</b> 평균 각도({mean_v:.1f}°)가 많이 펴져 있어 팔이 직선으로 잠기거나(Lock), 리드의 미세한 신호를 흡수·전달하기 어려울 수 있습니다. "
            f"팔꿈치에 10~15° 정도의 여유 있는 곡선을 주어 탄력적이고 유연한 연결감을 유지하는 것이 좋습니다."
        )

    return (f"{mean_v:.1f}°", f"{min_v:.1f}° ~ {max_v:.1f}°", f"{std_v:.1f}°"), comments


def evaluate_couple_distance(dist_series: pd.Series) -> Tuple[Tuple[str, str, str], List[str]]:
    """커플 중심 거리 변동률(CV%) 기반 연결감·홀드 간격 심층 진단."""
    clean = pd.to_numeric(dist_series, errors="coerce").dropna()
    if clean.empty:
        return ("N/A", "N/A", "N/A"), []
    mean_d = float(clean.mean())
    std_d = float(clean.std(ddof=0) if len(clean) == 1 else clean.std())
    min_d, max_d = float(clean.min()), float(clean.max())
    cv_pct = (std_d / mean_d * 100.0) if mean_d > 0 else 0.0

    if cv_pct < 12.0:
        comment = (
            f"<b>[커플 연결감 및 간격 유지 우수]</b> 두 사람 골반 중심 거리의 변동률(CV)이 {cv_pct:.1f}%로 매우 낮게 유지됩니다. "
            f"이는 회전 중 원심력이 발생하는 구간에서도 서로의 중심을 놓치지 않고 일정한 클로즈 홀드 간격과 호흡을 안정적으로 공유하고 있다는 의미입니다. "
            f"앞으로도 현재의 연결감(Connection)을 바탕으로 스텝의 보폭(Drive)과 스피드를 점진적으로 키워 나가시면 완성도가 더욱 높아집니다."
        )
    elif cv_pct < 25.0:
        comment = (
            f"<b>[커플 간격 조절 양호]</b> 동작 전환에 따라 두 사람의 중심 거리가 자연스럽게 조절되고 있습니다(변동률 CV {cv_pct:.1f}%, 범위 {min_d:.1f}~{max_d:.1f}px). "
            f"전반적인 리드와 팔로우는 원활하나, 빠른 회전이나 방향 전환(Pivot/Check) 직후 일시적으로 중심이 멀어졌다 다시 붙는 구간이 있는지 대시보드 영상에서 확인해 보세요. "
            f"<i>교정 팁:</i> 회전을 시작하기 전 두 사람의 우측 골반과 갈비뼈 접촉면의 압력을 일정하게 유지하는 데 집중해 보시면 훨씬 매끄러운 연결이 만들어집니다."
        )
    else:
        comment = (
            f"<b>[홀드 벌어짐 및 중심 이탈 주의]</b> 두 사람 중심 거리의 변동률(CV)이 {cv_pct:.1f}%({min_d:.1f}~{max_d:.1f}px)로 크게 측정되었습니다. "
            f"회전 시 발생하는 원심력을 서로의 코어로 버티지 못해 간격이 벌어지거나, 반대로 중심이 쏠려 과하게 밀착되는 구간이 반복될 때 나타납니다. "
            f"<i>추천 연습:</i> <b>'슬로우 템포 홀드 연결 드릴'</b>로, 평소보다 20% 느린 음악에 맞춰 상체 프레임과 접촉 압력이 절대 끊어지지 않도록 의식하며 베이직 스텝을 밟아 보세요."
        )

    return (f"{mean_d:.1f} px", f"{min_d:.1f} ~ {max_d:.1f} px", f"CV {cv_pct:.1f}%"), [comment]


def _generate_coaching_feedback(df_bio: pd.DataFrame, meta: Dict) -> List[str]:
    """Combine evaluate_torso_tilt, evaluate_elbow, evaluate_couple_distance & Rise/Fall into a rich coaching report."""
    if df_bio.empty or df_bio["frame_stability_score"].isna().all():
        return [
            "<b>[영상 촬영·검출 점검]</b> 영상에서 댄서 스켈레톤이 충분히 검출되지 않았습니다. 카메라를 댄서 정면 또는 45° 사선 구도로 배치해 머리부터 발끝까지 전신이 프레임 안에 들어오도록 조정하고, 역광을 피해 균일한 실내 조명을 확보해 주세요.",
            "<b>[추적 정확도 향상 팁]</b> 댄서 의상과 배경 간 명도·색상 대비가 뚜렷하고 해상도 720p 이상·30fps 이상으로 촬영하면 관절 복원 및 생체역학 지표 신뢰도가 크게 높아집니다.",
        ]

    notes: List[str] = []

    # 1. Leader & Follower 상체 기울기 (evaluate_torso_tilt)
    if "leader_spine_lean_deg" in df_bio.columns and not df_bio["leader_spine_lean_deg"].isna().all():
        _, l_torso_notes = evaluate_torso_tilt(df_bio["leader_spine_lean_deg"], role_label="리더")
        notes.extend(l_torso_notes)
    if "follower_spine_lean_deg" in df_bio.columns and not df_bio["follower_spine_lean_deg"].isna().all():
        _, f_torso_notes = evaluate_torso_tilt(df_bio["follower_spine_lean_deg"], role_label="팔로워")
        notes.extend(f_torso_notes)

    # 2. 팔꿈치 프레임 안정성 & 각도 (evaluate_elbow)
    if "leader_avg_elbow_deg" in df_bio.columns and not df_bio["leader_avg_elbow_deg"].isna().all():
        _, l_elbow_notes = evaluate_elbow(df_bio["leader_avg_elbow_deg"], "리더")
        notes.extend(l_elbow_notes)
    if "follower_avg_elbow_deg" in df_bio.columns and not df_bio["follower_avg_elbow_deg"].isna().all():
        _, f_elbow_notes = evaluate_elbow(df_bio["follower_avg_elbow_deg"], "팔로워")
        notes.extend(f_elbow_notes)

    # 3. 커플 연결감 및 중심 거리 CV% (evaluate_couple_distance)
    dist_col = "couple_center_dist_px" if "couple_center_dist_px" in df_bio.columns else "couple_distance_px"
    if dist_col in df_bio.columns and not df_bio[dist_col].isna().all():
        _, dist_notes = evaluate_couple_distance(df_bio[dist_col])
        notes.extend(dist_notes)

    # 4. Rise & Fall 수직 리듬 & 무릎 드라이브 보강
    if "leader_rise_fall_pct" in df_bio.columns and not df_bio["leader_rise_fall_pct"].isna().all():
        l_rise_amp = float(df_bio["leader_rise_fall_pct"].max() - df_bio["leader_rise_fall_pct"].min())
        l_knee = float(df_bio["leader_avg_knee_deg"].mean()) if "leader_avg_knee_deg" in df_bio.columns else float("nan")
        f_knee = float(df_bio["follower_avg_knee_deg"].mean()) if "follower_avg_knee_deg" in df_bio.columns else float("nan")
        sync_diff = float(df_bio["rise_sync_diff_pct"].mean()) if "rise_sync_diff_pct" in df_bio.columns else float("nan")
        notes.append(
            f"<b>[Rise & Fall · 하체 드라이브]</b> 수직 리듬 진폭 {l_rise_amp:.2f}%, 평균 무릎 각도 리더 {l_knee:.1f}°·팔로워 {f_knee:.1f}°, "
            f"커플 Rise 동기화 오차 {sync_diff:.2f}%로 측정되었습니다. 상승 정점(3박)에서 무릎을 잠그지 않고 부드러운 탄성을 유지한 채 "
            f"다음 1박 로어링으로 지연 하강(Delayed Lowering)하면 스윙 추진력과 왈츠 특유의 부유감이 한층 살아납니다."
        )

    return notes


def run_stage6_pdf_report(
    video_path: Path,
    df_bio: pd.DataFrame,
    meta: Dict,
    snapshot_path: Optional[Path],
    audio_status: str,
    out_dir: Path,
) -> Path:
    """Stage 6: Build a strictly 1-page A4 Korean Coaching Feedback PDF report."""
    print("\n[Stage 6/6] A4 1장 한글 코칭 피드백 PDF 리포트 생성 시작")
    reg_font_path, bold_font_path = find_korean_font()

    font_reg = "Helvetica"
    font_bold = "Helvetica-Bold"
    if reg_font_path:
        try:
            if reg_font_path.lower().endswith(".ttc"):
                pdfmetrics.registerFont(TTFont("KRFont", reg_font_path, subfontIndex=0))
            else:
                pdfmetrics.registerFont(TTFont("KRFont", reg_font_path))
            font_reg = "KRFont"
            if bold_font_path:
                if bold_font_path.lower().endswith(".ttc"):
                    pdfmetrics.registerFont(TTFont("KRFontBold", bold_font_path, subfontIndex=0))
                else:
                    pdfmetrics.registerFont(TTFont("KRFontBold", bold_font_path))
                font_bold = "KRFontBold"
            else:
                font_bold = "KRFont"
            pdfmetrics.registerFontFamily(
                "KRFont",
                normal="KRFont",
                bold=font_bold,
                italic="KRFont",
                boldItalic=font_bold,
            )
            print(f"  - 한글 폰트 로드 성공: {reg_font_path}")
        except Exception as exc:
            print(f"  [경고] 폰트 등록 실패({exc}), 기본 폰트로 대체합니다.")
    else:
        print("  [경고] 시스템에서 한글 TTF 폰트를 찾지 못했습니다. 기본 폰트로 출력합니다.")

    pdf_path = out_dir / "6_coaching_report.pdf"
    page_w, page_h = A4  # 595.27 x 841.89 pt
    c = canvas.Canvas(str(pdf_path), pagesize=A4)
    c.setTitle("Dancesport Biomechanics Coaching Report")

    margin = 14 * mm
    usable_w = page_w - 2 * margin

    # --- Top Banner ---
    banner_h = 24 * mm
    c.setFillColor(colors.HexColor("#0F172A"))
    c.rect(0, page_h - banner_h, page_w, banner_h, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#38BDF8"))
    c.rect(0, page_h - banner_h, page_w, 1.5 * mm, fill=1, stroke=0)

    c.setFillColor(colors.white)
    c.setFont(font_bold, 16)
    c.drawString(margin, page_h - 11.5 * mm, "댄스스포츠 AI 생체역학 코칭 리포트")
    c.setFont(font_reg, 8.5)
    c.setFillColor(colors.HexColor("#CBD5E1"))
    sub_line = (
        f"분석 영상: {video_path.name}  |  해상도: {meta['width']}x{meta['height']}  |  "
        f"{meta['total_frames']} 프레임 ({meta['duration_sec']:.1f}초, {meta['fps']:.1f}fps)  |  "
        f"생성일: {time.strftime('%Y-%m-%d %H:%M')}"
    )
    c.drawString(margin, page_h - 18.5 * mm, sub_line)

    # Helper for safe formatting
    def _fmt_mean(col: str, fmt: str = "{:.1f}", abs_val: bool = False, suffix: str = "") -> str:
        if col not in df_bio.columns or df_bio[col].isna().all():
            return "N/A"
        vals = np.abs(df_bio[col].to_numpy(dtype=np.float64)) if abs_val else df_bio[col].to_numpy(dtype=np.float64)
        return fmt.format(float(np.nanmean(vals))) + suffix

    # --- Section 1: 4 KPI Summary Cards ---
    y_cursor = page_h - banner_h - 6 * mm
    card_h = 20 * mm
    card_gap = 3.5 * mm
    card_w = (usable_w - 3 * card_gap) / 4.0

    kpis = [
        ("종합 프레임 안정성", _fmt_mean("frame_stability_score", "{:.1f}", False, " 점"), "100점 만점 기준", "#0284C7"),
        ("평균 어깨 수평 기울기", _fmt_mean("leader_shoulder_tilt_deg", "{:.1f}", True, "°"), "Leader 절대 평균", "#7C3AED"),
        ("평균 무릎 굴곡 각도", _fmt_mean("leader_avg_knee_deg", "{:.1f}", False, "°"), "Leader 하체 드라이브", "#059669"),
        ("커플 Rise 동기화 오차", _fmt_mean("rise_sync_diff_pct", "{:.2f}", False, " %"), "Leader-Follower 차이", "#E11D48"),
    ]
    for idx, (label, val_str, sub_txt, accent) in enumerate(kpis):
        cx = margin + idx * (card_w + card_gap)
        cy = y_cursor - card_h
        c.setFillColor(colors.HexColor("#F8FAFC"))
        c.setStrokeColor(colors.HexColor("#CBD5E1"))
        c.setLineWidth(0.7)
        c.roundRect(cx, cy, card_w, card_h, 2.5 * mm, fill=1, stroke=1)
        c.setFillColor(colors.HexColor(accent))
        c.rect(cx, cy + card_h - 2 * mm, card_w, 2 * mm, fill=1, stroke=0)

        c.setFillColor(colors.HexColor("#475569"))
        c.setFont(font_reg, 7.5)
        c.drawString(cx + 3 * mm, cy + card_h - 6.8 * mm, label)
        c.setFillColor(colors.HexColor("#0F172A"))
        c.setFont(font_bold, 13.5)
        c.drawString(cx + 3 * mm, cy + 6.5 * mm, val_str)
        c.setFillColor(colors.HexColor("#64748B"))
        c.setFont(font_reg, 6.8)
        c.drawString(cx + 3 * mm, cy + 2.2 * mm, sub_txt)

    # --- Section 2: Mini Graphs (3-Panel Figure) ---
    y_cursor = y_cursor - card_h - 5 * mm
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont(font_bold, 10.0)
    c.drawString(margin, y_cursor, "1. 핵심 생체역학 시계열 그래프 (Rise & Fall / 프레임 / 무릎 굴곡)")

    chart_h = 41 * mm
    chart_y = y_cursor - 2.5 * mm - chart_h
    chart_png = _build_mini_charts_png(df_bio, reg_font_path, bold_font_path)
    c.setStrokeColor(colors.HexColor("#E2E8F0"))
    c.rect(margin, chart_y, usable_w, chart_h, fill=0, stroke=1)
    c.drawImage(ImageReader(io.BytesIO(chart_png)), margin + 1 * mm, chart_y + 1 * mm, usable_w - 2 * mm, chart_h - 2 * mm)

    # --- Section 3: Mid-Row (Left: Biomechanics Comparison Table, Right: Pose Snapshot) ---
    y_cursor = chart_y - 5.5 * mm
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont(font_bold, 10.0)
    c.drawString(margin, y_cursor, "2. 댄서별 세부 생체역학 요약 & 대표 포즈 스냅샷")

    mid_h = 47 * mm
    mid_top = y_cursor - 2.5 * mm
    mid_bot = mid_top - mid_h
    table_w = usable_w * 0.57
    snap_w = usable_w * 0.40
    snap_x = margin + usable_w - snap_w

    # Table box
    headers = ["생체역학 항목", "Leader (ID 1)", "Follower (ID 2)"]
    rows_data = [
        ["Rise & Fall 진폭 (%)",
         f"{(df_bio['leader_rise_fall_pct'].max() - df_bio['leader_rise_fall_pct'].min()):.2f}%" if not df_bio["leader_rise_fall_pct"].isna().all() else "N/A",
         f"{(df_bio['follower_rise_fall_pct'].max() - df_bio['follower_rise_fall_pct'].min()):.2f}%" if not df_bio["follower_rise_fall_pct"].isna().all() else "N/A"],
        ["어깨 기울기 평균 (|°|)", _fmt_mean("leader_shoulder_tilt_deg", "{:.2f}", True, "°"), _fmt_mean("follower_shoulder_tilt_deg", "{:.2f}", True, "°")],
        ["상체 축 기울기 평균 (°)", _fmt_mean("leader_spine_lean_deg", "{:.2f}", False, "°"), _fmt_mean("follower_spine_lean_deg", "{:.2f}", False, "°")],
        ["무릎 굴곡 평균 (°)", _fmt_mean("leader_avg_knee_deg", "{:.1f}", False, "°"), _fmt_mean("follower_avg_knee_deg", "{:.1f}", False, "°")],
        ["팔꿈치 홀드 각도 (°)", _fmt_mean("leader_avg_elbow_deg", "{:.1f}", False, "°"), _fmt_mean("follower_avg_elbow_deg", "{:.1f}", False, "°")],
        ["프레임 확장 비율", _fmt_mean("leader_frame_open_ratio", "{:.2f}", False, "x"), _fmt_mean("follower_frame_open_ratio", "{:.2f}", False, "x")],
        ["평균 이동 속도 (px/s)", _fmt_mean("leader_com_speed_px_s", "{:.1f}", False, ""), _fmt_mean("follower_com_speed_px_s", "{:.1f}", False, "")],
    ]

    row_h = mid_h / (len(rows_data) + 1)
    col_ws = [table_w * 0.46, table_w * 0.27, table_w * 0.27]

    # Table Header
    c.setFillColor(colors.HexColor("#1E293B"))
    c.rect(margin, mid_top - row_h, table_w, row_h, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont(font_bold, 7.8)
    cur_x = margin
    for h_txt, cw in zip(headers, col_ws):
        c.drawString(cur_x + 2.5 * mm, mid_top - row_h + 1.8 * mm, h_txt)
        cur_x += cw

    # Table Rows
    for r_i, r_vals in enumerate(rows_data):
        ry = mid_top - (r_i + 2) * row_h
        bg = colors.HexColor("#F8FAFC") if r_i % 2 == 0 else colors.white
        c.setFillColor(bg)
        c.setStrokeColor(colors.HexColor("#E2E8F0"))
        c.setLineWidth(0.5)
        c.rect(margin, ry, table_w, row_h, fill=1, stroke=1)
        c.setFillColor(colors.HexColor("#0F172A"))
        cur_x = margin
        for c_i, (cell_txt, cw) in enumerate(zip(r_vals, col_ws)):
            c.setFont(font_bold if c_i == 0 else font_reg, 7.5)
            c.drawString(cur_x + 2.5 * mm, ry + 1.7 * mm, cell_txt)
            cur_x += cw

    # Snapshot Frame Panel
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.rect(snap_x, mid_bot, snap_w, mid_h, fill=1, stroke=1)
    if snapshot_path and snapshot_path.exists():
        c.drawImage(
            str(snapshot_path), snap_x + 1.5 * mm, mid_bot + 5.0 * mm,
            snap_w - 3 * mm, mid_h - 6.5 * mm, preserveAspectRatio=True, anchor="c"
        )
    c.setFillColor(colors.HexColor("#CBD5E1"))
    c.setFont(font_reg, 6.8)
    c.drawCentredString(snap_x + snap_w / 2.0, mid_bot + 1.3 * mm, "대표 스켈레톤 복원 프레임 (중간 시점)")

    # --- Section 4: AI Coaching Feedback Box ---
    y_cursor = mid_bot - 5.5 * mm
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont(font_bold, 10.0)
    c.drawString(margin, y_cursor, "3. 맞춤형 AI 코칭 피드백 및 개선 포인트 (진단 · 원인 · 교정 큐잉 · 추천 드릴)")

    fb_top = y_cursor - 2.2 * mm
    fb_bot = 18.5 * mm
    fb_h = fb_top - fb_bot
    c.setFillColor(colors.HexColor("#F0F9FF"))
    c.setStrokeColor(colors.HexColor("#BAE6FD"))
    c.setLineWidth(0.8)
    c.roundRect(margin, fb_bot, usable_w, fb_h, 2.5 * mm, fill=1, stroke=1)

    feedback_items = _generate_coaching_feedback(df_bio, meta)
    avail_h = fb_h - 5.0 * mm
    chosen_style = None
    chosen_gap = 1.6 * mm
    for fsize, lead, gap_mm in ((7.6, 10.6, 1.8), (7.2, 9.9, 1.5), (6.8, 9.3, 1.3), (6.4, 8.8, 1.1)):
        cand_style = ParagraphStyle(
            name=f"FeedbackBody_{fsize}",
            fontName=font_reg,
            fontSize=fsize,
            leading=lead,
            textColor=colors.HexColor("#0F172A"),
        )
        total_h = 0.0
        for idx, note in enumerate(feedback_items, start=1):
            p = Paragraph(f"<b>{idx}.</b> {note}", cand_style)
            _, ph = p.wrapOn(c, usable_w - 7 * mm, fb_h)
            total_h += ph + gap_mm * mm
        chosen_style = cand_style
        chosen_gap = gap_mm * mm
        if total_h <= avail_h:
            break

    cur_fb_y = fb_top - 2.8 * mm
    for idx, note in enumerate(feedback_items, start=1):
        p = Paragraph(f"<b>{idx}.</b> {note}", chosen_style)
        _, ph = p.wrapOn(c, usable_w - 7 * mm, fb_h)
        if cur_fb_y - ph < fb_bot + 1.2 * mm:
            break
        p.drawOn(c, margin + 3.5 * mm, cur_fb_y - ph)
        cur_fb_y -= ph + chosen_gap

    # --- Footer ---
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.setLineWidth(0.5)
    c.line(margin, 15.5 * mm, page_w - margin, 15.5 * mm)
    c.setFillColor(colors.HexColor("#64748B"))
    c.setFont(font_reg, 6.8)
    audio_short = "오디오 병합 완료" if "성공" in audio_status else "무음 대시보드 유지"
    c.drawString(margin, 10.5 * mm, f"파이프라인: YOLOv8-Pose · ByteTrack · Re-ID · Spline/Kalman 복원 · 생체역학 분석  |  {audio_short}")
    c.drawRightString(page_w - margin, 10.5 * mm, "Page 1 / 1  |  Dancesport Analyzer")

    c.showPage()
    c.save()

    # Cleanup temp snapshot file
    if snapshot_path and snapshot_path.exists():
        try:
            snapshot_path.unlink()
        except OSError:
            pass

    print(f"  [완료] A4 1장 PDF 리포트 생성 완료 -> {pdf_path.name}")
    return pdf_path


# =============================================================================
# Main Orchestrator
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dancesport 6-Stage Automated Biomechanics & Coaching Pipeline"
    )
    parser.add_argument("--video", type=str, required=True, help="분석할 댄스스포츠 영상 경로 (예: waltz_sample.mp4)")
    parser.add_argument("--out", type=str, default="analysis_output", help="산출물 저장 디렉토리 (기본값: analysis_output)")
    parser.add_argument("--model", type=str, default="yolov8m-pose.pt", help="YOLOv8-Pose 모델 경로/이름 (기본값: yolov8m-pose.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="객체 검출 신뢰도 임계값 (기본값: 0.25)")
    parser.add_argument("--kpt-conf", type=float, default=0.30, help="키포인트 유효성 임계값 (기본값: 0.30)")
    parser.add_argument("--couple", type=str, default="C-001", help="WDSF 심사 채점표 커플 ID (기본값: C-001)")
    parser.add_argument(
        "--dance",
        type=str,
        default="Waltz",
        choices=list(DANCE_RULES.keys()),
        help="WDSF 심사 채점표 종목 (기본값: Waltz)",
    )
    parser.add_argument(
        "--shorts",
        action="store_true",
        help="유튜브 쇼츠용 9:16(1080x1920) 세로 레이아웃으로 출력",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path = Path(args.video).resolve()
    out_dir = Path(args.out).resolve()

    if not video_path.exists():
        print(f"[에러] 입력 영상 파일이 존재하지 않습니다: {video_path}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    layout_label = "9:16 Shorts (1080x1920)" if args.shorts else "16:9 HD (1280x720)"
    print("=" * 72)
    print("  DANCESPORT ANALYZER - 7-STAGE AUTOMATED PIPELINE (+ WDSF AJS)")
    print("=" * 72)
    print(f"  - 입력 영상 : {video_path}")
    print(f"  - 출력 폴더 : {out_dir}")
    print(f"  - 포즈 모델 : {args.model}")
    print(f"  - 출력 규격 : {layout_label}")
    print(f"  - 심사 기준 : {args.dance} (Couple ID: {args.couple})")

    # Stage 1
    df_raw, meta = run_stage1_tracking(video_path, args.model, out_dir, conf_thresh=args.conf)

    # Stage 2
    df_restored = run_stage2_restoration(df_raw, meta, out_dir, kpt_conf_thresh=args.kpt_conf)

    # Stage 3
    df_bio = run_stage3_biomechanics(df_restored, meta, out_dir)

    # Stage 4 (--shorts 옵션 분기)
    if args.shorts:
        no_audio_mp4, snapshot_path = run_stage4_dashboard_shorts(video_path, df_restored, df_bio, meta, out_dir)
    else:
        no_audio_mp4, snapshot_path = run_stage4_dashboard(video_path, df_restored, df_bio, meta, out_dir)

    # Stage 5
    final_mp4, has_audio, audio_msg = run_stage5_audio_merge(
        video_path, no_audio_mp4, out_dir, shorts=args.shorts
    )

    # Stage 6
    pdf_path = run_stage6_pdf_report(video_path, df_bio, meta, snapshot_path, audio_msg, out_dir)

    # Stage 7: WDSF AJS Judging Sheet
    bio_csv = os.path.join(str(out_dir), "3_biomechanics.csv")
    judging_csv = os.path.join(str(out_dir), "7_wdsf_judging_sheet.csv")
    build_wdsf_judging_sheet(
        bio_csv=bio_csv,
        output_csv=judging_csv,
        couple_id=args.couple,
        dance_style=args.dance,
    )

    elapsed = time.time() - t_start
    print("\n" + "=" * 72)
    print(f"  전체 파이프라인 완료! (총 소요 시간: {elapsed:.2f}초)")
    print(f"  - 최종 대시보드 영상 : {final_mp4.name} (오디오 병합: {'예' if has_audio else '아니오'})")
    print(f"  - 최종 PDF 리포트    : {pdf_path.name}")
    print(f"  - WDSF 심사 채점표   : {Path(judging_csv).name}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
