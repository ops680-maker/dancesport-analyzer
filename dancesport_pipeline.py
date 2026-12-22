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
        msg = "원본 영상에 오디오 트랙이 없어 무음 대시보드 영상(4_dancesport_dashboard_no_audio.mp4)을 유지합니다."
        print(f"  [안내] {msg}")
        return dashboard_no_audio, False, msg

    out_with_audio = out_dir / "5_dancesport_dashboard_with_audio.mp4"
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


def _generate_coaching_feedback(df_bio: pd.DataFrame, meta: Dict) -> List[str]:
    """Generate rich, data-driven Korean dancesport coaching feedback & drills."""
    if df_bio.empty or df_bio["frame_stability_score"].isna().all():
        return [
            "<b>[영상 촬영·검출 점검]</b> 영상에서 댄서 스켈레톤이 충분히 검출되지 않았습니다. 카메라를 댄서 정면 또는 45° 사선 구도로 배치해 머리부터 발끝까지 전신이 프레임 안에 들어오도록 조정하고, 역광을 피해 균일한 실내 조명을 확보해 주세요.",
            "<b>[추적 정확도 향상 팁]</b> 댄서 의상과 배경 간 명도·색상 대비가 뚜렷하고 해상도 720p 이상·30fps 이상으로 촬영하면 YOLOv8-Pose + ByteTrack + 의상 색상 Re-ID의 관절 복원 및 생체역학 지표 신뢰도가 크게 높아집니다.",
        ]

    def _stat_mean(col: str, abs_val: bool = False) -> float:
        if col not in df_bio.columns or df_bio[col].isna().all():
            return float("nan")
        arr = df_bio[col].to_numpy(dtype=np.float64)
        return float(np.nanmean(np.abs(arr) if abs_val else arr))

    def _stat_std(col: str) -> float:
        if col not in df_bio.columns or df_bio[col].isna().all():
            return float("nan")
        return float(np.nanstd(df_bio[col].to_numpy(dtype=np.float64)))

    def _stat_range(col: str) -> float:
        if col not in df_bio.columns or df_bio[col].isna().all():
            return float("nan")
        arr = df_bio[col].to_numpy(dtype=np.float64)
        return float(np.nanmax(arr) - np.nanmin(arr))

    mean_stab = _stat_mean("frame_stability_score")
    min_stab = float(np.nanmin(df_bio["frame_stability_score"]))
    std_stab = _stat_std("frame_stability_score")

    l_tilt = _stat_mean("leader_shoulder_tilt_deg", abs_val=True)
    f_tilt = _stat_mean("follower_shoulder_tilt_deg", abs_val=True)
    l_spine = _stat_mean("leader_spine_lean_deg")
    f_spine = _stat_mean("follower_spine_lean_deg")
    l_spine_std = _stat_std("leader_spine_lean_deg")
    f_spine_std = _stat_std("follower_spine_lean_deg")

    l_knee = _stat_mean("leader_avg_knee_deg")
    f_knee = _stat_mean("follower_avg_knee_deg")
    l_elbow = _stat_mean("leader_avg_elbow_deg")
    f_elbow = _stat_mean("follower_avg_elbow_deg")
    l_open = _stat_mean("leader_frame_open_ratio")
    f_open = _stat_mean("follower_frame_open_ratio")

    l_rise_amp = _stat_range("leader_rise_fall_pct")
    f_rise_amp = _stat_range("follower_rise_fall_pct")
    sync_diff = _stat_mean("rise_sync_diff_pct")
    dist_mean = _stat_mean("couple_distance_px")
    dist_std = _stat_std("couple_distance_px")
    dist_cv = (dist_std / dist_mean * 100.0) if (not np.isnan(dist_mean) and dist_mean > 0) else float("nan")
    l_speed = _stat_mean("leader_com_speed_px_s")
    f_speed = _stat_mean("follower_com_speed_px_s")

    notes: List[str] = []

    # 1. 종합 프레임 안정성 & 밸런스
    if mean_stab >= 80.0:
        notes.append(
            f"<b>[종합 프레임 안정성]</b> 평균 {mean_stab:.1f}점(최저 {min_stab:.1f}점, 편차 ±{std_stab:.1f})으로 매우 탄탄한 밸런스를 유지했습니다. "
            f"이동·회전 구간에서도 상체 중심축이 흐트러지지 않으므로, 현재 코어 지지력을 바탕으로 스윙 진폭과 회전 스피드를 점진적으로 확장하는 단계적 훈련이 적합합니다."
        )
    elif mean_stab >= 60.0:
        notes.append(
            f"<b>[종합 프레임 안정성]</b> 평균 {mean_stab:.1f}점(최저 {min_stab:.1f}점, 편차 ±{std_stab:.1f})으로 기본 프레임은 양호하나, 체중 이동 전환점에서 상체 흔들림이 일부 감지됩니다. "
            f"복부 심부 코어(복횡근)를 가볍게 조인 상태에서 발바닥 전체로 바닥을 누르며 이동하는 슬로우 워크 드릴(분당 28마디 기준 4박 정지 체크)을 권장합니다."
        )
    else:
        notes.append(
            f"<b>[종합 프레임 안정성]</b> 평균 {mean_stab:.1f}점(최저 {min_stab:.1f}점)으로 프레임 흔들림 개선이 최우선 과제입니다. "
            f"회전 중 어깨 들림과 상체 쏠림이 동시 발생하기 쉬우므로, 솔로 밸런스(단독 스탠딩 포이즈)에서 골반-흉곽 정렬을 10초씩 고정한 뒤 클로즈 홀드로 연결하세요."
        )

    # 2. 어깨 수평 및 상체 홀드 (Leader & Follower 개별)
    if not np.isnan(l_tilt) or not np.isnan(f_tilt):
        l_str = f"{l_tilt:.1f}°" if not np.isnan(l_tilt) else "N/A"
        f_str = f"{f_tilt:.1f}°" if not np.isnan(f_tilt) else "N/A"
        if (not np.isnan(l_tilt) and l_tilt <= 6.0) and (np.isnan(f_tilt) or f_tilt <= 8.0):
            notes.append(
                f"<b>[어깨 라인·홀드 균형]</b> 리더 {l_str}·팔로워 {f_str}로 양측 모두 수평 탑라인이 안정적입니다. "
                f"스웨이(Sway) 표현 시에도 어깨 관절을 직접 꺾지 않고 발목-골반-갈비뼈의 일체형 기울기로 라인을 유지해 주세요."
            )
        else:
            notes.append(
                f"<b>[어깨 라인·홀드 교정]</b> 평균 어깨 기울기가 리더 {l_str}, 팔로워 {f_str}로 측정되었습니다. "
                f"리더는 승모근 긴장을 풀고 견갑골을 하강·안정시킨 상태에서 양 팔꿈치를 수평선상에 고정하며, 팔로워는 어깨를 기울이는 대신 흉추 신전(Upper Back Extension)과 목선 연장으로 쉐이프를 확장하세요."
            )

    # 3. 상체 축 정렬 (Poise / Spine Alignment)
    if not np.isnan(l_spine) or not np.isnan(f_spine):
        ls_str = f"{l_spine:.1f}°(±{l_spine_std:.1f}°)" if not np.isnan(l_spine) else "N/A"
        fs_str = f"{f_spine:.1f}°(±{f_spine_std:.1f}°)" if not np.isnan(f_spine) else "N/A"
        if (np.isnan(l_spine) or l_spine <= 8.0) and (np.isnan(f_spine) or f_spine <= 10.0):
            notes.append(
                f"<b>[척추 수직 정렬(Poise)]</b> 리더 {ls_str}, 팔로워 {fs_str}로 골반 위 흉곽과 머리 정렬이 매우 안정적입니다. "
                f"특히 변동폭이 작아 회전 축(Axis)이 잘 고정되어 있으며, 앞으로 전진 스텝 시 상체가 발보다 먼저 무너지지 않도록 힙 리드(Hip Lead) 감각을 유지하세요."
            )
        else:
            notes.append(
                f"<b>[척추 수직 정렬(Poise)]</b> 상체 축 기울기가 리더 {ls_str}, 팔로워 {fs_str}로 전후·좌우 쏠림이 관찰됩니다. "
                f"벽에 뒤통수·견갑골·천골을 가볍게 대고 서는 포이즈 체크 후, 스텝 착지 순간에도 흉골(가슴 중앙)이 골반 바로 위 수직선상에 머물도록 거울 교정 훈련을 병행하세요."
            )

    # 4. Rise & Fall 리듬 및 무릎 드라이브
    if not np.isnan(l_rise_amp) and not np.isnan(l_knee):
        fk_str = f"{f_knee:.1f}°" if not np.isnan(f_knee) else "N/A"
        if l_rise_amp < 2.0:
            notes.append(
                f"<b>[Rise & Fall·하체 드라이브]</b> 수직 진폭이 {l_rise_amp:.2f}%로 다소 얕으며 평균 무릎 각도는 리더 {l_knee:.1f}°·팔로워 {fk_str}입니다. "
                f"1박 준비 구간에서 무릎·발목 굴곡(Lowering)을 10~15° 더 깊게 압축한 뒤 바닥을 밀어내는 발목 신전(Foot Rise)으로 연결하면 스윙 추진력과 왈츠 특유의 부유감이 살아납니다."
            )
        else:
            notes.append(
                f"<b>[Rise & Fall·하체 드라이브]</b> 수직 진폭 {l_rise_amp:.2f}%(팔로워 {f_rise_amp:.2f}%), 평균 무릎 각도 리더 {l_knee:.1f}°·팔로워 {fk_str}로 부드러운 상승·하강 곡선이 형성되었습니다. "
                f"최고점(3박)에서 무릎을 과도하게 잠그지 말고 부드러운 탄성을 유지한 채 다음 1박 로어링으로 지연 하강(Delayed Lowering)하면 움직임이 한층 유연해집니다."
            )

    # 5. 팔꿈치 홀드 및 프레임 확장 비율
    if not np.isnan(l_elbow) and not np.isnan(l_open):
        fe_str = f"{f_elbow:.1f}°" if not np.isnan(f_elbow) else "N/A"
        fo_str = f"{f_open:.2f}x" if not np.isnan(f_open) else "N/A"
        notes.append(
            f"<b>[팔꿈치 탄성·프레임 확장]</b> 평균 팔꿈치 각도 리더 {l_elbow:.1f}°·팔로워 {fe_str}, 프레임 확장 비율 리더 {l_open:.2f}x·팔로워 {fo_str}입니다. "
            f"팔이 몸통 뒤로 밀리거나 팔꿈치가 떨어지지 않도록 광배근과 전거근으로 팔의 무게를 지지하고, 양 손목에서 팔꿈치까지 일정한 아치형 텐션을 유지하세요."
        )

    # 6. 커플 커넥션, 호흡 동기화 & 실전 훈련 처방
    if not np.isnan(sync_diff):
        cv_str = f"{dist_cv:.1f}%" if not np.isnan(dist_cv) else "N/A"
        spd_str = f"리더 {l_speed:.1f} / 팔로워 {f_speed:.1f} px/s" if not np.isnan(l_speed) else "측정 중"
        if sync_diff <= 2.5 and (np.isnan(dist_cv) or dist_cv <= 12.0):
            notes.append(
                f"<b>[커플 동기화·실전 처방]</b> Rise 동기화 오차 {sync_diff:.2f}%, 커플 중심 거리 변동률(CV) {cv_str}, 이동 속도({spd_str})로 두 선수의 호흡과 콘택트 밀착도가 매우 뛰어납니다. "
                f"실전 라운드 대비로 1분 30초 연속 루틴 중 후반부 피로 구간에서도 동일한 커넥션과 탑라인이 유지되는지 구간별 재촬영 비교를 추천합니다."
            )
        else:
            notes.append(
                f"<b>[커플 동기화·실전 처방]</b> Rise 동기화 오차 {sync_diff:.2f}%, 중심 거리 변동률(CV) {cv_str}({spd_str})로 전환 구간에서 간격 변화가 발생합니다. "
                f"음악 없이 메트로놈 카운트('1-2-3-and')에 맞춰 로어링 시작 타이밍과 우측 바디 콘택트 압력을 일정하게 유지하는 8마디 반복 드릴로 동기화 정밀도를 높이세요."
            )

    return notes[:6]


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
    y_cursor = y_cursor - card_h - 6 * mm
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont(font_bold, 10.5)
    c.drawString(margin, y_cursor, "1. 핵심 생체역학 시계열 그래프 (Rise & Fall / 프레임 / 무릎 굴곡)")

    chart_h = 49 * mm
    chart_y = y_cursor - 3 * mm - chart_h
    chart_png = _build_mini_charts_png(df_bio, reg_font_path, bold_font_path)
    c.setStrokeColor(colors.HexColor("#E2E8F0"))
    c.rect(margin, chart_y, usable_w, chart_h, fill=0, stroke=1)
    c.drawImage(ImageReader(io.BytesIO(chart_png)), margin + 1 * mm, chart_y + 1 * mm, usable_w - 2 * mm, chart_h - 2 * mm)

    # --- Section 3: Mid-Row (Left: Biomechanics Comparison Table, Right: Pose Snapshot) ---
    y_cursor = chart_y - 7 * mm
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont(font_bold, 10.5)
    c.drawString(margin, y_cursor, "2. 댄서별 세부 생체역학 요약 & 대표 포즈 스냅샷")

    mid_h = 56 * mm
    mid_top = y_cursor - 3 * mm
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
    c.setFont(font_bold, 8.2)
    cur_x = margin
    for h_txt, cw in zip(headers, col_ws):
        c.drawString(cur_x + 2.5 * mm, mid_top - row_h + 2.2 * mm, h_txt)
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
        c.setFont(font_reg, 8.0)
        cur_x = margin
        for c_i, (cell_txt, cw) in enumerate(zip(r_vals, col_ws)):
            c.setFont(font_bold if c_i == 0 else font_reg, 7.8)
            c.drawString(cur_x + 2.5 * mm, ry + 2.1 * mm, cell_txt)
            cur_x += cw

    # Snapshot Frame Panel
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.rect(snap_x, mid_bot, snap_w, mid_h, fill=1, stroke=1)
    if snapshot_path and snapshot_path.exists():
        c.drawImage(
            str(snapshot_path), snap_x + 1.5 * mm, mid_bot + 5.5 * mm,
            snap_w - 3 * mm, mid_h - 7 * mm, preserveAspectRatio=True, anchor="c"
        )
    c.setFillColor(colors.HexColor("#CBD5E1"))
    c.setFont(font_reg, 7.0)
    c.drawCentredString(snap_x + snap_w / 2.0, mid_bot + 1.5 * mm, "대표 스켈레톤 복원 프레임 (중간 시점)")

    # --- Section 4: AI Coaching Feedback Box ---
    y_cursor = mid_bot - 7 * mm
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont(font_bold, 10.5)
    c.drawString(margin, y_cursor, "3. 맞춤형 AI 코칭 피드백 및 개선 포인트")

    fb_top = y_cursor - 2.5 * mm
    fb_bot = 19.5 * mm
    fb_h = fb_top - fb_bot
    c.setFillColor(colors.HexColor("#F0F9FF"))
    c.setStrokeColor(colors.HexColor("#BAE6FD"))
    c.setLineWidth(0.8)
    c.roundRect(margin, fb_bot, usable_w, fb_h, 2.5 * mm, fill=1, stroke=1)

    p_style = ParagraphStyle(
        name="FeedbackBody",
        fontName=font_reg,
        fontSize=7.4,
        leading=10.3,
        textColor=colors.HexColor("#0F172A"),
    )
    feedback_items = _generate_coaching_feedback(df_bio, meta)
    cur_fb_y = fb_top - 3.2 * mm
    for idx, note in enumerate(feedback_items, start=1):
        p = Paragraph(f"<b>{idx}.</b> {note}", p_style)
        _, ph = p.wrapOn(c, usable_w - 7 * mm, fb_h)
        if cur_fb_y - ph < fb_bot + 1.5 * mm:
            break
        p.drawOn(c, margin + 3.5 * mm, cur_fb_y - ph)
        cur_fb_y -= ph + 1.8 * mm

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

    print("=" * 72)
    print("  DANCESPORT ANALYZER - 7-STAGE AUTOMATED PIPELINE (+ WDSF AJS)")
    print("=" * 72)
    print(f"  - 입력 영상 : {video_path}")
    print(f"  - 출력 폴더 : {out_dir}")
    print(f"  - 포즈 모델 : {args.model}")
    print(f"  - 심사 기준 : {args.dance} (Couple ID: {args.couple})")

    # Stage 1
    df_raw, meta = run_stage1_tracking(video_path, args.model, out_dir, conf_thresh=args.conf)

    # Stage 2
    df_restored = run_stage2_restoration(df_raw, meta, out_dir, kpt_conf_thresh=args.kpt_conf)

    # Stage 3
    df_bio = run_stage3_biomechanics(df_restored, meta, out_dir)

    # Stage 4
    no_audio_mp4, snapshot_path = run_stage4_dashboard(video_path, df_restored, df_bio, meta, out_dir)

    # Stage 5
    final_mp4, has_audio, audio_msg = run_stage5_audio_merge(video_path, no_audio_mp4, out_dir)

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
