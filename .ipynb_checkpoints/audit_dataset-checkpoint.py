import os
import cv2
import json
import hashlib
import argparse
import numpy as np
from pathlib import Path


def verify_and_audit_dataset(dataset_root: str, project_id: int,
                             dataset_name: str) -> dict:
    """
    Audite un dataset de Vision par Ordinateur : verifie l'existence,
    calcule les statistiques de resolution (H,W,C), les types NumPy et
    l'empreinte SHA-256 d'echantillons temoins.
    """
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"[ERREUR CRITIQUE] Dossier introuvable : {dataset_root}")

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".ppm"}
    video_exts = {".mp4", ".avi", ".mkv", ".mov"}

    image_files = [p for p in root.rglob("*") if p.suffix.lower() in valid_exts]
    video_files = [p for p in root.rglob("*") if p.suffix.lower() in video_exts]

    if len(image_files) == 0 and len(video_files) == 0:
        raise FileNotFoundError(f"[ERREUR CRITIQUE] Aucun media trouve dans {dataset_root}")

    resolutions, means, stds, sha256_samples = [], [], [], []
    sample_imgs = image_files[:min(50, len(image_files))]

    for idx, img_path in enumerate(sample_imgs):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is not None:
            h, w, c = img.shape
            resolutions.append((w, h, c))
            means.append(float(np.mean(img)))
            stds.append(float(np.std(img)))
            if idx < 5:  # empreinte cryptographique des 5 premiers temoins
                file_hash = hashlib.sha256(img_path.read_bytes()).hexdigest()[:16]
                sha256_samples.append({"file": img_path.name, "sha256_prefix": file_hash})

    report = {
        "project_id": project_id,
        "official_dataset": dataset_name,
        "total_images_verified": len(image_files),
        "total_videos_verified": len(video_files),
        "sample_resolution_WxHxC": resolutions[0] if resolutions else "Video-Only",
        "global_luminance_mean_uint8": round(float(np.mean(means)), 2) if means else 0.0,
        "global_contrast_std_uint8": round(float(np.std(stds)), 2) if stds else 0.0,
        "cryptographic_witnesses": sha256_samples
    }

    print(f"=== RAPPORT D'AUDIT : {dataset_name} ===")
    print(json.dumps(report, indent=4, ensure_ascii=False))
    return report


# ----------------------------------------------------------------------
# Audit complementaire specifique Projet 4 : analyse des videos SmartDoc
# (verification des dimensions 1080p et presence du ground truth 4 coins)
# ----------------------------------------------------------------------
def audit_smartdoc_videos(smartdoc_root: str) -> dict:
    """Ouvre chaque video .mp4 et verifie resolution + frames ; compte
    les fichiers de ground truth (coordonnees des 4 coins)."""
    root = Path(smartdoc_root)
    videos = sorted(root.rglob("*.mp4"))
    gt_files = [p for p in root.rglob("*")
                if p.suffix.lower() in {".txt", ".gt", ".csv"}]

    video_infos = []
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        if not cap.isOpened():
            video_infos.append({"video": v.name, "error": "unreadable"})
            continue
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = round(cap.get(cv2.CAP_PROP_FPS), 2)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        video_infos.append({
            "video": v.name, "width": w, "height": h,
            "fps": fps, "frames": n_frames,
            "is_full_hd_1080p": (w, h) == (1920, 1080)
        })

    report = {
        "videos_found": len(videos),
        "ground_truth_files_found": len(gt_files),
        "videos": video_infos
    }
    print("=== AUDIT SPECIFIQUE SMARTDOC-2015 (videos + ground truth) ===")
    print(json.dumps(report, indent=4, ensure_ascii=False))
    return report