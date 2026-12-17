"""Optional operator / person masking with torchvision Mask R-CNN v2 (COCO 'person').

Runs on the perspective views written by pc360.preprocess and ANDs the person masks into the
existing COLMAP masks (masks/<video_id>/cam<k>/<image>.png, 0 = ignore).

Licenses: torchvision code BSD-3; weights maskrcnn_resnet50_fpn_v2_coco (trained on COCO),
distributed by PyTorch. Weights are cached in ~/Tools/models/torch unless TORCH_HOME is set.

Usage:
    python -m pc360.person_mask --work data/work/m1 [--video-id <video_id>]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("TORCH_HOME", str(Path.home() / "Tools" / "models" / "torch"))

PERSON = 1  # COCO category index in torchvision


def log(msg: str) -> None:
    print(f"[person_mask] {msg}", file=sys.stderr, flush=True)


def imread(p: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"cannot read {p}")
    return img


def imwrite(p: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(p.suffix, img)
    if not ok:
        raise IOError(f"cannot encode {p}")
    buf.tofile(str(p))


class PersonSegmenter:
    def __init__(self, device: str | None = None, score: float = 0.5, mask_threshold: float = 0.5):
        import torch
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.score = score
        self.mask_threshold = mask_threshold
        weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = maskrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=min(score, 0.3))
        self.model.eval().to(self.device)
        log(f"Mask R-CNN v2 on {self.device}")

    def __call__(self, images_bgr: list[np.ndarray]) -> list[np.ndarray]:
        """Return one uint8 mask per image, 255 where a person is."""
        torch = self.torch
        batch = [torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1])).permute(2, 0, 1)
                 .to(self.device).float().div_(255) for im in images_bgr]
        with torch.inference_mode(), torch.autocast(self.device, enabled=self.device == "cuda"):
            outs = self.model(batch)
        res = []
        for im, o in zip(images_bgr, outs):
            keep = (o["labels"] == PERSON) & (o["scores"] >= self.score)
            m = np.zeros(im.shape[:2], np.uint8)
            if keep.any():
                pm = (o["masks"][keep, 0] >= self.mask_threshold).any(0)
                m[pm.cpu().numpy()] = 255
            res.append(m)
        return res


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0 or not mask.any():
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask, k)


def apply_person_masks(work: Path, video_id: str, seg: PersonSegmenter | None = None, batch: int = 4,
                       dilate_frac: float = 0.015, score: float = 0.5, images: list[Path] | None = None) -> dict:
    """Detect people in every view image of a video (or only `images`) and AND them into its COLMAP masks."""
    t0 = time.time()
    seg = seg or PersonSegmenter(score=score)
    img_root = work / "images" / video_id
    mask_root = work / "masks" / video_id
    subset = images is not None
    images = sorted(images) if subset else sorted(img_root.glob("cam*/frame_*.jpg"))
    if not images:
        raise FileNotFoundError(f"no images under {img_root}")
    n_hit, frac_sum = 0, 0.0
    per_cam: dict[str, int] = {}
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        imgs = [imread(p) for p in chunk]
        for p, im, pm in zip(chunk, imgs, seg(imgs)):
            mpath = mask_root / p.parent.name / (p.name + ".png")
            base = imread(mpath) if mpath.exists() else np.full(im.shape[:2], 255, np.uint8)
            if pm.any():
                pm = dilate(pm, int(round(dilate_frac * max(im.shape[:2]))))
                n_hit += 1
                frac_sum += float(np.mean(pm > 0))
                per_cam[p.parent.name] = per_cam.get(p.parent.name, 0) + 1
                base = np.where(pm > 0, 0, base).astype(np.uint8)
            mpath.parent.mkdir(parents=True, exist_ok=True)
            imwrite(mpath, base)
        if (i // batch + 1) % 25 == 0:
            log(f"  {min(i + batch, len(images))}/{len(images)} images")
    stats = {"images": len(images), "with_person": n_hit,
             "mean_person_fraction": round(frac_sum / max(1, n_hit), 4),
             "per_camera": dict(sorted(per_cam.items())), "seconds": round(time.time() - t0, 1)}
    log(f"  person found in {n_hit}/{len(images)} images ({stats['seconds']} s)")

    man = work / "manifests" / f"{video_id}.json"
    if man.exists():
        d = json.loads(man.read_text())
        if subset:  # keep the full-run stats, record the extra run separately
            d.setdefault("person_mask_added", []).append(stats)
        else:
            d["person_mask"] = stats
        man.write_text(json.dumps(d, indent=2))
    write_preview(work, video_id)
    return stats


def write_preview(work: Path, video_id: str, n_frames: int = 4, tile: int = 240) -> None:
    """Grid: rows = frames spread over the clip, columns = views, masked area tinted red."""
    cams = sorted({p.name for p in (work / "images" / video_id).glob("cam*")}, key=lambda s: int(s[3:]))
    if not cams:
        return
    frames = sorted(p.name for p in (work / "images" / video_id / cams[0]).glob("frame_*.jpg"))
    if not frames:
        return
    pick = [frames[int(round(k * (len(frames) - 1) / max(1, n_frames - 1)))] for k in range(n_frames)]
    rows = []
    for f in pick:
        row = []
        for c in cams:
            im = imread(work / "images" / video_id / c / f)
            mp = work / "masks" / video_id / c / (f + ".png")
            if mp.exists():
                m = imread(mp)
                im[m == 0] = (0.4 * im[m == 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
            row.append(cv2.resize(im, (tile, tile), interpolation=cv2.INTER_AREA))
        rows.append(np.hstack(row))
    out = work / "previews" / f"{video_id}_masks.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    imwrite(out, np.vstack(rows))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--video-id", action="append", help="default: every video in the workspace")
    p.add_argument("--score", type=float, default=0.5)
    p.add_argument("--dilate", type=float, default=0.015, help="dilation as a fraction of image size")
    p.add_argument("--batch", type=int, default=4)
    a = p.parse_args(argv)
    ids = a.video_id or sorted(d.name for d in (a.work / "images").iterdir() if d.is_dir())
    seg = PersonSegmenter(score=a.score)
    for vid in ids:
        log(f"{vid}")
        apply_person_masks(a.work, vid, seg, a.batch, a.dilate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
