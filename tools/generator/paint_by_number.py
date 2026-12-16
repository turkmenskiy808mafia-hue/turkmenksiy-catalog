#!/usr/bin/env python3
"""
Premium Paint by Number generator (v4).
- Плавные контуры (approxPolyDP с большим epsilon)
- Цифры в точке максимального удаления от границ (Distance Transform)
- Крупные цифры с белой обводкой
- Более гладкий reference
- Меньше регионов (крупнее)
"""
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import cv2
from skimage.segmentation import slic, watershed
from scipy import ndimage as ndi

DIFFICULTY_PARAMS = {
    "easy":     {"colors": 20, "min_region": 3000, "slic_n": 500,  "work_size": 900},
    "normal":   {"colors": 32, "min_region": 1800, "slic_n": 1000, "work_size": 1000},
    "advanced": {"colors": 48, "min_region": 1200, "slic_n": 1800, "work_size": 1100},
    "expert":   {"colors": 72, "min_region": 800,  "slic_n": 2800, "work_size": 1200},
}

MAX_SIDE = 1200
MIN_DIGIT_AREA = 1200
MIN_REGION_FINAL = 300
CONTOUR_BGR = (42, 58, 90)  # #5A3A2A


def load_and_resize(path, max_side=MAX_SIDE):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Не удалось открыть: {path}")
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def preprocess(img):
    return cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)


def slic_superpixels(img, n_segments):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    segments = slic(lab, n_segments=n_segments, compactness=15,
                    start_label=1, channel_axis=-1)
    return segments.astype(np.int32)


def color_quantize(img, k):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    pixels = lab.reshape(-1, 3)
    sample_size = min(len(pixels), 50000)
    idx = np.random.RandomState(42).choice(len(pixels), sample_size, replace=False)
    sample = pixels[idx]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    _, _, centers = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    centers = centers.reshape(-1, 3)
    d = np.linalg.norm(pixels[:, None, :] - centers[None, :, :], axis=2)
    labels = np.argmin(d, axis=1).reshape(h, w).astype(np.int32)
    return labels, centers


def merge_slic_with_colors(color_labels, slic_labels):
    out = np.zeros_like(color_labels)
    for s in range(1, slic_labels.max() + 1):
        mask = slic_labels == s
        if not mask.any():
            continue
        vals = color_labels[mask]
        counts = np.bincount(vals)
        out[mask] = int(np.argmax(counts))
    return out


def watershed_refine(img, labels):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = np.abs(ndi.sobel(gray))
    refined = watershed(grad, markers=labels, compactness=0.01)
    return refined.astype(np.int32)


def to_regions(labels):
    h, w = labels.shape
    out = np.zeros((h, w), dtype=np.int32)
    nid = 1
    for color in np.unique(labels):
        mask = (labels == color).astype(np.uint8)
        n, comp = cv2.connectedComponents(mask, connectivity=4)
        for c in range(1, n):
            out[comp == c] = nid
            nid += 1
    return out


def merge_small_regions(region_ids, min_size):
    h, w = region_ids.shape
    counts = np.bincount(region_ids.ravel())
    small = [i for i in range(1, len(counts)) if counts[i] < min_size]
    small.sort(key=lambda i: counts[i])

    for sid in small:
        ys, xs = np.where(region_ids == sid)
        if len(ys) == 0:
            continue
        neighbors = []
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ny, nx = ys + dy, xs + dx
            valid = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            nbrs = region_ids[ny[valid], nx[valid]]
            neighbors.extend(nbrs.tolist())
        neighbors = [n for n in neighbors if n != 0 and n != sid]
        if not neighbors:
            continue
        nb = np.bincount(neighbors)
        region_ids[ys, xs] = int(np.argmax(nb))
    return region_ids


def reassign_ids(region_ids):
    unique = np.unique(region_ids)
    unique = unique[unique != 0]
    mapping = {old: new + 1 for new, old in enumerate(unique)}
    mapping[0] = 0
    out = np.zeros_like(region_ids)
    for old, new in mapping.items():
        out[region_ids == old] = new
    return out


def compute_region_colors(img, region_ids):
    uniq = np.unique(region_ids)
    uniq = uniq[uniq != 0]
    return {int(rid): img[region_ids == rid].mean(axis=0) for rid in uniq}


def cluster_regions_by_color(region_colors, k):
    rids = list(region_colors.keys())
    arr = np.array([region_colors[r] for r in rids], dtype=np.float32)
    k = min(k, len(rids))
    if k < 2:
        k = max(2, len(rids))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    _, labels, centers = cv2.kmeans(arr, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()

    palette = {}
    for i, center in enumerate(centers):
        b = int(np.clip(center[0], 0, 255))
        g = int(np.clip(center[1], 0, 255))
        r = int(np.clip(center[2], 0, 255))
        palette[str(i + 1)] = "#{:02X}{:02X}{:02X}".format(r, g, b)

    region_to_color = {int(rid): int(lbl) + 1 for rid, lbl in zip(rids, labels)}
    return palette, region_to_color


def render_reference(region_ids, region_to_color, palette):
    h, w = region_ids.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for rid, cid in region_to_color.items():
        hexv = palette[str(cid)]
        rgb = tuple(int(hexv[i:i + 2], 16) for i in (1, 3, 5))
        out[region_ids == rid] = (rgb[2], rgb[1], rgb[0])
    # Более сильное сглаживание
    out = cv2.bilateralFilter(out, d=9, sigmaColor=60, sigmaSpace=60)
    out = cv2.medianBlur(out, 5)
    return out


def _max_distance_point(mask: np.ndarray) -> tuple:
    """
    Distance Transform: точка внутри маски, максимально удалённая от границ.
    Возвращает (x, y, radius).
    """
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(dist)
    return max_loc[0], max_loc[1], float(max_val)


def render_numbered(region_ids, region_to_color):
    h, w = region_ids.shape
    out = np.full((h, w, 3), 255, dtype=np.uint8)

    # 1. Контуры: получаем маску границ, потом findContours
    up = np.roll(region_ids, 1, axis=0)
    down = np.roll(region_ids, -1, axis=0)
    left = np.roll(region_ids, 1, axis=1)
    right = np.roll(region_ids, -1, axis=1)
    edge_mask = ((up != region_ids) | (down != region_ids) |
                 (left != region_ids) | (right != region_ids)).astype(np.uint8) * 255

    edge_mask = cv2.morphologyEx(edge_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edge_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        if cv2.contourArea(cnt) < 15:
            continue
        # Гладкая аппроксимация: epsilon = 2.5
        eps = 2.5
        sm = cv2.approxPolyDP(cnt, eps, True)
        cv2.polylines(out, [sm], isClosed=True, color=CONTOUR_BGR,
                      thickness=1, lineType=cv2.LINE_AA)

    # 2. Цифры
    counts = np.bincount(region_ids.ravel())
    for rid, cid in region_to_color.items():
        area = counts[rid]
        if area < MIN_DIGIT_AREA:
            continue
        mask = (region_ids == rid).astype(np.uint8)
        cx, cy, radius = _max_distance_point(mask)

        # Размер шрифта по радиусу
        if radius > 60:
            scale, thick = 1.8, 3
        elif radius > 35:
            scale, thick = 1.4, 3
        elif radius > 20:
            scale, thick = 1.1, 2
        elif radius > 12:
            scale, thick = 0.8, 2
        else:
            scale, thick = 0.6, 1

        font = cv2.FONT_HERSHEY_SIMPLEX
        text = str(cid)
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        pos = (cx - tw // 2, cy + th // 2)

        # Белая обводка
        cv2.putText(out, text, pos, font, scale, (255, 255, 255),
                    thick + 5, cv2.LINE_AA)
        # Чёрная цифра
        cv2.putText(out, text, pos, font, scale, (30, 30, 30),
                    thick, cv2.LINE_AA)

    return out


def render_region_mask(region_ids):
    if region_ids.max() > 65535:
        region_ids = (region_ids.astype(np.float32) * (65535 / region_ids.max())).astype(np.int32)
    return region_ids.astype(np.uint16)


def save_thumbnail(img_bgr, out_path, size=400):
    h, w = img_bgr.shape[:2]
    scale = min(1.0, size / max(h, w))
    thumb = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), thumb)


def process(input_path, output_dir, difficulty="normal", title="", category=""):
    params = DIFFICULTY_PARAMS.get(difficulty, DIFFICULTY_PARAMS["normal"])
    k_colors = params["colors"]
    min_region = params["min_region"]
    slic_n = params["slic_n"]
    work_size = params["work_size"]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = load_and_resize(input_path, max_side=work_size)
    h, w = img.shape[:2]

    img_den = preprocess(img)
    slic_labels = slic_superpixels(img_den, n_segments=slic_n)
    color_labels, _ = color_quantize(img_den, k_colors)
    merged = merge_slic_with_colors(color_labels, slic_labels)
    refined = watershed_refine(img_den, merged)
    region_ids = to_regions(refined)
    region_ids = merge_small_regions(region_ids, min_region)
    region_ids = merge_small_regions(region_ids, MIN_REGION_FINAL)
    region_ids = reassign_ids(region_ids)

    region_colors = compute_region_colors(img, region_ids)
    palette, region_to_color = cluster_regions_by_color(region_colors, k_colors)

    reference = render_reference(region_ids, region_to_color, palette)
    numbered = render_numbered(region_ids, region_to_color)
    mask = render_region_mask(region_ids)

    cv2.imwrite(str(out_dir / "reference.png"), reference)
    cv2.imwrite(str(out_dir / "numbered.png"), numbered)
    cv2.imwrite(str(out_dir / "region_mask.png"), mask)
    save_thumbnail(reference, out_dir / "thumbnail.png")

    regions_data = [{"id": int(rid), "colorId": int(cid)}
                    for rid, cid in region_to_color.items()]
    with open(out_dir / "palette.json", "w", encoding="utf-8") as f:
        json.dump({"colors": palette}, f, ensure_ascii=False, indent=2)
    with open(out_dir / "regions.json", "w", encoding="utf-8") as f:
        json.dump({"regions": regions_data}, f, ensure_ascii=False, indent=2)

    meta = {
        "id": hashlib.md5(f"{title}{input_path}".encode()).hexdigest()[:12],
        "title": title or "Untitled",
        "category": category or "misc",
        "difficulty": difficulty,
        "width": w,
        "height": h,
        "colorCount": len(palette),
        "regionCount": len(regions_data),
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return meta


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: paint_by_number.py <input> <output_dir> [difficulty] [title] [category]")
        sys.exit(1)
    meta = process(sys.argv[1], sys.argv[2],
                  sys.argv[3] if len(sys.argv) > 3 else "normal",
                  sys.argv[4] if len(sys.argv) > 4 else "",
                  sys.argv[5] if len(sys.argv) > 5 else "")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
