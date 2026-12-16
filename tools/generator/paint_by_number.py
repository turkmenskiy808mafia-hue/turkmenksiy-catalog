#!/usr/bin/env python3
"""
Premium Paint by Number generator (v5 — maximum quality).
- Крупные регионы, крупные читаемые цифры с белой обводкой
- Плавные коричневые контуры
- Живописный reference.png с лёгким повышением насыщенности
- Upscale reference.png до 2K (опционально 4K)
"""
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import cv2
from skimage.segmentation import slic, watershed
from scipy import ndimage as ndi

# ---- Параметры сложности ----
DIFFICULTY_PARAMS = {
    # colors: сколько уникальных цветов
    # min_region: минимальная площадь региона (px)
    # slic_n: число superpixel-сегментов
    # work_size: рабочее разрешение (для numbered/region_mask)
    # reference_upscale: до какого размера апскейлить reference.png
    "easy":     {"colors": 18, "min_region": 4000, "slic_n": 400,  "work_size": 900,  "reference_upscale": 2000},
    "normal":   {"colors": 30, "min_region": 2400, "slic_n": 900,  "work_size": 1000, "reference_upscale": 2000},
    "advanced": {"colors": 44, "min_region": 1600, "slic_n": 1600, "work_size": 1100, "reference_upscale": 2500},
    "expert":   {"colors": 64, "min_region": 1100, "slic_n": 2600, "work_size": 1200, "reference_upscale": 3000},
}

MAX_SIDE = 1200
MIN_DIGIT_AREA = 1400
MIN_REGION_FINAL = 400
CONTOUR_BGR = (42, 58, 90)  # #5A3A2A — тёмно-коричневый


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
    """Цветная reference-картинка + сглаживание + насыщенность."""
    h, w = region_ids.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for rid, cid in region_to_color.items():
        hexv = palette[str(cid)]
        rgb = tuple(int(hexv[i:i + 2], 16) for i in (1, 3, 5))
        out[region_ids == rid] = (rgb[2], rgb[1], rgb[0])

    # Сглаживание
    out = cv2.bilateralFilter(out, d=9, sigmaColor=60, sigmaSpace=60)
    out = cv2.medianBlur(out, 5)

    # Лёгкое повышение насыщенности (HSV)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.15, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return out


def upscale_reference(img_bgr, target_side):
    """Апскейл reference до target_side по большей стороне + unsharp mask."""
    h, w = img_bgr.shape[:2]
    if max(h, w) >= target_side:
        return img_bgr
    scale = target_side / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    up = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # Unsharp mask — вернуть резкость
    blur = cv2.GaussianBlur(up, (0, 0), sigmaX=1.5)
    sharp = cv2.addWeighted(up, 1.4, blur, -0.4, 0)
    return sharp


def _max_distance_point(mask):
    """Distance Transform → точка максимального удаления от границ."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(dist)
    return max_loc[0], max_loc[1], float(max_val)


def render_numbered(region_ids, region_to_color):
    h, w = region_ids.shape
    out = np.full((h, w, 3), 255, dtype=np.uint8)

    # ---- 1. Контуры ----
    up = np.roll(region_ids, 1, axis=0)
    down = np.roll(region_ids, -1, axis=0)
    left = np.roll(region_ids, 1, axis=1)
    right = np.roll(region_ids, -1, axis=1)
    edge_mask = ((up != region_ids) | (down != region_ids) |
                 (left != region_ids) | (right != region_ids)).astype(np.uint8) * 255

    edge_mask = cv2.morphologyEx(edge_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edge_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        if cv2.contourArea(cnt) < 20:
            continue
        sm = cv2.approxPolyDP(cnt, 3.0, True)
        cv2.polylines(out, [sm], isClosed=True, color=CONTOUR_BGR,
                      thickness=1, lineType=cv2.LINE_AA)

    # ---- 2. Цифры ----
    counts = np.bincount(region_ids.ravel())
    font = cv2.FONT_HERSHEY_SIMPLEX

    for rid, cid in region_to_color.items():
        area = counts[rid]
        if area < MIN_DIGIT_AREA:
            continue

        mask = (region_ids == rid).astype(np.uint8)
        cx, cy, radius = _max_distance_point(mask)
        if radius < 4:
            continue

        text = str(cid)

        # Размер шрифта от радиуса: цифра занимает ~60% диаметра
        # (cv2.getTextSize даёт ~0.7 * scale в высоту)
        target_px = radius * 1.1
        if target_px > 70:
            scale, thick = 2.4, 4
        elif target_px > 48:
            scale, thick = 1.9, 3
        elif target_px > 32:
            scale, thick = 1.5, 3
        elif target_px > 20:
            scale, thick = 1.2, 2
        elif target_px > 14:
            scale, thick = 0.9, 2
        else:
            scale, thick = 0.65, 1

        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        pos = (cx - tw // 2, cy + th // 2)

        # Белая обводка
        cv2.putText(out, text, pos, font, scale, (255, 255, 255),
                    thick + 6, cv2.LINE_AA)
        # Чёрная цифра
        cv2.putText(out, text, pos, font, scale, (25, 25, 25),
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
    ref_up = params["reference_upscale"]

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

    # numbered и mask — в рабочем разрешении
    numbered = render_numbered(region_ids, region_to_color)
    mask = render_region_mask(region_ids)

    # reference — в рабочем, потом апскейл
    reference = render_reference(region_ids, region_to_color, palette)
    reference_hd = upscale_reference(reference, ref_up)

    cv2.imwrite(str(out_dir / "numbered.png"), numbered)
    cv2.imwrite(str(out_dir / "region_mask.png"), mask)
    cv2.imwrite(str(out_dir / "reference.png"), reference_hd)
    save_thumbnail(reference_hd, out_dir / "thumbnail.png")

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
        "referenceWidth": reference_hd.shape[1],
        "referenceHeight": reference_hd.shape[0],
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
