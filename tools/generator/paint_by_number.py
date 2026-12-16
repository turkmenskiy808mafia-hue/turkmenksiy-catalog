#!/usr/bin/env python3
"""
Premium Semi-Realistic Paint by Number generator (v2).
- Крупные регионы, читаемые цифры
- Объединение регионов по близким цветам
- Плавный reference.png
"""
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import cv2
from skimage.segmentation import slic, watershed
from scipy import ndimage as ndi

# Параметры по уровням сложности
DIFFICULTY_PARAMS = {
    # colors: сколько уникальных цветов в палитре
    # min_region: минимальная площадь региона (px), меньше — сливаем с соседом
    # slic_n: сколько superpixel-сегментов
    # work_size: максимальная сторона рабочего изображения
    "easy":     {"colors": 24,  "min_region": 1500, "slic_n": 800,  "work_size": 900},
    "normal":   {"colors": 48,  "min_region": 900,  "slic_n": 1500, "work_size": 1000},
    "advanced": {"colors": 72,  "min_region": 600,  "slic_n": 2500, "work_size": 1100},
    "expert":   {"colors": 100, "min_region": 400,  "slic_n": 4000, "work_size": 1200},
}

MAX_SIDE = 1200
MIN_DIGIT_REGION_AREA = 600  # меньше этой площади цифру не рисуем


def load_and_resize(path: str, max_side: int = MAX_SIDE) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Не удалось открыть: {path}")
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(img_bgr, d=9, sigmaColor=75, sigmaSpace=75)


def slic_superpixels(img_bgr: np.ndarray, n_segments: int) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    segments = slic(lab, n_segments=n_segments, compactness=12,
                    start_label=1, channel_axis=-1)
    return segments.astype(np.int32)


def color_quantize(img_bgr: np.ndarray, k: int) -> np.ndarray:
    """k-means в Lab. Возвращает карту меток цветов."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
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


def merge_slic_with_colors(color_labels: np.ndarray, slic_labels: np.ndarray) -> np.ndarray:
    """Доминирующий цвет в каждом superpixel."""
    out = np.zeros_like(color_labels)
    for s in range(1, slic_labels.max() + 1):
        mask = slic_labels == s
        if not mask.any():
            continue
        vals = color_labels[mask]
        counts = np.bincount(vals)
        out[mask] = int(np.argmax(counts))
    return out


def watershed_refine(img_bgr: np.ndarray, labels: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = np.abs(ndi.sobel(gray))
    refined = watershed(grad, markers=labels, compactness=0.01)
    return refined.astype(np.int32)


def to_regions(labels: np.ndarray) -> np.ndarray:
    """Каждый цвет → связные компоненты → отдельные ID."""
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


def merge_small_regions(region_ids: np.ndarray, min_size: int) -> np.ndarray:
    """Маленькие регионы сливаем с самым частым соседом."""
    h, w = region_ids.shape
    counts = np.bincount(region_ids.ravel())
    small = [i for i in range(1, len(counts)) if counts[i] < min_size]

    # Сортируем по возрастанию площади — сначала самые мелкие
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
        nb_id = int(np.argmax(nb))
        region_ids[ys, xs] = nb_id
    return region_ids


def reassign_ids(region_ids: np.ndarray) -> np.ndarray:
    unique = np.unique(region_ids)
    unique = unique[unique != 0]
    mapping = {old: new + 1 for new, old in enumerate(unique)}
    mapping[0] = 0
    out = np.zeros_like(region_ids)
    for old, new in mapping.items():
        out[region_ids == old] = new
    return out


def compute_region_colors(img_bgr: np.ndarray, region_ids: np.ndarray) -> dict:
    """Средний цвет каждого региона в BGR."""
    uniq = np.unique(region_ids)
    uniq = uniq[uniq != 0]
    colors = {}
    for rid in uniq:
        mask = region_ids == rid
        mean = img_bgr[mask].mean(axis=0)
        colors[int(rid)] = mean
    return colors


def cluster_regions_by_color(region_colors: dict, k: int) -> tuple:
    """
    Группируем регионы по близким цветам.
    Возвращает:
      palette: {colorId: "#RRGGBB"}
      region_to_color: {region_id: colorId}
    """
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

    region_to_color = {}
    for rid, lbl in zip(rids, labels):
        region_to_color[int(rid)] = int(lbl) + 1

    return palette, region_to_color


def render_reference(region_ids: np.ndarray,
                     region_to_color: dict,
                     palette: dict) -> np.ndarray:
    """
    Reference-картинка: каждый регион закрашен цветом ПАЛИТРЫ (не средним).
    Дополнительно: применяем лёгкое размытие по границам регионов для
    «живописного» эффекта.
    """
    h, w = region_ids.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for rid, cid in region_to_color.items():
        hexv = palette[str(cid)]
        rgb = tuple(int(hexv[i:i + 2], 16) for i in (1, 3, 5))
        # PIL/RGB -> BGR
        bgr = (rgb[2], rgb[1], rgb[0])
        out[region_ids == rid] = bgr

    # Мягкое размытие на границах: применяем bilateral filter к готовой картинке
    out = cv2.bilateralFilter(out, d=5, sigmaColor=30, sigmaSpace=30)
    return out


def render_numbered(region_ids: np.ndarray,
                    region_to_color: dict) -> np.ndarray:
    """
    Numbered-картинка:
      - белый фон
      - чёрные контуры на границах регионов
      - цифра colorId в центре каждого КРУПНОГО региона
    """
    h, w = region_ids.shape
    out = np.full((h, w, 3), 255, dtype=np.uint8)

    # Контуры: границы между разными region_id
    # Используем векторный подход: сдвиг массива на 1 в 4 стороны
    up = np.roll(region_ids, 1, axis=0)
    down = np.roll(region_ids, -1, axis=0)
    left = np.roll(region_ids, 1, axis=1)
    right = np.roll(region_ids, -1, axis=1)
    edge = (up != region_ids) | (down != region_ids) | (left != region_ids) | (right != region_ids)
    out[edge] = (0, 0, 0)

    # Цифры
    counts = np.bincount(region_ids.ravel())
    for rid, cid in region_to_color.items():
        area = counts[rid]
        if area < MIN_DIGIT_REGION_AREA:
            continue  # слишком мелко — цифру не рисуем
        ys, xs = np.where(region_ids == rid)
        cy, cx = int(ys.mean()), int(xs.mean())
        text = str(cid)

        # Адаптивный размер
        if area > 8000:
            scale = 1.1
        elif area > 3000:
            scale = 0.9
        elif area > 1200:
            scale = 0.7
        else:
            scale = 0.5

        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = max(1, int(round(scale * 2)))
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        cv2.putText(out, text,
                    (cx - tw // 2, cy + th // 2),
                    font, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    return out


def render_region_mask(region_ids: np.ndarray) -> np.ndarray:
    if region_ids.max() > 65535:
        region_ids = (region_ids.astype(np.float32) * (65535 / region_ids.max())).astype(np.int32)
    return region_ids.astype(np.uint16)


def save_thumbnail(img_bgr: np.ndarray, out_path: Path, size: int = 400):
    h, w = img_bgr.shape[:2]
    scale = min(1.0, size / max(h, w))
    thumb = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), thumb)


def process(input_path: str, output_dir: str, difficulty: str = "normal",
            title: str = "", category: str = ""):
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
    region_ids = reassign_ids(region_ids)

    # ---- КЛЮЧЕВОЕ: объединяем регионы по близким цветам ----
    region_colors = compute_region_colors(img, region_ids)
    palette, region_to_color = cluster_regions_by_color(region_colors, k_colors)

    # ---- Рендер ----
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
