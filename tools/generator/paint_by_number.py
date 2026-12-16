#!/usr/bin/env python3
"""
Premium Semi-Realistic Paint by Number generator.
Turn any image into a numbered coloring page + region map + palette.

Usage:
    python paint_by_number.py <input_image> <output_dir> <difficulty>
    difficulty: easy | normal | advanced | expert
"""
import sys
import os
import json
import uuid
import hashlib
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
from skimage.segmentation import slic, watershed
from skimage.measure import regionprops
from scipy import ndimage as ndi

# ---- Параметры по уровням сложности ----
DIFFICULTY_PARAMS = {
    "easy":     {"colors": 40,  "min_region": 400, "slic_n": 1500, "work_size": 900},
    "normal":   {"colors": 70,  "min_region": 200, "slic_n": 3000, "work_size": 1000},
    "advanced": {"colors": 100, "min_region": 120, "slic_n": 5000, "work_size": 1100},
    "expert":   {"colors": 150, "min_region": 80,  "slic_n": 8000, "work_size": 1200},
}

MAX_SIDE = 1200  # максимальная сторона рабочего изображения


def load_and_resize(path: str, max_side: int = MAX_SIDE) -> np.ndarray:
    """Загружает изображение и уменьшает, если больше max_side."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Не удалось открыть изображение: {path}")
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    """
    Edge-preserving denoise.
    Bilateral filter убирает шум, сохраняя чёткие края —
    это критично для качества контуров.
    """
    return cv2.bilateralFilter(img_bgr, d=9, sigmaColor=75, sigmaSpace=75)


def quantize_colors(img_bgr: np.ndarray, k: int) -> np.ndarray:
    """
    Адаптивное квантование цветов через k-means.
    Возвращает изображение, где каждый пиксель — центр кластера.
    """
    # Используем Lab для перцептивно равномерного квантования
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    pixels = lab.reshape(-1, 3)

    # Для больших изображений — подвыборка для обучения, чтобы ускорить
    sample_size = min(len(pixels), 60000)
    idx = np.random.RandomState(42).choice(len(pixels), sample_size, replace=False)
    sample = pixels[idx]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    _, _, centers = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    # Назначаем каждый пиксель ближайшему центру
    centers = centers.reshape(-1, 3)
    # Расстояния (N, k)
    d = np.linalg.norm(pixels[:, None, :] - centers[None, :, :], axis=2)
    labels = np.argmin(d, axis=1).reshape(h, w).astype(np.int32)
    return labels, centers


def slic_superpixels(img_bgr: np.ndarray, n_segments: int) -> np.ndarray:
    """SLIC superpixels — однородные маленькие области."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    segments = slic(lab, n_segments=n_segments, compactness=10, start_label=1, channel_axis=-1)
    return segments.astype(np.int32)


def merge_labels_with_slic(color_labels: np.ndarray, slic_labels: np.ndarray) -> np.ndarray:
    """
    Объединяем информацию: для каждого superpixel берём доминирующий цвет.
    Это даёт сглаженные, но чёткие регионы.
    """
    h, w = color_labels.shape
    out = np.zeros((h, w), dtype=np.int32)
    n_slic = slic_labels.max()
    for s in range(1, n_slic + 1):
        mask = slic_labels == s
        if not mask.any():
            continue
        vals = color_labels[mask]
        # доминирующий цвет
        counts = np.bincount(vals)
        dom = int(np.argmax(counts))
        out[mask] = dom
    return out


def watershed_refine(img_bgr: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """
    Watershed уточняет границы: использует градиент яркости как ландшафт.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    grad = ndi.sobel(gray.astype(np.float32))
    grad = np.abs(grad)
    # Watershed принимает markers; у нас уже есть labels — используем их
    refined = watershed(grad, markers=labels, compactness=0.01)
    return refined.astype(np.int32)


def connected_components_from_labels(labels: np.ndarray) -> np.ndarray:
    """
    Разбиваем каждый цвет на связные компоненты.
    Каждая компонента = отдельный регион (ID).
    """
    h, w = labels.shape
    out = np.zeros((h, w), dtype=np.int32)
    next_id = 1
    # Для каждого уникального цвета находим связные компоненты
    for color in np.unique(labels):
        mask = (labels == color).astype(np.uint8)
        n, comp = cv2.connectedComponents(mask, connectivity=4)
        for c in range(1, n):
            cmask = comp == c
            out[cmask] = next_id
            next_id += 1
    return out


def filter_small_regions(region_ids: np.ndarray, min_size: int) -> np.ndarray:
    """
    Удаляет слишком маленькие регионы — сливает их с соседом.
    """
    h, w = region_ids.shape
    counts = np.bincount(region_ids.ravel())
    # counts[0] — фон, не трогаем
    small_ids = [i for i in range(1, len(counts)) if counts[i] < min_size]

    # Для каждого маленького региона — ищем соседа и перекрашиваем
    for sid in small_ids:
        ys, xs = np.where(region_ids == sid)
        if len(ys) == 0:
            continue
        # смотрим на соседей (4-связность)
        neighbors = []
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ny, nx = ys + dy, xs + dx
            valid = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            nbrs = region_ids[ny[valid], nx[valid]]
            neighbors.extend(nbrs.tolist())
        if not neighbors:
            continue
        # самый частый сосед
        nb = np.bincount(neighbors)
        nb_id = int(np.argmax(nb))
        if nb_id == 0:
            continue
        region_ids[ys, xs] = nb_id
    return region_ids


def reassign_ids(region_ids: np.ndarray) -> np.ndarray:
    """Перенумеровывает регионы: 1..N без пропусков."""
    unique = np.unique(region_ids)
    unique = unique[unique != 0]
    mapping = {old: new + 1 for new, old in enumerate(unique)}
    mapping[0] = 0
    out = np.zeros_like(region_ids)
    for old, new in mapping.items():
        out[region_ids == old] = new
    return out


def compute_palette(labels: np.ndarray, region_ids: np.ndarray) -> dict:
    """
    Для каждого региона — средний цвет (в RGB).
    Возвращает {
      "colors": {"1": "#RRGGBB", ...}   — палитра (цвета регионов),
      "region_to_color": {region_id: palette_id}
    }
    Но у нас регионы уже имеют цвет по квантованию.
    """
    # region_id -> средний цвет в исходном label-пространстве (мы храним centers в другом месте)
    # Эта функция принимает только region_ids; мы будем использовать центроиды k-means
    raise NotImplementedError


def build_palette_and_region_map(
    img_bgr: np.ndarray,
    region_ids: np.ndarray,
) -> tuple:
    """
    Для каждого региона находим средний цвет по исходному изображению.
    Затем группируем регионы с близкими цветами в одну палитру.

    Возвращает:
      palette: dict {"1": "#RRGGBB", ...}
      region_to_palette: dict {region_id: palette_id}
    """
    h, w = region_ids.shape
    uniq = np.unique(region_ids)
    uniq = uniq[uniq != 0]

    # средний цвет каждого региона
    region_colors = {}
    for rid in uniq:
        mask = region_ids == rid
        mean_bgr = img_bgr[mask].mean(axis=0)
        region_colors[int(rid)] = mean_bgr  # (3,)

    # Группируем по цвету: k-means по цветам регионов
    rids = list(region_colors.keys())
    color_arr = np.array([region_colors[r] for r in rids], dtype=np.float32)

    # Сколько уникальных цветов нам нужно? — пусть будет <= 150 (или по сложности)
    # Но проще: каждая группа = цвет палитры. Используем квантование с k=40..150.
    k = min(150, len(rids))
    if k < 4:
        k = len(rids)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    _, labels, centers = cv2.kmeans(color_arr, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()

    palette = {}
    for i, center in enumerate(centers):
        bgr = np.clip(center, 0, 255).astype(int)
        hex_color = "#{:02X}{:02X}{:02X}".format(bgr[2], bgr[1], bgr[0])
        palette[str(i + 1)] = hex_color

    region_to_palette = {}
    for rid, lbl in zip(rids, labels):
        region_to_palette[int(rid)] = int(lbl) + 1

    return palette, region_to_palette


def render_reference(img_bgr: np.ndarray, region_ids: np.ndarray, region_to_palette: dict) -> np.ndarray:
    """
    Reference-картинка: каждый регион закрашен средним цветом палитры.
    Это «что получится», если раскрасить всё.
    """
    h, w = region_ids.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for rid, pid in region_to_palette.items():
        mask = region_ids == rid
        # средний цвет региона по исходнику
        mean_bgr = img_bgr[mask].mean(axis=0)
        # но лучше — использовать цвет палитры, чтобы было единообразно
        # (пока используем средний цвет региона — он ближе к оригиналу)
        out[mask] = np.clip(mean_bgr, 0, 255).astype(np.uint8)
    return out


def render_numbered(region_ids: np.ndarray, region_to_palette: dict) -> np.ndarray:
    """
    Numbered-картинка:
      - белый фон
      - чёрные контуры на границах регионов
      - цифра палитры в центре каждого региона
    """
    h, w = region_ids.shape
    out = np.full((h, w, 3), 255, dtype=np.uint8)

    # Контуры: разница между соседними пикселями
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c = region_ids[y, x]
            if (region_ids[y, x + 1] != c or
                region_ids[y + 1, x] != c or
                region_ids[y, x - 1] != c or
                region_ids[y - 1, x] != c):
                out[y, x] = (0, 0, 0)

    # Цифры: центр масс каждого региона
    for rid, pid in region_to_palette.items():
        ys, xs = np.where(region_ids == rid)
        if len(ys) == 0:
            continue
        cy = int(ys.mean())
        cx = int(xs.mean())
        text = str(pid)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
        cv2.putText(out, text,
                    (cx - tw // 2, cy + th // 2),
                    font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
    return out


def render_region_mask(region_ids: np.ndarray) -> np.ndarray:
    """
    Маска регионов: PNG, где значение пикселя = ID региона.
    Кодируем как 16-битный grayscale (0..65535). Для Android удобно.
    """
    # Проверим, что max ID <= 65535
    if region_ids.max() > 65535:
        # масштабируем, чтобы уместиться
        region_ids = (region_ids * (65535 / region_ids.max())).astype(np.int32)
    return region_ids.astype(np.uint16)


def save_thumbnail(img_bgr: np.ndarray, out_path: Path, size: int = 400):
    h, w = img_bgr.shape[:2]
    scale = min(1.0, size / max(h, w))
    thumb = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), thumb)


def process(input_path: str, output_dir: str, difficulty: str = "normal",
            title: str = "", category: str = "", extra: dict = None):
    params = DIFFICULTY_PARAMS.get(difficulty, DIFFICULTY_PARAMS["normal"])
    k_colors = params["colors"]
    min_region = params["min_region"]
    slic_n = params["slic_n"]
    work_size = params["work_size"]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Загрузка + ресайз
    img = load_and_resize(input_path, max_side=work_size)
    h, w = img.shape[:2]

    # 2. Denoise
    img_den = preprocess(img)

    # 3. SLIC superpixels
    slic_labels = slic_superpixels(img_den, n_segments=slic_n)

    # 4. Квантование цветов
    color_labels, centers = quantize_colors(img_den, k_colors)

    # 5. Слияние SLIC + цветов (доминирующий цвет в каждом superpixel)
    merged = merge_labels_with_slic(color_labels, slic_labels)

    # 6. Watershed (уточнение)
    refined = watershed_refine(img_den, merged)

    # 7. Connected components: каждый цвет → связные регионы
    region_ids = connected_components_from_labels(refined)

    # 8. Фильтрация мелких
    region_ids = filter_small_regions(region_ids, min_region)

    # 9. Перенумерация
    region_ids = reassign_ids(region_ids)

    # 10. Палитра и соответствие region → palette
    palette, region_to_palette = build_palette_and_region_map(img, region_ids)

    # 11. Reference
    reference = render_reference(img, region_ids, region_to_palette)

    # 12. Numbered
    numbered = render_numbered(region_ids, region_to_palette)

    # 13. Сохранение
    cv2.imwrite(str(out_dir / "reference.png"), reference)
    cv2.imwrite(str(out_dir / "numbered.png"), numbered)
    save_thumbnail(reference, out_dir / "thumbnail.png")

    mask = render_region_mask(region_ids)
    cv2.imwrite(str(out_dir / "region_mask.png"), mask)

    # regions.json — список регионов с их цветами
    regions_data = []
    for rid, pid in region_to_palette.items():
        regions_data.append({
            "id": int(rid),
            "colorId": int(pid)
        })

    with open(out_dir / "palette.json", "w", encoding="utf-8") as f:
        json.dump({"colors": palette}, f, ensure_ascii=False, indent=2)

    with open(out_dir / "regions.json", "w", encoding="utf-8") as f:
        json.dump({"regions": regions_data}, f, ensure_ascii=False, indent=2)

    # metadata.json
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
    if extra:
        meta.update(extra)

    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return meta


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: paint_by_number.py <input> <output_dir> [difficulty] [title] [category]")
        sys.exit(1)

    inp = sys.argv[1]
    out_dir = sys.argv[2]
    difficulty = sys.argv[3] if len(sys.argv) > 3 else "normal"
    title = sys.argv[4] if len(sys.argv) > 4 else ""
    category = sys.argv[5] if len(sys.argv) > 5 else ""

    meta = process(inp, out_dir, difficulty, title, category)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
