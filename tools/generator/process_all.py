#!/usr/bin/env python3
"""
Обрабатывает все изображения из папки incoming/.
Для каждого .jpg/.jpeg/.png ищет .json с метаданными (title, category, difficulty).
Результат кладёт в paintings/<category>/<stem>_<id>/.
Исходники удаляет.
В конце пересобирает catalog.json.
"""
import json
import hashlib
import subprocess
import sys
import time
from pathlib import Path

INCOMING = Path("incoming")
PAINTINGS = Path("paintings")
GENERATOR = Path("tools/generator/paint_by_number.py")
CATALOG_FILE = Path("catalog.json")

CATEGORIES = [
    "people", "animals", "fantasy", "cinema", "music",
    "games", "aesthetics", "mandala", "food"
]


def build_catalog():
    items = []
    for category in CATEGORIES:
        cat_dir = PAINTINGS / category
        if not cat_dir.exists():
            continue
        for painting_dir in sorted(cat_dir.iterdir()):
            if not painting_dir.is_dir():
                continue
            meta_file = painting_dir / "metadata.json"
            if not meta_file.exists():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception as e:
                print(f"  !!! Bad metadata in {painting_dir}: {e}")
                continue
            items.append({
                "id": meta.get("id", painting_dir.name),
                "title": meta.get("title", ""),
                "category": category,
                "difficulty": meta.get("difficulty", "normal"),
                "width": meta.get("width", 0),
                "height": meta.get("height", 0),
                "colorCount": meta.get("colorCount", 0),
                "regionCount": meta.get("regionCount", 0),
                "path": f"paintings/{category}/{painting_dir.name}"
            })
    catalog = {"version": int(time.time()), "paintings": items}
    CATALOG_FILE.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"[CATALOG] {len(items)} painting(s) written to {CATALOG_FILE}")


def main():
    INCOMING.mkdir(exist_ok=True)
    PAINTINGS.mkdir(exist_ok=True)

    images = sorted(
        p for p in INCOMING.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )

    if not images:
        print("No images found in incoming/")
        build_catalog()
        return

    print(f"Found {len(images)} image(s)")

    for img_path in images:
        stem = img_path.stem
        meta_path = img_path.with_suffix(".json")

        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            meta = {}

        title = meta.get("title", stem)
        category = meta.get("category", "misc")
        difficulty = meta.get("difficulty", "normal")

        uid = hashlib.md5(f"{title}{img_path.name}".encode()).hexdigest()[:10]
        out_dir = PAINTINGS / category / f"{stem}_{uid}"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Processing {img_path.name} ===")
        print(f"  title={title}, category={category}, difficulty={difficulty}")
        print(f"  output={out_dir}")

        cmd = [
            sys.executable, str(GENERATOR),
            str(img_path), str(out_dir),
            difficulty, title, category
        ]
        print("  cmd:", " ".join(cmd))

        result = subprocess.run(cmd, capture_output=True, text=True)
        print("  --- stdout ---")
        print(result.stdout)
        if result.stderr:
            print("  --- stderr ---")
            print(result.stderr)

        if result.returncode != 0:
            print(f"  !!! FAILED with code {result.returncode}")
            continue

        img_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        print(f"  OK. Source deleted.")

    build_catalog()
    print("\nDone.")


if __name__ == "__main__":
    main()
