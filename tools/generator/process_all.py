#!/usr/bin/env python3
"""
Обрабатывает все изображения из папки incoming/.
Для каждого .jpg/.jpeg/.png ищет .json с метаданными (title, category, difficulty).
Результат кладёт в paintings/<category>/<stem>_<id>/.
Исходники удаляет.
"""
import json
import hashlib
import subprocess
import sys
from pathlib import Path

INCOMING = Path("incoming")
PAINTINGS = Path("paintings")
GENERATOR = Path("tools/generator/paint_by_number.py")

def main():
    if not INCOMING.exists():
        print("No incoming/ folder")
        return

    images = sorted(
        p for p in INCOMING.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )

    if not images:
        print("No images found in incoming/")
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
            # Не удаляем исходник при ошибке — чтобы можно было перезапустить
            continue

        # Удаляем только при успехе
        img_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        print(f"  OK. Source deleted.")

    print("\nDone.")

if __name__ == "__main__":
    main()
