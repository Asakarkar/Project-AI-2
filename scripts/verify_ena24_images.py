
import json
from pathlib import Path
from collections import Counter

RAW_DIR = Path("datasets/raw")
JSON_PATH = RAW_DIR / "ena24.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

images = data["images"]
annotations = data["annotations"]

print("Scanning extracted images...")

# Index all extracted images by filename
image_files = [
    p for p in RAW_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
]

file_index = {}
for path in image_files:
    file_index.setdefault(path.name.lower(), []).append(path)

matched = []
missing = []
ambiguous = []

for record in images:
    filename = Path(record["file_name"]).name.lower()
    candidates = file_index.get(filename, [])

    if len(candidates) == 1:
        matched.append((record, candidates[0]))
    elif len(candidates) == 0:
        missing.append(record["file_name"])
    else:
        ambiguous.append((record["file_name"], candidates))

# Check annotation image references
image_ids = {str(img["id"]) for img in images}
annotation_image_ids = {
    str(ann["image_id"]) for ann in annotations
}

orphan_annotations = annotation_image_ids - image_ids

# Check image dimensions and bounding boxes
invalid_boxes = []

for ann in annotations:
    image_record = next(
        (img for img in images
         if str(img["id"]) == str(ann["image_id"])),
        None
    )

    if image_record is None:
        continue

    x, y, w, h = ann["bbox"]
    width = image_record["width"]
    height = image_record["height"]

    if (
        w <= 0 or h <= 0 or
        x < 0 or y < 0 or
        x + w > width + 1 or
        y + h > height + 1
    ):
        invalid_boxes.append(ann["id"])

print("\n========== IMAGE MATCH REPORT ==========")
print("Images in metadata:", len(images))
print("Images found on disk:", len(image_files))
print("Matched metadata images:", len(matched))
print("Missing images:", len(missing))
print("Ambiguous filenames:", len(ambiguous))

print("\n========== ANNOTATION REPORT ==========")
print("Total annotations:", len(annotations))
print("Orphan annotation references:", len(orphan_annotations))
print("Invalid bounding boxes:", len(invalid_boxes))

if missing:
    print("\nFirst 10 missing files:", missing[:10])

if ambiguous:
    print("\nFirst 5 ambiguous filenames:")
    for name, paths in ambiguous[:5]:
        print(name, paths)

print("\nVerification completed.")
