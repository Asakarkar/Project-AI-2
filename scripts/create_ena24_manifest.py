
import json
import csv
from pathlib import Path

RAW_DIR = Path("datasets/raw")
JSON_PATH = RAW_DIR / "ena24.json"
OUTPUT_PATH = Path("datasets/processed/ena24_manifest.csv")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# Index extracted files by filename
file_index = {}

for path in RAW_DIR.rglob("*"):
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
        file_index.setdefault(path.name.lower(), []).append(path)

# Map category IDs to names
categories = {
    str(c["id"]): c["name"]
    for c in data["categories"]
}

# Group annotations by image
annotations_by_image = {}

for ann in data["annotations"]:
    image_id = str(ann["image_id"])
    annotations_by_image.setdefault(image_id, []).append(ann)

rows = []

for image in data["images"]:
    filename = Path(image["file_name"]).name.lower()
    candidates = file_index.get(filename, [])

    # Skip missing or ambiguous files
    if len(candidates) != 1:
        continue

    image_id = str(image["id"])

    for ann in annotations_by_image.get(image_id, []):
        rows.append({
            "image_id": image_id,
            "file_name": image["file_name"],
            "image_path": str(candidates[0]),
            "width": image["width"],
            "height": image["height"],
            "category_id": ann["category_id"],
            "category_name": categories.get(
                str(ann["category_id"]), "Unknown"
            ),
            "bbox_x": ann["bbox"][0],
            "bbox_y": ann["bbox"][1],
            "bbox_width": ann["bbox"][2],
            "bbox_height": ann["bbox"][3]
        })

fields = [
    "image_id", "file_name", "image_path",
    "width", "height", "category_id",
    "category_name", "bbox_x", "bbox_y",
    "bbox_width", "bbox_height"
]

with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

matched_images = sum(
    1 for image in data["images"]
    if len(file_index.get(
        Path(image["file_name"]).name.lower(), []
    )) == 1
)

print("Manifest created successfully!")
print("Matched images:", matched_images)
print("Annotations in manifest:", len(rows))
print("Output:", OUTPUT_PATH)
