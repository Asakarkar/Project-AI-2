
import json
from pathlib import Path
from collections import Counter

# Update this if your JSON has a different name/location
JSON_PATH = Path("datasets/raw/ena24.json")

if not JSON_PATH.exists():
    raise FileNotFoundError(f"Metadata not found: {JSON_PATH}")

with open(JSON_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

images = data.get("images", [])
annotations = data.get("annotations", [])
categories = data.get("categories", [])

print("\n========== ENA24 DATASET REPORT ==========")

print("Metadata keys:", list(data.keys()))
print("Total images:", len(images))
print("Total annotations:", len(annotations))
print("Total categories:", len(categories))

print("\n========== ANIMAL CATEGORIES ==========")

category_map = {
    category["id"]: category["name"]
    for category in categories
}

for category in categories:
    print(f'{category["id"]}: {category["name"]}')

print("\n========== ANNOTATION DISTRIBUTION ==========")

counts = Counter(
    annotation.get("category_id")
    for annotation in annotations
)

for category_id, count in counts.items():
    name = category_map.get(category_id, "Unknown")
    print(f"{name}: {count}")

print("\n========== FIRST IMAGE RECORD ==========")

if images:
    print(json.dumps(images[0], indent=4))

print("\n========== FIRST ANNOTATION ==========")

if annotations:
    print(json.dumps(annotations[0], indent=4))

print("\n========== IMAGE FIELD NAMES ==========")

if images:
    print(list(images[0].keys()))

print("\n========== INSPECTION COMPLETE ==========")
