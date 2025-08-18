# This script cleans YOLO label files by removing bounding boxes that are completely outside the image
# and clamping boxes that are partially outside so that all coordinates are within the image boundaries.
# It saves the cleaned label files to a new directory. Update the IMAGES_DIR, LABELS_DIR, and OUTPUT_LABELS_DIR paths as needed.

import os
from PIL import Image
import shutil

# Paths
IMAGES_DIR = "/home/eduardo/Downloads/Klabin/dataset/images/Acesso-Mirante-3-18-2025-orthophoto"
LABELS_DIR = "/home/eduardo/Downloads/Klabin/dataset/labels/Acesso-Mirante-3-18-2025-orthophoto"
OUTPUT_LABELS_DIR = "/home/eduardo/Downloads/Klabin/dataset/labels/Acesso-Mirante-3-18-2025-orthophoto_clean"
os.makedirs(OUTPUT_LABELS_DIR, exist_ok=True)

import numpy as np

def get_valid_bbox(img):
    """
    Returns the bounding box (x_min, y_min, x_max, y_max) of the valid (non-zero) area in the image.
    If the image is empty, returns the full image extent.
    """
    gray = img.convert("L")
    arr = np.array(gray, copy=True)
    ys, xs = np.nonzero(arr)
    if len(xs) == 0 or len(ys) == 0:
        return 0, 0, img.width, img.height
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    return x_min, y_min, x_max, y_max

def clamp(value, min_value, max_value):
    # Clamp a value between min_value and max_value
    return max(min_value, min(value, max_value))

def process_label(img_path, label_path, output_path):
    img = Image.open(img_path)
    width, height = img.size
    # Get the valid (non-zero) mask of the image
    gray = img.convert("L")
    arr = np.array(gray, copy=True)
    valid_mask = arr > 0

    with open(label_path, "r") as f:
        lines = f.readlines()

    new_lines = []

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue

        cls, x_center, y_center, w, h = parts
        x_center = float(x_center) * width
        y_center = float(y_center) * height
        w = float(w) * width
        h = float(h) * height

        # Calculate bounding box edges and round to int for indexing
        x_min = int(round(x_center - w / 2))
        x_max = int(round(x_center + w / 2))
        y_min = int(round(y_center - h / 2))
        y_max = int(round(y_center + h / 2))

        # Check if the box is fully inside the image
        if x_min < 0 or y_min < 0 or x_max > width or y_max > height:
            continue

        # Check if all pixels inside the box are valid (non-zero)
        # (y_max and x_max are exclusive for numpy slicing)
        if np.all(valid_mask[y_min:y_max, x_min:x_max]):
            # Convert back to normalized YOLO format
            new_x = (x_min + x_max) / 2 / width
            new_y = (y_min + y_max) / 2 / height
            new_w = (x_max - x_min) / width
            new_h = (y_max - y_min) / height
            # Add the line
            new_lines.append(f"{cls} {new_x:.6f} {new_y:.6f} {new_w:.6f} {new_h:.6f}\n")

    # Save the cleaned label
    with open(output_path, "w") as f:
        f.writelines(new_lines)

# Process all images and labels
for label_file in os.listdir(LABELS_DIR):
    if not label_file.endswith(".txt"):
        continue

    base = os.path.splitext(label_file)[0]

    # Find the corresponding image
    img_file = None
    for ext in [".jpg", ".png", ".jpeg", ".tif"]:
        candidate = os.path.join(IMAGES_DIR, base + ext)
        if os.path.exists(candidate):
            img_file = candidate
            break

    if img_file is None:
        print(f"⚠️ No image for {label_file}, skipping...")
        continue

    output_path = os.path.join(OUTPUT_LABELS_DIR, label_file)
    process_label(img_file, os.path.join(LABELS_DIR, label_file), output_path)

print("✅ Cleaned labels saved in:", OUTPUT_LABELS_DIR)
