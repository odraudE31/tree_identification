import os
import shutil
import random

# Original paths
IMAGES_DIR = "/home/eduardo/Downloads/Klabin/dataset/images"
LABELS_DIR = "/home/eduardo/Downloads/Klabin/dataset/labels"

# New organized dataset path
OUTPUT_DIR = "/home/eduardo/Downloads/Klabin/dataset_clean"
os.makedirs(OUTPUT_DIR, exist_ok=True)

for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

# List of label files
labels = [f for f in os.listdir(LABELS_DIR) if f.endswith(".txt")]
labels.sort()

# Shuffle to randomize dataset
random.shuffle(labels)

n = len(labels)
train_end = int(0.8 * n)
val_end = int(0.9 * n)

splits = {
    "train": labels[:train_end],
    "val": labels[train_end:val_end],
    "test": labels[val_end:]
}

# Rename and copy
counter = 1
for split, files in splits.items():
    for label_file in files:
        # File name without extension
        base = os.path.splitext(label_file)[0]

        # Find the corresponding image (png, jpg, jpeg, tif)
        img_file = None
        for ext in [".jpg", ".png", ".jpeg", ".tif"]:
            if os.path.exists(os.path.join(IMAGES_DIR, base + ext)):
                img_file = base + ext
                break

        if img_file is None:
            print(f"⚠️ No image found for {label_file}, skipping...")
            continue

        # New standardized name
        new_name = f"{counter:06d}"
        counter += 1

        # Copy image
        shutil.copy(
            os.path.join(IMAGES_DIR, img_file),
            os.path.join(OUTPUT_DIR, "images", split, new_name + os.path.splitext(img_file)[1])
        )

        # Copy label
        shutil.copy(
            os.path.join(LABELS_DIR, label_file),
            os.path.join(OUTPUT_DIR, "labels", split, new_name + ".txt")
        )

print("✅ Dataset organized at:", OUTPUT_DIR)
