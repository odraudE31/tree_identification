import cv2
import os

# paths
img_dir = "/home/eduardo/Downloads/Klabin/dataset/images/Acesso-Mirante-3-18-2025-orthophoto"   # folder with orthophotos
label_dir = "/home/eduardo/Downloads/Klabin/dataset/labels/Acesso-Mirante-3-18-2025-orthophoto_clean"  # folder with YOLO txt label files
out_dir = "/home/eduardo/Downloads/Klabin/dataset/see_labels"     # folder to save images with bounding boxes

os.makedirs(out_dir, exist_ok=True)

for label_file in os.listdir(label_dir):
    if not label_file.endswith(".txt"):
        continue
    
    # corresponding image name (same prefix, extension can be .jpg/.png)
    base_name = os.path.splitext(label_file)[0]
    img_path = os.path.join(img_dir, base_name + ".jpg")
    if not os.path.exists(img_path):
        img_path = os.path.join(img_dir, base_name + ".png")
    if not os.path.exists(img_path):
        print(f"Image for {label_file} not found")
        continue

    # load image
    img = cv2.imread(img_path)
    h, w, _ = img.shape

    # read labels
    with open(os.path.join(label_dir, label_file), "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls, x_center, y_center, bw, bh = map(float, parts)

            # convert YOLO -> absolute coordinates
            x_center, y_center, bw, bh = x_center * w, y_center * h, bw * w, bh * h
            x1 = int(x_center - bw / 2)
            y1 = int(y_center - bh / 2)
            x2 = int(x_center + bw / 2)
            y2 = int(y_center + bh / 2)

            # draw bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, str(int(cls)), (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.6, (0, 255, 0), 2)

    # save output
    cv2.imwrite(os.path.join(out_dir, base_name + "_boxed.jpg"), img)

print("Process finished! Check the 'see_labels' folder.")
