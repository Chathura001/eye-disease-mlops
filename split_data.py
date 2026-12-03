import os
import shutil
import random

RAW_DIR = "raw_data"
BASE_DIR = "data"
SPLIT_RATIO = 0.8  # 80% for training, 20% for testing/validation

random.seed(42)

classes = [d for d in os.listdir(RAW_DIR) if os.path.isdir(os.path.join(RAW_DIR, d))]

for cls in classes:
    src_folder = os.path.join(RAW_DIR, cls)
    images = [f for f in os.listdir(src_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    random.shuffle(images)

    split_idx = int(len(images) * SPLIT_RATIO)
    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]

    for split_name, split_list in [("train", train_imgs), ("val", val_imgs)]:
        dest_folder = os.path.join(BASE_DIR, split_name, cls)
        os.makedirs(dest_folder, exist_ok=True)
        for img in split_list:
            shutil.copy2(os.path.join(src_folder, img), os.path.join(dest_folder, img))

    print(f"{cls}: {len(train_imgs)} train, {len(val_imgs)} val")