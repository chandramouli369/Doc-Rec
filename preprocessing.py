import os
import random
import shutil
from multiprocessing import Pool, cpu_count
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import config

_num_cores = cpu_count() or 4
NUM_WORKERS = max(1, min(_num_cores - 2, 6))


def deskew_image(image):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 2:
        return image
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) > 0.5:
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated
    return image


def denoise_image(image):
    if len(image.shape) == 3:
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
    return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)


def adaptive_threshold(image):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    if len(image.shape) == 3:
        adaptive = cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR)
    return adaptive


def resize_image(image, target_size):
    h, w = image.shape[:2]
    target_h, target_w = target_size
    scale = min(target_h / h, target_w / w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if len(image.shape) == 3:
        padded = np.zeros((target_h, target_w, 3), dtype=resized.dtype)
    else:
        padded = np.zeros((target_h, target_w), dtype=resized.dtype)
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2
    padded[top : top + new_h, left : left + new_w] = resized
    return padded


def preprocess_image(image_path, output_path):
    image = cv2.imread(str(image_path))
    if image is None:
        return False
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return False
    if config.DESKEW_ENABLED:
        image = deskew_image(image)
    if config.DENOISE_ENABLED:
        image = denoise_image(image)
    if config.ADAPTIVE_THRESHOLD_ENABLED:
        image = adaptive_threshold(image)
    image = resize_image(image, config.IMAGE_SIZE)
    cv2.imwrite(str(output_path), image)
    return True


def _process_one(args):
    src_path, dst_path = args
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    return preprocess_image(src_path, dst_path)


def split_dataset():
    print("Splitting dataset...")
    class_dirs = [d for d in os.listdir(config.RAW_DATA_DIR) if os.path.isdir(os.path.join(config.RAW_DATA_DIR, d))]
    for class_dir in class_dirs:
        class_path = os.path.join(config.RAW_DATA_DIR, class_dir)
        images = [f for f in os.listdir(class_path) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        if not images:
            continue
        random.seed(42)
        shuffled = list(images)
        random.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * config.TRAIN_SPLIT)
        n_val = int(n * config.VAL_SPLIT)
        train_files = shuffled[:n_train]
        val_files = shuffled[n_train : n_train + n_val]
        test_files = shuffled[n_train + n_val :]
        for split_name, files in [("train", train_files), ("val", val_files), ("test", test_files)]:
            split_dir = os.path.join(config.PROCESSED_DATA_DIR, split_name, class_dir)
            os.makedirs(split_dir, exist_ok=True)
            for img_file in files:
                shutil.copy2(os.path.join(class_path, img_file), os.path.join(split_dir, img_file))


def process_dataset():
    print("Starting preprocessing pipeline...")
    print("=" * 50)
    if not os.path.exists(os.path.join(config.PROCESSED_DATA_DIR, "train")):
        split_dataset()
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(config.PROCESSED_DATA_DIR, split)
        if not os.path.exists(split_dir):
            continue
        tasks = []
        for class_dir in os.listdir(split_dir):
            class_path = os.path.join(split_dir, class_dir)
            if not os.path.isdir(class_path):
                continue
            for img_file in os.listdir(class_path):
                if img_file.lower().endswith((".png", ".jpg", ".jpeg")):
                    src = os.path.join(split_dir, class_dir, img_file)
                    dst = os.path.join(config.PROCESSED_DATA_DIR, split, class_dir, img_file)
                    tasks.append((src, dst))
        if not tasks:
            continue
        print(f"\nProcessing {split} set ({len(tasks)} images) with {NUM_WORKERS} workers...")
        chunksize = max(1, len(tasks) // (NUM_WORKERS * 4))
        with Pool(NUM_WORKERS) as pool:
            results = list(tqdm(pool.imap(_process_one, tasks, chunksize=chunksize), total=len(tasks), desc=f"Processing {split}", unit="img"))
        failed = sum(1 for r in results if not r)
        if failed:
            print(f"  Warning: {failed} images failed to process.")
    print("\nPreprocessing complete!")
    print(f"Processed images saved to: {config.PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    process_dataset()
