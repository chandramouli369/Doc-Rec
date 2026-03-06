from pathlib import Path
from tqdm import tqdm
import config

DATA_DIR = Path(config.DATA_DIR)
RAW_DATA_DIR = DATA_DIR / "raw"
NUM_IMAGES = getattr(config, "TOTAL_IMAGES", 36000)
CLASS_NAMES = getattr(config, "CLASS_NAMES", [])
HF_DATASET = "kiramai10/rvl-cdip"
HF_CLASS_NAMES = [
    "advertisement", "budget", "email", "file folder", "form", "handwritten",
    "invoice", "letter", "memo", "news article", "presentation", "questionnaire",
    "resume", "scientific publication", "scientific report", "specification",
]


def ensure_data_dirs():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in CLASS_NAMES:
        (RAW_DATA_DIR / name).mkdir(exist_ok=True)
    print(f"Data directory: {DATA_DIR.resolve()}")
    print(f"Raw images:     {RAW_DATA_DIR.resolve()}")


def stream_and_save_rvl_cdip(num_images=NUM_IMAGES, split="train", use_streaming=True):
    from datasets import load_dataset

    ensure_data_dirs()
    target_per_class = num_images // len(HF_CLASS_NAMES)
    saved_per_class = {i: 0 for i in range(len(HF_CLASS_NAMES))}
    total_saved = 0

    print(f"Loading from Hugging Face: {HF_DATASET} (split={split}, streaming={use_streaming})")
    print(f"Target: {num_images} images ({target_per_class} per class)\n")

    try:
        ds = load_dataset(HF_DATASET, split=split, streaming=use_streaming)
    except Exception as e:
        print(f"Streaming failed: {e}\nTrying non-streaming...")
        use_streaming = False
        ds = load_dataset(HF_DATASET, split=split, streaming=False)

    pbar = tqdm(total=num_images, unit="img", desc="Saving images")
    for example in ds:
        if total_saved >= num_images:
            break
        label = int(example["label"])
        if label < 0 or label >= len(HF_CLASS_NAMES):
            continue
        if saved_per_class[label] >= target_per_class:
            continue
        class_name = HF_CLASS_NAMES[label]
        saved_per_class[label] += 1
        total_saved += 1
        out_dir = RAW_DATA_DIR / class_name
        out_path = out_dir / f"{class_name}_{saved_per_class[label]:05d}.png"
        img = example.get("image")
        if img is not None:
            try:
                img.save(out_path)
            except Exception as e:
                pbar.write(f"Skip corrupt image: {e}")
                saved_per_class[label] -= 1
                total_saved -= 1
        pbar.update(1)
    pbar.close()
    print(f"\nSaved {total_saved} images to {RAW_DATA_DIR}")
    for i, name in enumerate(HF_CLASS_NAMES):
        print(f"  {name}: {saved_per_class[i]}")
    return total_saved


def download_rvl_cdip():
    print("RVL-CDIP from Hugging Face")
    print("=" * 50)
    print(f"Target directory: {DATA_DIR.resolve()}")
    print(f"Raw images:       {RAW_DATA_DIR.resolve()}")
    print(f"Dataset:          {HF_DATASET}")
    print(f"Sample size:      {NUM_IMAGES} images\n")

    existing = list(RAW_DATA_DIR.iterdir()) if RAW_DATA_DIR.exists() else []
    if existing:
        subdirs = [d for d in RAW_DATA_DIR.iterdir() if d.is_dir()]
        total_files = sum(1 for d in subdirs for _ in d.iterdir())
        if total_files >= NUM_IMAGES * 0.9:
            print(f"Dataset already present at {RAW_DATA_DIR} (~{total_files} images)")
            if input("Download and resample anyway? (y/n): ").strip().lower() != "y":
                return

    stream_and_save_rvl_cdip(num_images=NUM_IMAGES, split="train", use_streaming=True)


if __name__ == "__main__":
    download_rvl_cdip()
