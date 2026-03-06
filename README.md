# Document Classification (RVL-CDIP)

Classify document images into 16 types (letter, form, invoice, etc.) using EfficientNet-B0 and the RVL-CDIP dataset.

## Setup

```bash
cd "Doc Rec"
pip install -r requirements.txt
```

Optional: run `python check_gpu.py` to verify GPU/CUDA before training.

## Pipeline

Run in order:

| Step | Command | Output |
|------|---------|--------|
| 1. Download data | `python download_data.py` | `data/raw/` (36k images from Hugging Face) |
| 2. Preprocess | `python preprocessing.py` | `data/processed/train`, `val`, `test` |
| 3. Train | `python train_classifier.py` | `models/efficientnet_b0_*.h5`, `results/` |
| 4. Evaluate | `python evaluate.py` | Metrics and plots in `results/` |

## Config

Edit `config.py` to change:

- **Paths** – `DATA_DIR`, `MODELS_DIR`, etc. (default: under project folder).
- **Training** – `BATCH_SIZE`, `EPOCHS`, `FAST_TRAIN` (set `True` for quick runs).
- **Preprocessing** – `DESKEW_ENABLED`, `DENOISE_ENABLED`, `ADAPTIVE_THRESHOLD_ENABLED`.

## Project layout

```
Doc Rec/
  config.py           # Settings
  download_data.py    # Fetch RVL-CDIP from Hugging Face
  preprocessing.py   # Split + preprocess (multiprocessing)
  train_classifier.py # Train EfficientNet-B0
  evaluate.py        # Evaluate + optional late fusion
  check_gpu.py       # Check CUDA/GPU
  requirements.txt
  data/              # Created by scripts (gitignored)
  models/            # Saved models (gitignored)
  results/           # Plots and metrics (gitignored)
```

## License

RVL-CDIP data has its own terms; see dataset source. Code in this repo is for reference use.
