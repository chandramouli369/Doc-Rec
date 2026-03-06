import os

DATASET_NAME = "RVL-CDIP"
NUM_CLASSES = 16
CLASS_NAMES = [
    "letter", "form", "email", "handwritten", "advertisement",
    "scientific report", "scientific publication", "specification",
    "file folder", "news article", "budget", "invoice",
    "presentation", "questionnaire", "resume", "memo"
]

TOTAL_IMAGES = 36000
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
OCR_DATA_DIR = os.path.join(DATA_DIR, "ocr")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

IMAGE_SIZE = (224, 224)
DESKEW_ENABLED = False
DENOISE_ENABLED = False
ADAPTIVE_THRESHOLD_ENABLED = True

OCR_CONFIDENCE_THRESHOLD = 30
TESSERACT_CONFIG = r"--oem 3 --psm 6"

MODEL_NAME = "efficientnet-b0"
BATCH_SIZE = 32
EPOCHS = 20
EPOCHS_PHASE2 = 10
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 5
FAST_TRAIN = False

USE_LATE_FUSION = True
TFIDF_MAX_FEATURES = 5000
SVM_C = 1.0

for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, OCR_DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    os.makedirs(dir_path, exist_ok=True)
