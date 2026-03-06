"""
Evaluation with late fusion: CNN probabilities + TF-IDF + Linear SVM on OCR text
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import json
import config

def load_cnn_predictions():
    """Load CNN model and get predictions"""
    print("Loading CNN model and generating predictions...")
    
    # Load model
    model_path = os.path.join(config.MODELS_DIR, 'efficientnet_b0_best.h5')
    if not os.path.exists(model_path):
        model_path = os.path.join(config.MODELS_DIR, 'efficientnet_b0_final.h5')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError("CNN model not found. Please train the model first.")
    
    model = keras.models.load_model(model_path)
    
    # Create test generator
    test_datagen = ImageDataGenerator(rescale=1./255)
    test_gen = test_datagen.flow_from_directory(
        os.path.join(config.PROCESSED_DATA_DIR, 'test'),
        target_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    # Get predictions
    test_gen.reset()
    cnn_probs = model.predict(test_gen, verbose=1)
    cnn_preds = np.argmax(cnn_probs, axis=1)
    
    # Get true labels
    y_true = test_gen.classes
    class_names = list(test_gen.class_indices.keys())
    
    return cnn_probs, cnn_preds, y_true, class_names, test_gen

def load_ocr_features():
    """Load OCR text features"""
    print("Loading OCR features...")
    
    ocr_path = os.path.join(config.OCR_DATA_DIR, 'ocr_test.csv')
    if not os.path.exists(ocr_path):
        # Try loading from main OCR file
        ocr_path = os.path.join(config.OCR_DATA_DIR, 'ocr_results.csv')
        if os.path.exists(ocr_path):
            df = pd.read_csv(ocr_path)
            df = df[df['split'] == 'test']
        else:
            raise FileNotFoundError("OCR data not found. Please run OCR extraction first.")
    else:
        df = pd.read_csv(ocr_path)
    
    # Sort by image path to match CNN predictions order
    # This assumes the same order as test generator
    df = df.sort_values(['class', 'image_file']).reset_index(drop=True)
    
    return df['ocr_text'].fillna('').values, df['class'].values

def train_tfidf_svm(ocr_texts_train, y_train, ocr_texts_test):
    """Train TF-IDF + Linear SVM on OCR text"""
    print("Training TF-IDF + Linear SVM on OCR text...")
    
    # Vectorize text
    vectorizer = TfidfVectorizer(
        max_features=config.TFIDF_MAX_FEATURES,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )
    
    X_train_tfidf = vectorizer.fit_transform(ocr_texts_train)
    X_test_tfidf = vectorizer.transform(ocr_texts_test)
    
    # Train SVM
    svm = LinearSVC(C=config.SVM_C, random_state=42, max_iter=10000)
    svm.fit(X_train_tfidf, y_train)
    
    # Get predictions and probabilities (using decision function)
    svm_preds = svm.predict(X_test_tfidf)
    svm_scores = svm.decision_function(X_test_tfidf)
    
    # Convert scores to probabilities (softmax)
    svm_probs = np.exp(svm_scores - np.max(svm_scores, axis=1, keepdims=True))
    svm_probs = svm_probs / np.sum(svm_probs, axis=1, keepdims=True)
    
    return svm_probs, svm_preds, vectorizer, svm

def late_fusion(cnn_probs, svm_probs, weights=[0.7, 0.3]):
    """Combine CNN and SVM predictions using weighted fusion"""
    # Normalize probabilities
    cnn_probs_norm = cnn_probs / (np.sum(cnn_probs, axis=1, keepdims=True) + 1e-10)
    svm_probs_norm = svm_probs / (np.sum(svm_probs, axis=1, keepdims=True) + 1e-10)
    
    # Weighted combination
    fused_probs = weights[0] * cnn_probs_norm + weights[1] * svm_probs_norm
    fused_preds = np.argmax(fused_probs, axis=1)
    
    return fused_probs, fused_preds

def evaluate_late_fusion():
    """Main evaluation function with late fusion"""
    print("Evaluating with Late Fusion...")
    print("=" * 50)
    
    # Load CNN predictions
    cnn_probs, cnn_preds, y_true, class_names, test_gen = load_cnn_predictions()
    
    # Load OCR features
    ocr_texts_test, _ = load_ocr_features()
    
    # Need OCR texts for training too
    print("Loading training OCR data...")
    ocr_train_path = os.path.join(config.OCR_DATA_DIR, 'ocr_train.csv')
    if not os.path.exists(ocr_train_path):
        ocr_path = os.path.join(config.OCR_DATA_DIR, 'ocr_results.csv')
        if os.path.exists(ocr_path):
            df = pd.read_csv(ocr_path)
            df_train = df[df['split'] == 'train']
        else:
            raise FileNotFoundError("Training OCR data not found.")
    else:
        df_train = pd.read_csv(ocr_train_path)
    
    # Encode labels
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(df_train['class'].values)
    y_test_encoded = le.transform(test_gen.classes)
    
    # Train TF-IDF + SVM
    svm_probs, svm_preds, vectorizer, svm = train_tfidf_svm(
        df_train['ocr_text'].fillna('').values,
        y_train_encoded,
        ocr_texts_test
    )
    
    # Evaluate individual models
    print("\n" + "=" * 50)
    print("Individual Model Performance:")
    print("=" * 50)
    
    cnn_accuracy = accuracy_score(y_true, cnn_preds)
    cnn_f1 = f1_score(y_true, cnn_preds, average='macro')
    print(f"\nCNN (EfficientNet-B0):")
    print(f"  Accuracy: {cnn_accuracy:.4f} ({cnn_accuracy*100:.2f}%)")
    print(f"  Macro F1: {cnn_f1:.4f}")
    
    svm_accuracy = accuracy_score(y_true, svm_preds)
    svm_f1 = f1_score(y_true, svm_preds, average='macro')
    print(f"\nSVM (TF-IDF on OCR):")
    print(f"  Accuracy: {svm_accuracy:.4f} ({svm_accuracy*100:.2f}%)")
    print(f"  Macro F1: {svm_f1:.4f}")
    
    # Late fusion
    print("\n" + "=" * 50)
    print("Late Fusion Performance:")
    print("=" * 50)
    
    fused_probs, fused_preds = late_fusion(cnn_probs, svm_probs, weights=[0.7, 0.3])
    
    fused_accuracy = accuracy_score(y_true, fused_preds)
    fused_f1 = f1_score(y_true, fused_preds, average='macro')
    
    print(f"\nLate Fusion (CNN 70% + SVM 30%):")
    print(f"  Accuracy: {fused_accuracy:.4f} ({fused_accuracy*100:.2f}%)")
    print(f"  Macro F1: {fused_f1:.4f}")
    
    # Improvement
    improvement_acc = fused_accuracy - cnn_accuracy
    improvement_f1 = fused_f1 - cnn_f1
    print(f"\nImprovement over CNN:")
    print(f"  Accuracy: +{improvement_acc:.4f} ({improvement_acc*100:.2f}%)")
    print(f"  Macro F1: +{improvement_f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_true, fused_preds)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Late Fusion')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'confusion_matrix_fusion.png'), dpi=300)
    print(f"\nConfusion matrix saved to: {os.path.join(config.RESULTS_DIR, 'confusion_matrix_fusion.png')}")
    
    # Classification report
    report = classification_report(y_true, fused_preds, target_names=class_names, output_dict=True)
    print("\nClassification Report:")
    print(classification_report(y_true, fused_preds, target_names=class_names))
    
    # Save results
    results = {
        'cnn_accuracy': float(cnn_accuracy),
        'cnn_macro_f1': float(cnn_f1),
        'svm_accuracy': float(svm_accuracy),
        'svm_macro_f1': float(svm_f1),
        'fused_accuracy': float(fused_accuracy),
        'fused_macro_f1': float(fused_f1),
        'improvement_accuracy': float(improvement_acc),
        'improvement_f1': float(improvement_f1),
        'class_names': class_names
    }
    
    with open(os.path.join(config.RESULTS_DIR, 'late_fusion_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {os.path.join(config.RESULTS_DIR, 'late_fusion_results.json')}")
    
    # Analyze hard classes (letter vs memo, form vs questionnaire)
    print("\n" + "=" * 50)
    print("Analyzing Hard-to-Separate Classes:")
    print("=" * 50)
    
    hard_pairs = [
        ('letter', 'memo'),
        ('form', 'questionnaire')
    ]
    
    for class1, class2 in hard_pairs:
        if class1 in class_names and class2 in class_names:
            idx1 = class_names.index(class1)
            idx2 = class_names.index(class2)
            
            # Get misclassifications
            mask1 = (y_true == idx1)
            mask2 = (y_true == idx2)
            
            cnn_misroutes_1 = np.sum((cnn_preds[mask1] == idx2))
            cnn_misroutes_2 = np.sum((cnn_preds[mask2] == idx1))
            cnn_total_misroutes = cnn_misroutes_1 + cnn_misroutes_2
            
            fused_misroutes_1 = np.sum((fused_preds[mask1] == idx2))
            fused_misroutes_2 = np.sum((fused_preds[mask2] == idx1))
            fused_total_misroutes = fused_misroutes_1 + fused_misroutes_2
            
            reduction = cnn_total_misroutes - fused_total_misroutes
            reduction_pct = (reduction / cnn_total_misroutes * 100) if cnn_total_misroutes > 0 else 0
            
            print(f"\n{class1} vs {class2}:")
            print(f"  CNN misroutes: {cnn_total_misroutes}")
            print(f"  Fusion misroutes: {fused_total_misroutes}")
            print(f"  Reduction: {reduction} ({reduction_pct:.1f}%)")

if __name__ == "__main__":
    evaluate_late_fusion()
