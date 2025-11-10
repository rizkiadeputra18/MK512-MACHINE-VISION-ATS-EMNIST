# =============================================
# EMNIST CLASSIFICATION - HOG + SVM
# =============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix
import cv2
import os

print("=== EMNIST Classification Program ===")

# =============================================
# 1. LOAD DATASET
# =============================================

def load_dataset():
    """Load dataset EMNIST dari file CSV"""
    print("\n1. LOADING DATASET...")
    
    dataset_path = 'data/emnist-letters-train.csv'
    
    if not os.path.exists(dataset_path):
        print(f"ERROR: File '{dataset_path}' tidak ditemukan!")
        print("Pastikan file 'emnist-letters-train.csv' ada di folder 'data/'")
        return None
    
    print("✓ Dataset ditemukan!")
    df = pd.read_csv(dataset_path)
    print(f"Dataset loaded: {df.shape[0]} samples, {df.shape[1]} columns")
    
    return df

# =============================================
# 2. SAMPLING DATA
# =============================================

def sampling_data(df):
    """Sampling data dengan memastikan setiap kelas punya cukup samples"""
    print("\n2. SAMPLING DATA...")
    
    label_col = df.columns[0]
    
    # Cek distribusi kelas
    class_counts = df[label_col].value_counts()
    print("Distribusi kelas:")
    for class_label, count in class_counts.items():
        print(f"  Kelas {class_label}: {count} samples")
    
    # Sampling 50 samples per class untuk testing
    sampled_data = []
    for class_label in range(1, 27):
        class_samples = df[df[label_col] == class_label]
        if len(class_samples) >= 50:  # Kurangi jadi 50 per kelas
            sampled_class = class_samples.sample(n=50, random_state=42)
            sampled_data.append(sampled_class)
        else:
            print(f"  Kelas {class_label} hanya punya {len(class_samples)} samples")
    
    sampled_df = pd.concat(sampled_data, ignore_index=True)
    print(f"Sampling completed: {len(sampled_df)} total samples")
    print(f"Classes: {sampled_df[label_col].nunique()}")
    
    return sampled_df

# =============================================
# 3. PREPROCESSING
# =============================================

def preprocess_data(sampled_df):
    """Preprocessing: reshape dan normalisasi"""
    print("\n3. PREPROCESSING DATA...")
    
    label_col = sampled_df.columns[0]
    
    labels = sampled_df[label_col].values
    pixels = sampled_df.iloc[:, 1:].values
    
    images = pixels.reshape(-1, 28, 28)
    images = images.astype(np.float32) / 255.0
    
    print(f"Preprocessing completed:")
    print(f"Images shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Unique labels: {np.unique(labels)}")
    
    return images, labels

# =============================================
# 4. HOG FEATURE EXTRACTION
# =============================================

def extract_hog_features(images):
    """Ekstrak fitur HOG menggunakan OpenCV"""
    print("\n4. HOG FEATURE EXTRACTION...")
    
    hog = cv2.HOGDescriptor(
        _winSize=(28, 28),
        _blockSize=(14, 14),
        _blockStride=(7, 7),
        _cellSize=(7, 7),
        _nbins=9
    )
    
    features = []
    for i, img in enumerate(images):
        img_uint8 = (img * 255).astype(np.uint8)
        hog_feature = hog.compute(img_uint8)
        features.append(hog_feature.flatten())
        
        if (i + 1) % 100 == 0:
            print(f"Processed {i+1}/{len(images)} images")
    
    features = np.array(features)
    print(f"HOG features extracted: {features.shape}")
    
    return features

# =============================================
# 5. SVM CLASSIFICATION DENGAN LOOCV
# =============================================

def svm_loocv_evaluation(features, labels):
    """SVM classification dengan LOOCV evaluation"""
    print("\n5. SVM CLASSIFICATION WITH LOOCV...")
    
    # Pastikan ada cukup kelas dalam data
    unique_classes = np.unique(labels)
    print(f"Jumlah kelas dalam data: {len(unique_classes)}")
    print(f"Kelas: {unique_classes}")
    
    if len(unique_classes) < 2:
        print("ERROR: Data hanya punya 1 kelas, tidak bisa training SVM")
        return np.array([]), np.array([])
    
    # Gunakan semua data (sudah dikurangi jadi 50 per kelas)
    print(f"Menggunakan {len(features)} samples untuk LOOCV")
    
    svm = SVC(kernel='rbf', C=1.0, random_state=42)
    
    # LOOCV evaluation
    loo = LeaveOneOut()
    true_labels = []
    pred_labels = []
    
    for i, (train_idx, test_idx) in enumerate(loo.split(features)):
        X_train, X_test = features[train_idx], features[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]
        
        # Pastikan data training punya minimal 2 kelas
        if len(np.unique(y_train)) < 2:
            continue
            
        svm.fit(X_train, y_train)
        pred = svm.predict(X_test)
        
        true_labels.append(y_test[0])
        pred_labels.append(pred[0])
        
        if (i + 1) % 50 == 0:
            print(f"Completed {i+1}/{len(features)} iterations")
    
    return np.array(true_labels), np.array(pred_labels)

# =============================================
# 6. EVALUATION METRICS
# =============================================

def calculate_metrics(true_labels, pred_labels):
    """Hitung accuracy, precision, F1-score, dan confusion matrix"""
    print("\n6. CALCULATING METRICS...")
    
    if len(true_labels) == 0:
        print("Tidak ada data untuk dihitung metrics")
        return 0, 0, 0, np.array([])
    
    accuracy = accuracy_score(true_labels, pred_labels)
    precision = precision_score(true_labels, pred_labels, average='macro', zero_division=0)
    f1 = f1_score(true_labels, pred_labels, average='macro', zero_division=0)
    cm = confusion_matrix(true_labels, pred_labels)
    
    print("Metrics calculated:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    return accuracy, precision, f1, cm

# =============================================
# 7. VISUALIZATION
# =============================================

def visualize_results(true_labels, pred_labels, cm, images):
    """Visualisasi hasil: sample images dan confusion matrix"""
    print("\n7. VISUALIZING RESULTS...")
    
    # Buat folder results jika belum ada
    os.makedirs('results', exist_ok=True)
    
    if len(true_labels) == 0:
        print("Tidak ada data untuk divisualisasikan")
        return
    
    # Sample images
    plt.figure(figsize=(12, 5))
    for i in range(min(6, len(images))):
        plt.subplot(2, 3, i+1)
        plt.imshow(images[i], cmap='gray')
        plt.title(f'True: {true_labels[i]}, Pred: {pred_labels[i]}')
        plt.axis('off')
    plt.suptitle('Sample Predictions - EMNIST Letters')
    plt.tight_layout()
    plt.savefig('results/sample_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Confusion matrix
    if cm.size > 0:
        plt.figure(figsize=(10, 8))
        plt.imshow(cm, cmap='Blues')
        
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, f'{cm[i, j]}', 
                        ha='center', va='center', 
                        color='white' if cm[i, j] > cm.max()/2 else 'black')
        
        plt.title('Confusion Matrix - EMNIST Letters Classification')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.colorbar()
        plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()

# =============================================
# 8. SAVE RESULTS
# =============================================

def save_results(accuracy, precision, f1, cm):
    """Simpan hasil ke file"""
    print("\n8. SAVING RESULTS...")
    
    with open('results/classification_results.txt', 'w') as f:
        f.write("EMNIST CLASSIFICATION RESULTS\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("DATASET INFO:\n")
        f.write("-" * 20 + "\n")
        f.write("- Dataset: EMNIST Letters\n")
        f.write("- Samples per class: 50\n")
        f.write("- Total Classes: 26\n\n")
        
        f.write("MODEL PARAMETERS:\n")
        f.write("-" * 20 + "\n")
        f.write("HOG Parameters:\n")
        f.write("  - winSize: (28,28)\n")
        f.write("  - blockSize: (14,14)\n")
        f.write("  - blockStride: (7,7)\n")
        f.write("  - cellSize: (7,7)\n")
        f.write("  - nbins: 9\n\n")
        
        f.write("SVM Parameters:\n")
        f.write("  - kernel: rbf\n")
        f.write("  - C: 1.0\n")
        f.write("  - gamma: scale\n\n")
        
        f.write("EVALUATION METHOD:\n")
        f.write("-" * 20 + "\n")
        f.write("- Leave-One-Out Cross Validation (LOOCV)\n\n")
        
        f.write("RESULTS:\n")
        f.write("-" * 20 + "\n")
        f.write(f"Accuracy:  {accuracy:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"F1-Score:  {f1:.4f}\n")
    
    print("Results saved to 'results/classification_results.txt'")

# =============================================
# MAIN PROGRAM
# =============================================

def main():
    """Program utama"""
    print("Starting EMNIST Classification...")
    
    df = load_dataset()
    if df is None:
        return
    
    sampled_df = sampling_data(df)
    images, labels = preprocess_data(sampled_df)
    features = extract_hog_features(images)
    true_labels, pred_labels = svm_loocv_evaluation(features, labels)
    accuracy, precision, f1, cm = calculate_metrics(true_labels, pred_labels)
    visualize_results(true_labels, pred_labels, cm, images)
    save_results(accuracy, precision, f1, cm)
    
    print("\n" + "=" * 50)
    print("PROGRAM COMPLETED SUCCESSFULLY!")
    print("=" * 50)

if __name__ == "__main__":
    main()