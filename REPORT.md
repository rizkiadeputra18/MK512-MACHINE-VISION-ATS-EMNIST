LAPORAN HASIL PROGRAM EMNIST CLASSIFICATION

HASIL UTAMA:
✅ Accuracy: 83.77%
✅ Precision: 84.18% 
✅ F1-Score: 83.86%

DATA YANG DIGUNAKAN:
• Dataset: EMNIST Letters (Huruf A-Z)
• Total sample: 1,300 gambar
• Jumlah kelas: 26 huruf
• Sample per kelas: 50 gambar

METODE:
• Ekstraksi fitur: HOG (Histogram of Oriented Gradients)
• Klasifikasi: SVM (Support Vector Machine) 
• Evaluasi: LOOCV (Leave-One-Out Cross Validation)

PROSES YANG BERHASIL:
1. Load dataset EMNIST ✓
2. Sampling data 50 per kelas ✓
3. Ekstraksi fitur HOG ✓
4. Training SVM dengan LOOCV ✓
5. Hitung metrics evaluasi ✓
6. Visualisasi hasil ✓
7. Simpan hasil ke file ✓

KESIMPULAN:
Program berhasil mencapai accuracy 83.77% dalam mengklasifikasikan 26 huruf tulisan tangan menggunakan metode HOG + SVM.

File output yang dihasilkan:
• sample_predictions.png
• confusion_matrix.png  
• classification_results.txt
