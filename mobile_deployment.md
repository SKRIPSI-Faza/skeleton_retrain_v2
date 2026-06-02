# Deployment Skeleton Transformer BISINDO ke Mobile

Catatan pertimbangan untuk porting model real-time ke aplikasi mobile (Android / iOS).

## Ringkasan

Model ini **lebih cocok untuk mobile** dibanding CNN raw video karena:
- Ukuran kecil (629K parameter ≈ 2.5 MB)
- Input ringan (16 × 225 float = 14 KB per inferensi)
- MediaPipe sudah dirancang Google untuk on-device

## Yang Menguntungkan

| Aspek | Keuntungan |
|---|---|
| Ukuran model | 629K parameter (~2.5 MB) — muat di mobile |
| MediaPipe | Sudah dioptimasi untuk mobile (TFLite, GPU delegate) |
| Input ringan | 16 × 225 float per inferensi |
| Tidak butuh GPU besar | Transformer kecil jalan di CPU mobile dengan latensi rendah |

## Yang Perlu Diperhatikan

### 1. Konversi Model PyTorch → Mobile

| Pilihan | Use case |
|---|---|
| **PyTorch Mobile** (`.ptl`) | Paling simpel untuk Android native |
| **ONNX → TFLite** | Cross-platform (Android + iOS), bisa pakai GPU delegate |
| **CoreML** (via ONNX) | Khusus iOS, performa terbaik di Apple silicon |

### 2. Perbedaan Kamera HP vs Webcam Laptop

- **FOV berbeda** — kamera HP biasanya lebih lebar
  - Sudah ter-handle oleh normalisasi relatif bahu (shoulder width sebagai scale)
- **Resolusi** — HP biasanya lebih tinggi
  - Resize ke ~480p untuk hemat baterai dan tetap akurat
- **Orientasi** — eye-level (webcam) vs handheld / di meja (HP) → angle berbeda
  - Uji dengan posisi pemakaian yang sebenarnya

### 3. Framework UI

| Framework | Kecocokan |
|---|---|
| **Flutter** | Bagus — ada plugin MediaPipe & TFLite |
| **React Native** | Oke — setup MediaPipe lebih ribet |
| **Android Native (Kotlin)** | Optimal — MediaPipe Java API langsung |
| **iOS Native (Swift)** | Optimal — MediaPipe iOS support |

## Ekspektasi Realistis

Akurasi di HP **mirip dengan di laptop** (~70–90% per gestur kalau tangan terdeteksi jelas), karena yang menentukan akurasi adalah:
1. Kualitas deteksi MediaPipe (sama di semua platform)
2. Model itself (bobot identik)

Yang **bisa lebih jelek** di HP:
- Pencahayaan tidak terkontrol (outdoor, low-light)
- User memegang HP sendiri → tangan sering ter-crop dari frame
- Kamera depan biasanya lebih buruk dari kamera belakang

## Pipeline Inferensi yang Harus Dipertahankan

Apapun framework yang dipakai, pipeline harus **identik dengan training**:

1. Capture frame dari kamera
2. MediaPipe Holistic → pose (33 × 3) + left hand (21 × 3) + right hand (21 × 3)
3. Flatten ke vektor 225
4. Kumpul 16 frame (buffer atau periodik)
5. **Normalisasi per-sekuens** (CRITICAL):
   - Shoulder width hitung **2D saja** (xy, bukan xyz)
   - Normalisasi **hanya x dan y**, z **dibiarkan mentah**
   - Frame tanpa bahu → fallback standardisasi global per-frame
6. Forward pass model → softmax → argmax

Bug fundamental yang sempat terjadi: normalisasi 3D (ikut z) di realtime membuat distribusi input shifted dari training. Setelah dibetulkan ke normalisasi 2D, akurasi melonjak. Pastikan implementasi mobile mengikuti `normalize_sequence()` di [extract_landmarks.py](../28mei2026/extract_landmarks.py).

## Argumentasi untuk Skripsi

Untuk skripsi, ini bisa diangkat sebagai keunggulan utama skeleton vs CNN raw video:

> "Model ini ringan (~2.5 MB) dan deployable di perangkat mobile, bukan hanya proof-of-concept laboratorium. MediaPipe Holistic berjalan native di mobile dengan dukungan TFLite delegate, sehingga inferensi end-to-end dapat dilakukan on-device tanpa server."

## Langkah Selanjutnya (kalau jadi ke mobile)

1. Export model: `torch.jit.trace` → save `.ptl` atau `.onnx`
2. Buat aplikasi minimal: kamera + MediaPipe + model inferensi + UI label
3. Uji di device target dengan berbagai kondisi pencahayaan & posisi
4. Optimasi: GPU delegate, quantization int8 (kalau perlu lebih cepat)
