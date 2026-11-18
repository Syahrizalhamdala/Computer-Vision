# Laporan Praktikum: Implementasi Conditional Generative Adversarial Network (cGAN)

## 1. Judul Praktikum
Implementasi Conditional Generative Adversarial Network (cGAN) pada Dataset MNIST Menggunakan TensorFlow

## 2. Tujuan Praktikum
1. Menjalankan implementasi Conditional GAN (cGAN) berdasarkan kode sumber dari repository GitHub acuan.
2. Memahami arsitektur dan mekanisme kerja Generator, Discriminator, serta conditioning berbasis label pada cGAN.
3. Melakukan training pada dataset MNIST dan menghasilkan citra angka 0–9 secara kondisional.
4. Menganalisis hasil training (loss dan kualitas citra hasil generate).
5. Membandingkan perbedaan metode Vanilla GAN, cGAN, DCGAN, dan WGAN.

## 3. Landasan Teori GAN
Generative Adversarial Network (GAN) adalah model generatif yang terdiri dari dua jaringan saraf yang dilatih secara bersaing (adversarial):
- **Generator (G)**: mempelajari pemetaan dari noise acak `z` (ruang laten) menjadi data sintetis yang menyerupai data asli.
- **Discriminator (D)**: mempelajari membedakan data asli (real) dan data hasil buatan Generator (fake).

Proses training berbentuk permainan *minimax*: Generator berusaha menipu Discriminator agar menganggap data palsu sebagai asli, sedangkan Discriminator berusaha mengklasifikasikan dengan benar. Pada Vanilla GAN, fungsi objektif dasarnya menggunakan Binary Cross-Entropy (BCE) untuk membedakan real/fake. GAN standar menghasilkan sampel berdasarkan distribusi data yang dipelajari **tanpa kondisi kelas yang diberikan secara eksplisit**, sehingga jenis/kategori sampel yang dihasilkan tidak dapat dikendalikan secara langsung.

## 4. Landasan Teori Conditional GAN
Conditional GAN (cGAN) adalah pengembangan GAN dengan menambahkan **informasi kondisi** (misalnya label kelas `y`) pada proses pembangkitan dan diskriminasi. Dengan kondisi tersebut, model dapat diarahkan untuk menghasilkan sampel pada kelas tertentu.

Pada cGAN:
- **Generator** menerima noise `z` dan label kondisi `y`, lalu menghasilkan data `G(z|y)`.
- **Discriminator** menerima data (real/fake) bersama label kondisi `y`, lalu memprediksi apakah pasangan (data, y) valid/asli atau tidak.
- **Generator dan Discriminator sama-sama menerima informasi kondisi/label**.

Pada implementasi ini, label MNIST (0–9) direpresentasikan sebagai vektor one-hot (10 dimensi) dan digunakan sebagai kondisi agar model dapat menghasilkan angka sesuai label yang diminta.

## 5. Penjelasan Arsitektur Generator dan Discriminator
Implementasi mengacu pada `cGAN.py` dari repository acuan (dipertahankan arsitekturnya), dengan penyesuaian minimal kompatibilitas TensorFlow 2.19/Keras 3 (lihat README).

### 5.1 Generator
- **Input**: noise `z` berdimensi 100 dan label one-hot `y` berdimensi 10.
- **Conditioning**: `z` dan `y` digabung (`concatenate`) lalu diproyeksikan dengan `Dense(3*3*512)` dan di-reshape menjadi tensor `3×3×512`.
- **Upsampling** (Conv2DTranspose):
  - `Conv2DTranspose(256, kernel=3, stride=2, padding='valid')` → `BatchNormalization` → `LeakyReLU(0.2)`
  - `Conv2DTranspose(128, kernel=4, stride=2, padding='same')` → `BatchNormalization` → `LeakyReLU(0.2)`
  - `Conv2DTranspose(1, kernel=4, stride=2, padding='same', activation='sigmoid')`
- **Output**: citra grayscale `28×28` dengan nilai [0,1].

### 5.2 Discriminator
- **Input**: citra `X` berukuran `28×28` dan label one-hot `Y` berdimensi 10.
- **Conditioning**: label `Y` diubah menjadi peta spasial `28×28×10` (pada kode asli dengan `reshape+tile`; pada implementasi kompatibel dengan `Reshape+UpSampling2D` ekuivalen) lalu dikonkatenasi dengan citra yang di-reshape menjadi `28×28×1` (menjadi input `28×28×11`).
- **Downsampling** (Conv2D):
  - `Conv2D(128, kernel=4, stride=2, padding='same')`
  - `Conv2D(256, kernel=4, stride=2, padding='same')` → `BatchNormalization` → `LeakyReLU(0.2)`
  - `Conv2D(512, kernel=4, stride=2, padding='same')` → `BatchNormalization` → `LeakyReLU(0.2)`
- **Output**: `Dense(1)` menghasilkan logit real/fake (tanpa sigmoid, karena loss menggunakan `from_logits=True`).

### 5.3 Loss dan Optimizer
- **Loss**: `BinaryCrossentropy(from_logits=True)`.
  - `G_loss`: mendorong `D(G(z,y), y)` agar diklasifikasikan sebagai real (target 1).
  - `D_loss`: real `(x_real,y)` → target 1 dan fake `(x_fake,y)` → target 0.
- **Optimizer**: Adam dengan learning rate `2e-4` untuk Generator dan Discriminator (sesuai kode asli).

## 6. Langkah Implementasi
1. **Persiapan proyek**: membuat folder `Tugas_cGAN/` beserta subfolder `results/`, `models/`, `screenshots/`; menyiapkan `requirements.txt`.
2. **Analisis kode asli**: mempelajari `cGAN.py` dari repository acuan (arsitektur, conditioning, loss, training loop).
3. **Penyesuaian minimal kompatibilitas**: menonaktifkan install TF 2.0 RC1, menggunakan backend Matplotlib non-GUI, serta menyesuaikan pemanggilan layer/operasi agar kompatibel dengan TensorFlow 2.19/Keras 3 di CPU Mac tanpa mengubah arsitektur dan konsep utama (detail di README).
4. **Pembuatan skrip training**: `train.py` dengan parameter `--epochs`, `--log-every`, `--results-dir`, `--models-dir` dan mode CPU (`CUDA_VISIBLE_DEVICES=-1`).
5. **Menjalankan training**: uji awal (epoch kecil) untuk memastikan tidak ada error, lalu menjalankan training yang lebih panjang untuk menghasilkan artefak visualisasi dan model.
6. **Penyimpanan hasil**: gambar asli MNIST, sampel hasil generate per interval, hasil kondisional 0–9, grafik loss, dan model `.keras`.

## 7. Hasil Running Program
Eksperimen dijalankan pada **Python 3.12.7** dengan **TensorFlow 2.19.0** di MacBook (CPU, tanpa GPU NVIDIA). Dataset MNIST berhasil dimuat, model Generator dan Discriminator berhasil dibuat, proses training berjalan, serta loss dicetak ke terminal/log. Selain uji awal beberapa epoch untuk memastikan tidak ada error, dilakukan eksekusi training yang selesai hingga akhir dan menghasilkan artefak berikut.

**Log training aktual (dari `screenshots/training_log.txt`, eksekusi `python -u train.py --epochs 200 --log-every 50`):**
```text
Starting cGAN training: epochs=200, log_every=50, results_dir=results, models_dir=models
epoch: 1; G_loss: 0.611223; D_loss: 1.596709
epoch: 50; G_loss: 0.774106; D_loss: 1.233643
epoch: 100; G_loss: 0.846836; D_loss: 1.106081
epoch: 150; G_loss: 0.912993; D_loss: 1.235938
epoch: 200; G_loss: 0.787154; D_loss: 1.198344
Training selesai. Hasil disimpan di folder results/ dan models/.
```

**Artefak yang dihasilkan (berdasarkan eksekusi program):**
- `results/original_mnist.png`
- `results/generated_images.png`
- `results/generated_digits_0_9.png`
- `results/loss_graph.png`
- `results/generated_epoch_00001.png`, `generated_epoch_00050.png`, `generated_epoch_00100.png`, `generated_epoch_00150.png`, `generated_epoch_00200.png` (sampel progres interval 50)
- `models/generator.keras`, `models/discriminator.keras`
- `screenshots/training_log.txt`

> Catatan: Training GAN bersifat stokastik; hasil (bentuk citra dan nilai loss) dapat berbeda jika dijalankan ulang. Eksekusi terdokumentasi di atas (200 epoch, CPU) bersifat uji/eksperimen awal agar program tuntas dan menghasilkan seluruh artefak; konfigurasi epoch dapat ditingkatkan pada `train.py` (mis. ribuan epoch seperti konfigurasi asli) untuk hasil yang lebih baik.

## 8. Dokumentasi Gambar Hasil Generate
- **Contoh gambar asli dataset MNIST**: `results/original_mnist.png` (sampel 10 citra asli).
- **Hasil gambar yang dihasilkan Generator (akhir)**: `results/generated_images.png` (grid 10 citra dari noise visualisasi dengan label kondisi yang digunakan pada proses visualisasi).
- **Hasil generate berdasarkan label angka 0 sampai 9**: `results/generated_digits_0_9.png` (setiap kolom/posisi merepresentasikan kondisi label 0–9).
- **Grafik loss**: `results/loss_graph.png` (kurva Generator Loss dan Discriminator Loss terhadap epoch/step log).
- **Progres per epoch (sampel)**: `results/generated_epoch_00001.png` s.d. `generated_epoch_00200.png` (interval 50).

## 9. Analisis Hasil Training
Analisis berikut didasarkan pada log dan artefak aktual yang dihasilkan (epoch 1–200, log setiap 50, dari `screenshots/training_log.txt` dan isi folder `results/`):

1. **Kemiripan dengan angka MNIST**: Pada tahap awal (epoch 1–50) hasil generator pada sampel progres masih dominan berupa pola/noise buram dan belum membentuk digit yang jelas. Pada epoch 100–200 mulai tampak struktur goresan yang lebih menyerupai digit MNIST, namun detail dan ketajaman bentuk masih terbatas karena jumlah iterasi training relatif sedikit (200 epoch) dan dijalankan di CPU. Secara umum, kualitas visual cenderung meningkat seiring bertambahnya epoch, tetapi belum setara hasil training jangka panjang.
2. **Kesesuaian label (conditioning 0–9)**: File `results/generated_digits_0_9.png` berisi hasil generate dengan kondisi label 0–9 (satu label per kolom/posisi). Pada tahap training awal ini, pemisahan bentuk antar kelas belum sepenuhnya konsisten/sempurna; hal ini wajar karena model belum lama dilatih. Mekanisme conditioning (label diberikan ke Generator dan Discriminator) sudah berjalan, dan kesesuaian label umumnya membaik jika training dilanjutkan lebih lama.
3. **Perubahan Generator Loss**: Dari log aktual, G_loss bergerak dari **0.611223 (epoch 1)** → **0.774106 (epoch 50)** → **0.846836 (epoch 100)** → **0.912993 (epoch 150)** → **0.787154 (epoch 200)**. Terlihat fluktuasi (naik-turun), yang merupakan perilaku umum pada training GAN karena dinamika adversarial antara G dan D; nilai loss tidak selalu berbanding lurus dengan kualitas visual.
4. **Perubahan Discriminator Loss**: D_loss bergerak dari **1.596709 (epoch 1)** → **1.233643 (epoch 50)** → **1.106081 (epoch 100)** → **1.235938 (epoch 150)** → **1.198344 (epoch 200)**, menurun dari awal lalu berfluktuasi di kisaran ~1.1–1.24, mengindikasikan proses saling adaptasi antara Discriminator dan Generator.
5. **Kendala selama proses training**:
   - **Kompatibilitas versi**: Kode asli ditulis untuk TensorFlow 2.0 RC1; pada TensorFlow 2.19/Keras 3 muncul error `KerasTensor cannot be used as input to a TensorFlow function` saat menggunakan `tf.nn.*`/`tf.reshape`/`tf.tile` langsung pada tensor simbolik serta isu input `tr` (bool) pada BatchNormalization. Diperbaiki secara minimal dengan layer Keras (`BatchNormalization`, `LeakyReLU`, `Reshape`, `UpSampling2D`) dan pengaturan mode `training=` secara eksplisit, tanpa mengubah arsitektur inti dan konsep conditioning.
   - **Keterbatasan komputasi CPU**: Training di MacBook (CPU, tanpa GPU NVIDIA) relatif lambat sehingga eksekusi terdokumentasi dibatasi 200 epoch agar selesai dan menghasilkan seluruh artefak; kualitas visual belum optimal dibandingkan training jangka panjang.
   - **Sifat training GAN**: Nilai loss berosilasi dan tidak selalu mencerminkan kualitas visual secara langsung; kestabilan dan konvergensi bergantung pada durasi training serta konfigurasi.
6. **Kelebihan dan kekurangan cGAN yang digunakan**:
   - *Kelebihan*: Mampu mengontrol/mengarahkan kelas angka yang dihasilkan melalui label kondisi; arsitektur relatif sederhana dan mudah dipahami; conditioning diterapkan pada Generator maupun Discriminator.
   - *Kekurangan*: Kualitas gambar sangat bergantung pada lama training; proses training dapat tidak stabil (loss fluktuatif); arsitektur conv-transpose sederhana dapat menghasilkan citra kurang tajam/berartefak dibanding pendekatan yang lebih mutakhir; evaluasi pada praktikum ini masih bersifat kualitatif (visual).

## 10. Tabel Perbedaan Vanilla GAN, cGAN, DCGAN, dan WGAN

| Aspek | Vanilla GAN | Conditional GAN (cGAN) | Deep Convolutional GAN (DCGAN) | Wasserstein GAN (WGAN) |
|---|---|---|---|---|
| **Pengertian** | Model generatif adversarial dasar yang mempelajari distribusi data dari noise tanpa kondisi kelas eksplisit. | Pengembangan GAN yang menambahkan informasi kondisi (mis. label) agar hasil generasi dapat dikendalikan. | Varian GAN yang menggunakan arsitektur deep convolutional (CNN) untuk meningkatkan kualitas dan stabilitas pembangkitan citra. | Varian GAN yang menggunakan jarak Wasserstein (Earth Mover's Distance) sebagai kritik terhadap distribusi untuk training yang lebih stabil. |
| **Arsitektur** | Umumnya MLP/dense (pada formulasi awal), terdiri dari Generator dan Discriminator. | Mirip Vanilla GAN (bisa dense/conv) namun G dan D menerima input kondisi tambahan. | Generator memakai Conv/ConvTranspose (tanpa/ minim dense), Discriminator memakai Conv; penggunaan BatchNorm, LeakyReLU, dll. | Arsitektur G/D bisa mirip DCGAN/conv, tetapi D berperan sebagai *critic* (tanpa sigmoid di output). |
| **Cara kerja** | G memetakan `z → x_fake`; D membedakan real vs fake melalui permainan minimax. | G memetakan `(z,y) → x_fake|y`; D menilai keaslian pasangan `(x,y)`; label mengarahkan generasi. | Sama seperti GAN namun memanfaatkan operasi konvolusional untuk menangkap struktur spasial citra lebih baik. | Critic mengestimasi jarak Wasserstein antara distribusi real dan fake; G meminimalkan jarak tersebut. |
| **Input Generator** | Vektor noise `z`. | Noise `z` **dan** label/kondisi `y`. | Vektor noise `z` (umumnya diproyeksikan lalu di-upsample konvolusional). | Vektor noise `z`. |
| **Input Discriminator** | Data/citra `x` (real atau fake). | Data/citra `x` **dan** label/kondisi `y` (pasangan kondisional). | Data/citra `x` (real atau fake), diproses secara konvolusional. | Data/citra `x` (sebagai *critic*, menilai skor/kualitas distribusi). |
| **Fungsi Loss** | Binary Cross-Entropy / adversarial loss (minimax/NS). | Binary Cross-Entropy/adversarial loss **dengan conditioning** pada G dan D. | Umumnya BCE/adversarial loss (seperti Vanilla/DCGAN) dengan arsitektur konvolusional. | Wasserstein loss (approx. E[D(x)] - E[D(G(z))]) dengan pembatasan Lipschitz (weight clipping pada WGAN asli; gradient penalty pada WGAN-GP). |
| **Kelebihan** | Konsep sederhana, fondasi model generatif adversarial. | Hasil generasi dapat dikontrol per kelas/atribut; berguna untuk generasi terarah. | Kualitas citra biasanya lebih baik dan training relatif lebih stabil untuk data citra dibanding MLP GAN. | Kurva loss lebih informatif dan training cenderung lebih stabil/mengurangi mode collapse. |
| **Kekurangan** | Training tidak stabil, sulit konvergen, tidak terkontrol per kelas. | Tetap dapat tidak stabil; membutuhkan label/kondisi yang benar; kualitas bergantung data dan training. | Tetap bisa mode collapse/instabil; butuh desain arsitektur dan tuning yang tepat. | Implementasi lebih kompleks (batasan Lipschitz/GP), komputasi bisa lebih berat, tuning tetap diperlukan. |
| **Contoh penerapan** | Pembangkitan data sintetis sederhana, pembelajaran representasi dasar. | Pembangkitan digit/objek sesuai kelas, image-to-image dengan kondisi, text-to-image (dengan kondisi). | Sintesis citra realistis (wajah, objek), augmentasi data citra. | Sintesis citra dengan training lebih stabil, riset generatif yang memerlukan konvergensi lebih baik. |

### Penekanan Perbedaan Vanilla GAN dan cGAN
- **GAN (Vanilla)** menghasilkan data berdasarkan distribusi yang dipelajari **tanpa kondisi kelas yang diberikan secara eksplisit**, sehingga kita tidak dapat menentukan kelas output secara langsung.
- **cGAN** menggunakan **informasi tambahan seperti label** untuk mengarahkan hasil generasi ke kelas tertentu.
- Pada **cGAN, Generator dan Discriminator sama-sama menerima informasi kondisi/label** (Generator: `z` dan `y`; Discriminator: `x` dan `y`).

## 11. Kesimpulan
1. Implementasi cGAN berbasis kode acuan berhasil dijalankan pada dataset MNIST menggunakan TensorFlow di CPU (MacBook) setelah penyesuaian kompatibilitas minimal tanpa mengubah arsitektur dan mekanisme conditioning utama.
2. Model mampu melakukan proses training (loss tercatat) dan menghasilkan artefak berupa citra asli, citra hasil generate, citra kondisional label 0–9, grafik loss, serta file model tersimpan.
3. Pada eksekusi uji (200 epoch), hasil visual mulai menunjukkan struktur digit namun belum optimal; peningkatan jumlah epoch dan waktu training diperlukan untuk kualitas dan konsistensi label yang lebih baik.
4. cGAN memberikan keunggulan kontrol generasi berbasis label dibanding Vanilla GAN karena baik Generator maupun Discriminator memanfaatkan informasi kondisi, meskipun tantangan stabilitas training GAN tetap ada.

