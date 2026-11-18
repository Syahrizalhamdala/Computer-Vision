# Tugas Deep Learning - Conditional GAN (cGAN) MNIST

## 1. Persiapan Proyek
Proyek ini menggunakan implementasi cGAN berbasis kode asli:
- https://github.com/shinyflight/Simple-GAN-TensorFlow-2.0/blob/master/cGAN.py

Struktur utama:
- `cGAN.py`: implementasi model cGAN (Generator, Discriminator, loss, training loop, visualisasi)
- `train.py`: skrip untuk menjalankan training dengan parameter yang bisa diatur
- `requirements.txt`: dependensi Python
- `results/`: hasil gambar generate dan grafik loss
- `models/`: model hasil training (`.keras`)
- `screenshots/`: bukti log proses running

## 2. Lingkungan & Dependensi
- Python yang digunakan: **Python 3.12.7** (`/opt/anaconda3/bin/python3`)
- TensorFlow terinstal di lingkungan: **TensorFlow 2.19.0**
- Perangkat: MacBook (tanpa GPU NVIDIA/CUDA) — training dijalankan di **CPU** (`CUDA_VISIBLE_DEVICES=-1` di `train.py`).

Dependensi (`requirements.txt`):
```txt
tensorflow>=2.10
numpy
matplotlib
```

## 3. Perintah Menjalankan Proyek
> Jalankan dari folder proyek: `Tugas_cGAN/`

### (Opsional) Buat virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Instal dependensi
```bash
pip install -r requirements.txt
```
Jika sudah menggunakan environment Anaconda yang memiliki TensorFlow kompatibel, langkah ini bisa dilewati.

### Training (uji cepat)
```bash
python train.py --epochs 5 --log-every 1
```

### Training (contoh lebih panjang, dapat disesuaikan)
```bash
python train.py --epochs 1000 --log-every 100
```

Parameter `train.py`:
- `--epochs`: jumlah epoch/iterasi training (default 1000)
- `--log-every`: interval pencetakan loss dan penyimpanan sampel epoch
- `--results-dir`: folder hasil visualisasi (default `results`)
- `--models-dir`: folder model tersimpan (default `models`)

## 4. Output yang Dihasilkan
Setelah training selesai, program menyimpan:
- `results/original_mnist.png` — contoh gambar asli MNIST
- `results/generated_images.png` — hasil generate akhir (grid 10 gambar)
- `results/generated_digits_0_9.png` — hasil generate kondisional untuk label 0–9
- `results/loss_graph.png` — grafik Generator Loss dan Discriminator Loss
- `results/generated_epoch_XXXXX.png` — sampel per interval log
- `models/generator.keras` dan `models/discriminator.keras` — model hasil training
- `screenshots/training_log.txt` — log proses training (jika dijalankan dengan redirect/tee)

## 5. Catatan Kompatibilitas (Perubahan Minimal dari Kode Asli)
Kode asli `cGAN.py` ditulis untuk TensorFlow 2.0 RC1 (`tensorflow-gpu==2.0.0-rc1`) dan menggunakan `plt.show()` serta input `tr` (bool tensor) untuk mengontrol BatchNormalization. Untuk dapat dijalankan di TensorFlow 2.19 (CPU/Mac) dengan tetap mempertahankan arsitektur dan konsep utama, dilakukan perubahan minimal berikut:
1. **Menonaktifkan magic install** `#!pip install -q tensorflow-gpu==2.0.0-rc1` (dikomentari).
2. **Backend matplotlib non-interaktif** (`matplotlib.use("Agg")`) agar gambar dapat disimpan ke file tanpa GUI.
3. **Kompatibilitas TF2.19/Keras 3**: mengganti `tf.nn.leaky_relu(...)` dan `BatchNormalization()(x, training=tr)` yang memicu error `KerasTensor` menjadi layer `BatchNormalization()` + `LeakyReLU(negative_slope=0.2)`; input `tr` (bool tensor) pada model asli dihapus karena tidak terhubung/menyebabkan konflik di Keras 3, dan mode training/inference dikontrol eksplisit melalui argumen `training=` saat pemanggilan model.
4. **Kompatibilitas pada Discriminator**: mengganti operasi TF mentah `tf.reshape/tf.tile` pada label (yang memicu error `KerasTensor` di TF 2.19/Keras 3) dengan layer `Reshape` + `UpSampling2D(size=(28,28))` untuk menghasilkan peta label spasial `(28,28,10)` yang ekuivalen (konsep conditioning tetap sama).
5. **Pembungkusan eksekusi**: menambahkan fungsi `load_data()`, `save_generated_grid()`, `train()` dan blok `if __name__ == "__main__"` agar bisa diimpor oleh `train.py` serta menyimpan hasil (gambar, grafik loss, model).
6. **Perbaikan visualisasi**: output generator (sigmoid, rentang [0,1]) ditampilkan/disimpan pada skala [0,1] agar visualisasi benar.

Arsitektur inti (Conv/Conv2DTranspose), mekanisme conditioning (label one-hot dikonkatenasi ke noise pada Generator dan ke peta spasial citra pada Discriminator), BinaryCrossentropy (from_logits=True), dan optimizer Adam (2e-4) **dipertahankan** sesuai kode asli.

## 6. Analisis Kode Sumber (`cGAN.py`)
- **Import library**: TensorFlow untuk model/training, NumPy untuk utilitas array, Matplotlib untuk visualisasi.
- **Dataset MNIST**: dimuat via `tf.keras.datasets.mnist.load_data()`, dinormalisasi ke [0,1], label diubah menjadi one-hot (10 kelas) dan dibuat iterator batch berulang.
- **Generator**: input noise `z` (100-dim) dan label `y` (10-dim) digabung, diproyeksikan ke tensor 3×3×512 lalu di-upsample dengan `Conv2DTranspose` hingga 28×28; aktivasi akhir sigmoid menghasilkan citra.
- **Discriminator**: input citra `X` (28×28) dan label `Y` (10-dim); label diperluas ke peta spasial 28×28×10 lalu dikonkatenasi dengan citra, diproses oleh Conv2D bertingkat, output berupa logit (Dense(1)) real/fake.
- **Conditional input/label**: label one-hot digunakan sebagai kondisi pada Generator dan Discriminator (inti cGAN).
- **Loss function**: `BinaryCrossentropy(from_logits=True)`. `G_loss` mendorong output D pada gambar palsu menuju label 1; `D_loss` membedakan real→1 dan fake→0.
- **Optimizer**: Adam dengan learning rate 2e-4 untuk G dan D.
- **Training loop**: setiap iterasi mengambil batch data & noise, menghitung loss G/D dengan `GradientTape`, lalu memperbarui parameter G dan D.
- **Proses generate gambar**: `G([z, y], training=False)` menghasilkan citra sesuai noise dan label kondisi; hasil disimpan sebagai grid gambar.

## 7. Panduan Screenshot Bukti Pengerjaan
Ambil screenshot berikut dan simpan di folder `screenshots/` (atau lampirkan di laporan):
1. **Struktur folder proyek**: tampilan `ls`/explorer yang menunjukkan `Tugas_cGAN/` beserta `cGAN.py`, `train.py`, `requirements.txt`, `results/`, `models/`, `screenshots/`.
2. **Versi Python & TensorFlow**: output `python3 --version` dan cuplikan `pip show tensorflow` (atau `python -c "import tensorflow as tf; print(tf.__version__)"`).
3. **Proses training berjalan**: terminal yang menampilkan log `epoch: ...; G_loss: ...; D_loss: ...` (atau isi `screenshots/training_log.txt`).
4. **Isi folder hasil**: `results/` berisi `original_mnist.png`, `generated_images.png`, `generated_digits_0_9.png`, `loss_graph.png`, dan sampel epoch.
5. **Isi folder model**: `models/` berisi `generator.keras` dan `discriminator.keras`.
6. **Visualisasi hasil**: buka/tampilkan `results/generated_digits_0_9.png`, `results/generated_images.png`, dan `results/loss_graph.png`.

## 8. Catatan Eksperimen
Hasil training GAN bersifat stokastik dan sangat bergantung pada jumlah epoch, inisialisasi, dan sumber daya (CPU). Untuk kualitas gambar yang lebih baik, tingkatkan `--epochs` (mis. beberapa ribu hingga mendekati konfigurasi asli) dan jalankan lebih lama di CPU. Analisis pada `analysis.md` harus mengacu pada output aktual yang dihasilkan dari eksekusi program.
