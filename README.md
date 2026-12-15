# Vision Lab — segmentasi bangunan

Vision Lab adalah aplikasi React dan Flask untuk segmentasi bangunan pada citra udara menggunakan PyTorch. Fitur utamanya mencakup perbandingan sembilan model, grafik evaluasi, tampilan layar penuh, ekspor mask PNG dan riwayat SQLite lokal.

## Menjalankan di macOS atau Linux

Diuji dengan Python 3.12. Frontend sudah dibangun sehingga Node.js hanya dibutuhkan saat mengubah tampilan.

```sh
git clone https://github.com/Adittt11/building_extraction.git
cd building_extraction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Buka http://127.0.0.1:5050 dan hentikan server dengan Ctrl+C. Aplikasi ini memerlukan server Python lokal. GitHub Pages saja tidak menjalankan inferensi.

## Bobot inferensi

Berkas bobot tidak disertakan dalam repositori. Salin berkas berikut dari instalasi Vision Lab yang memiliki bobot tepercaya ke lokasi relatif yang sama di folder building_extraction. Untuk menjalankan satu model, cukup pasang berkas model tersebut dan muat ulang halaman. Tanpa bobot, grafik evaluasi dan gambar contoh tetap dapat dilihat.

| Lokasi | Model |
| --- | --- |
| `weights152.pt` | ResNet152 FDA |
| `weights152_fda_adaptif.pt` | ResNet152 FDA Adaptif |
| `weights152_baseline.pt` | ResNet152 Baseline |
| `weights152_no_fda.pt` | ResNet152 No FDA |
| `weights101_grid.pt` | ResNet101 Grid |
| `weights101.pt` | ResNet101 |
| `r50.pt` | ResNet50 |
| `ref101.pt` | ResNet101 FDA |
| `backup_r50/weights.pt` | ResNet50 + MSFA |

Untuk pemilik checkpoint asli, skrip extract.py, extract152_baseline.py, extract152_no_fda.py, extract152_fda_adaptif.py, extract101.py, extract101_grid.py dan extract_extra.py membaca struktur eksperimen di direktori induk. Jalankan hanya jika perlu mengekstrak ulang model terkait. Skrip tersebut tidak mengunduh data dan tidak mengekstrak ResNet50 + MSFA.

## Menggunakan website

Pilih citra udara RGB, lalu klik **Jalankan segmentasi**. JPG dan PNG maksimal 10 MB dan 20 megapiksel. Rasio citra dipertahankan. Sisi pendek diupayakan minimal 512 piksel dengan batas sisi panjang 960 piksel. API memproses hingga empat potongan 512 × 512, mengisi sisi yang kurang dengan pencerminan dan menggabungkan probabilitas berbobot sebelum penerapan ambang. Padding dibuang sebelum pembersihan mask. Mask biner dikembalikan ke dimensi asli sesuai orientasi EXIF. Ukuran unduhan tidak menunjukkan resolusi detail prediksi. Gambar besar dapat memerlukan waktu beberapa menit di CPU. Persentase menunjukkan bagian piksel yang diprediksi sebagai bangunan, bukan akurasi atau luas dalam meter persegi. Mask PNG memakai putih untuk bangunan dan hitam untuk latar.

## API lokal

- GET /api/model mengembalikan informasi model.
- POST /api/predict menerima multipart dengan kolom image. Respons JSON memuat mask berupa data URL PNG dan coverage dalam persen.

```sh
curl -F image=@static/contoh.png http://127.0.0.1:5050/api/predict -o hasil.json
```

Flask memuat bobot sesuai permintaan dan menyimpan model terakhir di memori. Inferensi CPU memakai normalisasi ImageNet, TTA D4, tanpa FDA saat prediksi, ambang 0,5, opening 3 × 3 dan luas minimum 120 piksel. Hasil contoh awal tersimpan di static/mask.png. Klik Jalankan segmentasi untuk menghitung ulang melalui API.

Website menggunakan U-Net V3 ResNet152 dari output_v3_resnet152/v3_r152_b8/checkpoints/best_*.pth (epoch 49). extract.py memverifikasi 1093 tensor dan menyimpan bobot inferensi. Folder backup_r50 juga dipakai untuk inferensi ResNet50 dan perlu dipertahankan.

## Frontend React

Sumber tampilan ada di frontend/main.jsx dan frontend/style.css. Flask menyajikan hasil build dari static/ sehingga penggunaan biasa cukup menjalankan python3 app.py. Sesudah mengubah frontend, jalankan perintah berikut dari folder web-segmentasi.

```sh
cd frontend
npm ci
npm run build
```

Muat ulang halaman. Di tab Bandingkan, seret garis atau gunakan tombol panah saat penggeser dipilih.

## Pemilihan model

Pilih model dari sidebar kiri atau menu atas pada layar kecil. Mengganti model mempertahankan gambar dan menghapus hasil aktif. Klik Jalankan segmentasi untuk memproses ulang. Dashboard merangkum semua prediksi yang tersimpan di basis data lokal.

GET /api/model menyediakan daftar models. Kirim kolom multipart model bersama image ke POST /api/predict.

| ID | Arsitektur | Bobot |
| --- | --- | --- |
| plain50 | U-Net V3 tanpa MSFA | r50.pt, best epoch 48 |
| ref101 | ResNet101 FDA + Entropy | ref101.pt, best epoch 46 |
| resnet152_fda_adaptif | U-Net V3 FDA adaptif (75 % saat training) | weights152_fda_adaptif.pt, best epoch 50 |
| resnet152_baseline | U-Net BPN, ablasi A tanpa modul tambahan dan FDA | weights152_baseline.pt, best epoch 48 |
| resnet152_no_fda | U-Net V3 BPN saja | weights152_no_fda.pt, best epoch 37 |
| resnet152 (default) | U-Net V3 | weights152.pt, best epoch 49 |
| resnet101_grid | U-Net V3 Grid | weights101_grid.pt, best epoch 34 |
| resnet101 | U-Net V3 | weights101.pt, best epoch 33 |
| resnet50 | U-Net V4 + MSFA | backup_r50/weights.pt, final epoch 50 |

## Dashboard, perbandingan, dan riwayat

ResNet152 No FDA memakai eksperimen v3_r152_bpn_only_b8, dilatih hanya dengan BPN. ResNet152 FDA adalah model lama dengan FDA saat training. Keduanya memprediksi langsung tanpa gambar referensi.

ResNet101 Grid memakai dataset_split_grid dari eksperimen v3_r101_grid_b8_new. Data uji berbeda dari ResNet101 lama sehingga perubahan skor tidak mengisolasi pengaruh model.

Dashboard memuat metrik dari frontend/metrics.json, salinan bpn_test_metrics_evaluate.json untuk sembilan eksperimen BPN Test. Metrik F1 kelas bangunan setara dengan Dice untuk mask biner. Evaluasi memakai best, sedangkan prediksi aplikasi ResNet50 + MSFA memakai final. Waktu proses lokal dihitung selama segmentasi termasuk seluruh potongan dan pascaproses, tanpa pemuatan bobot, transfer data atau penyimpanan. Rata-rata lintas gambar tidak mengontrol resolusi atau jumlah potongan.

Di Perbandingan, pilih gambar lalu tekan Bandingkan 9 model. Model berjalan berurutan. Setiap prediksi sukses menambah satu baris ke riwayat. Buka Detail untuk melihat overlay, mask, layar penuh dan unduhan.

SQLite menyimpan nama berkas, citra RGB PNG, mask dan statistik di vision.sqlite3 di samping app.py. Citra yang sama dideduplikasi. Riwayat tetap ada setelah server ditutup, tanpa penghapusan otomatis. Sesi lama sebelum SQLite tidak diimpor. Simpan database secara privat dan jangan publikasikan server ini karena API riwayat tidak memiliki autentikasi. Untuk pencadangan, hentikan server sebelum menyalin database. Variabel VISION_DB dapat memilih database terpisah.

GET /api/history mengembalikan metadata terbaru lebih dulu. GET /api/history/<id>/image dan GET /api/history/<id>/mask mengembalikan PNG.

ResNet50 V3 tanpa MSFA tetap menggunakan modifikasi E (attention gate, ASPP, boundary head dan MixStyle). ResNet50 V4 menggunakan Multi-Scale Feature Aggregation untuk menggabungkan fitur empat skala decoder. ID API resnet50 tetap merujuk V4 agar riwayat lama konsisten.

ResNet101 FDA + Entropy berasal dari output_H100_resnet100_ref/l4_b8. Bawaan mengikuti GOOGLE_ORIGINAL. Kolom multipart reference opsional khusus ref101 menerapkan FDA saat inferensi menggunakan citra BPN dengan beta 0,01. Ini eksperimen tambahan di luar evaluasi asli. SQLite menyimpan nama referensi saja. Grafik waktu menggabungkan kedua mode ref101.
