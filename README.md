# 🎓 Sistem Klasifikasi Otomatis Keluhan Mahasiswa terhadap Layanan Kampus

> Aplikasi berbasis **Natural Language Processing (NLP)** dan **Support Vector Machine (SVM)** untuk mengklasifikasikan teks keluhan mahasiswa ke dalam tiga kategori: **Akademik**, **Fasilitas**, dan **Teknologi**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-orange)
![Gradio](https://img.shields.io/badge/UI-Gradio-yellow)
![Status](https://img.shields.io/badge/Status-Dalam%20Pengembangan-lightgrey)
![Mata Kuliah](https://img.shields.io/badge/Mata%20Kuliah-10S3001%20Kecerdasan%20Buatan-green)

**Proyek 2 – Mata Kuliah 10S3001 Kecerdasan Buatan (S1 Informatika) – Kelompok 11**

---

## 📑 Daftar Isi

1. [Ringkasan Proyek](#1--ringkasan-proyek)
2. [Latar Belakang](#2--latar-belakang)
3. [Tujuan dan Ruang Lingkup](#3--tujuan-dan-ruang-lingkup)
4. [Kategori Keluhan dan Panduan Pelabelan](#4--kategori-keluhan-dan-panduan-pelabelan)
5. [Fitur Aplikasi](#5--fitur-aplikasi)
6. [Arsitektur dan Alur Sistem](#6--arsitektur-dan-alur-sistem)
7. [Teknologi yang Digunakan](#7--teknologi-yang-digunakan)
8. [Struktur Folder Proyek](#8--struktur-folder-proyek)
9. [Dataset](#9--dataset)
10. [Metode dan Algoritma](#10--metode-dan-algoritma)
11. [Instalasi](#11--instalasi)
12. [Cara Menjalankan](#12--cara-menjalankan)
13. [Kode Inti (Template Siap Pakai)](#13--kode-inti-template-siap-pakai)
14. [Evaluasi Model](#14--evaluasi-model)
15. [Etika Penggunaan AI](#15--etika-penggunaan-ai)
16. [Keterbatasan Sistem](#16--keterbatasan-sistem)
17. [Pembagian Tugas Kelompok](#17--pembagian-tugas-kelompok)
18. [Rencana Pengembangan (Roadmap)](#18--rencana-pengembangan-roadmap)
19. [Checklist Pengumpulan Proyek](#19--checklist-pengumpulan-proyek)
20. [Panduan Kolaborasi (Git)](#20--panduan-kolaborasi-git)
21. [Troubleshooting](#21--troubleshooting)
22. [FAQ](#22--faq)
23. [Glosarium](#23--glosarium)
24. [Referensi](#24--referensi)
25. [Tim dan Kontak](#25--tim-dan-kontak)

---

## 1. 📌 Ringkasan Proyek

| Item | Keterangan |
|---|---|
| **Judul** | Sistem Klasifikasi Otomatis Keluhan Mahasiswa terhadap Layanan Kampus |
| **Jenis Agen/Bidang** | Machine Learning – Natural Language Processing (NLP) |
| **Algoritma** | Support Vector Machine (SVM) |
| **Representasi Teks** | TF-IDF (Term Frequency – Inverse Document Frequency) |
| **Bahasa Pemrograman** | Python |
| **Antarmuka** | Web app dengan Gradio |
| **Kategori Output** | Akademik, Fasilitas, Teknologi |
| **Mata Kuliah** | 10S3001 – Kecerdasan Buatan (S1 Informatika) |
| **Kelompok** | Kelompok 11 |

**Cara kerja singkat:** pengguna memasukkan teks keluhan (atau mengunggah file CSV), sistem membersihkan teks, mengubahnya menjadi vektor TF-IDF, lalu SVM memprediksi kategori beserta **skor keyakinan**. Hasil hanyalah **prediksi** dan dapat diperiksa kembali oleh manusia.

---

## 2. 📖 Latar Belakang

Mahasiswa menyampaikan keluhan lewat banyak kanal (formulir, e-mail, media sosial, grup pesan). Staf kampus harus membaca dan memilah keluhan satu per satu agar sampai ke unit yang tepat, misalnya bagian akademik, sarana prasarana, atau unit TI. Proses manual ini:

- memakan waktu ketika jumlah keluhan banyak,
- rawan salah arah (keluhan sampai ke unit yang salah),
- sulit dianalisis secara agregat (misalnya kategori keluhan apa yang paling banyak).

Klasifikasi teks otomatis dapat membantu **pemilahan awal** keluhan sehingga staf dapat merespons lebih cepat. Sistem ini **bukan pengganti keputusan manusia**, melainkan alat bantu.

---

## 3. 🎯 Tujuan dan Ruang Lingkup

### Tujuan

1. Membangun model klasifikasi teks keluhan mahasiswa ke dalam 3 kategori dengan akurasi yang baik.
2. Menerapkan konsep kecerdasan berbasis data (machine learning + NLP) ke dalam aplikasi sederhana yang dapat dijalankan.
3. Menerapkan prinsip etika AI (privasi, keadilan, transparansi, pengawasan manusia) pada rancangan dan antarmuka sistem.
4. Menyusun dokumentasi dan manual pembuatan sehingga proyek dapat direproduksi.

### Ruang Lingkup (In Scope)

- Klasifikasi teks berbahasa Indonesia (formal maupun informal).
- Tiga kategori: Akademik, Fasilitas, Teknologi.
- Input teks tunggal dan input massal via CSV.
- Menampilkan kategori prediksi, skor keyakinan, dan peringatan jika keyakinan rendah.
- Evaluasi model (accuracy, precision, recall, F1, confusion matrix).

### Di Luar Lingkup (Out of Scope)

- Menilai atau mengidentifikasi individu pengirim keluhan.
- Menentukan tingkat urgensi atau sentimen keluhan (dapat menjadi pengembangan lanjutan).
- Integrasi langsung ke sistem resmi kampus.
- Mengambil keputusan otomatis tanpa peninjauan manusia.

---

## 4. 🗂️ Kategori Keluhan dan Panduan Pelabelan

Panduan ini **wajib dipakai bersama** oleh seluruh anggota agar label konsisten.

### 4.1 Definisi Kategori

| Kategori | Cakupan | Contoh Topik |
|---|---|---|
| **Akademik** | Hal yang berkaitan dengan perkuliahan dan administrasi akademik | Jadwal kuliah bentrok, nilai terlambat keluar, dosen sering tidak hadir, kurikulum, KRS/KHS (aspek administrasi), bimbingan skripsi, ujian |
| **Fasilitas** | Sarana dan prasarana fisik kampus | AC rusak, kursi/meja rusak, toilet kotor, parkir sempit, lab kurang alat, perpustakaan panas, lampu mati, kantin |
| **Teknologi** | Sistem dan infrastruktur teknologi informasi | Wi-Fi lambat, portal akademik error, e-learning tidak bisa login, aplikasi kampus crash, proyektor/komputer lab bermasalah dari sisi software |

### 4.2 Aturan Kasus Abu-abu

Beberapa keluhan menyentuh dua kategori. Gunakan aturan berikut:

1. **Tentukan akar masalah utama**, bukan konteks kejadiannya.
   - *"Wi-Fi kampus lambat saat mengisi KRS"* → **Teknologi** (akar masalah: jaringan).
   - *"Jadwal KRS dibuka mendadak tanpa pengumuman"* → **Akademik** (akar masalah: administrasi).
2. **Perangkat fisik rusak** → **Fasilitas**; **sistem/software/jaringan bermasalah** → **Teknologi**.
   - *"Proyektor di ruang 301 rusak"* → **Fasilitas**.
   - *"Komputer lab tidak bisa membuka aplikasi karena lisensi habis"* → **Teknologi**.
3. Jika tetap ragu, **diskusikan dalam kelompok** dan catat keputusan pada tabel kasus abu-abu (4.3).
4. Hindari memberi label ganda. Satu teks = satu label.

### 4.3 Tabel Kasus Abu-abu (isi seiring pengembangan)

| No | Teks | Label Final | Alasan |
|---|---|---|---|
| 1 | Wi-Fi kampus lambat saat mengisi KRS | Teknologi | Akar masalah jaringan |
| 2 | Proyektor kelas 301 tidak menyala | Fasilitas | Perangkat fisik |
| 3 | *(tambahkan)* | | |

---

## 5. ✨ Fitur Aplikasi

### Fitur Wajib (Prioritas Tinggi)

- [ ] **Klasifikasi teks tunggal**: pengguna mengetik keluhan lalu mendapat kategori.
- [ ] **Skor keyakinan** untuk setiap kategori (probabilitas).
- [ ] **Peringatan keyakinan rendah**: jika skor tertinggi di bawah ambang (misalnya 60%), tampil pesan "Perlu ditinjau manusia".
- [ ] **Disclaimer transparansi**: "Hasil ini adalah prediksi sistem, bukan keputusan final."
- [ ] **Klasifikasi massal via CSV** (memenuhi syarat input lewat dataset).
- [ ] **Anonimisasi otomatis** pada teks (menyamarkan e-mail, nomor telepon, NIM).

### Fitur Tambahan (Nilai Plus)

- [ ] Tab **Evaluasi Model** (accuracy, F1, confusion matrix).
- [ ] **Kata paling berpengaruh** per kategori (penjelasan model).
- [ ] **Koreksi label oleh pengguna** (human-in-the-loop), disimpan untuk pelatihan ulang.
- [ ] **Unduh hasil klasifikasi** dalam bentuk CSV.
- [ ] Grafik distribusi kategori dari hasil CSV.

---

## 6. 🧭 Arsitektur dan Alur Sistem

### 6.1 Alur Integrasi (Pipeline)

```mermaid
flowchart LR
    A[Dataset Keluhan\n(CSV)] --> B[Preprocessing\nCase folding, anonimisasi,\nnormalisasi, stopword, stemming]
    B --> C[Ekstraksi Fitur\nTF-IDF]
    C --> D[Model SVM]
    D --> E[(Model Tersimpan\n.joblib)]
    E --> F[Antarmuka Gradio]
    G[Input Pengguna\nTeks / CSV] --> F
    F --> H[Output\nKategori + Skor Keyakinan\n+ Peringatan]
    H --> I[Tinjauan Manusia\nVerifikasi / Koreksi]
```

### 6.2 Alur Pengguna

```mermaid
flowchart TD
    U[Pengguna membuka aplikasi] --> M{Pilih mode}
    M -->|Teks tunggal| T[Ketik keluhan]
    M -->|CSV| C[Unggah file CSV]
    T --> P[Sistem memproses]
    C --> P
    P --> R[Tampil kategori + skor keyakinan]
    R --> K{Keyakinan >= ambang?}
    K -->|Ya| OK[Tampil hasil + disclaimer]
    K -->|Tidak| W[Tampil peringatan: perlu ditinjau manusia]
    OK --> V[Staf dapat memeriksa/koreksi]
    W --> V
```

### 6.3 Diagram Komponen

```
┌──────────────────────────────────────────────────────────┐
│                     app.py (Gradio)                      │
│  Tab 1: Teks tunggal | Tab 2: CSV | Tab 3: Evaluasi      │
└───────────────┬──────────────────────────────────────────┘
                │ memanggil
┌───────────────▼──────────────────────────────────────────┐
│          src/classifier.py (KeluhanClassifier)           │
│   load_model() | predict() | predict_batch() | evaluate()│
└───────┬──────────────────────────────┬───────────────────┘
        │ memakai                      │ memuat
┌───────▼──────────────┐       ┌───────▼───────────────────┐
│ src/preprocessing.py │       │ models/model_svm.joblib   │
│ (pembersihan teks)   │       │ (TF-IDF + SVM)            │
└──────────────────────┘       └───────────────────────────┘
```

---

## 7. 🛠️ Teknologi yang Digunakan

| Komponen | Teknologi | Fungsi |
|---|---|---|
| Bahasa | Python 3.10+ | Bahasa utama proyek |
| ML | scikit-learn | TF-IDF, SVM, evaluasi, GridSearch |
| NLP Indonesia | PySastrawi | Stemming dan stopword removal bahasa Indonesia |
| Data | pandas, numpy | Manipulasi dataset |
| Visualisasi | matplotlib, seaborn | Confusion matrix dan grafik |
| UI | Gradio | Antarmuka web |
| Penyimpanan model | joblib | Simpan/muat model |
| Kontrol versi | Git + GitHub | Kolaborasi tim |

---

## 8. 📁 Struktur Folder Proyek

```
klasifikasi-keluhan-mahasiswa/
│
├── data/
│   ├── keluhan.csv                # Dataset utama (min. 100, target ±300)
│   ├── contoh_input.csv           # Contoh file untuk uji klasifikasi massal
│   └── koreksi_pengguna.csv       # (opsional) Hasil koreksi label dari pengguna
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py           # Fungsi pembersihan teks
│   ├── classifier.py              # Kelas KeluhanClassifier
│   └── train.py                   # Skrip pelatihan + evaluasi
│
├── models/
│   └── model_svm.joblib           # Model hasil pelatihan (dibuat oleh train.py)
│
├── reports/
│   ├── classification_report.txt  # Hasil evaluasi
│   └── confusion_matrix.png       # Gambar confusion matrix
│
├── docs/
│   ├── panduan_pelabelan.md       # Panduan pelabelan data
│   ├── etika_ai.md                # Dokumen etika AI + rujukan
│   └── diagram/                   # Diagram alur dan fitur
│
├── app.py                         # Aplikasi Gradio
├── requirements.txt               # Daftar dependensi
├── .gitignore
└── README.md                      # Dokumen ini
```

> **Catatan:** folder `models/` dan `reports/` dapat dibuat otomatis oleh `train.py`.

---

## 9. 🗃️ Dataset

### 9.1 Dataset yang dipakai

File utama: [`keluhan_mahasiswa_150.csv`](keluhan_mahasiswa_150.csv). Dataset berisi 150 keluhan berlabel, yaitu 50 data untuk setiap kategori. Ini memenuhi batas minimal 100 data pada tugas.

### 9.2 Kolom

| Kolom | Isi |
|---|---|
| `id_keluhan` | ID unik untuk menemukan dan membahas satu baris. ID tidak dipakai sebagai fitur model. |
| `teks_keluhan` | Teks keluhan yang dibaca dan diproses oleh model. |
| `kategori` | Label target: `Akademik`, `Fasilitas`, atau `Teknologi`. |

Contoh baris:

```csv
id_keluhan,teks_keluhan,kategori
KEL-001,"Jadwal kuliah pengganti sering bentrok dengan mata kuliah lain tanpa pemberitahuan awal.",Akademik
KEL-051,"Pendingin ruangan di gedung kuliah lantai tiga tidak berfungsi sehingga kelas terasa panas.",Fasilitas
KEL-101,"Koneksi Wi-Fi kampus di gedung perkuliahan sering terputus saat mengunggah tugas ke LMS.",Teknologi
```

### 9.3 Arti kategori

| Kategori | Dipakai untuk keluhan tentang |
|---|---|
| Akademik | Jadwal, nilai, KRS, perkuliahan, dan administrasi akademik. |
| Fasilitas | Ruang kelas, AC, toilet, parkir, dan sarana fisik kampus. |
| Teknologi | Wi-Fi, portal, LMS, aplikasi, dan sistem informasi kampus. |

Jika keluhan menyentuh lebih dari satu kategori, pilih kategori yang menjelaskan akar masalah utamanya. Contoh: Wi-Fi lambat saat mengisi KRS masuk `Teknologi` karena akar masalahnya jaringan.

### 9.4 Cara aplikasi memakai dataset

- Pelatihan membaca kolom `teks_keluhan` dan `kategori`, lalu membagi data secara stratified 80:20 untuk evaluasi.
- Tab CSV menerima `teks_keluhan`; kolom `kategori` bersifat opsional dan dipakai untuk menghitung akurasi hasil.
- `id_keluhan` boleh ikut pada CSV input dan akan terbawa ke hasil prediksi, tetapi tidak memengaruhi klasifikasi.
- [`hasil_prediksi_keluhan.csv`](hasil_prediksi_keluhan.csv) adalah keluaran aplikasi, bukan dataset utama.
- Model tersimpan di `model_svm_keluhan.pkl`. Jika file model itu sudah ada, aplikasi memuat model tersimpan; mengubah dataset saja tidak otomatis melatih ulang model.

### 9.5 Pemeriksaan dataset

Pemeriksaan format menemukan 150 baris data, 50 per kategori, tanpa baris kosong atau teks duplikat. Pemeriksaan pola e-mail, nomor telepon, dan rangkaian 8–12 digit juga tidak menemukan kecocokan. Label tetap perlu ditinjau kelompok terhadap panduan pelabelan. Pemeriksaan pola tidak menggantikan peninjauan manual isi keluhan.

Asal pengumpulan setiap contoh belum dicatat sebagai kolom. Jika data nyata ditambahkan, catat sumber dan pastikan tidak ada identitas pribadi.

---

## 10. 🧠 Metode dan Algoritma

### 10.1 Tahap Preprocessing

| No | Tahap | Penjelasan | Contoh |
|---|---|---|---|
| 1 | Anonimisasi | Hapus e-mail, nomor telepon, NIM, URL | `hubungi 0812xxxx` → `hubungi` |
| 2 | Case folding | Ubah ke huruf kecil | `Wifi Lemot` → `wifi lemot` |
| 3 | Pembersihan | Hapus tanda baca, angka, emoji | `error!!! 😡` → `error` |
| 4 | Normalisasi kata | Ubah kata tidak baku | `gak` → `tidak`, `yg` → `yang` |
| 5 | Tokenisasi | Pecah kalimat menjadi kata | `wifi tidak stabil` → `[wifi, tidak, stabil]` |
| 6 | Stopword removal | Hapus kata umum tak bermakna | `yang`, `di`, `dan` |
| 7 | Stemming | Ubah ke kata dasar (Sastrawi) | `mengisi` → `isi` |

> **Peringatan:** kata negasi seperti `tidak` bisa ikut terhapus oleh daftar stopword bawaan. Periksa hasilnya dan pertimbangkan mempertahankan kata negasi (lihat kode di bagian 13).

### 10.2 TF-IDF

TF-IDF mengubah teks menjadi vektor angka berdasarkan seberapa penting suatu kata dalam sebuah dokumen dibanding seluruh korpus.

```
TF-IDF(t, d) = TF(t, d) × IDF(t)
IDF(t)       = log( N / df(t) )   (varian scikit-learn memakai smoothing)
```

Parameter yang akan dicoba: `ngram_range` (1,1) vs (1,2), `sublinear_tf`, `min_df`.

### 10.3 Support Vector Machine (SVM)

SVM mencari **hyperplane** yang memisahkan kelas dengan margin terbesar. Untuk 3 kelas, scikit-learn memakai strategi one-vs-one. Pada teks dengan dimensi tinggi, **kernel linear** biasanya cukup baik dan cepat.

Hyperparameter yang akan di-tuning:

| Parameter | Nilai yang dicoba |
|---|---|
| `kernel` | `linear`, `rbf` |
| `C` | 0.1, 1, 10 |
| `ngram_range` (TF-IDF) | (1,1), (1,2) |

### 10.4 Skor Keyakinan

Dengan `SVC(probability=True)`, scikit-learn menghitung probabilitas lewat kalibrasi Platt. Skor ini adalah **perkiraan keyakinan model**, bukan jaminan kebenaran. Ambang peringatan default: **0,60** (dapat diubah).

---

## 11. ⚙️ Instalasi

### 11.1 Prasyarat

- Python **3.10 atau lebih baru**
- pip
- Git (opsional, untuk kolaborasi)

### 11.2 Langkah Instalasi

```bash
# 1. Clone repositori (atau salin folder proyek)
git clone https://github.com/<username>/klasifikasi-keluhan-mahasiswa.git
cd klasifikasi-keluhan-mahasiswa

# 2. Buat virtual environment
python -m venv venv

# 3. Aktifkan virtual environment
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# Windows (CMD):
venv\Scripts\activate.bat
# macOS / Linux:
source venv/bin/activate

# 4. Pasang dependensi
pip install -r requirements.txt
```

### 11.3 Isi `requirements.txt`

```text
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
PySastrawi>=1.4.0
joblib>=1.3
matplotlib>=3.7
seaborn>=0.12
gradio>=4.0
```

---

## 12. ▶️ Cara Menjalankan

### Langkah 1: Jalankan aplikasi

```bash
python app.py
```

Buka alamat yang tampil di terminal (biasanya `http://127.0.0.1:7860`).

### Langkah 2: Gunakan aplikasi

- **Satu keluhan**: ketik keluhan lalu klasifikasikan.
- **Banyak keluhan**: unggah CSV dengan kolom `teks_keluhan`; `kategori` opsional untuk menghitung akurasi.
- **Model & etika**: lihat ringkasan evaluasi dan prinsip penggunaan AI.

### Format CSV Input (untuk Tab CSV)

```csv
teks_keluhan,kategori
"Wi-Fi di perpustakaan sering putus",Teknologi
"Nilai saya belum keluar padahal sudah lewat batas",Akademik
"Kursi di kelas banyak yang patah",Fasilitas
```

Kolom `kategori` boleh dihilangkan jika file hanya akan diklasifikasikan. Jika isi dataset utama diubah, latih ulang model karena aplikasi akan memuat file model yang sudah ada.

---

## 13. 💻 Kode Inti (Template Siap Pakai)

> Kode di bawah adalah **kerangka awal** yang dapat langsung disalin. Sesuaikan kamus normalisasi, ambang, dan parameter dengan hasil eksperimen kelompok.

### 13.1 `src/preprocessing.py`

```python
"""Preprocessing teks keluhan mahasiswa berbahasa Indonesia."""
import re

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Kamus normalisasi kata tidak baku -> baku (tambahkan seiring menemukan kata baru)
KAMUS_NORMALISASI = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak",
    "tdk": "tidak", "gk": "tidak", "enggak": "tidak",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk",
    "krn": "karena", "karna": "karena", "sdh": "sudah", "udh": "sudah",
    "udah": "sudah", "blm": "belum", "belom": "belum", "jd": "jadi",
    "tp": "tapi", "bgt": "banget", "bs": "bisa", "lemot": "lambat",
    "dosennya": "dosen", "wi-fi": "wifi", "wi fi": "wifi",
}

# Kata yang TIDAK boleh dihapus sebagai stopword (penting untuk makna)
KATA_DIPERTAHANKAN = {"tidak", "belum", "bukan", "kurang", "tanpa"}

_stemmer = StemmerFactory().create_stemmer()
_stopwords = set(StopWordRemoverFactory().get_stop_words()) - KATA_DIPERTAHANKAN


def anonimkan(teks: str) -> str:
    """Samarkan data pribadi sederhana: URL, e-mail, nomor telepon, NIM."""
    teks = re.sub(r"https?://\S+|www\.\S+", " ", teks)           # URL
    teks = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " ", teks)      # e-mail
    teks = re.sub(r"(\+62|62|0)8\d{7,12}", " ", teks)            # nomor HP
    teks = re.sub(r"\b\d{8,12}\b", " ", teks)                    # NIM / angka panjang
    return teks


def bersihkan_teks(teks: str, stemming: bool = True) -> str:
    """Pipeline lengkap pembersihan teks."""
    if not isinstance(teks, str):
        return ""

    teks = anonimkan(teks)
    teks = teks.lower()
    teks = re.sub(r"wi[\s-]?fi", "wifi", teks)                   # samakan penulisan wifi
    teks = re.sub(r"[^a-z\s]", " ", teks)                        # hapus tanda baca, angka, emoji
    teks = re.sub(r"\s+", " ", teks).strip()

    token = [KAMUS_NORMALISASI.get(t, t) for t in teks.split()]
    token = [t for t in token if t not in _stopwords]

    hasil = " ".join(token)
    if stemming:
        hasil = _stemmer.stem(hasil)
    return hasil


if __name__ == "__main__":
    contoh = "Wifi kampus lemot bgt, gak bisa login e-learning!! Hub 081234567890"
    print(bersihkan_teks(contoh))
```

### 13.2 `src/classifier.py`

```python
"""Kelas utama untuk pelatihan, penyimpanan, dan prediksi."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.preprocessing import bersihkan_teks

KATEGORI = ["Akademik", "Fasilitas", "Teknologi"]
AMBANG_KEYAKINAN = 0.60
PATH_MODEL = Path("models/model_svm.joblib")


class KeluhanClassifier:
    def __init__(self, ambang: float = AMBANG_KEYAKINAN):
        self.ambang = ambang
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("svm", SVC(kernel="linear", C=1.0, probability=True,
                        class_weight="balanced", random_state=42)),
        ])

    # ---------- Pelatihan ----------
    def latih(self, teks_bersih, label):
        self.pipeline.fit(teks_bersih, label)

    def evaluasi(self, teks_bersih, label):
        pred = self.pipeline.predict(teks_bersih)
        laporan = classification_report(label, pred, labels=KATEGORI, zero_division=0)
        matriks = confusion_matrix(label, pred, labels=KATEGORI)
        return laporan, matriks

    # ---------- Prediksi ----------
    def prediksi(self, teks: str) -> dict:
        bersih = bersihkan_teks(teks)
        if not bersih:
            return {"kategori": None, "skor": {}, "perlu_tinjauan": True,
                    "pesan": "Teks kosong atau tidak dapat diproses."}

        proba = self.pipeline.predict_proba([bersih])[0]
        kelas = self.pipeline.classes_
        skor = {k: float(p) for k, p in zip(kelas, proba)}
        kategori = max(skor, key=skor.get)
        perlu = skor[kategori] < self.ambang
        return {"kategori": kategori, "skor": skor, "perlu_tinjauan": perlu, "pesan": ""}

    def prediksi_massal(self, df: pd.DataFrame, kolom: str = "teks") -> pd.DataFrame:
        hasil = [self.prediksi(t) for t in df[kolom].astype(str)]
        out = df.copy()
        out["kategori_prediksi"] = [h["kategori"] for h in hasil]
        out["keyakinan"] = [round(max(h["skor"].values()), 3) if h["skor"] else None
                            for h in hasil]
        out["perlu_tinjauan"] = [h["perlu_tinjauan"] for h in hasil]
        return out

    # ---------- Simpan / Muat ----------
    def simpan(self, path: Path = PATH_MODEL):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)

    @classmethod
    def muat(cls, path: Path = PATH_MODEL) -> "KeluhanClassifier":
        obj = cls()
        obj.pipeline = joblib.load(path)
        return obj
```

### 13.3 `src/train.py`

```python
"""Skrip pelatihan: python -m src.train"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

from src.classifier import KATEGORI, KeluhanClassifier
from src.preprocessing import bersihkan_teks

PATH_DATA = "keluhan_mahasiswa_150.csv"


def main():
    df = pd.read_csv(PATH_DATA).dropna(subset=["teks_keluhan", "kategori"])
    df = df.drop_duplicates(subset="teks_keluhan")
    print("Distribusi kategori:\n", df["kategori"].value_counts(), "\n")

    df["teks_bersih"] = df["teks_keluhan"].apply(bersihkan_teks)
    df = df[df["teks_bersih"].str.len() > 0]

    X_latih, X_uji, y_latih, y_uji = train_test_split(
        df["teks_bersih"], df["kategori"],
        test_size=0.2, stratify=df["kategori"], random_state=42,
    )

    model = KeluhanClassifier()
    model.latih(X_latih, y_latih)

    laporan, matriks = model.evaluasi(X_uji, y_uji)
    print(laporan)

    Path("reports").mkdir(exist_ok=True)
    Path("reports/classification_report.txt").write_text(laporan, encoding="utf-8")

    plt.figure(figsize=(6, 5))
    sns.heatmap(matriks, annot=True, fmt="d", cmap="Blues",
                xticklabels=KATEGORI, yticklabels=KATEGORI)
    plt.xlabel("Prediksi")
    plt.ylabel("Label Sebenarnya")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("reports/confusion_matrix.png", dpi=150)

    model.simpan()
    print("Model tersimpan di models/model_svm.joblib")


if __name__ == "__main__":
    main()
```

### 13.4 `app.py` (Gradio)

```python
"""Aplikasi Gradio: python app.py"""
from pathlib import Path
import tempfile

import gradio as gr
import pandas as pd

from src.classifier import KeluhanClassifier

DISCLAIMER = ("⚠️ **Catatan:** Hasil ini adalah **prediksi sistem AI**, bukan keputusan final. "
              "Mohon diperiksa kembali oleh petugas yang berwenang. "
              "Jangan memasukkan data pribadi (nama, NIM, nomor telepon).")

model = KeluhanClassifier.muat()


def klasifikasi_teks(teks):
    if not teks or not teks.strip():
        return None, "Silakan masukkan teks keluhan."
    h = model.prediksi(teks)
    if h["kategori"] is None:
        return None, h["pesan"]

    pesan = f"**Prediksi kategori: {h['kategori']}**\n\n"
    if h["perlu_tinjauan"]:
        pesan += ("🔶 Keyakinan model **rendah**, sangat disarankan untuk "
                  "ditinjau manusia.\n\n")
    pesan += DISCLAIMER
    return h["skor"], pesan


def klasifikasi_csv(berkas):
    if berkas is None:
        return None, None, "Silakan unggah file CSV."
    path = berkas if isinstance(berkas, str) else berkas.name
    df = pd.read_csv(path)
    if "teks" not in df.columns:
        return None, None, "File CSV harus memiliki kolom bernama `teks`."

    hasil = model.prediksi_massal(df)
    keluaran = Path(tempfile.gettempdir()) / "hasil_klasifikasi.csv"
    hasil.to_csv(keluaran, index=False, encoding="utf-8-sig")
    return hasil, str(keluaran), "Selesai. " + DISCLAIMER


def baca_evaluasi():
    laporan = Path("reports/classification_report.txt")
    gambar = Path("reports/confusion_matrix.png")
    teks = laporan.read_text(encoding="utf-8") if laporan.exists() else "Belum ada laporan."
    return teks, str(gambar) if gambar.exists() else None


with gr.Blocks(title="Klasifikasi Keluhan Mahasiswa") as demo:
    gr.Markdown("# 🎓 Klasifikasi Otomatis Keluhan Mahasiswa\n"
                "Kategori: **Akademik**, **Fasilitas**, **Teknologi**")

    with gr.Tab("Klasifikasi Teks"):
        masukan = gr.Textbox(lines=4, label="Tulis keluhan Anda",
                             placeholder="Contoh: Wifi di perpustakaan sering putus...")
        tombol = gr.Button("Klasifikasikan", variant="primary")
        label_out = gr.Label(label="Skor Keyakinan per Kategori")
        info_out = gr.Markdown()
        tombol.click(klasifikasi_teks, masukan, [label_out, info_out])

    with gr.Tab("Klasifikasi CSV"):
        berkas = gr.File(label="Unggah CSV (kolom: teks)", file_types=[".csv"])
        tombol_csv = gr.Button("Proses CSV", variant="primary")
        tabel = gr.Dataframe(label="Hasil Klasifikasi")
        unduh = gr.File(label="Unduh Hasil")
        info_csv = gr.Markdown()
        tombol_csv.click(klasifikasi_csv, berkas, [tabel, unduh, info_csv])

    with gr.Tab("Evaluasi Model"):
        tombol_ev = gr.Button("Tampilkan Evaluasi")
        laporan_out = gr.Textbox(label="Classification Report", lines=12)
        gambar_out = gr.Image(label="Confusion Matrix")
        tombol_ev.click(baca_evaluasi, None, [laporan_out, gambar_out])

    gr.Markdown(DISCLAIMER)

if __name__ == "__main__":
    demo.launch()
```

### 13.5 Tuning dengan GridSearchCV (opsional)

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

pipe = Pipeline([("tfidf", TfidfVectorizer(sublinear_tf=True)),
                 ("svm", SVC(probability=True, class_weight="balanced", random_state=42))])

param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "svm__kernel": ["linear", "rbf"],
    "svm__C": [0.1, 1, 10],
}

grid = GridSearchCV(pipe, param_grid, cv=5, scoring="f1_macro", n_jobs=-1)
grid.fit(X_latih, y_latih)
print("Parameter terbaik:", grid.best_params_)
print("F1 macro (CV):", grid.best_score_)
```

### 13.6 Baseline Pembanding (Naive Bayes)

```python
from sklearn.naive_bayes import MultinomialNB

nb = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
               ("nb", MultinomialNB())])
nb.fit(X_latih, y_latih)
# Bandingkan F1 macro Naive Bayes vs SVM di dokumen sebagai dasar pemilihan algoritma.
```

---

## 14. 📊 Evaluasi Model

### 14.1 Skema Pengujian

- Pembagian data **80% latih / 20% uji** dengan `stratify` agar proporsi kelas terjaga.
- Untuk dataset kecil, tambahkan **5-fold cross-validation** agar hasil lebih stabil.

### 14.2 Metrik

| Metrik | Arti |
|---|---|
| **Accuracy** | Persentase prediksi benar dari seluruh data uji |
| **Precision** | Dari semua yang diprediksi kelas X, berapa yang benar |
| **Recall** | Dari semua data kelas X sebenarnya, berapa yang berhasil ditemukan |
| **F1-score** | Rata-rata harmonik precision dan recall |
| **Macro-F1** | Rata-rata F1 semua kelas (adil untuk tiap kelas) |
| **Confusion matrix** | Tabel prediksi vs label sebenarnya, menunjukkan kelas yang sering tertukar |

> Lihat metrik **per kelas**, bukan hanya akurasi total, agar sesuai prinsip keadilan.

### 14.3 Tabel Hasil (isi setelah pelatihan)

| Model | Accuracy | Macro-F1 | Catatan |
|---|---|---|---|
| Naive Bayes (baseline) | _isi_ | _isi_ | |
| SVM linear | _isi_ | _isi_ | |
| SVM RBF | _isi_ | _isi_ | |
| SVM terbaik (setelah tuning) | _isi_ | _isi_ | Parameter: _isi_ |

### 14.4 Analisis Kesalahan

Setelah pelatihan, kumpulkan teks yang salah diprediksi, lalu tulis analisisnya:

```python
salah = df_uji[df_uji["label"] != df_uji["prediksi"]]
print(salah[["teks", "label", "prediksi"]])
```

Pertanyaan analisis: kategori mana yang paling sering tertukar? Apakah karena kasus abu-abu? Kata apa yang menyebabkan salah arah?

---

## 15. ⚖️ Etika Penggunaan AI

Penerapan etika pada proyek ini merujuk pada **UNESCO Recommendation on the Ethics of AI (2021)** dan **NIST AI Risk Management Framework 1.0 (2023)**.

| Prinsip | Risiko | Langkah Mitigasi pada Proyek | Bukti di Sistem |
|---|---|---|---|
| **Privasi** | Keluhan bisa memuat nama, NIM, atau kontak pribadi | Dataset tanpa identitas; anonimisasi otomatis (regex) pada preprocessing; peringatan di UI agar tidak memasukkan data pribadi | `anonimkan()` di `preprocessing.py`; teks disclaimer di Gradio |
| **Keadilan** | Model bias ke kategori dengan data lebih banyak; gaya bahasa tertentu kurang dikenali | Jumlah data seimbang; `class_weight="balanced"`; variasi gaya bahasa; evaluasi per kelas | Distribusi label dan classification report |
| **Transparansi** | Pengguna mengira hasil AI pasti benar | Menyatakan bahwa hasil adalah prediksi; menampilkan skor keyakinan; mendokumentasikan sumber data (termasuk yang dibantu AI) | Disclaimer + skor keyakinan + kolom `sumber` |
| **Pengawasan manusia** | Keputusan salah diterapkan otomatis | Peringatan keyakinan rendah; hasil dapat diperiksa dan dikoreksi staf; sistem hanya alat bantu pemilahan awal | Flag `perlu_tinjauan`; unduhan CSV untuk verifikasi |
| **Akuntabilitas** *(tambahan)* | Tidak jelas siapa yang bertanggung jawab | Penanggung jawab keputusan akhir adalah staf kampus, bukan sistem; versi model dan data didokumentasikan | Dokumentasi di repositori |
| **Batasan sistem** *(tambahan)* | Penyalahgunaan untuk menilai individu | Sistem hanya untuk 3 kategori; tidak mengidentifikasi atau menilai pengirim | Bagian *Ruang Lingkup* dan *Keterbatasan* |

### Alur Pengawasan Manusia

```
Keluhan masuk → Prediksi AI (kategori + keyakinan)
              → Staf meninjau → Benar: teruskan ke unit terkait
                              → Salah: koreksi label (dicatat untuk perbaikan model)
```

### Rujukan Etika

- UNESCO (2021). *Recommendation on the Ethics of Artificial Intelligence*. https://www.unesco.org/ethics-ai/en/recommendation
- NIST (2023). *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*. https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10

---

## 16. 🚧 Keterbatasan Sistem

1. **Ukuran dataset kecil**: model dapat kurang general pada keluhan dengan gaya bahasa yang belum pernah dilihat.
2. **Hanya 3 kategori**: keluhan di luar kategori (misalnya keuangan, kemahasiswaan) akan dipaksa masuk ke salah satu kategori.
3. **Kasus abu-abu**: keluhan yang menyentuh dua kategori sulit diklasifikasi dengan satu label.
4. **Bahasa campuran dan slang**: singkatan atau bahasa daerah yang tidak ada di kamus normalisasi dapat menurunkan akurasi.
5. **Skor keyakinan bukan jaminan**: probabilitas SVM adalah estimasi dan dapat terlalu percaya diri.
6. **Anonimisasi berbasis regex**: tidak dapat mendeteksi semua nama orang. Pengguna tetap diminta tidak menulis data pribadi.
7. **Tidak menangkap konteks panjang**: TF-IDF tidak memahami urutan dan makna kalimat secara mendalam.

---

## 17. 👥 Pembagian Tugas Kelompok

> Maksimal 3 anggota per kelompok. Isi nama dan NIM, sesuaikan tugas sesuai kesepakatan.

| Anggota | NIM | Peran Utama | Tanggung Jawab |
|---|---|---|---|
| **Lyson Manik** (Perwakilan) | _isi_ | _isi, contoh: Koordinator + Dataset_ | Komunikasi dengan dosen, pembuatan & pelabelan dataset, dokumen etika AI |
| _Anggota 2_ | _isi_ | _contoh: Model AI_ | `preprocessing.py`, `classifier.py`, `train.py`, evaluasi, tuning |
| _Anggota 3_ | _isi_ | _contoh: Antarmuka + Dokumentasi_ | `app.py` (Gradio), integrasi, diagram fitur, manual pembuatan program |

**Tugas bersama:** pengisian dataset, uji coba aplikasi, penulisan dokumen, dan **video YouTube (semua anggota wajib tampil dan berbicara)**.

---

## 18. 🗺️ Rencana Pengembangan (Roadmap)

| Tahap | Kegiatan | Keluaran | Status |
|---|---|---|---|
| 1 | Persetujuan judul dan metode dengan dosen | Persetujuan | ⬜ |
| 2 | Penyusunan panduan pelabelan | `docs/panduan_pelabelan.md` | ⬜ |
| 3 | Pengumpulan dan pelabelan dataset (≥100, target ±300) | `keluhan_mahasiswa_150.csv` | ⬜ |
| 4 | Implementasi preprocessing | `src/preprocessing.py` | ⬜ |
| 5 | Pelatihan SVM dan baseline | `src/train.py`, model | ⬜ |
| 6 | Tuning dan evaluasi | `reports/` | ⬜ |
| 7 | Pembuatan antarmuka Gradio | `app.py` | ⬜ |
| 8 | Fitur tambahan (CSV, peringatan, evaluasi) | Aplikasi lengkap | ⬜ |
| 9 | Penyusunan dokumen laporan | Dokumen PDF/Word | ⬜ |
| 10 | Pembuatan video YouTube | Tautan video | ⬜ |
| 11 | Pengujian akhir dan pengumpulan (minggu ke-15) | Seluruh artefak | ⬜ |

### Ide Pengembangan Lanjutan

- Menambah kategori (Keuangan, Kemahasiswaan, Layanan Administrasi).
- Menambah deteksi **tingkat urgensi** atau **sentimen**.
- Mencoba model lain (Logistic Regression, Random Forest, IndoBERT) sebagai pembanding.
- Menambah fitur penjelasan prediksi (kata yang paling berpengaruh).
- Pelatihan ulang berkala memakai data koreksi dari staf.

---

## 19. ✅ Checklist Pengumpulan Proyek

Sesuai ketentuan penilaian (total 100 poin). Dikumpulkan pada **akhir minggu ke-15**.

| Komponen | Bobot | Status |
|---|---|---|
| **Source code**: kelas AI (Python) | 20 | ⬜ |
| **Source code**: antarmuka sistem (Gradio) | 10 | ⬜ |
| **Dataset** (min. 100 data) | 15 | ⬜ |
| **Dokumen**: halaman sampul + kelompok | 1 | ⬜ |
| **Dokumen**: tugas anggota pada proyek | 2 | ⬜ |
| **Dokumen**: deskripsi singkat aplikasi | 2 | ⬜ |
| **Dokumen**: rancangan fitur aplikasi (diagram) | 5 | ⬜ |
| **Dokumen**: etika AI yang dianut + bukti rujukan | 10 | ⬜ |
| **Manual pembuatan program** (berisi koding dan cara pembuatannya) | 10 | ⬜ |
| **Video YouTube** (penjelasan oleh seluruh anggota) | 25 | ⬜ |
| **Total** | **100** | |

### Checklist Video YouTube (bobot terbesar)

- [ ] Semua anggota tampil dan berbicara.
- [ ] Menjelaskan latar belakang dan tujuan singkat.
- [ ] Menjelaskan alur: dataset → preprocessing → TF-IDF → SVM → Gradio.
- [ ] Demo aplikasi langsung (teks tunggal dan CSV).
- [ ] Menunjukkan hasil evaluasi (akurasi, confusion matrix).
- [ ] Menjelaskan penerapan etika AI (privasi, keadilan, transparansi, pengawasan manusia).
- [ ] Audio jelas dan layar terbaca.
- [ ] Diunggah ke YouTube dan tautan dicantumkan di dokumen.

### Checklist Final Sebelum Kumpul

- [ ] Aplikasi bisa dijalankan dari nol mengikuti README.
- [ ] `requirements.txt` lengkap.
- [ ] Tidak ada data pribadi di dataset.
- [ ] Model dan laporan evaluasi sudah dibuat.
- [ ] Tautan video bisa dibuka publik atau tidak terdaftar (unlisted).
- [ ] Nama dan NIM seluruh anggota tercantum.

---

## 20. 🔀 Panduan Kolaborasi (Git)

### Alur Dasar

```bash
git checkout -b fitur/nama-fitur      # buat branch baru
git add .
git commit -m "feat: tambah anonimisasi nomor telepon"
git push origin fitur/nama-fitur      # lalu buat Pull Request
```

### Konvensi Pesan Commit

| Awalan | Arti |
|---|---|
| `feat:` | Fitur baru |
| `fix:` | Perbaikan bug |
| `data:` | Perubahan dataset |
| `docs:` | Perubahan dokumentasi |
| `refactor:` | Perapian kode tanpa ubah perilaku |

### `.gitignore` yang Disarankan

```text
venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
.DS_Store
# Opsional: model besar tidak perlu di-commit
# models/*.joblib
```

### Aturan Kerja Tim

1. Jangan bekerja langsung di `main`.
2. Beri tahu anggota lain sebelum mengubah `keluhan_mahasiswa_150.csv` (hindari konflik).
3. Setiap perubahan dataset dicatat di pesan commit (`data: tambah 30 keluhan Teknologi`).

---

## 21. 🩺 Troubleshooting

| Masalah | Penyebab Umum | Solusi |
|---|---|---|
| `ModuleNotFoundError: Sastrawi` | Paket belum terpasang | `pip install PySastrawi` |
| `ModuleNotFoundError: src` | Menjalankan dari folder salah | Jalankan dari folder utama proyek dengan `python -m src.train` |
| `FileNotFoundError: models/model_svm.joblib` | Model belum dilatih | Jalankan `python -m src.train` dahulu |
| `ValueError: The least populated class...` | Data per kelas terlalu sedikit untuk split/CV | Tambah data per kategori |
| Akurasi sangat rendah | Data sedikit, label tidak konsisten | Periksa panduan pelabelan, tambah data, perbaiki label |
| Akurasi 100% | Kemungkinan data duplikat/bocor antar train dan uji | Hapus duplikat sebelum split, tambah variasi data |
| Pelatihan lambat | Stemming Sastrawi pada banyak teks | Normal untuk ratusan data; simpan hasil stemming ke kolom `teks_bersih` agar tidak diulang |
| Gradio tidak terbuka | Port terpakai | `demo.launch(server_port=7861)` |
| Kolom `teks` tidak ditemukan saat unggah CSV | Nama kolom berbeda | Ubah nama kolom menjadi `teks` |
| Karakter aneh di CSV (Excel) | Masalah encoding | Simpan CSV dengan UTF-8 |

---

## 22. ❓ FAQ

**Mengapa memakai SVM, bukan deep learning?**
Untuk dataset kecil sampai menengah dan teks pendek, TF-IDF + SVM sering memberi hasil yang kuat, cepat dilatih, tidak butuh GPU, dan mudah dijelaskan.

**Apakah 100 data cukup?**
Cukup untuk memenuhi syarat tugas, tetapi hasil evaluasi lebih bermakna dengan ±300 data (±100 per kategori).

**Bolehkah data dibuat dengan bantuan AI?**
Boleh, selama dicek manual, diberi penanda `ai_dibantu`, dan dicantumkan di dokumen sebagai bentuk transparansi.

**Bagaimana jika keluhan masuk dua kategori?**
Gunakan aturan akar masalah utama pada bagian 4.2 dan catat di tabel kasus abu-abu.

**Apakah skor keyakinan = peluang benar?**
Tidak sepenuhnya. Itu perkiraan model dan dapat terlalu percaya diri. Karena itu tetap dibutuhkan pengawasan manusia.

**Bisakah aplikasi dipakai tanpa model hasil pelatihan?**
Tidak. Jalankan `python -m src.train` terlebih dahulu agar `models/model_svm.joblib` tersedia.

---

## 23. 📚 Glosarium

| Istilah | Arti |
|---|---|
| **NLP** | Natural Language Processing, cabang AI yang memproses bahasa manusia |
| **Preprocessing** | Pembersihan dan penyiapan teks sebelum dimodelkan |
| **Stopword** | Kata umum yang kurang bermakna (yang, di, dan) |
| **Stemming** | Mengubah kata berimbuhan menjadi kata dasar |
| **TF-IDF** | Pembobotan kata berdasarkan frekuensi dan kelangkaannya di seluruh dokumen |
| **SVM** | Support Vector Machine, algoritma klasifikasi yang mencari batas pemisah dengan margin terbesar |
| **Kernel** | Fungsi yang menentukan bentuk batas pemisah pada SVM |
| **Hyperparameter** | Pengaturan model yang ditentukan sebelum pelatihan (misalnya `C`) |
| **Confusion matrix** | Tabel perbandingan prediksi dan label sebenarnya |
| **F1-score** | Gabungan precision dan recall |
| **Stratified split** | Pembagian data yang menjaga proporsi kelas |
| **Human-in-the-loop** | Manusia terlibat memeriksa/mengoreksi hasil AI |
| **Gradio** | Library Python untuk membuat antarmuka web aplikasi ML |

---

## 24. 🔗 Referensi

**Etika AI**
- UNESCO (2021). *Recommendation on the Ethics of Artificial Intelligence*. https://www.unesco.org/ethics-ai/en/recommendation
- NIST (2023). *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*. https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10

**Dokumentasi Teknis**
- scikit-learn: https://scikit-learn.org/stable/
- Gradio: https://www.gradio.app/docs
- PySastrawi: https://github.com/har07/PySastrawi

**Tambahkan di sini** referensi jurnal atau artikel tentang klasifikasi teks, TF-IDF, dan SVM yang kelompok gunakan di dokumen.

---

## 25. 📬 Tim dan Kontak

| Nama | NIM | Peran | Kontak |
|---|---|---|---|
| Lyson Manik | _isi_ | Perwakilan Kelompok 11 | _isi_ |
| _Anggota 2_ | _isi_ | _isi_ | _isi_ |
| _Anggota 3_ | _isi_ | _isi_ | _isi_ |

**Dosen Pengampu:** _isi nama dosen_
**Mata Kuliah:** 10S3001 – Kecerdasan Buatan (S1 Informatika)

---

> *Proyek ini dibuat untuk keperluan pembelajaran. Hasil klasifikasi merupakan prediksi sistem AI dan harus diperiksa kembali oleh manusia sebelum digunakan untuk pengambilan keputusan.*
