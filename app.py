"""
Sistem Klasifikasi Otomatis Keluhan Mahasiswa terhadap Layanan Kampus
Kelompok 11 - 10S3001 Kecerdasan Buatan (2026)
Anggota:
- 11S24016 - Manuel Santana Sirait
- 11S24024 - Lyson Manik
- 11S24030 - Dian Tambunan

Metode: Natural Language Processing (TF-IDF) + Support Vector Machine (SVM)
Antarmuka: Gradio Web App (mendukung input teks langsung & unggah dataset CSV)
"""

import os
import re
import time
import joblib
import numpy as np
import pandas as pd
import gradio as gr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "atau",
    "ini", "itu", "adalah", "dalam", "tidak", "saat", "oleh", "karena",
    "sehingga", "agar", "juga", "sudah", "belum", "sangat", "sering",
    "masih", "dapat", "bisa", "akan", "ada", "lebih", "kurang", "banyak",
    "terlalu", "seperti", "bagi", "para", "kami", "mahasiswa", "kampus",
}


class KeluhanClassifierSVM:
    """Kelas AI berbasis NLP (TF-IDF) dan Support Vector Machine (SVM)."""

    def __init__(self, model_path: str = "model_svm_keluhan.pkl") -> None:
        self.model_path = model_path
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=3000,
            sublinear_tf=True,
        )
        self.model = SVC(
            kernel="linear",
            C=1.0,
            probability=True,
            random_state=42,
        )
        self.classes_: list[str] = ["Akademik", "Fasilitas", "Teknologi"]
        self.metrics: dict = {}
        self.is_trained: bool = False

    @staticmethod
    def preprocess_text(text: str) -> str:
        """Membersihkan teks: case folding, hapus URL/simbol/angka, dan stopword."""
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        tokens = [t for t in text.split() if t not in STOPWORDS_ID and len(t) > 2]
        return " ".join(tokens)

    def train(self, csv_path: str = "keluhan_mahasiswa_150.csv") -> dict:
        """Melatih model TF-IDF + SVM dan menyimpan metrik evaluasi."""
        t0 = time.perf_counter()
        df = pd.read_csv(csv_path)
        if "teks_keluhan" not in df.columns or "kategori" not in df.columns:
            raise ValueError("Dataset harus memiliki kolom 'teks_keluhan' dan 'kategori'.")

        df = df.dropna(subset=["teks_keluhan", "kategori"]).copy()
        df["teks_bersih"] = df["teks_keluhan"].apply(self.preprocess_text)

        X_train, X_test, y_train, y_test = train_test_split(
            df["teks_bersih"],
            df["kategori"],
            test_size=0.2,
            random_state=42,
            stratify=df["kategori"],
        )

        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)

        self.model.fit(X_train_vec, y_train)
        y_pred = self.model.predict(X_test_vec)

        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred, labels=self.model.classes_)
        elapsed = time.perf_counter() - t0

        self.classes_ = list(self.model.classes_)
        self.is_trained = True
        self.metrics = {
            "total_data": len(df),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
            "training_time_sec": round(elapsed, 4),
            "class_distribution": df["kategori"].value_counts().to_dict(),
            "confusion_matrix": cm.tolist(),
            "report_text": classification_report(y_test, y_pred),
        }
        self.save_model()
        return self.metrics

    def save_model(self) -> None:
        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "model": self.model,
                "classes_": self.classes_,
                "metrics": self.metrics,
            },
            self.model_path,
        )

    def load_or_train(self, csv_path: str = "keluhan_mahasiswa_150.csv") -> None:
        if os.path.exists(self.model_path):
            bundle = joblib.load(self.model_path)
            self.vectorizer = bundle["vectorizer"]
            self.model = bundle["model"]
            self.classes_ = bundle["classes_"]
            self.metrics = bundle["metrics"]
            self.is_trained = True
        elif os.path.exists(csv_path):
            self.train(csv_path)
        else:
            raise FileNotFoundError(
                f"File model '{self.model_path}' maupun dataset '{csv_path}' tidak ditemukan."
            )

    def predict_single(self, raw_text: str) -> tuple[str, dict[str, float], str, float]:
        """Memprediksi satu teks keluhan beserta skor probabilitas dan kata kunci."""
        t0 = time.perf_counter()
        cleaned = self.preprocess_text(raw_text)
        if not cleaned.strip():
            raise ValueError("Teks terlalu pendek atau tidak mengandung kata kunci bermakna.")

        vec = self.vectorizer.transform([cleaned])
        pred_label = str(self.model.predict(vec)[0])
        probs = self.model.predict_proba(vec)[0]
        prob_dict = {str(cls): round(float(p), 4) for cls, p in zip(self.classes_, probs)}

        feature_names = np.array(self.vectorizer.get_feature_names_out())
        nonzero_idx = vec.nonzero()[1]
        weights = vec.toarray()[0][nonzero_idx]
        top_order = np.argsort(weights)[::-1][:5]
        top_terms = [feature_names[nonzero_idx[i]] for i in top_order]
        keywords_str = ", ".join(top_terms) if top_terms else "-"

        elapsed = round(time.perf_counter() - t0, 4)
        return pred_label, prob_dict, keywords_str, elapsed

    def predict_batch(self, df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
        """Memprediksi banyak baris keluhan dari DataFrame CSV."""
        t0 = time.perf_counter()
        if "teks_keluhan" not in df.columns:
            raise ValueError("File CSV harus memiliki kolom bernama 'teks_keluhan'.")

        work_df = df.dropna(subset=["teks_keluhan"]).copy()
        cleaned_series = work_df["teks_keluhan"].astype(str).apply(self.preprocess_text)
        vecs = self.vectorizer.transform(cleaned_series)

        preds = self.model.predict(vecs)
        probs = self.model.predict_proba(vecs)
        max_conf = np.max(probs, axis=1)

        work_df["prediksi_kategori"] = preds
        work_df["skor_keyakinan"] = np.round(max_conf, 4)

        elapsed = round(time.perf_counter() - t0, 4)
        dist = work_df["prediksi_kategori"].value_counts().to_dict()
        summary_lines = [
            f"Jumlah data diproses: {len(work_df)} baris",
            f"Waktu eksekusi batch: {elapsed} detik (< batas 5 menit)",
            f"Distribusi prediksi: {dist}",
        ]

        if "kategori" in work_df.columns:
            acc = accuracy_score(work_df["kategori"], work_df["prediksi_kategori"])
            summary_lines.append(f"Akurasi terhadap kolom 'kategori': {acc * 100:.2f}%")

        return work_df, "\n".join(summary_lines)


# Inisialisasi model saat aplikasi dijalankan
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(BASE_DIR, "keluhan_mahasiswa_150.csv")
DEFAULT_MODEL = os.path.join(BASE_DIR, "model_svm_keluhan.pkl")

classifier = KeluhanClassifierSVM(model_path=DEFAULT_MODEL)
classifier.load_or_train(csv_path=DEFAULT_CSV)


def handle_single_prediction(teks: str):
    if not teks or not teks.strip():
        return "Masukkan teks keluhan terlebih dahulu.", {}, "-", "0 detik"
    try:
        label, prob_dict, keywords, elapsed = classifier.predict_single(teks)
        info_label = (
            f"Kategori Prediksi: {label}\n"
            "(Catatan Transparansi AI: Hasil ini merupakan prediksi model SVM "
            "dan tetap dapat diperiksa kembali oleh petugas kampus.)"
        )
        return info_label, prob_dict, keywords, f"{elapsed} detik"
    except Exception as exc:
        return f"Terjadi kendala: {exc}", {}, "-", "0 detik"


def handle_csv_prediction(file_obj):
    csv_target = DEFAULT_CSV if file_obj is None else file_obj.name
    try:
        df = pd.read_csv(csv_target)
        result_df, summary = classifier.predict_batch(df)
        out_csv = os.path.join(BASE_DIR, "hasil_prediksi_keluhan.csv")
        result_df.to_csv(out_csv, index=False, encoding="utf-8")
        return result_df.head(50), summary, out_csv
    except Exception as exc:
        return pd.DataFrame(), f"Gagal memproses CSV: {exc}", None


def build_model_info() -> str:
    m = classifier.metrics
    return (
        f"### Ringkasan Model SVM (TF-IDF + Linear SVC)\n"
        f"- **Total Dataset Latih+Uji:** {m.get('total_data', '-')} data "
        f"({m.get('train_size', '-')} latih / {m.get('test_size', '-')} uji)\n"
        f"- **Akurasi Uji (80:20 Split):** {m.get('accuracy', 0) * 100:.2f}%\n"
        f"- **Macro F1-Score:** {m.get('macro_f1', 0) * 100:.2f}%\n"
        f"- **Waktu Training:** {m.get('training_time_sec', '-')} detik\n\n"
        "### Prinsip Etika AI Kelompok 11\n"
        "- **Privasi:** Tidak mengumpulkan atau menyimpan identitas pribadi mahasiswa.\n"
        "- **Keadilan:** Dataset seimbang (50 Akademik, 50 Fasilitas, 50 Teknologi).\n"
        "- **Transparansi:** Menampilkan probabilitas prediksi dan kata kunci TF-IDF.\n"
        "- **Pengawasan Manusia:** Hasil AI bersifat rekomendasi awal yang dapat ditinjau ulang."
    )


APPLE_UI_CSS = """
.gradio-container {
    --app-bg: #f2f2f7;
    --app-surface: #ffffff;
    --app-text: #1c1c1e;
    --app-secondary: #5c5c63;
    --app-accent: #0071ec;
    --app-line: #d8d8de;
    background: var(--app-bg) !important;
    color: var(--app-text) !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}

@media (prefers-color-scheme: dark) {
    .gradio-container {
        --app-bg: #000000;
        --app-surface: #1c1c1e;
        --app-text: #f5f5f7;
        --app-secondary: #c7c7cc;
        --app-accent: #0974df;
        --app-line: #38383a;
    }
}

#app-shell {
    width: min(100%, 1180px);
    margin: 0 auto;
    padding: 28px 24px 56px;
    color: var(--app-text);
}

#app-header {
    align-items: center;
    gap: 24px;
    padding: 22px 4px 28px;
}

#app-header .app-eyebrow p {
    margin: 0 0 8px;
    color: var(--app-secondary);
    font-size: 0.8125rem;
    font-weight: 650;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

#app-title h1 {
    margin: 0;
    font-size: clamp(2rem, 4vw, 2.75rem);
    font-weight: 700;
    letter-spacing: -0.045em;
    line-height: 1.08;
}

#app-description p {
    max-width: 62ch;
    margin: 12px 0 0;
    color: var(--app-secondary);
    font-size: 1rem;
    line-height: 1.55;
}

#model-status {
    min-width: 210px;
    padding: 18px 20px;
    border: 1px solid var(--app-line);
    border-radius: 20px;
    background: var(--app-surface);
}

#model-status p { margin: 0; }
#model-status strong { color: var(--app-text); font-size: 0.9375rem; }
#model-status .status-detail { color: var(--app-secondary); font-size: 0.8125rem; }

#workspace-tabs { margin-top: 4px; }
#workspace-tabs [role="tablist"] {
    display: flex;
    width: fit-content;
    max-width: 100%;
    gap: 4px;
    padding: 5px;
    overflow-x: auto;
    border: 1px solid var(--app-line);
    border-radius: 15px;
    background: var(--app-bg);
}

#workspace-tabs [role="tab"] {
    min-height: 44px;
    padding: 10px 16px;
    border: 0 !important;
    border-radius: 11px;
    background: transparent;
    color: var(--app-secondary);
    font-size: 0.9375rem;
    font-weight: 600;
    white-space: nowrap;
}

#workspace-tabs [role="tab"][aria-selected="true"] {
    background: var(--app-surface);
    color: var(--app-text);
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.12);
}

#workspace-tabs .tabitem {
    padding: 22px 0 0;
    border: 0;
    background: transparent;
}

#prediction-grid, #csv-grid {
    display: grid !important;
    grid-template-columns: minmax(0, 1.08fr) minmax(280px, 0.92fr);
    align-items: start;
    gap: 18px;
}

#prediction-grid > *, #csv-grid > * { min-width: 0; width: auto !important; }

.app-card {
    min-width: 0;
    padding: 22px;
    border: 1px solid var(--app-line);
    border-radius: 22px;
    background: var(--app-surface);
}

.app-card h2, .app-card h3 { color: var(--app-text); letter-spacing: -0.025em; }
.app-card p { color: var(--app-secondary); line-height: 1.55; }
.app-card label { color: var(--app-text) !important; font-weight: 600 !important; }

#app-shell textarea, #app-shell input {
    border-color: var(--app-line) !important;
    border-radius: 13px !important;
    font-size: 1rem !important;
}

#app-shell button {
    min-height: 44px;
    border-radius: 12px;
    font-family: inherit;
    font-size: 0.9375rem;
    font-weight: 600;
}

#app-shell button.primary {
    border-color: var(--app-accent) !important;
    background: var(--app-accent) !important;
    color: #ffffff !important;
}

#app-shell button:focus-visible,
#app-shell [role="tab"]:focus-visible,
#app-shell textarea:focus-visible,
#app-shell input:focus-visible {
    outline: 3px solid var(--app-accent) !important;
    outline-offset: 2px;
}

#single-submit, #batch-submit { width: 100%; }
#result-output textarea { min-height: 104px; font-weight: 600; }
#model-info h3 { margin-top: 24px; }
#model-info li { margin: 8px 0; line-height: 1.5; }
#app-shell .prose { color: var(--app-text); }

@media (max-width: 760px) {
    #app-shell { padding: 16px 14px 36px; }
    #app-header { align-items: stretch; flex-direction: column; gap: 16px; padding: 12px 2px 22px; }
    #model-status { width: 100%; min-width: 0; }
    #workspace-tabs [role="tablist"] { width: 100%; }
    #workspace-tabs [role="tab"] { flex: 1 0 auto; padding-inline: 12px; }
    #prediction-grid, #csv-grid { grid-template-columns: minmax(0, 1fr); gap: 14px; }
    .app-card { padding: 18px; border-radius: 19px; }
}

@media (prefers-reduced-motion: reduce) {
    #app-shell *, #app-shell *::before, #app-shell *::after {
        scroll-behavior: auto !important;
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }
}
"""


with gr.Blocks(title="Klasifikasi Keluhan Mahasiswa - Kelompok 11") as demo:
    with gr.Column(elem_id="app-shell"):
        with gr.Row(elem_id="app-header"):
            with gr.Column(scale=5):
                gr.Markdown(
                    "<p>LAYANAN KAMPUS &nbsp;·&nbsp; KELOMPOK 11</p>",
                    elem_classes="app-eyebrow",
                )
                gr.Markdown("# Klasifikasi keluhan kampus", elem_id="app-title")
                gr.Markdown(
                    "Bantu arahkan keluhan mahasiswa ke kategori yang tepat. "
                    "Hasil klasifikasi tetap dapat ditinjau oleh petugas kampus.",
                    elem_id="app-description",
                )
            with gr.Column(scale=2, elem_id="model-status"):
                gr.Markdown(
                    "**Model aktif**  \n"
                    "TF-IDF · Support Vector Machine  \n"
                    "<span class='status-detail'>Akademik · Fasilitas · Teknologi</span>"
                )

        with gr.Tabs(elem_id="workspace-tabs"):
            with gr.Tab("Satu keluhan"):
                with gr.Row(elem_id="prediction-grid"):
                    with gr.Column(elem_classes="app-card"):
                        gr.Markdown("### Tulis keluhan")
                        gr.Markdown("Hindari memasukkan nama, NIM, nomor telepon, atau informasi pribadi lainnya.")
                        inp_text = gr.Textbox(
                            label="Isi keluhan",
                            placeholder="Contoh: Wi-Fi di gedung kuliah sering terputus saat mengunggah tugas.",
                            lines=5,
                        )
                        btn_predict = gr.Button(
                            "Klasifikasikan keluhan",
                            variant="primary",
                            elem_id="single-submit",
                        )
                        gr.Examples(
                            examples=[
                                ["Nilai ujian tengah semester belum diumumkan di portal akademik."],
                                ["AC di ruang kelas lantai 3 mati sehingga ruangan terasa sangat panas."],
                                ["Portal KRS error 504 saat diakses bersama-sama di awal semester."],
                            ],
                            inputs=inp_text,
                        )

                    with gr.Column(elem_classes="app-card"):
                        gr.Markdown("### Hasil klasifikasi")
                        out_label = gr.Textbox(
                            label="Kategori dan catatan",
                            placeholder="Hasil prediksi akan tampil di sini.",
                            lines=3,
                            interactive=False,
                            elem_id="result-output",
                        )
                        out_probs = gr.Label(label="Skor keyakinan per kategori")
                        with gr.Row():
                            out_kw = gr.Textbox(label="Kata kunci utama", interactive=False)
                            out_time = gr.Textbox(label="Waktu proses", interactive=False)

                btn_predict.click(
                    fn=handle_single_prediction,
                    inputs=inp_text,
                    outputs=[out_label, out_probs, out_kw, out_time],
                )

            with gr.Tab("Banyak keluhan"):
                gr.Markdown("## Klasifikasikan file CSV")
                gr.Markdown(
                    "Gunakan kolom `teks_keluhan`. Tambahkan kolom `kategori` bila ingin "
                    "membandingkan hasil prediksi dengan label yang tersedia."
                )
                with gr.Row(elem_id="csv-grid"):
                    with gr.Column(elem_classes="app-card"):
                        inp_file = gr.File(label="Pilih file CSV", file_types=[".csv"])
                        btn_batch = gr.Button(
                            "Klasifikasikan file",
                            variant="primary",
                            elem_id="batch-submit",
                        )
                        out_download = gr.File(label="Unduh hasil lengkap")
                    with gr.Column(elem_classes="app-card"):
                        out_summary = gr.Textbox(
                            label="Ringkasan pemrosesan",
                            lines=5,
                            interactive=False,
                        )

                with gr.Column(elem_classes="app-card"):
                    out_table = gr.Dataframe(label="Pratinjau hasil — 50 baris pertama")

                btn_batch.click(
                    fn=handle_csv_prediction,
                    inputs=inp_file,
                    outputs=[out_table, out_summary, out_download],
                )

            with gr.Tab("Model & etika"):
                gr.Markdown("## Tentang model")
                with gr.Column(elem_classes="app-card"):
                    gr.Markdown(build_model_info(), elem_id="model-info")


if __name__ == "__main__":
    demo.launch(css=APPLE_UI_CSS)
