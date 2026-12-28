"""Fill README.md and the notebook analysis. Usage: python finalize.py [DEMO_URL]"""
import csv
import json
import re
import sys
from pathlib import Path

REPO = "https://github.com/angielinaa/ml-uap"
NOTEBOOK = Path("Phishing_Email_Detection.ipynb")

EN = """## Analysis
- **DistilBERT is the best model** (F1 0.9933): about 19 false positives and 22 false negatives
  out of 6806 test emails. Its pretrained self-attention captures context.
- **Bi-LSTM** (F1 0.9837) is about 0.96 points lower: about 45 false positives and 55 false
  negatives. It learns its embeddings from scratch.
- **TF-IDF + Logistic Regression** (F1 0.9860) slightly beats Bi-LSTM, which suggests that
  distinctive words already separate the classes well in this dataset.
- **The ensemble** (F1 0.9920) does not improve on DistilBERT alone.
- Training times are not a fair comparison: the Bi-LSTM time covers three tuning runs, while the
  DistilBERT time covers only the final training.

"""

ID = """### Catatan analisis
- **Model terbaik:** DistilBERT (F1 0,9933), karena pretrained dan self-attention menangkap konteks.
- **Kesalahan DistilBERT:** sekitar 19 false positive dan 22 false negative dari 6.806 email test.
- **Bi-LSTM:** F1 0,9837, sekitar 45 false positive dan 55 false negative.
- **Baseline TF-IDF:** F1 0,9860, sedikit di atas Bi-LSTM. Kata khas sudah sangat membedakan kedua kelas.
- **Ensemble:** F1 0,9920, tidak lebih baik daripada DistilBERT sendiri.
- **Prioritas error:** false negative lebih berbahaya karena phishing lolos ke pengguna.
- **Trade-off:** DistilBERT paling akurat, tetapi modelnya jauh lebih besar dan lebih lambat.
- **Keterbatasan:** email lama berbahasa Inggris, kelas phishing memuat spam, dan sumber tiap kelas
  berbeda, sehingga performa di email masa kini kemungkinan lebih rendah."""

# guard: the text above is only valid for these results
with open("assets/metrics.csv", newline="", encoding="utf-8") as f:
    f1 = {row[""]: round(float(row["f1"]), 4) for row in csv.DictReader(f)}
expected = {"TF-IDF + LogReg": 0.986, "Bi-LSTM": 0.9837, "DistilBERT": 0.9933, "Ensemble": 0.992}
if f1 != expected:
    sys.exit(f"metrics.csv berbeda dari hasil yang dianalisis: {f1}")

readme = Path("README.md")
text = readme.read_text(encoding="utf-8")
text = re.sub(r"https://github\.com/USERNAME/[\w-]+", REPO, text)
text = text.replace("cd phishing-email-detection-bilstm-distilbert", "cd ml-uap")
if len(sys.argv) > 1:
    text = re.sub(r"(## Live Demo\s+)\S+", lambda m: m.group(1) + sys.argv[1], text)
if "## Analysis\n" not in text:
    text = text.replace("## Limitations", EN + "## Limitations")
readme.write_text(text, encoding="utf-8")
print("README.md diperbarui")

nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"
         and "".join(c["source"]).startswith("### Catatan analisis")]
if cells:
    cells[0]["source"] = ID.splitlines(keepends=True)
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Catatan analisis di notebook diisi")
else:
    print("Cell 'Catatan analisis' tidak ditemukan")
if "YOUR-APP" in text:
    print("Link demo belum diisi: python finalize.py https://nama-app.streamlit.app")
if not any(c.get("outputs") for c in nb["cells"]):
    print("Notebook belum ada outputnya: ganti dengan versi hasil run dari Colab, lalu jalankan lagi")