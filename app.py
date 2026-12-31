import html
import os
from email import message_from_bytes, policy
from pathlib import Path

import pandas as pd
import streamlit as st

from phishing import PhishingPredictor

st.set_page_config(page_title="Phishing Email Detector", page_icon="🛡", layout="wide")
# edit colours here: background, card, text, accent
THEMES = {"light": ("#ffffff", "#f5f5f7", "#1d1d1f", "#0066d6"),
          "dark": ("#000000", "#161618", "#f5f5f7", "#3ea6ff")}
MODEL_INFO = {"TF-IDF + LogReg": "Fast baseline based on word weights.",
              "Bi-LSTM": "Reads the word order in both directions.",
              "DistilBERT": "Pretrained transformer, best test score.",
              "Ensemble": "Weighted mix of DistilBERT and Bi-LSTM."}
MODEL_DETAILS = {  # how it works, how it was tuned, test mistakes at threshold 50%
    "TF-IDF + LogReg": ("Scores words and word pairs, then a logistic regression weighs them. Ignores word order.",
                        "Three values of C compared on the validation set.", 31, 55),
    "Bi-LSTM": ("Learns word vectors from scratch and reads each email forwards and backwards.",
                "Three configurations compared on validation, with early stopping.", 45, 55),
    "DistilBERT": ("A pretrained, smaller version of BERT, fine-tuned on these emails.",
                   "Two learning rates tried on 20% of training data, best epoch picked on validation.", 19, 22),
    "Ensemble": ("Averages the DistilBERT and Bi-LSTM scores.",
                 "The mixing weight was chosen on the validation set.", 24, 25)}
METRIC_INFO = {"Accuracy": "Share of all emails classified correctly.",
               "Precision": "Of the emails flagged as phishing, how many really were.",
               "Recall": "Of all real phishing emails, how many were caught.",
               "F1": "Balance of precision and recall.",
               "ROC AUC": "How well phishing is ranked above legitimate mail; 0.5 is guessing.",
               "Train seconds": "Training time; lower is faster. Not directly comparable between models."}


GUIDE = [
    ("comparison.png", "Model comparison",
     "<p>Each group of bars is one model and each colour is one score. A taller bar is better.</p>"
     "<p>The vertical axis does not start at 0, so small gaps look bigger than they are. DistilBERT is "
     "highest, but all four models are within about 1 point of each other.</p>"),
    ("roc.png", "ROC curve: catching phishing vs false alarms",
     "<p>Bottom axis: share of safe emails wrongly flagged. Side axis: share of phishing emails caught. "
     "“Positive label 1” means phishing.</p>"
     "<p>Each line shows this trade-off as the threshold changes. The best result is the top-left corner: "
     "many catches, few false alarms.</p>"
     "<p>The lines overlap because all models are very close. AUC sums up each line (1 is perfect): "
     "TF-IDF 0.9991, Bi-LSTM 0.9981, DistilBERT 0.9997, Ensemble 0.9996. The legend rounds these to 1.00, "
     "which does not mean perfect.</p>"),
    ("eda.png", "About the data",
     "<p><b>Left chart:</b> number of safe and phishing emails. The two groups are fairly balanced "
     "(about 55% safe, 45% phishing).</p>"
     "<p><b>Middle chart:</b> email length in words. Tall bars on the left mean most emails are short. "
     "Very long emails are grouped at 1,000 words.</p>"
     "<p><b>Right chart:</b> how much data remained at each cleaning step: from 59,436 emails to "
     "45,367 after removing repeated ones.</p>"),
]


EXPLAIN = [
    ("Accuracy", ["How many of all answers were right.",
                  "0.9940 means about 994 of 1,000 emails are judged correctly. Around 0.5 is like guessing."]),
    ("Precision", ["When the app says “phishing”, how often is that true?",
                   "0.9938 means about 994 of 1,000 warnings are real. A low value means many false alarms."]),
    ("Recall", ["Of all real phishing emails, how many are caught?",
                "0.9929 means about 993 of 1,000 are caught and 7 slip through. A low value is risky."]),
    ("F1", ["One score that balances precision and recall.",
            "It is high only when both are high: few false alarms and few missed emails."]),
    ("ROC AUC", ["Can the model rank phishing above safe mail?",
                 "0.9997 means it ranks them correctly in almost every pair. 0.5 is guessing."]),
    ("Train seconds", ["How long training took. Lower is faster, not more accurate.",
                       "Not a fair race: the Bi-LSTM time covers three runs, DistilBERT only the final one."]),
]
MODELS = [
    ("TF-IDF + LogReg", ["Like a checklist of telling words. Words such as “verify” or “prize” add weight.",
                         "It ignores word order."]),
    ("Bi-LSTM", ["Like reading a sentence from both ends, remembering the order of words.",
                 "It learned language only from our emails."]),
    ("DistilBERT", ["Like a reader who already studied lots of English, then practised on emails.",
                    "It understands context best, but is larger and slower."]),
    ("Ensemble", ["Like asking two readers (DistilBERT and Bi-LSTM) and combining their opinions.",
                  "It needs both models to run."]),
]


@st.cache_resource(show_spinner="Loading models...")
def load():
    predictor = PhishingPredictor("artifacts")
    source = "artifacts/distilbert"
    if not os.path.exists(source):
        try:
            source = st.secrets["HF_REPO"]
        except Exception:
            source = None
    if source:
        try:
            predictor.load_bert(source)
        except Exception as error:
            st.warning(f"DistilBERT unavailable: {error}")
    return predictor


def read_email(file):
    """Return (subject, body) from an .eml or .txt file."""
    data = file.getvalue()
    if not file.name.lower().endswith(".eml"):
        return "", data.decode("utf-8", errors="replace")
    msg = message_from_bytes(data, policy=policy.default)
    part = msg.get_body(preferencelist=("plain", "html"))
    try:
        body = part.get_content() if part else ""
    except (LookupError, ValueError):
        body = part.get_payload(decode=True).decode("utf-8", errors="replace")
    return str(msg["subject"] or ""), body


def percent(p):
    return ">99.9%" if p > 0.999 else "<0.1%" if p < 0.001 else f"{p:.1%}"


def table(df):
    st.markdown(f'<div class="table-wrap">{df.to_html(border=0)}</div>', unsafe_allow_html=True)


def block(markup):
    st.markdown(markup, unsafe_allow_html=True)


predictor = load()
topbar = st.container(key="topbar")
left, middle, right = topbar.columns([1.2, 3, 1.2], vertical_alignment="center")
mode = "dark" if right.toggle("Dark", key="dark") else "light"
colors = THEMES[mode]
PAGES = ["Overview", "Upload a file", "Type or paste", "Batch CSV", "Model performance"]
state = st.session_state
state.setdefault("page", PAGES[0])
state.setdefault("model", predictor.models[len(predictor.models[:3]) - 1])
state.setdefault("threshold", 0.5)
state["threshold"] = state["threshold"]  # keep the value while the slider is hidden


def choose(key, value):
    st.session_state[key] = value


def menu_item(key, value):
    st.button(value, key=f"{key}-{value}", on_click=choose, args=(key, value),
              type="primary" if state[key] == value else "tertiary")


CHECKS = ["Upload a file", "Type or paste", "Batch CSV"]
state.setdefault("open_check", False)


def toggle_check():
    st.session_state.open_check = not st.session_state.open_check


def model_settings():
    with st.container(key="settings"):
        st.markdown('<div class="menu-label">Model</div>', unsafe_allow_html=True)
        for name in predictor.models:
            menu_item("model", name)
        st.markdown('<div class="menu-label">Phishing threshold</div>', unsafe_allow_html=True)
        st.slider("Phishing threshold", 0.1, 0.9, step=0.05, key="threshold", label_visibility="collapsed")
        st.caption("← flags more emails · flags fewer →")


with left.popover("☰ Menu"):
    menu_item("page", "Overview")
    st.button("Check email ▾" if state.open_check else "Check email ▸", key="check-group",
              on_click=toggle_check, type="primary" if state.page in CHECKS else "tertiary")
    if state.open_check:
        with st.container(key="submenu"):
            for name in CHECKS:
                menu_item("page", name)
                if state.page == name:
                    model_settings()
    menu_item("page", "Model performance")
page, model, threshold = state.page, state.model, state.threshold
middle.markdown('<div class="wordmark"><span class="logo" role="img" aria-label="Phishing email detector"></span></div>', unsafe_allow_html=True)

css = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
variables = "".join(f"--{n}:{c};" for n, c in zip(("bg", "card", "ink", "accent"), colors))
block(f"<style>{css}\n:root{{{variables}}}</style>")  # @import must come first
def cards(items):
    block('<div class="grid">' + "".join(
        f'<div class="card"><h4>{title}</h4>' + "".join(f"<p>{line}</p>" for line in lines) + "</div>"
        for title, lines in items) + "</div>")


with st.container(key="introslot"):  # always present, so the layout never jumps
    if "intro_done" not in state:
        state.intro_done = True
        block('<div class="intro"><span class="logo big"></span></div>')

with st.container(key="view-" + page.replace(" ", "-").lower()):
    if page == "Overview":
        block('<div class="hero split"><div><p class="eyebrow">Email threat analysis</p>'
              '<h1>Think <em>before</em><br>you click.</h1></div>'
              '<div class="hero-side"><p>Check a suspicious email with four machine learning models '
              'before you trust its links.</p><div class="stats">'
              '<div><b>45,367</b><span>cleaned emails</span></div>'
              '<div><b>4</b><span>models compared</span></div>'
              '<div><b>0.9933</b><span>best test F1</span></div></div></div></div>')
    else:
        block(f'<div class="hero small"><h1>{"Check email" if page in CHECKS else page}</h1>'
              f'<p>{page if page in CHECKS else ""}</p></div>')
    if page in CHECKS:
        block(f'<div class="center"><span class="pill">Model: {model}</span>'
              f'<span class="pill">Threshold: {threshold:.2f}</span></div>')


    def go_check():
        st.session_state.page = "Upload a file"
        st.session_state.open_check = True


    if page == "Overview":
        st.subheader("How the models were tested")
        st.write("45,367 cleaned emails were split into 70% training, 15% validation (to choose settings) "
                 "and 15% test (6,806 emails, only for the final score). Near-duplicates were removed "
                 "before splitting, so the same email cannot appear in two parts.")
        cards([
            ("TF-IDF + LogReg", ["<b>How it works:</b> weighs distinctive words and word pairs. A simple baseline.",
                                 "<b>Tuning:</b> three regularisation values compared on validation.",
                                 "<b>Test:</b> F1 0.9860 · 31 false alarms · 55 missed."]),
            ("Bi-LSTM", ["<b>How it works:</b> reads up to 256 words forwards and backwards.",
                         "<b>Tuning:</b> three configurations, early stopping on validation F1.",
                         "<b>Test:</b> F1 0.9837 · 45 false alarms · 55 missed."]),
            ("DistilBERT", ["<b>How it works:</b> pretrained transformer, fine-tuned on these emails.",
                            "<b>Tuning:</b> two learning rates tried on 20% of training data.",
                            "<b>Test:</b> F1 0.9933 · 19 false alarms · 22 missed."]),
            ("Ensemble", ["<b>How it works:</b> mixes DistilBERT and Bi-LSTM scores.",
                          "<b>Tuning:</b> mixing weight chosen on validation.",
                          "<b>Test:</b> F1 0.9920 · 24 false alarms · 25 missed."])])
        st.subheader("What the threshold slider does")
        st.write("Each email gets a phishing score from 0 to 1. It is labelled phishing when the score "
                 "is at least the threshold. Moving the slider changes the decision, not the score.")
        cards([("← Left (0.1)", ["Strict. Catches more phishing, but more safe emails are flagged."]),
               ("Middle (0.5)", ["Default. A score of 50% or more counts as phishing. Test results use this."]),
               ("Right (0.9)", ["Lenient. Flags only very high scores, so more phishing can slip through."])])
        block('<div class="note"><b>Limitation</b><p>The models learned from older English emails and the '
              'phishing class also contains spam. A result is a warning sign, not proof.</p></div>')
        st.button("Start checking", type="primary", on_click=go_check)

    if page in CHECKS[:2]:
        upload, subject, body = None, "", ""
        if page == "Upload a file":
            upload = st.file_uploader("Email file (.eml or .txt)", type=["eml", "txt"])
            st.caption("Gmail: open the email, ⋮ menu, Download message.")
        else:
            subject = st.text_input("Subject (optional)")
            body = st.text_area("Email body", height=200)
        if st.button("Analyze email", type="primary"):
            if upload:
                subject, body = read_email(upload)
            text = f"{subject}\n{body}".strip()
            if not predictor.clean(text):
                st.warning("Upload a file first." if page == "Upload a file" and not upload
                           else "No readable text found.")
            else:
                p = float(predictor.predict([text], model)[0])
                kind, title = ("bad", "Likely phishing") if p >= threshold else ("good", "Likely legitimate")
                block(f'<div class="result {kind}"><h3>{title}</h3><b>{percent(p)}</b><p>phishing score</p>'
                      f'<div class="bar"><i style="width:{p * 100:.1f}%"></i></div>'
                      '<p>This is the model score, not proof. Very high values are common and can '
                      'still be wrong, especially for modern emails.</p></div>')
                words = predictor.top_words(text)
                if words:
                    chips = "".join(f'<span class="pill">{html.escape(w.replace("urltoken", "[link]"))}</span>'
                                    for w, _ in words)
                    block(f"<p>Words that raised suspicion (TF-IDF baseline)</p>{chips}")

    if page == "Batch CSV":
        st.caption("CSV with a 'subject' and/or 'body' column. The first 500 rows are checked.")
        file = st.file_uploader("CSV file", type="csv")
        if st.button("Analyze CSV", type="primary", disabled=file is None):
            try:
                file.seek(0)
                first = file.readline().decode("utf-8", errors="replace")
                file.seek(0)
                sep = ";" if first.count(";") > first.count(",") else ","
                df = pd.read_csv(file, sep=sep, nrows=500, encoding_errors="replace")
                df.columns = [str(c).strip().lower() for c in df.columns]
                cols = [c for c in ("subject", "body") if c in df.columns]
                if df.empty or not cols:
                    st.error(f"Need a 'subject' or 'body' column. Found: {', '.join(df.columns)}")
                else:
                    texts = df[cols].fillna("").astype(str).agg("\n".join, axis=1).tolist()
                    with st.spinner(f"Checking {len(texts)} emails..."):
                        scores = predictor.predict(texts, model)
                    df.insert(0, "prediction", ["Phishing" if p >= threshold else "Legitimate" for p in scores])
                    df.insert(1, "score", [percent(p) for p in scores])
                    flagged = int((scores >= threshold).sum())
                    st.success(f"{flagged} of {len(df)} emails flagged as phishing.")
                    st.download_button("Download results", df.to_csv(index=False), "predictions.csv")
                    block("".join(
                        f'<div class="row {"bad" if r["prediction"] == "Phishing" else "good"}">'
                        f'<strong>{r["prediction"]} · {html.escape(r["score"])}</strong>'
                        f'<p>{html.escape(" ".join(str(r.get(c, "")) for c in cols)[:180])}</p></div>'
                        for r in df.head(50).fillna("").to_dict("records")))
            except Exception as error:
                st.error(f"Could not process this CSV: {error}")

    if page == "Model performance":
        st.caption("Measured on 6,806 test emails not used for training. Scores closer to 1 are better.")
        if os.path.exists("assets/metrics.csv"):
            m = pd.read_csv("assets/metrics.csv", index_col=0)
            m.columns = list(METRIC_INFO)[:len(m.columns)]
            table(m.round(4).astype(object).fillna("-"))
        st.subheader("How to read the numbers")
        st.write("Every score except training time runs from 0 to 1. Closer to 1 is better, "
                 "closer to 0 is worse. Examples below use DistilBERT.")
        cards(EXPLAIN)
        st.subheader("The four models in plain words")
        cards(MODELS)
        block('<div class="card wide"><h4>Which one is best?</h4>'
              '<p><b>1. DistilBERT</b> F1 0.9933. About 41 mistakes in 6,806 emails.</p>'
              '<p><b>2. Ensemble</b> F1 0.9920. About 49 mistakes. Mixing did not help.</p>'
              '<p><b>3. TF-IDF + LogReg</b> F1 0.9860. About 86 mistakes. Simplest and fast.</p>'
              '<p><b>4. Bi-LSTM</b> F1 0.9837. About 100 mistakes.</p>'
              '<p>All four are close. Real emails today may be harder than this test.</p></div>')
        for image, title, text in GUIDE:
            if os.path.exists(f"assets/{image}"):
                st.subheader(title)
                st.image(f"assets/{image}")
                block(f'<div class="card">{text}</div>')