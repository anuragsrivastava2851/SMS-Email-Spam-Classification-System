import base64
import datetime
import inspect
import re
import sys
from pathlib import Path

import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from streamlit import runtime

# Lets "python app2.py" work too: it restarts the file with "streamlit run".
if __name__ == "__main__" and not runtime.exists():
    from streamlit.web import cli

    sys.argv = [
        "streamlit", "run", __file__,
        "--theme.base=light",
        "--theme.primaryColor=#1D4ED8",
        "--theme.backgroundColor=#F8FAFC",
        "--theme.secondaryBackgroundColor=#FFFFFF",
        "--theme.textColor=#0F172A",
    ]
    sys.exit(cli.main())

FOLDER = Path(__file__).parent  # model files sit next to this script

st.set_page_config(page_title="SpamShield", page_icon="🛡️", layout="wide")

# ---------------------------------------------------------------- styling
st.markdown("""<style>
:root {
  --navy: #0F2A4A; --blue: #1D4ED8; --ink: #0F172A; --muted: #475569;
  --line: #E2E8F0; --surface: #FFFFFF; --page: #F3F6FB; --radius: 12px;
}
.stApp {background: var(--page);}
.block-container {max-width: 1120px; padding: 4.5rem 2rem 3rem 2rem;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {background: var(--page);}

/* Header panel: brand row on top, hero message below */
.brand {background: var(--navy); border-radius: 16px; overflow: hidden; margin-bottom: 28px;}
.brand-top {display: flex; align-items: center; gap: 16px; padding: 18px 28px;
  border-bottom: 1px solid rgba(255,255,255,.12);}
.brand-top img {width: 52px; height: 52px; flex: none; display: block;}
.brand-text {flex: 1; min-width: 0;}
.brand .brand-name {color: #FFFFFF; font-size: 30px; font-weight: 800; line-height: 1.1; letter-spacing: -0.5px; margin: 0;}
.brand .brand-sub {color: #BFDBFE; font-size: 15px; margin: 4px 0 0 0;}
.online {flex: none; color: #166534; background: #DCFCE7; border-radius: 999px; padding: 6px 14px;
  font-size: 13px; font-weight: 600; white-space: nowrap;}
.hero-body {padding: 28px 28px 32px 28px;}
.brand .hero-title {color: #FFFFFF; font-size: 32px; font-weight: 800; line-height: 1.2; margin: 0;}
.brand .hero-text {color: #DBEAFE; font-size: 16px; margin: 10px 0 0 0;}

/* Section headings */
.section {margin: 34px 0 16px 0;}
.section h3 {color: var(--ink); font-size: 19px; font-weight: 700; margin: 0; padding: 0;}
.section span {color: var(--muted); font-size: 14px;}

/* Info cards */
.cards {display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 18px; margin-bottom: 20px;}
.card {background: var(--surface); color: var(--ink); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 20px 22px; box-shadow: 0 1px 3px rgba(15,42,74,.06);}
.card small {display: block; color: var(--muted); font-size: 13px; font-weight: 500;}
.card b {display: block; font-size: 21px; margin-top: 4px; line-height: 1.25;}
.card p {color: var(--muted); font-size: 13px; margin: 6px 0 0 0;}
.cards.two {grid-template-columns: repeat(2, 1fr);}
.cards.tight .card {padding: 14px 18px;}
.cards.tight .card b {font-size: 19px;}

/* Verdict */
.verdict {border-radius: var(--radius); padding: 18px 20px; border-left: 7px solid; margin-bottom: 18px; color: #334155;}
.verdict b {display: block; font-size: 24px; margin-bottom: 2px;}
.spam {background: #FEF2F2; border-color: #DC2626;} .spam b {color: #991B1B;}
.ham {background: #F0FDF4; border-color: #16A34A;} .ham b {color: #166534;}

.chip {display: inline-block; background: #FEF3C7; color: #78350F; border: 1px solid #FCD34D;
  border-radius: 999px; padding: 4px 12px; margin: 0 6px 8px 0; font-size: 13px;}

/* Inputs and buttons */
.stTextArea textarea {border: 1px solid #94A3B8; border-radius: 10px; font-size: 15px;}
.stButton button, .stDownloadButton button {border-radius: 8px; font-weight: 600; min-height: 2.6rem;}
.st-key-settings, .st-key-details {background: var(--surface); border-radius: var(--radius); padding: 14px 18px;}
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stMainBlockContainer"] {background: var(--page);}
[data-testid="stHeaderActionElements"], .section h3 a {display: none;}
div[data-baseweb="tab-panel"] {padding-top: 1.5rem;}
div[data-testid="stTabs"] {margin-top: 8px;}
.hint {color: var(--muted); font-size: 14px; margin: 20px 0 8px 0;}
.foot {text-align: center; color: var(--muted); font-size: 12px; margin-top: 32px;}

@media (max-width: 640px) {
  .brand-top {padding: 16px 20px; flex-wrap: wrap;}
  .brand .brand-name {font-size: 26px;}
  .brand .hero-title {font-size: 24px;}
  .hero-body {padding: 22px 20px 26px 20px;}
}
</style>""", unsafe_allow_html=True)

# Two-tone shield logo (light left half, deep blue right half), sent as an image
# because st.markdown strips inline SVG.
LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48">'
    '<path d="M24 3L6 9V23C6 34 14 42 24 45Z" fill="#60A5FA"/>'
    '<path d="M24 3L42 9V23C42 34 34 42 24 45Z" fill="#2563EB"/>'
    '<path d="M24 3L42 9V23C42 34 34 42 24 45C14 42 6 34 6 23V9Z" fill="none" stroke="#DBEAFE" stroke-width="1.6" stroke-linejoin="round"/>'
    '</svg>'
)
LOGO_URI = "data:image/svg+xml;base64," + base64.b64encode(LOGO_SVG.encode()).decode()


def box(key):
    """Bordered container with a key so CSS can target it."""
    try:
        return st.container(border=True, key=key)
    except TypeError:
        return st.container(border=True)


def section(title, note=""):
    st.markdown(f'<div class="section"><h3>{title}</h3>' + (f"<span>{note}</span>" if note else "") + "</div>",
                unsafe_allow_html=True)


def show_cards(items, tight=False, two=False):
    """items: list of (label, value, note)."""
    body = "".join(f'<div class="card"><small>{k}</small><b>{v}</b>' + (f"<p>{n}</p>" if n else "") + "</div>"
                   for k, v, n in items)
    st.markdown(f'<div class="cards{" tight" if tight else ""}{" two" if two else ""}">{body}</div>', unsafe_allow_html=True)


def stretch(fn):
    """Full width on both old and new Streamlit versions."""
    p = inspect.signature(fn).parameters.get("width")
    # Old versions of st.dataframe have a numeric width, so check the default type.
    if p is not None and isinstance(p.default, str):
        return {"width": "stretch"}
    return {"use_container_width": True}


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner="Loading model...")
def load_resources():
    model = joblib.load(FOLDER / "spam_model.pkl")
    tfidf = joblib.load(FOLDER / "vectorizer.pkl")
    try:
        stop = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        stop = set(stopwords.words("english"))
    return model, tfidf, PorterStemmer(), stop


try:
    model, tfidf, ps, stop_words = load_resources()
except FileNotFoundError as e:
    st.error(f"Model file not found: {e.filename}. Keep spam_model.pkl and vectorizer.pkl next to this file.")
    st.stop()


def clean_text(text):
    words = re.sub("[^a-z]", " ", str(text).lower()).split()
    return " ".join(ps.stem(w) for w in words if w not in stop_words)


def predict(cleaned_list, threshold):
    """Return (list of is_spam, list of probability or None)."""
    vectors = tfidf.transform(cleaned_list).toarray()
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vectors)[:, list(model.classes_).index(1)]
        return [bool(p >= threshold) for p in probs], [float(p) for p in probs]
    return [int(v) == 1 for v in model.predict(vectors)], [None] * len(cleaned_list)


def find_signals(text):
    low = text.lower()
    found = []
    if re.search(r"https?://|www\.", low):
        found.append("Contains a link")
    if re.search(r"\+?\d[\d\s-]{8,}\d", text):
        found.append("Contains a phone number")
    if re.search(r"[$€£₹]\s?\d|\b\d+\s?(rs|usd|inr)\b", low):
        found.append("Mentions money")
    if text.count("!") >= 2:
        found.append("Many exclamation marks")
    letters = [c for c in text if c.isalpha()]
    if len(letters) > 15 and sum(c.isupper() for c in letters) / len(letters) > 0.4:
        found.append("Mostly capital letters")
    words = ["limited", "bonus", "guaranteed", "loan", "reward", "act now", "winner", "credit", "free", "win", "won",
             "prize", "urgent", "claim", "cash", "offer", "click", "congratulations", "verify", "password",
             "suspended", "lottery"]
    hits = [w for w in words if re.search(rf"\b{w}\b", low)]
    if hits:
        found.append("Suspicious words: " + ", ".join(hits))
    return found


EXAMPLES = {
    "Prize scam": "Congratulations! You've won a $1,000 gift card. Click http://bit.ly/claim-now to claim your prize before midnight!",
    "Bank alert": "URGENT: Your bank account has been suspended. Verify your details now to avoid permanent closure.",
    "Work email": "Hi Rahul, the project review is moved to 3 PM tomorrow. Please share the updated slides before the meeting.",
}

st.session_state.setdefault("message", "")
st.session_state.setdefault("result", None)
st.session_state.setdefault("history", [])


def set_message(value):
    st.session_state.message = value
    st.session_state.result = None


def clear_history():
    st.session_state.history = []


# ---------------------------------------------------------------- header
st.markdown(
    f'<div class="brand"><div class="brand-top"><img src="{LOGO_URI}" alt="SpamShield logo">'
    '<div class="brand-text"><p class="brand-name">SpamShield</p>'
    '<p class="brand-sub">Check whether an SMS or email is spam.</p></div>'
    '<span class="online">● Model online</span></div>'
    '<div class="hero-body"><p class="hero-title">Detect spam in SMS and email, instantly</p>'
    '<p class="hero-text">Paste a message or upload a file to see the verdict and the warning signs.</p></div></div>',
    unsafe_allow_html=True)

show_cards([("Classifier", type(model).__name__, "Trained model"),
            ("Vocabulary", f"{len(tfidf.vocabulary_):,}", "Terms the model knows"),
            ("Supported input", "SMS and email", "Single message or CSV"),
            ("Language", "English", "Text only")])

section("This session")
summary = st.empty()

with box("settings"):
    s1, s2, s3 = st.columns([2, 1, 1], vertical_alignment="center") \
        if "vertical_alignment" in inspect.signature(st.columns).parameters else st.columns([2, 1, 1])
    threshold = s1.slider("Spam threshold (lower is stricter)", 0.10, 0.90, 0.50, 0.05)
    show_signals = s2.toggle("Show warning signs", value=True)
    show_clean = s3.toggle("Show cleaned text", value=False)

st.write("")

tab_check, tab_batch, tab_about = st.tabs(["Check a message", "Check a CSV file", "How it works"])

# ---------------------------------------------------------------- single message
with tab_check:
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.text_area("Message", key="message", height=220, placeholder="Paste your message here")
        b1, b2 = st.columns(2)
        analyze = b1.button("Analyze message", type="primary", **stretch(st.button))
        b2.button("Clear", on_click=set_message, args=("",), **stretch(st.button))

        st.markdown('<div class="hint">Try an example</div>', unsafe_allow_html=True)
        for col, (name, value) in zip(st.columns(3), EXAMPLES.items()):
            col.button(name, on_click=set_message, args=(value,), **stretch(st.button))

    if analyze:
        text = st.session_state.message.strip()
        if not text:
            st.session_state.result = None
            left.warning("Enter a message first.")
        else:
            cleaned = clean_text(text)
            flags, probs = predict([cleaned], threshold)
            st.session_state.result = {"text": text, "spam": flags[0], "prob": probs[0], "cleaned": cleaned}
            st.session_state.history.insert(0, {
                "Time": datetime.datetime.now().strftime("%H:%M:%S"),
                "Message": text[:60],
                "Result": "Spam" if flags[0] else "Not spam",
                "Spam probability": f"{probs[0]:.1%}" if probs[0] is not None else "n/a",
            })
            del st.session_state.history[25:]

    with right:
        res = st.session_state.result
        if res is None:
            st.info("Your result will appear here.")
        else:
            cls, title, note = (("spam", "Spam detected", "Do not click links or share personal details.")
                                if res["spam"] else
                                ("ham", "Not spam", "This message looks legitimate. Stay careful with links."))
            st.markdown(f'<div class="verdict {cls}"><b>{title}</b>{note}</div>', unsafe_allow_html=True)
            p = res["prob"]
            if p is not None:
                st.metric("Spam probability", f"{p:.1%}")
                st.progress(p)
            signs = find_signals(res["text"])
            risk = "n/a" if p is None else "High" if p >= 0.75 else "Medium" if p >= 0.4 else "Low"
            show_cards([("Risk level", risk, ""), ("Warning signs", len(signs), ""),
                        ("Characters", len(res["text"]), ""), ("Words", len(res["text"].split()), "")],
                       tight=True, two=True)

    res = st.session_state.result
    if res is not None and (show_signals or show_clean):
        section("Analysis details")
        with box("details"):
            if show_signals:
                st.markdown("**Warning signs**")
                signs = find_signals(res["text"])
                if signs:
                    st.markdown("".join(f'<span class="chip">{x}</span>' for x in signs), unsafe_allow_html=True)
                else:
                    st.write("None found.")
            if show_clean:
                st.markdown("**Cleaned text (model input)**")
                st.info(res["cleaned"] or "Nothing left after cleaning.")

    if st.session_state.history:
        section("Recent checks", "Last 25 messages from this session")
        st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True, **stretch(st.dataframe))
        h1, h2 = st.columns(2)
        h1.download_button("Download history", pd.DataFrame(st.session_state.history).to_csv(index=False).encode("utf-8"),
                           "history.csv", "text/csv", **stretch(st.download_button))
        h2.button("Clear history", on_click=clear_history, **stretch(st.button))

    section("Stay safe")
    show_cards([("Links", "Check first", "Do not open unexpected or shortened links."),
                ("Passwords and OTPs", "Never share", "A real bank will not ask for them by message."),
                ("Urgency", "Slow down", "Pressure to act quickly is a common scam tactic."),
                ("Sender", "Verify", "Contact the company through its official website.")])

# ---------------------------------------------------------------- CSV
with tab_batch:
    section("Check a CSV file", "Upload a file and pick the column that holds the messages.")
    upload = st.file_uploader("Upload a CSV file (first 5,000 rows are checked)", type=["csv"])
    if upload is not None:
        try:
            try:
                df = pd.read_csv(upload)
            except UnicodeDecodeError:
                upload.seek(0)
                df = pd.read_csv(upload, encoding="latin-1")
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            st.error("This file could not be read. Upload a valid CSV file.")
            df = pd.DataFrame()

        if not df.empty:
            names = ("text", "message", "v2", "email", "body", "sms")
            guess = next((i for i, c in enumerate(df.columns) if str(c).lower() in names), 0)
            column = st.selectbox("Column with the messages", df.columns, index=guess)
            if st.button("Analyze file", type="primary"):
                work = df.head(5000).copy()
                flags, probs = predict([clean_text(t) for t in work[column].fillna("")], threshold)
                work["Result"] = ["Spam" if f else "Not spam" for f in flags]
                work["Spam probability"] = probs
                m1, m2 = st.columns(2)
                m1.metric("Messages checked", len(work))
                m2.metric("Flagged as spam", sum(flags))
                st.dataframe(work, hide_index=True, **stretch(st.dataframe))
                st.download_button("Download results", work.to_csv(index=False).encode("utf-8"),
                                   "spamshield_results.csv", "text/csv")

# ---------------------------------------------------------------- about
with tab_about:
    section("How it works", "Every message goes through the same four steps.")
    show_cards([("Step 1", "Clean", "Lowercase the text and remove numbers and symbols."),
                ("Step 2", "Simplify", "Drop common words and reduce the rest to root forms."),
                ("Step 3", "Convert", "Turn the text into TF-IDF features."),
                ("Step 4", "Classify", "The model scores the features.")])
    st.info("The model works on English text. Treat the result as guidance, not a guarantee.")

# ---------------------------------------------------------------- session summary (fills the placeholder above)
with summary.container():
    total = len(st.session_state.history)
    spam = sum(h["Result"] == "Spam" for h in st.session_state.history)
    show_cards([("Messages checked", total, "Last 25 are kept"), ("Spam", spam, "Flagged this session"),
                ("Not spam", total - spam, "Looked legitimate"),
                ("Spam rate", f"{spam / total:.0%}" if total else "0%", "Share of checked messages")])

st.markdown('<div class="foot">© 2026 SpamShield. Built with Streamlit and NLTK.</div>', unsafe_allow_html=True)