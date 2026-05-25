# =============================================================================
#  BookLens — Prediktor žanra knjige
#  Autor: Marta Žderić, Ivan Seletković, 2026
# =============================================================================

import re
import json
import joblib
import numpy as np
import streamlit as st

# Mora biti PRVI Streamlit poziv u aplikaciji
st.set_page_config(
    page_title="BookLens",
    page_icon="📖",
    layout="centered"
)

# CSS stilovi
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
  background-color: #080b12 !important;
  color: #e2e8f0 !important;
  font-family: 'Sora', sans-serif !important;
}

[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], #MainMenu, footer, header {
  display: none !important;
  visibility: hidden;
}

.block-container { padding: 2rem 1.5rem 4rem !important; max-width: 760px !important; }

.hero { display: flex; flex-direction: column; align-items: center; text-align: center; padding: 1.5rem 0 2.5rem; animation: fadeUp .5s ease both; }
.badge { display: inline-flex; align-items: center; gap: 6px; background: rgba(99,102,241,.12); border: 1px solid rgba(99,102,241,.3); color: #a5b4fc; font-size: .7rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; padding: 5px 14px; border-radius: 100px; margin-bottom: 1.5rem; }
.badge-dot { width: 6px; height: 6px; background: #6366f1; border-radius: 50%; animation: pulse 2s infinite; }
.hero-title { font-size: clamp(2rem, 5vw, 3rem); font-weight: 700; line-height: 1.15; color: #f8fafc; margin-bottom: 1rem; }
.hero-title span { background: linear-gradient(135deg, #818cf8, #c084fc, #f472b6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; }
.hero-subtitle { font-size: 1rem; color: #64748b; max-width: 480px; margin: 0 auto; line-height: 1.7; text-align: center; }

.genre-pills { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin: 1.75rem 0 2.5rem; }
.pill { font-size: .72rem; font-weight: 500; padding: 5px 14px; border-radius: 100px; border: 1px solid; }
.p-fantazija  { background: rgba(139,92,246,.1);  border-color: rgba(139,92,246,.35);  color: #c4b5fd; }
.p-triler     { background: rgba(239,68,68,.1);   border-color: rgba(239,68,68,.35);   color: #fca5a5; }
.p-scifi      { background: rgba(6,182,212,.1);   border-color: rgba(6,182,212,.35);   color: #67e8f9; }
.p-romantika  { background: rgba(236,72,153,.1);  border-color: rgba(236,72,153,.35);  color: #f9a8d4; }
.p-misterij   { background: rgba(245,158,11,.1);  border-color: rgba(245,158,11,.35);  color: #fcd34d; }
.p-horor      { background: rgba(20,184,166,.1);  border-color: rgba(20,184,166,.35);  color: #5eead4; }
.p-povijesna  { background: rgba(248,113,113,.1); border-color: rgba(248,113,113,.35); color: #fca5a5; }

.input-label-standalone { font-size: .8rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #475569; margin-bottom: .5rem; }
[data-testid="stTextArea"] { background: #0d1117; border: 1px solid #1e293b; border-radius: 16px; padding: 1.25rem 1.75rem 1.5rem !important; margin-bottom: 1.25rem; }
[data-testid="stTextArea"] textarea { background: #060910 !important; border: 1px solid #1e293b !important; border-radius: 10px !important; color: #e2e8f0 !important; font-family: 'Sora', sans-serif !important; font-size: .9rem !important; line-height: 1.65 !important; padding: 14px 16px !important; resize: vertical !important; }
[data-testid="stTextArea"] textarea:focus { border-color: #6366f1 !important; box-shadow: 0 0 0 3px rgba(99,102,241,.15) !important; }
[data-testid="stTextArea"] label { display: none !important; }

[data-testid="stButton"] > button { width: 100%; background: linear-gradient(135deg, #6366f1, #8b5cf6) !important; color: #fff !important; border: none !important; border-radius: 10px !important; padding: 14px 24px !important; font-family: 'Sora', sans-serif !important; font-size: .875rem !important; font-weight: 600 !important; box-shadow: 0 0 20px rgba(99,102,241,.25) !important; }
[data-testid="stButton"] > button:hover { transform: translateY(-1px) !important; box-shadow: 0 0 30px rgba(99,102,241,.4) !important; }


.result-card { background: linear-gradient(135deg, rgba(99,102,241,.08), rgba(139,92,246,.05)); border: 1px solid rgba(99,102,241,.25); border-radius: 16px; padding: 2rem; text-align: center; animation: fadeUp .4s ease both; position: relative; overflow: hidden; }
.result-card::before { content: ''; position: absolute; top: -40px; left: 50%; transform: translateX(-50%); width: 200px; height: 80px; background: radial-gradient(ellipse, rgba(99,102,241,.3), transparent 70%); pointer-events: none; }
.result-genre-label { font-size: .7rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: #6366f1; margin-bottom: .5rem; }
.result-genre-name  { font-size: 2.25rem; font-weight: 700; color: #f8fafc; margin-bottom: 1.5rem; }
.confidence-label   { font-size: .75rem; color: #475569; font-weight: 500; margin-bottom: .75rem; }
.confidence-bar-bg  { background: #1e293b; border-radius: 100px; height: 6px; overflow: hidden; margin-bottom: .5rem; }
.confidence-bar-fill{ height: 100%; border-radius: 100px; background: linear-gradient(90deg, #6366f1, #8b5cf6, #c084fc); }
.confidence-value   { font-family: 'JetBrains Mono', monospace; font-size: .85rem; color: #a5b4fc; }
.alt-section  { margin-top: 1.5rem; padding-top: 1.5rem; border-top: 1px solid #1e293b; }
.alt-title    { font-size: .7rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: #334155; margin-bottom: 1rem; }
.alt-row      { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
.alt-genre-name { font-size: .8rem; color: #94a3b8; width: 165px; text-align: left; flex-shrink: 0; }
.alt-bar-bg   { flex: 1; background: #1e293b; border-radius: 100px; height: 4px; overflow: hidden; }
.alt-bar-fill { height: 100%; border-radius: 100px; background: #334155; }
.alt-pct      { font-family: 'JetBrains Mono', monospace; font-size: .72rem; color: #475569; width: 38px; text-align: right; flex-shrink: 0; }

.stats-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 2.5rem; }
.stat-card  { background: #0d1117; border: 1px solid #1e293b; border-radius: 12px; padding: 1.25rem; text-align: center; }
.stat-value { font-family: 'JetBrains Mono', monospace; font-size: 1.4rem; font-weight: 500; color: #f8fafc; }
.stat-label { font-size: .7rem; font-weight: 500; color: #475569; letter-spacing: .06em; text-transform: uppercase; margin-top: 4px; }

.error-card { background: rgba(239,68,68,.06); border: 1px solid rgba(239,68,68,.2); border-radius: 12px; padding: 1rem 1.25rem; color: #fca5a5; font-size: .85rem; }
.footer     { text-align: center; color: #1e293b; font-size: .72rem; margin-top: 3rem; padding-top: 1.5rem; border-top: 1px solid #0f172a; letter-spacing: .04em; }

[data-testid="stExpander"] { background: transparent !important; border: 1px solid #1e293b !important; border-radius: 10px !important; margin-bottom: 2rem !important; }
[data-testid="stExpander"]:hover { border-color: #334155 !important; }
[data-testid="stExpander"] summary { padding: 12px 20px !important; font-family: 'Sora', sans-serif !important; font-size: .8rem !important; font-weight: 500 !important; color: #64748b !important; background: transparent !important; }
[data-testid="stExpander"] summary:hover { color: #a5b4fc !important; }
[data-testid="stExpander"] > div > div { padding: 0 12px 8px !important; }

@keyframes fadeUp { from { opacity: 0; transform: translateY(16px); } to { opacity: 1; transform: translateY(0); } }
@keyframes pulse  { 0%, 100% { opacity: 1; } 50% { opacity: .4; } }
</style>
""", unsafe_allow_html=True)

# Žanrovi — CSS klasa i emoji ikona
GENRES = {
    "Fantazija":             ("p-fantazija",  "🔮"),
    "Triler":                ("p-triler",     "🔪"),
    "Znanstvena fantastika": ("p-scifi",      "🚀"),
    "Romantika":             ("p-romantika",  "💌"),
    "Misterij":              ("p-misterij",   "🔍"),
    "Horor":                 ("p-horor",      "👻"),
    "Povijesna fikcija":     ("p-povijesna",  "📜"),
}

PILL_LABELS = {
    "Fantazija":             "🔮 Fantazija",
    "Triler":                "🔪 Triler",
    "Znanstvena fantastika": "🚀 Sci-Fi",
    "Romantika":             "💌 Romantika",
    "Misterij":              "🔍 Misterij",
    "Horor":                 "👻 Horor",
    "Povijesna fikcija":     "📜 Povijesna",
}

# =============================================================================
# FUNKCIJE
# =============================================================================

def preprocess(text: str) -> str:
    """Normalizacija teksta — mala slova, bez interpunkcije."""
    text = text.lower()
    text = re.sub(r"[^\wčćžšđ\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource(show_spinner=False)
def load_model():
    """Učitava model i metapodatke. Rezultat se kešira."""
    model = joblib.load("model/genre_pipeline.joblib")
    with open("model/meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def predict_genre(model, text: str):
    """Vraća predviđeni žanr, pouzdanost i rangiranu listu svih žanrova."""
    clean   = preprocess(text)
    proba   = model.predict_proba([clean])[0]
    classes = model.classes_
    top_idx = np.argmax(proba)
    ranked  = sorted(zip(classes, proba), key=lambda x: -x[1])
    return classes[top_idx], proba[top_idx], ranked


model, meta = load_model()

# =============================================================================
# UI
# =============================================================================

st.markdown("""
<div class="hero">
  <div class="badge"><span class="badge-dot"></span>Machine Learning &middot; 7 žanrova</div>
  <div class="hero-title">Prepoznaj žanr knjige<br><span>Odmah.</span></div>
  <p class="hero-subtitle">
    Unesite opis knjige i model strojnog učenja će klasificirati
    njezin žanr.
  </p>
</div>
""", unsafe_allow_html=True)

# Pill tagovi za žanrove
pills = '<div class="genre-pills">'
for genre, (css, _) in GENRES.items():
    pills += f'<span class="pill {css}">{PILL_LABELS[genre]}</span>'
pills += '</div>'
st.markdown(pills, unsafe_allow_html=True)

st.markdown('<div class="input-label-standalone">Opis knjige</div>', unsafe_allow_html=True)
description = st.text_area(
    label="",
    placeholder="A young detective returns to his hometown to investigate the disappearance of a childhood friend.",
    height=130,
)

btn = st.button("✦ Predvidi žanr", use_container_width=True)

_all_results = meta.get("all_results", {})
_best_name   = meta.get("best_model", "")
_sorted      = sorted(_all_results.items(), key=lambda x: x[1]["accuracy"], reverse=True)

_rows = ""
for name, res in _sorted:
    pct      = int(res["accuracy"] * 100)
    is_best  = name == _best_name
    label    = f"🥇 {name}" if is_best else name
    bold     = "font-weight:600;color:#a5b4fc;" if is_best else ""
    bar_col  = "background:linear-gradient(90deg,#6366f1,#8b5cf6);" if is_best else "background:#334155;"
    _rows += (
        f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">'
        f'<span style="font-size:.72rem;color:#94a3b8;width:160px;flex-shrink:0;{bold}">{label}</span>'
        f'<span style="flex:1;background:#1e293b;border-radius:100px;height:4px;overflow:hidden;">'
        f'<span style="display:block;height:100%;border-radius:100px;width:{pct}%;{bar_col}"></span></span>'
        f'<span style="font-size:.68rem;color:#475569;width:32px;text-align:right;{bold}">{pct}%</span>'
        f'</div>'
    )

_acc = int(meta.get("test_accuracy", 0) * 100)
_f1  = meta.get("test_f1", 0)

with st.expander("Kako funkcionira"):
    st.markdown(f"""
    <div style="padding:4px 0 8px;">
      <p style="font-size:.82rem;color:#64748b;line-height:1.7;margin-bottom:16px;">
        Model je treniran na javno dostupnom skupu opisa knjiga (CMU Book Summary Dataset, Wikipedia).<br>
        Uspoređeno je više algoritama — u aplikaciji je automatski korišten najbolji.<br>
        Rezultati ispod prikazuju predikciju i pouzdanost modela za svaki žanr.
      </p>
      <div style="margin-bottom:6px;font-size:.7rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:#334155;">Usporedba algoritama</div>
      {_rows}
      <div style="margin-top:12px;font-size:.72rem;color:#475569;">
        Pobjednik: <span style="color:#a5b4fc;">{_best_name}</span> &nbsp;·&nbsp;
        Točnost: <span style="color:#a5b4fc;">{_acc}%</span> &nbsp;·&nbsp;
        F1: <span style="color:#a5b4fc;">{_f1:.3f}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

if btn:
    if not description or len(description.strip()) < 20:
        st.markdown(
            '<div class="error-card">⚠️ Unesite opis od najmanje 20 znakova za točnu predikciju.</div>',
            unsafe_allow_html=True
        )
    else:
        with st.spinner("Analiziram opis..."):
            top_genre, top_conf, ranked = predict_genre(model, description)

        _, icon = GENRES.get(top_genre, ("", "📖"))
        conf_pct = int(top_conf * 100)

        st.markdown(f"""
        <div class="result-card">
          <div class="result-genre-label">Predviđeni žanr</div>
          <div class="result-genre-name">{icon} {top_genre}</div>
          <div class="confidence-label">Pouzdanost modela</div>
          <div class="confidence-bar-bg">
            <div class="confidence-bar-fill" style="width:{conf_pct}%"></div>
          </div>
          <div class="confidence-value">{conf_pct}%</div>
          <div class="alt-section">
            <div class="alt-title">Raspodjela po žanrovima</div>
        """, unsafe_allow_html=True)

        for genre, prob in ranked:
            pct       = int(prob * 100)
            _, g_icon = GENRES.get(genre, ("", "📖"))
            is_top    = genre == top_genre
            hl        = "style='color:#a5b4fc;'" if is_top else ""
            bar       = "background:linear-gradient(90deg,#6366f1,#8b5cf6);" if is_top else ""
            st.markdown(f"""
              <div class="alt-row">
                <div class="alt-genre-name" {hl}>{g_icon} {genre}</div>
                <div class="alt-bar-bg"><div class="alt-bar-fill" style="width:{pct}%;{bar}"></div></div>
                <div class="alt-pct" {hl}>{pct}%</div>
              </div>
            """, unsafe_allow_html=True)

        st.markdown("</div></div>", unsafe_allow_html=True)

acc     = int(meta["test_accuracy"] * 100)
samples = meta.get("num_samples", "?")

st.markdown(f"""
<div class="stats-grid">
  <div class="stat-card"><div class="stat-value">{acc}%</div><div class="stat-label">Točnost</div></div>
  <div class="stat-card"><div class="stat-value">{samples}</div><div class="stat-label">Primjera</div></div>
  <div class="stat-card"><div class="stat-value">7</div><div class="stat-label">Žanrova</div></div>
</div>
<div class="footer">Izgrađeno sa scikit-learn &middot; {meta['best_model']} &middot; TF-IDF</div>
""", unsafe_allow_html=True)