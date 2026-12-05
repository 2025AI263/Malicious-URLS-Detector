"""
app.py - Streamlit dashboard for the malicious URL detector.

Run:  streamlit run app.py

Only the look of the page and the layout live here. Predictions still come from
predict_url() in src/predict.py, and the dashboard reads the files that
src/train.py writes into reports/ (metrics.json, model_comparison.csv, PNG plots).
"""
import base64
import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from src.predict import MODEL_PATH, predict_url

st.set_page_config(page_title="Malicious URL Detector", page_icon="🛡️", layout="wide")

REPORTS = Path("reports")
MODEL_NAMES = {"logreg": "Logistic Regression", "rf": "Random Forest", "gb": "Gradient Boosting"}

# Accent colours for the cards (mint / green / sky-blue family)
TEAL, SKY, MINT, AQUA, OCEAN, SLATE, ROSE = "#0B7A74", "#1F7FC0", "#178A63", "#0E8DA3", "#244E7C", "#52717A", "#C7466A"

SAMPLES = {
    "safe": "https://www.wikipedia.org\nhttps://www.google.com\nhttps://www.python.org/downloads/",
    "risky": "http://paypa1-secure-login.xyz/verify\nhttp://192.168.4.5:8080/login.html\n"
             "http://free-bonus-update.top/account.php?id=88421",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
:root{
  --ink:#06302E; --ink2:#0E4743; --muted:#4D6D6C; --line:#BFE3D5;
  --deep:#072F33; --deep2:#0B4650; --teal:#0B7A74; --sky:#1F7FC0; --green:#178A63; --rose:#C7466A; --mint:#7DF0C8;
  --danger:#C7466A; --danger-bg:#FBE3EA; --ok:#12794F; --ok-bg:#D6F3E5; --err:#52717A; --err-bg:#E4EDF0;
}
.stApp{background:linear-gradient(165deg,#A6E2CD 0%,#7ECFB4 45%,#5DB89E 100%); background-attachment:fixed; color:var(--ink);
  font-family:'DM Sans',sans-serif;}
[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:transparent;}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,.stApp textarea,.stApp button{font-family:'DM Sans',sans-serif;}
header[data-testid="stHeader"]{background:transparent;}
[data-testid="stAppDeployButton"],.stAppDeployButton{display:none;}
#MainMenu,footer{visibility:hidden;}
.block-container{max-width:1200px; padding-top:1.6rem; padding-bottom:3rem;}

/* ---------- sidebar (dark) ---------- */
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#072F33 0%,#0A4048 60%,#0B4650 100%); border-right:none;}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg{color:#CFEDE4;}
.brand{display:flex; gap:12px; align-items:center; background:linear-gradient(135deg,#7DF0C8,#5CC8F5);
  color:#06302E; padding:14px 16px; border-radius:16px; margin-bottom:22px; box-shadow:0 8px 20px rgba(0,0,0,.25);}
.brand-logo{font-size:1.5rem; background:rgba(255,255,255,.55); border-radius:12px; width:44px; height:44px;
  display:flex; align-items:center; justify-content:center;}
.brand-name{font-family:'Plus Jakarta Sans',sans-serif; font-weight:800; font-size:1.08rem; line-height:1.2;}
.brand-sub{font-size:.78rem; font-weight:600; opacity:.75;}
.side-title{font-size:.74rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; color:var(--mint); margin:6px 0 2px;}
.side-note{font-size:.86rem; color:#CDEBE2; background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.14);
  border-radius:12px; padding:11px 13px; margin-top:4px; line-height:1.55;}
.side-note b{color:#fff;}
.side-facts{background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.14); border-radius:14px; padding:6px 14px; margin-top:6px;}
.side-facts div{display:flex; justify-content:space-between; gap:10px; padding:9px 0; border-bottom:1px dashed rgba(255,255,255,.18); font-size:.86rem;}
.side-facts div:last-child{border-bottom:none;}
.side-facts span{color:#9FD1C4;} .side-facts b{color:#fff; text-align:right;}
section[data-testid="stSidebar"] [data-testid="stSliderTickBar"] *{color:#9FD1C4 !important;}

/* ---------- hero (dark) ---------- */
.hero{display:flex; justify-content:space-between; gap:24px; align-items:center; flex-wrap:wrap; color:#fff;
  background:radial-gradient(circle at 88% 12%,rgba(232,100,124,.38),transparent 38%),
             radial-gradient(circle at 6% 115%,rgba(92,201,167,.35),transparent 42%),
             linear-gradient(120deg,#072F33 0%,#0B4650 52%,#136C8C 100%);
  border-radius:26px; padding:34px 38px; margin-bottom:24px; box-shadow:0 18px 40px rgba(4,36,40,.38);}
.hero h1{font-family:'Plus Jakarta Sans',sans-serif; font-size:3.1rem; line-height:1.05; margin:0 0 10px; color:#fff;
  font-weight:800; letter-spacing:-.025em; padding:0;}
.hero h1 span{background:linear-gradient(90deg,#7DF0C8,#5CC8F5); -webkit-background-clip:text; background-clip:text; color:transparent;}
.hero .bar{width:72px; height:6px; border-radius:999px; background:linear-gradient(90deg,#F08FA8,#E8647C); margin:0 0 16px;}
.hero p{margin:0 0 16px; max-width:580px; color:#D8F3EA; font-size:1.06rem; line-height:1.6;}
.pills span{display:inline-block; font-size:.8rem; font-weight:700; padding:6px 14px; border-radius:999px; margin:0 8px 8px 0; color:#06302E;}
.pills .p1{background:#7DF0C8;} .pills .p2{background:#8AD6F7;} .pills .p3{background:#F6A6BA;} .pills .p4{background:#E8F5F0;}
.hero-stat{background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.28); border-radius:20px;
  padding:18px 30px; text-align:center; min-width:190px; backdrop-filter:blur(4px);}
.hero-stat b{display:block; font-family:'Plus Jakarta Sans',sans-serif; font-size:2.8rem; line-height:1.1; color:#7DF0C8;}
.hero-stat span{font-size:.8rem; color:#D8F3EA; letter-spacing:.09em; text-transform:uppercase; font-weight:700;}

/* ---------- tabs: big, each with its own colour ---------- */
[role="tablist"],[data-baseweb="tab-list"]{gap:14px; background:transparent; border-bottom:none !important; box-shadow:none !important;
  margin-bottom:10px; overflow:visible !important; padding:10px 6px 14px;}
[role="tablist"]::before,[role="tablist"]::after,div:has(> [role="tablist"])::before,div:has(> [role="tablist"])::after{display:none !important; content:none !important;}
div:has(> [role="tablist"]){border-bottom:none !important; box-shadow:none !important;}
[role="tablist"] > [data-testid="stTab"]:nth-child(1),button[data-baseweb="tab"]:nth-of-type(1){--tc:#0B7A74;}
[role="tablist"] > [data-testid="stTab"]:nth-child(2),button[data-baseweb="tab"]:nth-of-type(2){--tc:#1F7FC0;}
[role="tablist"] > [data-testid="stTab"]:nth-child(3),button[data-baseweb="tab"]:nth-of-type(3){--tc:#C7466A;}
[data-testid="stTab"],button[data-baseweb="tab"]{background:#fff; border:none; border-bottom:5px solid var(--tc,#0B7A74); border-radius:16px;
  padding:13px 28px 11px; height:auto; box-shadow:0 8px 18px rgba(4,36,40,.18); transition:transform .15s, box-shadow .15s;}
[data-testid="stTab"]:hover,button[data-baseweb="tab"]:hover{transform:translateY(-2px);}
[data-testid="stTab"] p,button[data-baseweb="tab"] p{font-family:'Plus Jakarta Sans',sans-serif; font-weight:800; font-size:1.08rem; margin:0;
  color:var(--tc,#0B7A74); letter-spacing:.005em;}
[data-testid="stTab"][aria-selected="true"],button[data-baseweb="tab"][aria-selected="true"]{background:var(--tc,#0B7A74);
  box-shadow:0 12px 24px rgba(4,36,40,.32); transform:translateY(-3px);}
[data-testid="stTab"][aria-selected="true"] p,button[data-baseweb="tab"][aria-selected="true"] p{color:#fff;}
.react-aria-SelectionIndicator,div[data-baseweb="tab-highlight"],div[data-baseweb="tab-border"]{display:none !important;}

/* slider: shift Streamlit's default red to the teal family (track and thumb only, not the tick labels) */
[data-testid="stSlider"] [role="group"] > [data-orientation="horizontal"] > div:not([data-testid="stSliderTickBar"]){filter:hue-rotate(182deg) brightness(1.55) saturate(1.5);}
[data-testid="stSlider"] div[data-baseweb="slider"] > div:first-child,[data-testid="stSlider"] [role="slider"]{filter:hue-rotate(182deg) brightness(1.55) saturate(1.5);}

/* ---------- headings and cards ---------- */
.section-title{font-family:'Plus Jakarta Sans',sans-serif; font-size:1.6rem; font-weight:800; color:var(--ink);
  margin:18px 0 4px; padding-left:14px; border-left:7px solid #E8647C; line-height:1.2;}
.section-sub{font-size:1rem; font-weight:500; color:var(--ink2); margin:0 0 14px 21px;}
.card{background:#fff; border:1px solid rgba(255,255,255,.7); border-radius:20px; padding:22px 24px;
  box-shadow:0 10px 26px rgba(4,36,40,.16); height:100%;}
.card h4{margin:0 0 10px; font-family:'Plus Jakarta Sans',sans-serif; font-size:1.12rem; font-weight:800; color:var(--accent,var(--ink));}
.card p,.card li{color:var(--muted); font-size:.95rem; line-height:1.65;}
.card p,.card li,.fig p{font-family:'DM Sans',sans-serif;}
.card b{color:var(--ink);}
.card ul{margin:6px 0 0 18px; padding:0;}
.card.accent,.fig{position:relative; overflow:hidden;}
.card.accent::before,.fig::before{content:""; position:absolute; left:0; right:0; top:0; height:6px; background:var(--accent);}
.card.dark{background:linear-gradient(160deg,#072F33,#0C4D58); border-color:#0C4D58;}
.card.dark h4{color:var(--mint);} .card.dark p,.card.dark li{color:#CFEDE4;} .card.dark b{color:#fff;}
.grid{display:grid; gap:16px; margin:8px 0 18px;}
.g4{grid-template-columns:repeat(4,1fr);} .g5{grid-template-columns:repeat(5,1fr);}
@media (max-width:900px){.g4,.g5{grid-template-columns:repeat(2,1fr);}}

/* ---------- KPI: solid colour tiles ---------- */
.kpi{position:relative; overflow:hidden; border-radius:18px; padding:18px 20px; color:#fff;
  background:linear-gradient(135deg,var(--accent),color-mix(in srgb,var(--accent) 72%,#000)); box-shadow:0 12px 26px rgba(4,36,40,.26);}
.kpi::after{content:""; position:absolute; right:-28px; top:-28px; width:110px; height:110px; border-radius:50%; background:rgba(255,255,255,.13);}
.kpi-label{font-size:.76rem; font-weight:800; letter-spacing:.1em; text-transform:uppercase; color:rgba(255,255,255,.86);}
.kpi-value{font-family:'Plus Jakarta Sans',sans-serif; font-size:2.2rem; font-weight:800; color:#fff; line-height:1.25; font-variant-numeric:tabular-nums;}
.kpi-note{font-size:.84rem; color:rgba(255,255,255,.88);}

/* ---------- verdict ---------- */
.verdict{border-radius:22px; padding:24px 28px; margin:8px 0 18px; display:flex; justify-content:space-between;
  align-items:center; gap:20px; flex-wrap:wrap; border:2px solid; box-shadow:0 10px 26px rgba(4,36,40,.16);}
.verdict.bad{background:var(--danger-bg); border-color:var(--danger);} .verdict.ok{background:var(--ok-bg); border-color:var(--green);}
.verdict.err{background:var(--err-bg); border-color:var(--err);}
.verdict .v-title{font-family:'Plus Jakarta Sans',sans-serif; font-size:1.9rem; font-weight:800;}
.verdict.bad .v-title{color:var(--danger);} .verdict.ok .v-title{color:var(--ok);} .verdict.err .v-title{color:var(--err);}
.verdict .v-url{color:var(--muted); font-size:.92rem; word-break:break-all; max-width:560px;}
.verdict .v-prob{font-family:'Plus Jakarta Sans',sans-serif; font-size:2.4rem; font-weight:800; color:var(--ink);}

/* ---------- results table ---------- */
.table-wrap{background:#fff; border-radius:20px; overflow:hidden; box-shadow:0 10px 26px rgba(4,36,40,.16);}
.rtable{width:100%; border-collapse:collapse; font-size:.94rem;}
.rtable th{background:#0B3B3C; color:#9FF0D3; font-size:.75rem; letter-spacing:.1em; text-transform:uppercase;
  text-align:left; padding:14px 18px; font-weight:800;}
.rtable td{padding:13px 18px; border-bottom:1px solid #E5F1EB; color:var(--ink); vertical-align:middle;}
.rtable tr:last-child td{border-bottom:none;}
.rtable tbody tr:nth-child(even) td{background:#F5FBF8;}
.rtable td.url{max-width:460px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-family:ui-monospace,Consolas,monospace; font-size:.85rem;}
.badge{display:inline-block; padding:5px 13px; border-radius:999px; font-weight:800; font-size:.74rem; letter-spacing:.06em;}
.badge.bad{background:var(--danger); color:#fff;} .badge.ok{background:var(--green); color:#fff;} .badge.err{background:var(--err); color:#fff;}
.pcell{display:flex; align-items:center; gap:10px; min-width:170px;}
.pbar{flex:1; height:9px; background:#DDEBE5; border-radius:999px; overflow:hidden;}
.pbar span{display:block; height:100%; border-radius:999px;}
.pbar .bad{background:var(--danger);} .pbar .ok{background:#2FBF86;} .pbar .err{background:var(--err);}
.pcell b{font-variant-numeric:tabular-nums; min-width:54px; text-align:right;}

/* ---------- figure cards ---------- */
.fig{background:#fff; border-radius:20px; padding:22px 22px 18px; box-shadow:0 10px 26px rgba(4,36,40,.16); height:100%;}
.fig-head{display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px; flex-wrap:wrap;}
.fig-title{font-family:'Plus Jakarta Sans',sans-serif; font-weight:800; font-size:1.15rem; color:var(--ink);}
.tag{font-size:.7rem; font-weight:800; letter-spacing:.07em; text-transform:uppercase; padding:5px 11px; border-radius:999px;
  background:var(--accent); color:#fff;}
.fig-img{background:#fff; border-radius:12px; height:350px; display:flex; align-items:center; justify-content:center;}
.fig-img img{max-width:100%; max-height:100%; object-fit:contain;}
.fig p{color:var(--muted); font-size:.93rem; line-height:1.65; margin:14px 0 0;} .fig p b{color:var(--ink);}
.fig-wide{display:flex; gap:26px; align-items:center; flex-wrap:wrap;}
.fig-wide .fig-img{flex:1 1 420px; height:auto;} .fig-wide .fig-img img{max-height:470px;} .fig-wide .fig-text{flex:1 1 320px;}
.missing{padding:40px 10px; color:var(--muted); font-size:.9rem;}

/* ---------- pipeline steps and checklist ---------- */
.steps{display:grid; grid-template-columns:repeat(5,1fr); gap:14px; margin:10px 0 22px;}
@media (max-width:900px){.steps{grid-template-columns:1fr;}}
.step{background:#fff; border-radius:18px; padding:18px; box-shadow:0 10px 24px rgba(4,36,40,.15); border-bottom:6px solid var(--accent);}
.step .n{width:36px; height:36px; border-radius:12px; background:var(--accent); color:#fff; font-weight:800; font-size:1.05rem;
  display:flex; align-items:center; justify-content:center; margin-bottom:12px;}
.step b{display:block; margin-bottom:5px; font-family:'Plus Jakarta Sans',sans-serif; font-size:1.02rem; color:var(--ink);}
.step span{color:var(--muted); font-size:.88rem; line-height:1.55; display:block; font-family:'DM Sans',sans-serif;}
.check{display:flex; gap:14px; padding:14px 0; border-bottom:1px dashed var(--line);}
.check:last-child{border-bottom:none;}
.check .ok{flex:none; width:28px; height:28px; border-radius:50%; background:var(--green); color:#fff; font-weight:800;
  display:flex; align-items:center; justify-content:center;}
.check b{display:block; color:var(--ink); font-size:1rem;} .check span{color:var(--muted); font-size:.9rem; line-height:1.6; font-family:'DM Sans',sans-serif;}

/* ---------- inputs and buttons ---------- */
.stTextArea textarea{border-radius:16px; border:2px solid #0B7A74; background:#fff; color:var(--ink);
  font-family:ui-monospace,Consolas,monospace; font-size:.92rem;}
.stTextArea div[data-baseweb="textarea"]{border-radius:16px; border-color:#0B7A74; background:#fff;}
.stTextArea div[data-baseweb="textarea"]:focus-within{border-color:#0B7A74; box-shadow:0 0 0 4px rgba(11,122,116,.22);}
.stButton>button,.stDownloadButton>button{border-radius:14px; font-weight:700; border:2px solid #fff; background:#fff; color:var(--ink);
  box-shadow:0 6px 14px rgba(4,36,40,.14); padding-top:.55rem; padding-bottom:.55rem;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--teal); color:var(--teal);}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{background:linear-gradient(135deg,#0B7A74,#0B5C6B); border-color:#0B7A74; color:#fff;}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{background:linear-gradient(135deg,#0B5C6B,#072F33); border-color:#072F33; color:#fff;}
.stDownloadButton>button{background:linear-gradient(135deg,#1F7FC0,#164E7A); border-color:#1F7FC0; color:#fff;}
.stDownloadButton>button:hover{background:#164E7A; border-color:#164E7A; color:#fff;}
.foot{text-align:center; color:var(--ink2); font-size:.86rem; font-weight:600; margin-top:28px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------- helpers
def md(markup: str) -> None:
    """Render HTML. Lines are stripped and joined so Markdown never treats them as a code block."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def load_metrics() -> dict:
    f = REPORTS / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else {}


def load_comparison():
    f = REPORTS / "model_comparison.csv"
    return pd.read_csv(f) if f.exists() else None


@st.cache_data
def img_tag(path: str, alt: str) -> str:
    p = Path(path)
    if not p.exists():
        return '<div class="missing">Run training to generate this figure.</div>'
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}"/>'


def kpi(label: str, value: str, note: str, color: str) -> str:
    return (f'<div class="kpi" style="--accent:{color}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>')


def pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.2f}%"


def verdict_of(prob, threshold: float) -> str:
    if prob is None:
        return "ERROR"
    return "MALICIOUS" if prob >= threshold else "BENIGN"


CSS_CLASS = {"MALICIOUS": "bad", "BENIGN": "ok", "ERROR": "err"}


def results_table(rows: list, threshold: float, limit: int = 200) -> str:
    body = []
    for i, (url, prob) in enumerate(rows[:limit], 1):
        v = verdict_of(prob, threshold)
        c = CSS_CLASS[v]
        if prob is None:
            cell = '<span style="color:var(--muted)">n/a</span>'
        else:
            cell = (f'<div class="pcell"><div class="pbar"><span class="{c}" style="width:{prob * 100:.1f}%"></span></div>'
                    f'<b>{prob * 100:.1f}%</b></div>')
        body.append(f'<tr><td>{i}</td><td class="url" title="{html.escape(url)}">{html.escape(url)}</td>'
                    f'<td><span class="badge {c}">{v}</span></td><td>{cell}</td></tr>')
    note = (f'<p class="section-sub" style="padding:10px 16px 14px;margin:0">Showing the first {limit} rows. '
            f'Download the CSV for all {len(rows)}.</p>' if len(rows) > limit else "")
    return ('<div class="table-wrap"><table class="rtable"><thead><tr><th>#</th><th>URL</th><th>Verdict</th>'
            f'<th>Malicious probability</th></tr></thead><tbody>{"".join(body)}</tbody></table>{note}</div>')


def set_urls(text: str) -> None:
    st.session_state["urls_text"] = text


# ----------------------------------------------------------------- guards and data
if not Path(MODEL_PATH).exists():
    st.error("Model not found. Train it first with `python -m src.train --data data/<your_file>.csv`.")
    st.stop()

M = load_metrics()
COMP = load_comparison()
model_name = MODEL_NAMES.get(M.get("best_model", ""), M.get("best_model", "Model"))
scoring = str(M.get("cv_metric", "f1")).upper()

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    md('<div class="brand"><div class="brand-logo">🛡️</div><div><div class="brand-name">URL Detector</div>'
       '<div class="brand-sub">scikit-learn ML Pipeline</div></div></div>')
    md('<div class="side-title">Decision threshold</div>')
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05, label_visibility="collapsed",
                          help="A URL is flagged malicious when its probability is at least this value.")
    md(f'<div class="side-note">Flag a URL as <b>malicious</b> at <b>{threshold:.2f}</b> or higher. '
       'A lower value catches more threats (higher recall) but raises false alarms.</div>')
    if M:
        folds = ""
        if COMP is not None and len(COMP) and "n_candidates" in COMP:
            folds = f'{int(COMP.iloc[0]["total_fits"] // COMP.iloc[0]["n_candidates"])}-fold'
        md('<div class="side-title" style="margin-top:18px">Model facts</div>'
           '<div class="side-facts">'
           f'<div><span>Model</span><b>{model_name}</b></div>'
           f'<div><span>Train rows</span><b>{M.get("n_train", "n/a"):,}</b></div>'
           f'<div><span>Test rows</span><b>{M.get("n_test", "n/a"):,}</b></div>'
           f'<div><span>Cross-validation</span><b>{folds or "n/a"}</b></div>'
           f'<div><span>Tuned on</span><b>{scoring}</b></div></div>')

# ----------------------------------------------------------------- hero
hero_stat = (f'<div class="hero-stat"><b>{M["test_f1"] * 100:.1f}%</b><span>Test F1 score</span></div>'
             if "test_f1" in M else "")
md('<div class="hero"><div><h1>Malicious <span>URL Detector</span></h1><div class="bar"></div>'
   '<p>Paste any link and get an instant verdict from a scikit-learn pipeline that reads the shape of a URL: '
   'its length, symbols, domain and character patterns.</p>'
   f'<div class="pills"><span class="p1">{model_name}</span><span class="p2">Cross-validated search</span>'
   '<span class="p3">Held-out test evaluation</span><span class="p4">Saved with joblib</span></div></div>'
   f'{hero_stat}</div>')

tab_scan, tab_perf, tab_how = st.tabs(["🔎 URL Scanner", "📈 Model Performance", "🧩 How It Works"])

# ----------------------------------------------------------------- tab 1: scanner
with tab_scan:
    left, right = st.columns([3, 2], gap="large")
    with left:
        md('<div class="section-title">Scan URLs</div>'
           '<div class="section-sub">Enter one URL per line. You can check many links at the same time.</div>')
        st.session_state.setdefault("urls_text", "")
        st.text_area("URLs", key="urls_text", height=190, label_visibility="collapsed",
                     placeholder="https://www.wikipedia.org\nhttp://paypa1-secure-login.xyz/verify")
        b1, b2, b3, b4 = st.columns([1.5, 1, 1, 0.8])
        scan = b1.button("Scan URLs", type="primary", use_container_width=True)
        b2.button("Safe sample", on_click=set_urls, args=(SAMPLES["safe"],), use_container_width=True)
        b3.button("Risky sample", on_click=set_urls, args=(SAMPLES["risky"],), use_container_width=True)
        b4.button("Clear", on_click=set_urls, args=("",), use_container_width=True)
    with right:
        md('<div class="card accent dark" style="--accent:#7DF0C8"><h4>How to read a result</h4>'
           '<p>The model returns the <b>probability that a URL is malicious</b>. '
           'The verdict compares that probability with the threshold in the sidebar.</p>'
           '<ul><li><b>BENIGN</b>: probability below the threshold</li>'
           '<li><b>MALICIOUS</b>: probability at or above the threshold</li>'
           '<li><b>ERROR</b>: the URL could not be processed</li></ul>'
           '<p>The model sees only the URL text, never the web page itself.</p></div>')

    if scan:
        urls = [line.strip() for line in st.session_state["urls_text"].splitlines() if line.strip()]
        if not urls:
            st.warning("Please enter at least one URL.")
        else:
            scanned = []
            with st.spinner("Checking URLs..."):
                for u in urls:
                    try:
                        scanned.append((u, float(predict_url(u)["malicious_probability"])))
                    except Exception:
                        scanned.append((u, None))
            st.session_state["results"] = scanned

    rows = st.session_state.get("results")
    if rows:
        verdicts = [verdict_of(p, threshold) for _, p in rows]
        md('<div class="section-title" style="margin-top:22px">Scan results</div>')
        md('<div class="grid g4">'
           + kpi("Total URLs", str(len(rows)), "checked in this scan", SKY)
           + kpi("Malicious", str(verdicts.count("MALICIOUS")), f"at threshold {threshold:.2f}", ROSE)
           + kpi("Benign", str(verdicts.count("BENIGN")), "look safe", MINT)
           + kpi("Errors", str(verdicts.count("ERROR")), "could not be scored", SLATE) + '</div>')
        if len(rows) == 1:
            url, prob = rows[0]
            v = verdicts[0]
            md(f'<div class="verdict {CSS_CLASS[v]}"><div><div class="v-title">{v}</div>'
               f'<div class="v-url">{html.escape(url)}</div></div>'
               f'<div class="v-prob">{"n/a" if prob is None else f"{prob * 100:.1f}%"}</div></div>')
        md(results_table(rows, threshold))
        export = pd.DataFrame({
            "URL": [u for u, _ in rows],
            "Result": verdicts,
            "Malicious Probability": [None if p is None else round(p * 100, 2) for _, p in rows],
        })
        st.download_button("Download results as CSV", data=export.to_csv(index=False).encode("utf-8"),
                           file_name="url_scan_results.csv", mime="text/csv")

# ----------------- tab 2: performance
with tab_perf:
    if not M:
        st.info("No metrics found yet. Run `python -m src.train ...` to create reports/metrics.json.")
    else:
        md('<div class="section-title">Held-out test results</div>'
           f'<div class="section-sub">Measured once on {M.get("n_test", "n/a"):,} URLs the model never saw during '
           'training or tuning.</div>')
        md('<div class="grid g5">'
           + kpi("Precision", pct(M.get("test_precision")), "flagged URLs that were truly malicious", TEAL)
           + kpi("Recall", pct(M.get("test_recall")), "malicious URLs that were caught", SKY)
           + kpi("F1 score", pct(M.get("test_f1")), "balance of precision and recall", MINT)
           + kpi("ROC-AUC", f'{M.get("test_roc_auc", 0):.4f}', "ranking quality, 1.0 is perfect", ROSE)
           + kpi("Accuracy", pct(M.get("test_accuracy")), f'baseline {pct(M.get("baseline_accuracy"))}', OCEAN)
           + '</div>')

        gap = M.get("cv_minus_test_gap")
        test_same = M.get(f'test_{str(M.get("cv_metric", "f1")).lower()}_same_as_cv', M.get("test_f1", 0))
        params = ", ".join(f"{k.split('__')[-1]}={v}" for k, v in M.get("best_params", {}).items()) or "n/a"
        md('<div class="grid g4">'
           f'<div class="card accent" style="--accent:{TEAL}"><h4>Best model</h4><p><b>{model_name}</b><br>{params}</p></div>'
           f'<div class="card accent" style="--accent:{SKY}"><h4>Cross-validation vs test</h4>'
           f'<p>CV {scoring} <b>{M.get("cv_score", 0):.4f}</b><br>Test {scoring} <b>{test_same:.4f}</b>'
           f'{"" if gap is None else f"<br>Gap (CV minus test) <b>{gap:+.4f}</b>"}</p></div>'
           f'<div class="card accent" style="--accent:{MINT}"><h4>Data split</h4>'
           f'<p>Train <b>{M.get("n_train", 0):,}</b><br>Test <b>{M.get("n_test", 0):,}</b><br>'
           f'Malicious share <b>{M.get("class_balance_malicious_ratio", 0) * 100:.1f}%</b></p></div>'
           f'<div class="card accent" style="--accent:{OCEAN}"><h4>Baseline</h4>'
           f'<p>Always guessing the majority class gives accuracy <b>{pct(M.get("baseline_accuracy"))}</b> '
           f'and F1 <b>{M.get("baseline_f1", 0):.2f}</b>.</p></div></div>')

        cm = M.get("confusion_matrix", [[0, 0], [0, 0]])
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            md(f'<div class="fig" style="--accent:{TEAL}"><div class="fig-head"><span class="fig-title">Confusion matrix</span>'
               '<span class="tag">Test set</span></div>'
               f'<div class="fig-img">{img_tag(str(REPORTS / "confusion_matrix.png"), "Confusion matrix")}</div>'
               f'<p>Rows are the true class, columns the prediction. <b>{tn:,}</b> benign URLs were cleared and '
               f'<b>{tp:,}</b> malicious URLs were caught. The model raised <b>{fp:,}</b> false alarms and '
               f'missed <b>{fn:,}</b> malicious URLs.</p></div>')
        with c2:
            md(f'<div class="fig" style="--accent:{SKY}"><div class="fig-head"><span class="fig-title">ROC curve</span>'
               '<span class="tag">All thresholds</span></div>'
               f'<div class="fig-img">{img_tag(str(REPORTS / "roc_curve.png"), "ROC curve")}</div>'
               '<p>Shows the true positive rate against the false positive rate at every possible threshold. '
               f'The curve hugs the top-left corner and the area under it is <b>{M.get("test_roc_auc", 0):.4f}</b> '
               '(1.0 is perfect, 0.5 is guessing).</p></div>')
        md('<div style="height:14px"></div>')
        md(f'<div class="fig" style="--accent:{MINT}"><div class="fig-head"><span class="fig-title">Feature importance</span>'
           '<span class="tag">Interpretability</span></div><div class="fig-wide">'
           f'<div class="fig-img">{img_tag(str(REPORTS / "feature_importance.png"), "Feature importance")}</div>'
           '<div class="fig-text"><p>The 20 features with the largest absolute weight in the model. '
           'Names starting with <b>hand__</b> are handcrafted URL numbers, <b>tld__</b> is the domain ending, and '
           '<b>txt__</b> are character n-grams from the URL text.</p>'
           '<p>The chart shows how strongly a feature is used, not whether it points to safe or malicious. '
           'Strong signals such as <b>.php</b>, <b>.exe</b>, <b>/wp</b> and the <b>.ru</b> domain match known '
           'attack patterns, while the leading <b>https://www.</b> features show what this dataset treats as normal.</p>'
           '</div></div></div>')

        if COMP is not None and len(COMP):
            score_col = next((c for c in COMP.columns if c.startswith("cv_")), None)
            trs = "".join(
                f'<tr><td><b>{MODEL_NAMES.get(r["model"], r["model"])}</b></td>'
                f'<td>{r[score_col]:.4f}</td><td>{r["total_fits"]}</td><td>{html.escape(str(r["best_params"]))}</td></tr>'
                for _, r in COMP.iterrows())
            md('<div class="section-title" style="margin-top:22px">Model comparison (cross-validation)</div>'
               '<div class="table-wrap"><table class="rtable"><thead><tr><th>Model</th>'
               f'<th>CV {score_col.replace("cv_", "").upper()}</th><th>Fits</th><th>Best parameters</th></tr></thead>'
               f'<tbody>{trs}</tbody></table></div>')

# ----------------------------------------------------------------- tab 3: how it works
with tab_how:
    md('<div class="section-title">The pipeline</div>'
       '<div class="section-sub">One scikit-learn Pipeline turns a raw URL into a verdict. Every preprocessing step is '
       'fitted on training data only, which prevents data leakage.</div>')
    steps = [
        (TEAL, "Raw URL", "A single text string, for example http://paypa1-secure-login.xyz/verify"),
        (SKY, "Feature extraction", "24 handcrafted numbers (length, dots, digits, IP, keywords, entropy), the domain ending, "
                                    "and character 3 to 5-grams"),
        (MINT, "ColumnTransformer", "Scaling for numbers, one-hot encoding for the domain, TF-IDF for the text"),
        (AQUA, "Classifier", f"{model_name}, tuned with cross-validated randomized search"),
        (ROSE, "Verdict", "Malicious probability compared with the decision threshold"),
    ]
    md('<div class="steps">' + "".join(
        f'<div class="step" style="--accent:{c}"><div class="n">{i}</div><b>{t}</b><span>{d}</span></div>'
        for i, (c, t, d) in enumerate(steps, 1)) + '</div>')

    folds_txt, cand_txt = "n", "n"
    if COMP is not None and len(COMP) and "n_candidates" in COMP:
        cand_txt = str(int(COMP.iloc[0]["n_candidates"]))
        folds_txt = str(int(COMP.iloc[0]["total_fits"] // COMP.iloc[0]["n_candidates"]))
    total_fits = M.get("total_fits_all_models", "n/a")
    items = [
        ("Problem and data split",
         f'Binary target (1 = malicious, 0 = benign). Malicious share {M.get("class_balance_malicious_ratio", 0) * 100:.1f}%. '
         f'Stratified 80/20 split with random_state=42 before any fitting; baseline accuracy {pct(M.get("baseline_accuracy"))}.'),
        ("Preprocessing inside the Pipeline",
         "The ColumnTransformer (scaler, one-hot encoder, TF-IDF) is the first step of the Pipeline, so it is refitted on "
         "each training fold and no test information leaks."),
        ("Cross-validated search",
         f'RandomizedSearchCV with {folds_txt}-fold cross-validation, scoring {scoring}, {cand_txt} candidates '
         f'({total_fits} fits). Best CV {scoring} {M.get("cv_score", 0):.4f}.'),
        ("Held-out test evaluation",
         "The test set is used once, after model selection: precision, recall, F1, ROC-AUC and the confusion matrix."),
        ("Saved model",
         "The fitted Pipeline is saved with joblib (models/model.joblib) and reloaded by predict_url(). "
         "Seeds are fixed with random_state=42 and the dependencies are listed in requirements.txt."),
    ]
    a, b = st.columns([3, 2], gap="medium")
    with a:
        md('<div class="card accent" style="--accent:#0B7A74"><h4>Project checklist</h4>' + "".join(
            f'<div class="check"><div class="ok">✓</div><div><b>{t}</b><span>{d}</span></div></div>'
            for t, d in items) + '</div>')
    with b:
        md('<div class="card accent dark" style="--accent:#F08FA8"><h4>Limitations</h4><ul>'
           '<li>The model sees only the URL text, not the page content.</li>'
           '<li>Attackers can change their URLs to avoid known patterns.</li>'
           '<li>In the training data almost every benign URL starts with <b>https://www.</b>, so the model leans on '
           'that style. Links written differently can be scored less reliably.</li>'
           '<li>The subdomain count is simple and does not handle suffixes such as co.uk.</li></ul></div>')

md('<div class="foot">Educational use only. Predictions are statistical estimates, not a security guarantee.</div>')