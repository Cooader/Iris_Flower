import streamlit as st
import numpy as np
import pickle

st.set_page_config(
    page_title="Iris Species Predictor",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f4f1ec;
}

.stApp > header {
    background: transparent;
}

/* ── Hero Section ── */
.hero-wrap {
    background: #1a2e1a;
    border-radius: 24px;
    padding: 52px 48px 44px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}

.hero-wrap::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    border-radius: 50%;
    background: rgba(134, 179, 93, 0.12);
}

.hero-wrap::after {
    content: '';
    position: absolute;
    bottom: -40px; left: 20px;
    width: 140px; height: 140px;
    border-radius: 50%;
    background: rgba(93, 148, 179, 0.08);
}

.hero-eyebrow {
    font-family: 'DM Sans', sans-serif;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #86b35d;
    margin-bottom: 14px;
}

.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 46px;
    line-height: 1.1;
    color: #86b35d;
    margin: 0 0 16px;
}

.hero-title em {
    font-style: italic;
    color: #86b35d;
}

.hero-title .word-iris {
    color: #86b35d;
}

.hero-title .word-predictor {
    color: #86b35d;
}

.hero-desc {
    font-size: 15px;
    color: #8a9e7e;
    line-height: 1.7;
    max-width: 400px;
    margin: 0;
}

/* ── Measurement Card ── */
.meas-card {
    background: #ffffff;
    border-radius: 20px;
    padding: 36px 36px 28px;
    margin-bottom: 24px;
    border: 1px solid #e4dfd7;
}

.section-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: #9c9387;
    margin-bottom: 28px;
    display: flex;
    align-items: center;
    gap: 10px;
}

.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #ece8e2;
}

/* ── Number Input overrides ── */
div[data-testid="stNumberInput"] label {
    font-size: 13px !important;
    font-weight: 500 !important;
    color: #4a4035 !important;
    letter-spacing: 0.2px;
}

div[data-testid="stNumberInput"] input {
    border: 1.5px solid #e4dfd7 !important;
    border-radius: 10px !important;
    background: #faf8f5 !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    color: #1a1208 !important;
    padding: 10px 14px !important;
    transition: border-color 0.2s ease !important;
}

div[data-testid="stNumberInput"] input:focus {
    border-color: #3d6b2a !important;
    background: #ffffff !important;
    box-shadow: 0 0 0 3px rgba(61,107,42,0.10) !important;
    outline: none !important;
}

div[data-testid="stNumberInput"] button {
    background: #f0ece4 !important;
    border: 1px solid #e4dfd7 !important;
    color: #4a4035 !important;
    border-radius: 8px !important;
    font-size: 16px !important;
}

div[data-testid="stNumberInput"] button:hover {
    background: #e4dfd7 !important;
}

/* ── Button ── */
div[data-testid="stButton"] button {
    background: #1a2e1a !important;
    color: #acd374 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 18px 0 !important;
    width: 100% !important;
    height: auto !important;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
    margin-top: 8px;
}

div[data-testid="stButton"] button:hover {
    background: #243d24 !important;
    transform: translateY(-1px);
    box-shadow: 0 8px 24px rgba(26,46,26,0.25) !important;
}

div[data-testid="stButton"] button:active {
    transform: translateY(0);
}

/* ── Result Card ── */
.result-card {
    border-radius: 20px;
    padding: 36px;
    margin-top: 24px;
    display: flex;
    gap: 28px;
    align-items: flex-start;
}

.result-setosa    { background: #e8f4e8; border: 1.5px solid #b8d9b8; }
.result-versicolor { background: #e8eef4; border: 1.5px solid #b8ccd9; }
.result-virginica  { background: #f4ebe8; border: 1.5px solid #d9c0b8; }

.result-img-wrap {
    width: 130px;
    flex-shrink: 0;
    border-radius: 14px;
    overflow: hidden;
}

.result-img-wrap img {
    width: 130px;
    height: 130px;
    object-fit: cover;
    display: block;
}

.result-text-wrap { flex: 1; }

.result-found {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    margin-bottom: 6px;
}

.result-setosa    .result-found { color: #3a7a3a; }
.result-versicolor .result-found { color: #2a4e72; }
.result-virginica  .result-found { color: #7a3a2a; }

.result-species {
    font-family: 'DM Serif Display', serif;
    font-size: 34px;
    line-height: 1.1;
    margin: 0 0 10px;
    color: #1a1208;
}

.result-latin {
    font-style: italic;
    font-family: 'DM Serif Display', serif;
    font-size: 15px;
    margin-bottom: 14px;
}

.result-setosa    .result-latin { color: #5a9a5a; }
.result-versicolor .result-latin { color: #3a6e92; }
.result-virginica  .result-latin { color: #9a4a3a; }

.result-desc {
    font-size: 13.5px;
    line-height: 1.65;
    color: #5c5248;
}

/* ── Confidence Pips ── */
.conf-row {
    display: flex;
    gap: 5px;
    margin-top: 16px;
    align-items: center;
}

.conf-label {
    font-size: 11px;
    color: #9c9387;
    font-weight: 500;
    letter-spacing: 0.5px;
    margin-right: 4px;
}

.pip {
    width: 10px; height: 10px;
    border-radius: 50%;
}

.pip-on-setosa    { background: #3a7a3a; }
.pip-on-versicolor { background: #2a4e72; }
.pip-on-virginica  { background: #7a3a2a; }
.pip-off { background: #ddd9d2; }

/* ── Measurement Summary ── */
.meas-summary {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    margin-top: 20px;
}

.meas-chip {
    background: rgba(255,255,255,0.6);
    border: 1px solid rgba(255,255,255,0.4);
    border-radius: 10px;
    padding: 8px 14px;
    font-size: 12px;
    font-weight: 500;
}

/* ── Info chips in header ── */
.stat-row {
    display: flex;
    gap: 10px;
    margin-top: 28px;
    flex-wrap: wrap;
}

.stat-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 100px;
    padding: 7px 14px;
    font-size: 12px;
    color: #8a9e7e;
}

.stat-chip strong { color: #c4d9a8; font-weight: 600; }

/* ── Divider ── */
.slider-divider {
    height: 1px;
    background: #ece8e2;
    margin: 20px 0;
}

/* ── Streamlit chrome cleanup ── */
#MainMenu, footer, header { visibility: hidden; }
div[data-testid="stDecoration"] { display: none; }
.block-container {
    padding-top: 32px !important;
    padding-bottom: 40px !important;
    max-width: 680px !important;
}
</style>
""", unsafe_allow_html=True)


# ── Load model ──────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("iris_dataset.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

SPECIES_DATA = {
    0: {
        "name": "Setosa",
        "latin": "Iris setosa",
        "cls": "result-setosa",
        "found": "Species identified",
        "desc": "A small, delicate iris native to Arctic and subarctic regions. Characterised by distinctively short petals and relatively wide sepals. Often found in bogs and marshy meadows.",
        "img": "https://upload.wikimedia.org/wikipedia/commons/a/a7/Irissetosa1.jpg",
        "pip_cls": "pip-on-setosa",
        "conf": 5,
    },
    1: {
        "name": "Versicolor",
        "latin": "Iris versicolor",
        "cls": "result-versicolor",
        "found": "Species identified",
        "desc": "The Blue Flag iris, widespread across eastern North America. Displays a beautiful mix of violet-blue petals with distinctive yellow and white markings near the centre.",
        "img": "https://upload.wikimedia.org/wikipedia/commons/4/41/Iris_versicolor_3.jpg",
        "pip_cls": "pip-on-versicolor",
        "conf": 4,
    },
    2: {
        "name": "Virginica",
        "latin": "Iris virginica",
        "cls": "result-virginica",
        "found": "Species identified",
        "desc": "The Virginia Iris, the largest of the three species. A grand flower with broad, striking petals found in wet habitats along the eastern United States coastline.",
        "img": "https://upload.wikimedia.org/wikipedia/commons/9/9f/Iris_virginica.jpg",
        "pip_cls": "pip-on-virginica",
        "conf": 4,
    },
}


# ── Hero ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-wrap">
    <div class="hero-eyebrow">Botanical Intelligence</div>
    <h1 class="hero-title"><span class="word-iris">Iris</span> <em>Species</em><br><span class="word-predictor">Predictor</span></h1>
    <p class="hero-desc">Enter the measurements of your flower and our model will classify it among three iconic iris species.</p>
    <div class="stat-row">
        <span class="stat-chip"><strong>150</strong> training samples</span>
        <span class="stat-chip"><strong>3</strong> species</span>
        <span class="stat-chip"><strong>4</strong> features</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Measurement Inputs ────────────────────────────────────────────────
st.markdown("""
<div class="meas-card">
    <div class="section-label">Flower measurements</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input("Sepal length (cm)  —  4.0 to 8.0", min_value=4.0, max_value=8.0, value=5.5, step=0.1, format="%.1f")
    petal_length = st.number_input("Petal length (cm)  —  1.0 to 7.0", min_value=1.0, max_value=7.0, value=4.0, step=0.1, format="%.1f")
with col2:
    sepal_width  = st.number_input("Sepal width (cm)  —  2.0 to 4.5",  min_value=2.0, max_value=4.5, value=3.0, step=0.1, format="%.1f")
    petal_width  = st.number_input("Petal width (cm)  —  0.1 to 2.5",  min_value=0.1, max_value=2.5, value=1.2, step=0.1, format="%.1f")

st.markdown("</div>", unsafe_allow_html=True)


# ── Predict Button ─────────────────────────────────────────────────────
predict = st.button("Identify species →")


# ── Result ─────────────────────────────────────────────────────────────
if predict:
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    pred_idx   = model.predict(input_data)[0]
    sp         = SPECIES_DATA[pred_idx]

    pips_html = "".join([
        f'<div class="pip {sp["pip_cls"] if i < sp["conf"] else "pip-off"}"></div>'
        for i in range(5)
    ])

    st.markdown(f"""
    <div class="result-card {sp['cls']}">
        <div class="result-img-wrap">
            <img src="{sp['img']}" alt="{sp['name']}" />
        </div>
        <div class="result-text-wrap">
            <div class="result-found">{sp['found']}</div>
            <div class="result-species">{sp['name']}</div>
            <div class="result-latin">{sp['latin']}</div>
            <div class="result-desc">{sp['desc']}</div>
            <div class="conf-row">
                <span class="conf-label">Confidence</span>
                {pips_html}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="meas-summary">
        <div class="meas-chip">Sepal {sepal_length} × {sepal_width} cm</div>
        <div class="meas-chip">Petal {petal_length} × {petal_width} cm</div>
    </div>
    """, unsafe_allow_html=True)
