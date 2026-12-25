"""Local Streamlit viewer for the Med-Predict research pipeline."""
from html import escape

import joblib
import streamlit as st

from backend.ml.features import MODEL_PATH
from backend.rag.pipeline import analyze

st.set_page_config(page_title="Med-Predict · Evidence explorer", page_icon="🔎", layout="wide")
st.html("""
<style>
.stApp {background:#f4f7f6;color:#143331}
.stMainBlockContainer {max-width:1120px;padding-top:3.8rem}
[data-testid="stHeader"] {background:transparent}
[data-testid="stVerticalBlockBorderWrapper"] {background:white}
h1,h2,h3 {letter-spacing:-.035em}
.brand {font:700 13px system-ui;letter-spacing:.14em;color:#06766b}
.quote {background:#103d39;color:white;border-radius:18px;padding:24px 28px;margin:6px 0}
.quote small {color:#8de4cd;letter-spacing:.1em;font-weight:700}
.quote p {font:normal 22px/1.45 Georgia;margin:14px 0}
.quote footer {font-size:13px;color:#c6e3dc}
.row {display:flex;justify-content:space-between;gap:14px;margin:13px 0 5px}
.track {height:6px;border-radius:6px;background:#e1eae8;overflow:hidden}
.track div {height:100%;background:#078576}
</style>""")
st.html('<div class="brand">MED-PREDICT &nbsp; / &nbsp; LOCAL RAG DEMO</div>')
st.title("Evidence explorer")
st.write("Follow a symptom query from five model predictions to the original dataset sentence.")
st.caption("Research only · Scores are uncalibrated. This demo cannot diagnose or assess urgency.")

samples = {"Skin symptoms": ["itching", "skin rash", "nodal skin eruptions"],
           "Headache": ["headache", "acidity", "visual disturbances"],
           "Sneezing and watery eyes": ["continuous sneezing", "shivering", "chills", "watering from eyes"],
           "Sneezing and cough": ["continuous sneezing", "chills", "fatigue", "cough"],
           "Cough and fever": ["chills", "fatigue", "cough", "high fever"],
           "Chills and sweating": ["chills", "vomiting", "high fever", "sweating"],
           "Stomach pain and acidity": ["stomach pain", "acidity", "ulcers on tongue", "vomiting"],
           "Vomiting and diarrhoea": ["vomiting", "sunken eyes", "dehydration", "diarrhoea"],
           "Neck and back pain": ["back pain", "weakness in limbs", "neck pain", "dizziness"],
           "Joint stiffness": ["muscle weakness", "stiff neck", "swelling joints", "movement stiffness"],
           "Rash and blackheads": ["skin rash", "pus filled pimples", "blackheads"],
           "Rash and peeling": ["skin rash", "joint pain", "skin peeling", "silver like dusting"]}
vocab = list(joblib.load(MODEL_PATH)["symptom_encoder"].classes_)
example = st.selectbox("Sample query", list(samples))
if st.session_state.get("example") != example:
    st.session_state.example = example
    st.session_state.symptoms = samples[example]
    st.session_state.pop("run", None)

left, right = st.columns([4, 1], vertical_alignment="bottom")
selected = left.multiselect("Symptoms · edit the sample or build your own", vocab, key="symptoms")
clicked = right.button("Run RAG", type="primary", width="stretch", disabled=not selected)
if not selected:
    st.info("Choose at least one symptom.")
    st.stop()
if clicked or ("run" not in st.session_state and selected == samples[example]):
    with st.spinner("Ranking candidates, searching ChromaDB and selecting a sentence with MedGemma…"):
        st.session_state.run = (tuple(selected), analyze(selected))
if st.session_state.get("run", (None,))[0] != tuple(selected):
    st.info("Press Run RAG to update the results for your selection.")
    st.stop()
result = st.session_state.run[1]
evidence = result["evidence"]
if evidence:
    st.html(f"""<div class="quote"><small>MEDGEMMA &nbsp; / &nbsp; EXACT SOURCE EXCERPT</small>
    <p>“{escape(evidence['excerpt'])}”</p>
    <footer>{escape(evidence['source'])}</footer></div>""")
else:
    st.warning("MedGemma did not select a source sentence. No excerpt is shown.")

a, b = st.columns(2, gap="large")
with a:
    st.subheader("01  ·  XGBoost")
    st.caption("Top five model scores across all disease labels")
    for pred in result["predictions"]:
        score = pred["probability"]
        label = f"{score:.2%}" if score >= .0001 else "<0.01%"
        st.html(f"""<div class="row"><span>{escape(pred['disease'])}</span><b>{escape(label)}</b></div>
        <div class="track"><div style="width:{100*score}%"></div></div>""")
with b:
    st.subheader("02  ·  ChromaDB")
    st.caption("MiniLM cosine distance · lower means a closer text match")
    for i, ref in enumerate(result["references"], 1):
        with st.expander(f"{i}.  {ref['disease']}   ·   {ref['distance']:.3f}"):
            st.text(ref["source"])
            st.write(ref["description"])
with st.expander("View pipeline JSON"):
    st.json(result)
