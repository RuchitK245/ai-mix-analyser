"""
app.py - drag-and-drop web page for the AI mix analyser

Run from your project folder:   streamlit run app.py
Needs analyser.py, model_v2.joblib and features_v2.csv in the same folder.
"""
import os
import tempfile

import pandas as pd
import streamlit as st

import analyser as an
import tagger as tg

st.set_page_config(page_title="AI Mix Analyser", page_icon="🎧", layout="centered")

st.title("🎧 AI Mix Analyser")
st.write("Drop in a stereo track and the AI will tell you, in plain English, "
         "whether it sounds muddy, harsh, or has bass that is too wide.")

missing = [f for f in (an.MODEL_FILE, an.DATA_FILE) if not os.path.exists(f)]
if missing:
    st.error("Missing file(s): " + ", ".join(missing) +
             ". Run this from your project folder after training the model "
             "in the notebook.")
    st.stop()

upload = st.file_uploader("Drag and drop a track here (WAV, MP3, FLAC)",
                          type=["wav", "mp3", "flac"])


@st.cache_data(show_spinner=False)
def run_analysis(file_bytes, suffix):
    """Analyse once per file, so the page does not redo work on every click."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        return an.get_results(tmp_path), None
    except an.AnalyserError as e:
        return None, str(e)
    finally:
        os.remove(tmp_path)


@st.cache_data(show_spinner="Asking the sound-recognition model...")
def run_tags(file_bytes, suffix):
    """Tag the track with the pretrained model. Cached like run_analysis."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        return tg.top_tags(tmp_path)
    finally:
        os.remove(tmp_path)


if upload is not None:
    with st.spinner("Listening to your track... (about 10-30 seconds)"):
        suffix = os.path.splitext(upload.name)[1]
        results, error = run_analysis(upload.getvalue(), suffix)

    if error:
        st.error(error)
        st.stop()

    r = results
    st.audio(upload)

    # ---- verdict ----
    box = st.success if r["best"] == "clean" else st.warning
    box(f"**{r['headline']}**")
    c1, c2 = st.columns(2)
    c1.metric("Confidence", f"{r['conf']:.0%}")
    c1.caption(r["conf_word"].capitalize())
    c2.metric("Sections agreeing",
              f"{r['sections_best']} of {r['sections_total']}")
    if r["second"]:
        st.caption(f"Also some signs of: {an.HEADLINE[r['second']]} "
                   f"({r['p2']:.0%})")

    # ---- how sure is the AI about each class ----
    st.subheader("How sure is the AI?")
    probs = pd.Series({an.NICE_NAME[k]: v for k, v in r["probs"].items()})
    st.bar_chart(probs, horizontal=True)

    # ---- measurements ----
    st.subheader("What was measured")
    rows = [{"Measurement": m["name"],
             "This track": an.fmt_measure(m, "value"),
             "Typical clean mix": an.fmt_measure(m, "typical"),
             "Verdict": m["words"]} for m in r["measures"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # ---- advice ----
    st.subheader("What to try")
    st.info(r["advice"])

    # ---- what the pretrained sound model hears (optional add-on) ----
    st.subheader("What the track sounds like")
    try:
        tags = run_tags(upload.getvalue(), suffix)
        st.write(tg.describe(tags, r["best"]))
        st.dataframe(pd.DataFrame({"Sound": [t for t, _ in tags],
                                   "Strength": [f"{s:.0%}" for _, s in tags]}),
                     hide_index=True, width="stretch")
    except Exception:
        st.caption("Sound description is not available on this computer "
                   "(it needs tensorflow and tensorflow_hub).")

    report_text = an.format_report(upload.name, r)
    st.download_button("Download report (.txt)", report_text,
                       file_name="report_" + os.path.splitext(upload.name)[0] + ".txt")
    st.caption(an.LIMITS_NOTE)
else:
    st.caption("Tip: use a track that is not one of the songs the model was "
               "trained on, and make sure it is a stereo file.")
