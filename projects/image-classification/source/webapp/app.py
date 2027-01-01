"""Yoga pose classifier web app (Streamlit).

Run:  pip install -r requirements.txt
      streamlit run app.py

Upload one or more photos, pick a quantized (int8 ONNX) model from the dropdown, and the app shows the
predicted pose together with a bar chart of the top-k class probabilities.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                    # find inference.py however the app is launched
from inference import Classifier, load_image     # noqa: E402
MODEL_DIR, SAMPLE_DIR = HERE / "models", HERE / "samples"
CONFIG = json.loads((MODEL_DIR / "models.json").read_text())
CLASSES = json.loads((MODEL_DIR / "classes.json").read_text())
MODELS = {m["name"]: m for m in CONFIG["models"]}

st.set_page_config(page_title="Yoga Pose Classifier", layout="wide")
st.markdown("<style>[data-testid='stSidebar'] {min-width: 360px; max-width: 360px;}</style>", unsafe_allow_html=True)


@st.cache_resource
def get_classifier(name):
    """Load each ONNX session once and keep it for the lifetime of the server."""
    return Classifier(MODEL_DIR, MODELS[name])


def label(i):
    """'eka pada koundinyanasana ii' -> 'Eka Pada Koundinyanasana II (One-Legged Sage Koundinya's Pose II)'."""
    c = CLASSES[i]
    words = [w.upper() if set(w) <= set("iv") else w.capitalize() for w in c["sanskrit"].split()]
    return f"{' '.join(words)} ({c['english']})"


def prob_chart(probs, k):
    """Horizontal bar chart of the k most likely poses; the predicted pose is highlighted."""
    top = probs.argsort()[::-1][:k]
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * k + 0.8))
    colors = ["#2a9d8f"] + ["#a8b5c2"] * (k - 1)
    ax.barh(range(k)[::-1], probs[top], color=colors)
    ax.set_yticks(range(k)[::-1])
    ax.set_yticklabels([label(i) for i in top], fontsize=9)
    for y, p in zip(range(k)[::-1], probs[top]):
        ax.text(p + 0.01, y, f"{p:.1%}", va="center", fontsize=9)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("probability")
    ax.set_title(f"Top-{k} predicted poses", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------- sidebar: model selection ----------------
st.sidebar.header("Model")
names = list(MODELS)
choice = st.sidebar.selectbox("Quantized model (int8 ONNX)", names, index=names.index(CONFIG["default"]))
m = MODELS[choice]
st.sidebar.markdown(
    f"- Input: **{m['input_size']}x{m['input_size']}** ({m['resize']})\n"
    f"- Size: **{m['size_mb']:.1f} MB**\n"
    f"- Test accuracy (int8): **{m['test_acc']:.1%}**\n"
    f"- CPU latency (1 thread): **{m['cpu_ms']:.1f} ms**"
)
top_k = st.sidebar.slider("Classes to plot", 3, 10, 5)
compare = st.sidebar.checkbox("Also compare all models", value=False)

# ---------------- main page ----------------
st.title("Yoga Pose Classifier")
st.caption("107 yoga poses | ADSP 32023 Advanced Computer Vision, Assignment 2 | models are int8-quantized ONNX running on CPU")

uploads = st.file_uploader("Upload test image(s)", type=["jpg", "jpeg", "png", "gif", "webp", "bmp"],
                           accept_multiple_files=True)
samples = sorted(p.name for p in SAMPLE_DIR.glob("*")) if SAMPLE_DIR.exists() else []
sample = st.selectbox("...or try a sample test image", ["(none)"] + samples)

images = [(u.name, u) for u in uploads or []]
if sample != "(none)":
    images.append((sample, SAMPLE_DIR / sample))
if not images:
    st.info("Upload an image or pick a sample to get a prediction.")

clf = get_classifier(choice)
for fname, src in images:
    try:
        im = load_image(src)
    except Exception as e:                      # not an image / corrupt file
        st.error(f"Could not read {fname}: {e}")
        continue
    probs, ms = clf.predict(im)
    pred = int(probs.argmax())
    st.divider()
    left, right = st.columns([1, 1.4])
    with left:
        shown = im.copy()
        shown.thumbnail((560, 420))                 # keep tall photos from pushing the chart off screen
        st.image(shown, caption=fname)
    with right:
        st.subheader(label(pred))
        st.markdown(f"Confidence **{probs[pred]:.1%}**  |  model: *{choice}*  |  inference **{ms:.1f} ms**")
        st.pyplot(prob_chart(probs, top_k), clear_figure=True)
    if compare:
        rows = []
        for n in names:
            p, t = get_classifier(n).predict(im)
            rows.append({"model": n, "prediction": label(int(p.argmax())), "confidence": f"{p.max():.1%}", "ms": round(t, 1)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
