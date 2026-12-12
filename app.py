import html
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from robustai.attacks.factory import ATTACKS, generate_adversarial, perturbation_stats
from robustai.config import OUTPUTS_DIR
from robustai.data.preprocessing import build_transform
from robustai.data.validation import validate_image_bytes
from robustai.models.art_wrapper import make_art_classifier
from robustai.models.loader import load_model
from robustai.models.registry import MODEL_REGISTRY

st.set_page_config(page_title="RobustAI", page_icon="🛡️", layout="wide")

CYAN, RED, GREEN = "#0E7490", "#BE123C", "#047857"

st.markdown("""
<style>
.stApp { background: #F5EFE0; }
.hero h1 { font-size: 3rem; font-weight: 800; margin: 0;
  background: linear-gradient(90deg, #0E7490, #4F46E5, #BE123C);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { color: #4B5563; font-size: 1.1rem; margin-top: .3rem; }
.card { background: rgba(255,255,255,.65); border: 1px solid rgba(0,0,0,.12);
  border-radius: 16px; padding: 18px 20px; height: 100%; }
.lbl { color: #4B5563; font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; }
.val { font-size: 1.5rem; font-weight: 700; margin-top: 4px; line-height: 1.2; }
.sub { color: #4B5563; font-size: .9rem; margin-top: 2px; }
section[data-testid="stSidebar"] { background: #EADFC8; }
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="hero"><h1>RobustAI</h1>'
    '<p>Can a tiny, invisible change fool an image-recognition AI? Test it, measure it.</p></div>',
    unsafe_allow_html=True,
)


def card(label, value, sub="", color="#1F2937"):
    st.markdown(
        f'<div class="card"><div class="lbl">{html.escape(label)}</div>'
        f'<div class="val" style="color:{color}">{html.escape(str(value))}</div>'
        f'<div class="sub">{html.escape(str(sub))}</div></div>',
        unsafe_allow_html=True,
    )


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def to_uint8(a):
    return (np.clip(a.transpose(1, 2, 0), 0, 1) * 255).round().astype(np.uint8)


@st.cache_resource(show_spinner="Loading model (first time downloads weights)...")
def get_model(key):
    lm = load_model(key)
    clf = make_art_classifier(lm.model, input_size=lm.crop_size, device=lm.device)
    tf = build_transform(lm.resize_size, lm.crop_size, lm.interpolation)
    return lm, clf, tf


def run_attack(model_key, data, attack, params):
    lm, clf, tf = get_model(model_key)
    img = Image.open(io.BytesIO(data)).convert("RGB")
    x = tf(img).unsqueeze(0).numpy().astype(np.float32)
    p0 = softmax(clf.predict(x))[0]
    x_adv = generate_adversarial(clf, x, attack, params)
    p1 = softmax(clf.predict(x_adv))[0]
    return {"model": lm.display_name, "attack": ATTACKS[attack]["label"], "params": params,
            "cats": lm.categories, "x": x[0], "x_adv": x_adv[0], "p0": p0, "p1": p1,
            "stats": perturbation_stats(x, x_adv)}


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("⚙️ Experiment")
    model_key = st.selectbox("Model", sorted(MODEL_REGISTRY),
                             format_func=lambda k: MODEL_REGISTRY[k].display_name)
    attack = st.selectbox("Attack", list(ATTACKS), format_func=lambda k: ATTACKS[k]["label"])
    eps255, iters = 8, 10
    if attack in ("fgsm", "pgd"):
        eps255 = st.slider("Perturbation strength ε (out of 255)", 1, 32, 8,
                           help="Max change allowed per pixel. 8 is barely visible.")
    if attack == "pgd":
        iters = st.slider("PGD iterations", 1, 50, 10, help="More steps = stronger but slower.")
    if attack == "deepfool":
        st.caption("DeepFool has no ε: it searches for the smallest change that flips the answer. Slow on CPU.")
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    run = st.button("🚀 Run attack", type="primary", use_container_width=True)

e = eps255 / 255
params = ({"eps": e} if attack == "fgsm"
          else {"eps": e, "eps_step": e / 4, "max_iter": iters} if attack == "pgd" else {})

tab1, tab2, tab3 = st.tabs(["🔬 Attack Lab", "📊 Model Comparison", "ℹ️ About"])

# ---------------- Tab 1 ----------------
with tab1:
    if run:
        if uploaded is None:
            st.warning("Upload an image in the sidebar first.")
        else:
            try:
                data = uploaded.getvalue()
                validate_image_bytes(data, uploaded.name)
                with st.spinner("Attacking the model..."):
                    st.session_state["res"] = run_attack(model_key, data, attack, params)
            except ValueError as err:
                st.error(str(err))
            except Exception as err:
                st.error(f"Something went wrong: {err}")

    res = st.session_state.get("res")
    if res is None:
        st.info("👈 Upload a photo, choose a model and attack, then press **Run attack**.")
    else:
        cats, p0, p1 = res["cats"], res["p0"], res["p1"]
        c0, c1 = int(p0.argmax()), int(p1.argmax())
        fooled = c0 != c1
        st.caption(f"Model: {res['model']}  |  Attack: {res['attack']}  |  Settings: {res['params']}")

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            card("Original prediction", cats[c0], f"{p0[c0]:.1%} confidence", CYAN)
        with k2:
            card("Adversarial prediction", cats[c1], f"{p1[c1]:.1%} confidence", RED if fooled else GREEN)
        with k3:
            card("Result", "FOOLED ❌" if fooled else "HELD ✅",
                 "Prediction changed" if fooled else "Prediction unchanged", RED if fooled else GREEN)
        with k4:
            drop = (p1[c0] - p0[c0]) * 100
            card("Confidence in original class", f"{drop:+.1f} pts",
                 f"{p0[c0]:.1%} → {p1[c0]:.1%}")

        st.write("")
        i1, i2, i3 = st.columns(3)
        d = res["x_adv"] - res["x"]
        m = float(np.abs(d).max())
        diff = np.clip(0.5 + d / (2 * m), 0, 1) if m > 0 else np.full_like(d, 0.5)
        i1.image(to_uint8(res["x"]), caption="Original", use_container_width=True)
        i2.image(to_uint8(res["x_adv"]), caption="Adversarial", use_container_width=True)
        i3.image(to_uint8(diff), caption="Difference (amplified so you can see it)", use_container_width=True)

        s = res["stats"]
        m1, m2, m3 = st.columns(3)
        with m1:
            card("Largest pixel change (L∞)", f"{s['linf'][0] * 255:.2f} / 255")
        with m2:
            card("Overall change (L2)", f"{s['l2'][0]:.3f}")
        with m3:
            card("Pixels changed", f"{s['l0'][0]:.1%}")

        top = sorted(set(np.argsort(-p0)[:3].tolist()) | set(np.argsort(-p1)[:3].tolist()))
        names = [cats[i] for i in top]
        fig = go.Figure()
        fig.add_bar(x=names, y=[p0[i] * 100 for i in top], name="Original", marker_color=CYAN)
        fig.add_bar(x=names, y=[p1[i] * 100 for i in top], name="Adversarial", marker_color=RED)
        fig.update_layout(barmode="group", template="plotly_white", height=380,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          yaxis_title="Confidence (%)", title="Confidence before vs after the attack",
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

        buf = io.BytesIO()
        Image.fromarray(to_uint8(res["x_adv"])).save(buf, format="PNG")
        st.download_button("⬇️ Download adversarial image", buf.getvalue(),
                           "adversarial.png", "image/png")
        st.caption("Predictions above use the exact float image. The saved PNG is rounded to 8-bit, "
                   "which can weaken an attack slightly.")

# ---------------- Tab 2 ----------------
with tab2:
    st.subheader("Which model is hardest to fool?")
    files = sorted(OUTPUTS_DIR.glob("compare_*.csv"))
    if not files:
        st.info("No results yet. Run this in the Terminal, then refresh:\n\n"
                "`python -m robustai.compare --attack fgsm --eps 8`")
    else:
        pick = st.selectbox("Experiment", files, format_func=lambda p: p.stem)
        df = pd.read_csv(pick)
        fig = go.Figure()
        for col, name, colour in [("clean_accuracy", "Clean accuracy", CYAN),
                                  ("robust_accuracy", "Robust accuracy", GREEN),
                                  ("attack_success_rate", "Attack success rate", RED)]:
            fig.add_bar(x=df["model"], y=df[col] * 100, name=name, marker_color=colour)
        fig.update_layout(barmode="group", template="plotly_dark", height=420,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          yaxis_title="%", margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
        show = df.copy()
        for col in ("clean_accuracy", "robust_accuracy", "attack_success_rate"):
            show[col] = (show[col] * 100).round(1).astype(str) + "%"
        st.dataframe(show.sort_values("model"), use_container_width=True, hide_index=True)
        st.caption(f"Based on {int(df['n_images'].iloc[0])} images per model. "
                   "Small samples give rough, indicative rankings, not conclusive ones.")

# ---------------- Tab 3 ----------------
with tab3:
    st.subheader("About RobustAI")
    st.markdown("""
**What it does:** adds tiny, almost invisible changes to an image and checks whether a pretrained AI changes its answer.

**Models:** ResNet-50, MobileNetV2, EfficientNet-B0 (pretrained on ImageNet, never retrained).

**Attacks**
- **FGSM:** one step of size ε in the direction that increases the model's error most.
- **PGD:** FGSM repeated in small steps, kept within ε. Stronger.
- **DeepFool:** finds the smallest change that crosses the decision boundary.

**Metrics**
- **Clean accuracy:** correct on normal images.
- **Robust accuracy:** correct after the attack.
- **Attack success rate:** of the images the model got right at first, the share the attack flipped.

**Limits:** white-box attacks (the attacker sees the model), untargeted, three models, small test sets.
""")