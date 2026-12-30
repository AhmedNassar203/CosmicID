import base64
import math
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="CosmicID", page_icon="🔭", layout="wide")
ROOT = Path(__file__).parent
BANDS = ["u", "g", "r", "i", "z"]
INFO = {  # label: name, color, image search, description
    "STAR": ("Star", "#F2C14E", "star cluster hubble",
             "A ball of hot plasma powered by nuclear fusion. Most catalogued stars belong to "
             "our own Milky Way, so their redshift is very close to zero."),
    "GALAXY": ("Galaxy", "#5AA9E6", "spiral galaxy hubble",
               "A gravitationally bound system of stars, gas, dust and dark matter. Distant "
               "galaxies show a positive redshift because the universe is expanding."),
    "QSO": ("Quasar", "#E0689F", "quasar",
            "The extremely bright core of a distant galaxy, powered by gas falling onto a "
            "supermassive black hole. Quasars often have high redshifts."),
}
COLORS = {k: v[1] for k, v in INFO.items()}


@st.cache_resource
def load_bundle():
        return joblib.load(ROOT / "cosmic_model.pkl")


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_nasa(query):
    r = requests.get("https://images-api.nasa.gov/search",
                     params={"q": query, "media_type": "image"}, timeout=8)
    r.raise_for_status()
    return r.json()["collection"]["items"][0]["links"][0]["href"]


def image_for(key, query):
    local = ROOT / "assets" / f"{key}.jpg"   # your own picture wins
    if local.exists():
        return str(local)
    try:
        return fetch_nasa(query)
    except Exception:
        return None


def style_chart(fig, title):
    fig.update_layout(title=title, template="plotly_dark", height=380,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,23,54,.6)",
                      margin=dict(l=10, r=10, t=50, b=10))
    return fig


hero = image_for("hero", "carina nebula webb")
if hero and not hero.startswith("http"):   # local file: embed it
    hero = "data:image/jpeg;base64," + base64.b64encode(Path(hero).read_bytes()).decode()
bg = f"url('{hero}')" if hero else "none"
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Marcellus&family=IBM+Plex+Sans:wght@400;600&display=swap');
html, body, p, label, input, button {{font-family:'IBM Plex Sans',sans-serif;}}
h1,h2,h3 {{font-family:'Marcellus',serif !important;}}
.hero {{padding:90px 36px;border-radius:4px 4px 48px 4px;margin-bottom:24px;
  background:linear-gradient(90deg,#070B1F 15%,rgba(7,11,31,.25)),{bg} center/cover, #111736;}}
.hero h1 {{font-size:clamp(2.6rem,7vw,5rem);margin:0;}}
.hero p {{max-width:520px;font-size:1.1rem;}}
.result {{border-left:5px solid var(--c);padding:14px 22px;background:#111736;}}
.result h2 {{color:var(--c);margin:0;font-size:2.8rem;}}
.stButton button, .stFormSubmitButton button {{width:100%;}}
</style>
<div class="hero"><h1>CosmicID</h1>
<p>Cosmic Classifier: identify a star, galaxy or quasar from its light and redshift.</p></div>
""", unsafe_allow_html=True)

try:
    bundle = load_bundle()
except Exception as error:
    st.error(f"Could not load model/cosmic_model.pkl. Run export_model.py first. Details: {error}")
    st.stop()
model, sample = bundle["model"], bundle["sample"]
sample = sample.assign(**{"class": sample["class"].str.upper()})

FIELDS = BANDS + ["redshift"]
for f in FIELDS:
    st.session_state.setdefault(f, f"{sample[f].median():.5f}")


def load_example(label):
    row = sample[sample["class"] == label].sample(1).iloc[0]
    for f in FIELDS:
        st.session_state[f] = f"{row[f]:.5f}"


st.subheader("Object measurements")
st.caption("Type your values, or load a real object from the test data.")
for col, (label, info) in zip(st.columns(3), INFO.items()):
    col.button(f"Load a {info[0].lower()}", on_click=load_example, args=(label,))

with st.form("inputs"):
    cols = st.columns(3)
    for n, f in enumerate(FIELDS):
        cols[n % 3].text_input("Redshift" if f == "redshift" else f"{f} magnitude", key=f)
    go_btn = st.form_submit_button("Predict Object", type="primary")

if go_btn:
    try:   # text boxes keep English digits in every browser language
        values = {f: float(st.session_state[f].replace("\u066b", ".").replace(",", ".")) for f in FIELDS}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError
    except ValueError:
        st.session_state.pop("last", None)
        st.error("Please enter a number in every field.")
        st.stop()
    for a, b in zip(BANDS[:-1], BANDS[1:]):      # same colour indices as training
        values[f"{a}-{b}"] = values[a] - values[b]
    st.session_state["last"] = values

values = st.session_state.get("last")
if values:
    X = pd.DataFrame([values])[bundle["features"]]
    label = str(model.predict(X)[0]).upper()
    name, color = INFO[label][:2]
    outside = [f for f in FIELDS if not sample[f].min() <= values[f] <= sample[f].max()]
    if outside:
        st.warning(f"Outside the range of the data: {', '.join(outside)}. Treat the result with caution.")
    left, right = st.columns([1, 2])
    left.markdown(f'<div class="result" style="--c:{color}"><p>Predicted object</p>'
                  f'<h2>{name}</h2></div>', unsafe_allow_html=True)
    if hasattr(model, "predict_proba"):
        keys = [str(c).upper() for c in model.classes_]
        probs = model.predict_proba(X)[0]
        fig = go.Figure(go.Bar(x=[INFO[k][0] for k in keys], y=probs,
                               marker_color=[COLORS[k] for k in keys],
                               text=[f"{p:.1%}" for p in probs], textposition="outside"))
        fig.update_yaxes(range=[0, 1.15], tickformat=".0%")
        right.plotly_chart(style_chart(fig, "Class probabilities"))

    a, b = st.columns(2)
    fig = px.scatter(sample, x="g-r", y="u-g", color="class", color_discrete_map=COLORS, opacity=.45)
    fig.add_scatter(x=[values["g-r"]], y=[values["u-g"]], mode="markers", name="Your object",
                    marker=dict(size=18, symbol="star", color="white"))
    fig.update_xaxes(range=[-1, 3])
    fig.update_yaxes(range=[-1, 5])
    a.plotly_chart(style_chart(fig, "Colour-colour diagram"))
    fig = go.Figure(go.Scatter(x=BANDS, y=[values[f] for f in BANDS], mode="lines+markers",
                               line=dict(color=color, width=3), marker_size=11))
    fig.update_yaxes(autorange="reversed", title="magnitude (brighter is higher)")
    b.plotly_chart(style_chart(fig, "Brightness across the five filters"))
    fig = px.box(sample, x="class", y="redshift", color="class", color_discrete_map=COLORS, points=False)
    fig.add_hline(y=values["redshift"], line_dash="dash", annotation_text="Your object")
    st.plotly_chart(style_chart(fig, "Redshift by class"))

st.subheader("Meet the three classes")
for col, (label, (name, color, query, text)) in zip(st.columns(3), INFO.items()):
    img = image_for(label.lower(), query)
    if img:
        col.image(img)
    col.markdown(f"<h3 style='color:{color}'>{name}</h3>", unsafe_allow_html=True)
    col.write(text)

st.caption(f"Model: {bundle['name']}. Test accuracy {bundle['accuracy']:.2%}, "
           f"macro F1 {bundle['f1']:.3f}. Pictures: NASA Image and Video Library.")
