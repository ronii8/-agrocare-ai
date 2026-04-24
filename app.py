import json
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import streamlit as st
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATHS = [
    ROOT_DIR / "model.onnx",
    ROOT_DIR / "model.keras",
    ROOT_DIR / "model.h5",
    ROOT_DIR / "model.pkl",
    ROOT_DIR / "model_full.pkl",
]
META_PATH = ROOT_DIR / "model_meta.json"
IMAGE_SIZE = (64, 64)
SUPPORTED_UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp"]
TOP_MATCH_COUNT = 3


# Compatibility wrapper for models saved with a label encoder.
class LabelledModel:
    def __init__(self, model, encoder):
        self.model = model
        self.encoder = encoder

    def predict(self, X):
        predicted = self.model.predict(X)
        return self.encoder.inverse_transform(predicted)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def inject_css() -> None:
    st.markdown(
        """
<style>
@import url("https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700&family=Playfair+Display:wght@400;600&display=swap");

:root {
  --bg: #0f1a14;
  --panel: #1c2a22;
  --panel-2: #233429;
  --ink: #e7f2e7;
  --muted: #b7c7b7;
  --accent: #7bd77b;
  --accent-2: #4fc08d;
  --stroke: #2f4638;
  --glow: rgba(123, 215, 123, 0.25);
}

html, body, [class*="css"] {
  font-family: "Montserrat", system-ui, sans-serif;
}

.stApp {
  background: radial-gradient(circle at 12% 10%, rgba(79, 192, 141, 0.18), transparent 40%),
    radial-gradient(circle at 85% 12%, rgba(123, 215, 123, 0.18), transparent 35%),
    linear-gradient(160deg, #0c1611 0%, #102019 35%, #13241c 100%);
  color: var(--ink);
}

section.main > div {
  max-width: 1200px;
  padding-top: 2.8rem;
  padding-bottom: 4rem;
}

.hero {
  margin-bottom: 18px;
}

.hero-card {
  background: var(--panel);
  border: 1px solid var(--stroke);
  border-radius: 36px;
  padding: 26px 28px;
  box-shadow: 0 26px 60px rgba(8, 16, 12, 0.5);
}

.hero h1 {
  font-family: "Playfair Display", serif;
  font-weight: 600;
  font-size: clamp(2.4rem, 3.3vw, 3.8rem);
  margin: 0 0 14px;
  letter-spacing: 0.01em;
}

.hero p {
  margin: 0;
  color: var(--muted);
  font-size: 1.05rem;
  line-height: 1.7;
}

.badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  border-radius: 999px;
  border: 1px solid var(--stroke);
  background: #1a2c22;
  padding: 6px 14px;
  font-weight: 700;
  color: var(--accent);
  margin-bottom: 16px;
  text-transform: uppercase;
  font-size: 0.78rem;
  letter-spacing: 0.14em;
}

.grid-cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 18px;
  margin: 14px 0 24px;
}

.circle-card {
  background: var(--panel-2);
  border: 1px solid var(--stroke);
  border-radius: 50%;
  aspect-ratio: 1 / 1;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;
  text-align: center;
  padding: 18px;
  box-shadow: 0 18px 35px rgba(8, 16, 12, 0.35);
}

.circle-card h4 {
  margin: 0 0 6px;
  font-size: 0.78rem;
  color: var(--muted);
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.12em;
}

.circle-card p {
  margin: 0;
  font-size: 1.1rem;
  font-weight: 700;
  color: var(--ink);
}

.mini-card {
  background: var(--panel-2);
  border: 1px solid var(--stroke);
  border-radius: 30px;
  padding: 16px 18px;
  box-shadow: 0 18px 35px rgba(8, 16, 12, 0.35);
}

.mini-card h4 {
  margin: 0 0 6px;
  font-size: 0.95rem;
  color: var(--muted);
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
}

.mini-card p {
  margin: 0;
  font-size: 1.25rem;
  font-weight: 700;
  color: var(--ink);
}

.card {
  background: var(--panel);
  border: 1px solid var(--stroke);
  border-radius: 32px;
  padding: 22px 24px;
  box-shadow: 0 20px 50px rgba(8, 16, 12, 0.45);
  margin-bottom: 22px;
}

.callout {
  background: #1b2e22;
  border: 1px dashed #355241;
  border-radius: 999px;
  padding: 16px 18px;
  color: var(--muted);
  font-weight: 600;
  margin-bottom: 18px;
}

div[data-testid="stMetric"] {
  background: var(--panel-2);
  border: 1px solid var(--stroke);
  padding: 16px;
  border-radius: 28px;
  box-shadow: 0 12px 30px rgba(8, 16, 12, 0.35);
}

div[data-testid="stMetric"] label {
  font-weight: 600;
  color: var(--muted);
}

div[data-testid="stMetric"] * {
  color: var(--ink);
}

div.stButton > button {
  background: var(--accent);
  color: #0f1a14;
  border: none;
  border-radius: 999px;
  padding: 12px 22px;
  font-weight: 600;
  transition: transform 0.18s ease, box-shadow 0.18s ease;
}

div.stButton > button:hover {
  transform: translateY(-1px);
  box-shadow: 0 12px 28px var(--glow);
}

div.stButton > button:focus {
  box-shadow: 0 0 0 2px rgba(123, 215, 123, 0.3);
}

textarea, input, select {
  border-radius: 20px !important;
  background: #16241c !important;
  color: var(--ink) !important;
  border: 1px solid #2a3b2f !important;
}

div[data-testid="stTabs"] button[role="tab"] {
  font-weight: 600;
  color: var(--muted);
}

div[data-testid="stTabs"] button[aria-selected="true"] {
  color: var(--accent-2);
}

code, pre {
  background: #16241c !important;
  color: #d6f2d6 !important;
  border: 1px solid #2a3b2f !important;
}

div[data-testid="stCodeBlock"] {
  background: #16241c !important;
  border-radius: 12px;
}

div[data-testid="stSidebar"] {
  background: #0b130f;
  color: var(--ink);
}

div[data-testid="stSidebar"] h2,
div[data-testid="stSidebar"] h3,
div[data-testid="stSidebar"] p,
div[data-testid="stSidebar"] li,
div[data-testid="stSidebar"] span {
  color: #f0efe9;
}

div[data-testid="stSidebar"] code {
  color: #bfe9c2;
}

</style>
        """,
        unsafe_allow_html=True,
    )


def load_meta() -> dict:
    if not META_PATH.exists():
        return {}
    try:
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def discover_model_files() -> List[Path]:
    return [path for path in MODEL_PATHS if path.exists()]


@st.cache_data(show_spinner=False)
def inspect_model_file(path_str: str, path_mtime: float, meta_mtime: float) -> dict:
    del path_mtime, meta_mtime
    path = Path(path_str)
    meta = load_meta()
    summary = {
        "name": path.name,
        "path": path_str,
        "kind": path.suffix.lower().lstrip("."),
        "class_count": None,
        "image_size": None,
        "error": None,
    }

    if path.suffix.lower() == ".pkl":
        try:
            with open(path, "rb") as f:
                payload = pickle.load(f)
            if isinstance(payload, dict):
                classes = None
                for key in ("classes", "class_names", "labels"):
                    if key in payload:
                        classes = payload[key]
                        break
                if classes is not None:
                    summary["class_count"] = len(classes)
                elif payload.get("num_classes") is not None:
                    summary["class_count"] = int(payload["num_classes"])
                image_size = payload.get("image_size")
                if isinstance(image_size, (list, tuple)) and len(image_size) == 2:
                    summary["image_size"] = f"{int(image_size[0])}x{int(image_size[1])}"
        except Exception as exc:  # pragma: no cover - defensive
            summary["error"] = str(exc)
    else:
        classes = meta.get("classes")
        if isinstance(classes, list):
            summary["class_count"] = len(classes)
        elif meta.get("num_classes") is not None:
            try:
                summary["class_count"] = int(meta["num_classes"])
            except (TypeError, ValueError):
                summary["class_count"] = None
        image_size = meta.get("image_size")
        if isinstance(image_size, (list, tuple)) and len(image_size) == 2:
            summary["image_size"] = f"{int(image_size[0])}x{int(image_size[1])}"
    return summary


def format_model_option(summary: dict) -> str:
    parts = [summary["name"]]
    if summary.get("class_count") is not None:
        parts.append(f'{summary["class_count"]} classes')
    if summary.get("image_size"):
        parts.append(summary["image_size"])
    if summary.get("error"):
        parts.append("inspect error")
    return " | ".join(parts)


def choose_default_model_name(model_summaries: List[dict]) -> Optional[str]:
    if not model_summaries:
        return None
    best_summary = max(
        model_summaries,
        key=lambda summary: (
            summary.get("class_count") if summary.get("class_count") is not None else -1,
            Path(summary["path"]).stat().st_mtime,
        ),
    )
    return best_summary["name"]


@st.cache_resource(show_spinner=False)
def load_model(path_str: str, path_mtime: float, meta_mtime: float) -> Tuple[Optional[object], Optional[str], Optional[Path], dict]:
    del path_mtime, meta_mtime
    if not path_str:
        return None, None, None, {}

    path = Path(path_str)
    if not path.exists():
        return None, f"Model file not found: {path}", None, {}

    if path.suffix == ".onnx":
        try:
            import onnxruntime as ort  # type: ignore
        except Exception as exc:
            return None, str(exc), None, {}
        try:
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            meta = load_meta()
            meta["kind"] = "onnx"
            return {
                "session": session,
                "input_name": session.get_inputs()[0].name,
            }, None, path, meta
        except Exception as exc:  # pragma: no cover - defensive
            return None, str(exc), None, {}

    if path.suffix in (".keras", ".h5"):
        try:
            import tensorflow as tf  # type: ignore
        except Exception as exc:
            return None, str(exc), None, {}
        try:
            model = tf.keras.models.load_model(path)
            meta = load_meta()
            meta["kind"] = "keras"
            return model, None, path, meta
        except Exception as exc:  # pragma: no cover - defensive
            return None, str(exc), None, {}

    try:
        with open(path, "rb") as f:
            model = pickle.load(f)
        meta = load_meta()
        meta["kind"] = "pickle"
        return model, None, path, meta
    except Exception as exc:  # pragma: no cover - defensive
        return None, str(exc), None, {}


def unwrap_model(model):
    if isinstance(model, dict) and "model" in model:
        return model["model"]
    if isinstance(model, dict):
        for key in ("classifier", "clf", "estimator"):
            if key in model:
                return model[key]
    return getattr(model, "model", model)


def get_feature_count(model, model_kind: Optional[str]) -> Optional[int]:
    if model_kind in {"keras", "onnx"}:
        return None
    base_model = unwrap_model(model)
    return getattr(base_model, "n_features_in_", None)


def get_encoder_classes(model, model_meta: dict) -> Optional[np.ndarray]:
    if isinstance(model, dict):
        for key in ("classes", "class_names", "labels"):
            if key in model:
                return np.array(model[key])
    encoder = getattr(model, "encoder", None)
    if encoder is not None and hasattr(encoder, "classes_"):
        return encoder.classes_
    base_model = unwrap_model(model)
    model_classes = getattr(base_model, "classes_", None)
    if model_classes is not None:
        return model_classes
    if model_meta and "classes" in model_meta:
        return np.array(model_meta["classes"])
    return None


def get_image_size(model, model_meta: dict):
    if isinstance(model, dict) and "image_size" in model:
        size = model["image_size"]
        if isinstance(size, (list, tuple)) and len(size) == 2:
            return tuple(int(v) for v in size)
    if model_meta and "image_size" in model_meta:
        size = model_meta["image_size"]
        if isinstance(size, (list, tuple)) and len(size) == 2:
            return tuple(int(v) for v in size)
    return IMAGE_SIZE


def get_class_count(classes: Optional[np.ndarray], model_meta: dict) -> Optional[int]:
    if classes is not None:
        return int(len(classes))
    value = model_meta.get("num_classes")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def prepare_image_features(
    image: Image.Image, image_size=IMAGE_SIZE, raw_pixel_input: bool = False
) -> np.ndarray:
    image = image.convert("RGB")
    image = image.resize(image_size)
    array = np.asarray(image, dtype=np.float32)
    if raw_pixel_input:
        return np.expand_dims(array, axis=0)
    array = array / 255.0
    return array.flatten().reshape(1, -1)


def prettify_label(label) -> str:
    text = str(label)
    text = text.replace("___", " - ")
    text = text.replace("__", " ")
    text = text.replace("_", " ")
    text = " ".join(text.split())
    return text


def label_key(label) -> str:
    text = prettify_label(label).lower()
    for ch in ["(", ")", "-", ",", "/", ":"]:
        text = text.replace(ch, " ")
    return " ".join(text.split())


SOLUTION_LIBRARY = [
    ("healthy", ["Maintain regular scouting.", "Avoid overwatering and keep foliage dry."]),
    (
        "yellow leaf curl virus",
        ["Remove infected plants promptly.", "Control whiteflies and use insect-proof nets."],
    ),
    ("mosaic virus", ["Remove infected plants.", "Disinfect tools and avoid handling plants when wet."]),
    (
        "citrus greening",
        ["Remove infected trees where required.", "Control citrus psyllids and monitor nearby trees."],
    ),
    ("huanglongbing", ["Remove infected trees where required.", "Control citrus psyllids and monitor nearby trees."]),
    ("powdery mildew", ["Improve airflow and reduce humidity.", "Remove infected leaves early."]),
    ("leaf mold", ["Reduce humidity and improve airflow.", "Avoid wetting leaves late in the day."]),
    ("early blight", ["Remove lower infected leaves.", "Use crop rotation and mulch to reduce splash."]),
    ("late blight", ["Remove infected tissue immediately.", "Avoid overhead irrigation; keep leaves dry."]),
    ("septoria leaf spot", ["Prune lower leaves for airflow.", "Water at soil level and avoid leaf wetness."]),
    ("bacterial spot", ["Use disease-free seed/seedlings.", "Avoid overhead irrigation and handle plants gently."]),
    ("common rust", ["Plant resistant varieties when possible.", "Remove heavily infected leaves."]),
    ("cedar apple rust", ["Prune infected leaves early.", "Remove nearby junipers if practical."]),
    ("apple scab", ["Remove fallen leaves.", "Prune for better airflow."]),
    ("black rot", ["Remove mummified fruit and infected branches.", "Sanitize pruning tools."]),
    ("gray leaf spot", ["Rotate crops and reduce residue.", "Ensure proper spacing for airflow."]),
    ("cercospora leaf spot", ["Remove infected leaves.", "Avoid overhead irrigation."]),
    ("target spot", ["Remove infected foliage.", "Improve airflow and avoid wet leaves."]),
    ("spider mites", ["Rinse leaves with water.", "Use miticides or beneficial predators if needed."]),
    ("leaf scorch", ["Reduce plant stress with proper watering.", "Remove heavily damaged leaves."]),
    ("esca", ["Remove infected wood during pruning.", "Sanitize tools between vines."]),
    ("leaf blight", ["Remove infected leaves.", "Use crop rotation and avoid overhead irrigation."]),
    ("rust", ["Improve airflow and remove infected leaves.", "Use resistant varieties when possible."]),
]


def get_solution_tips(label) -> list:
    key = label_key(label)
    for keyword, tips in SOLUTION_LIBRARY:
        if keyword in key:
            return tips
    return [
        "Remove severely infected leaves.",
        "Improve airflow and avoid overhead irrigation.",
        "Consult a local agronomist for treatment options.",
    ]


def resolve_label(label, classes: Optional[np.ndarray]):
    if classes is not None:
        try:
            if isinstance(label, (int, np.integer)) and 0 <= int(label) < len(classes):
                return classes[int(label)]
            if isinstance(label, (float, np.floating)) and float(label).is_integer():
                idx = int(label)
                if 0 <= idx < len(classes):
                    return classes[idx]
        except Exception:
            pass
    return label


def render_top_matches(scores: Optional[np.ndarray], classes: Optional[np.ndarray]) -> None:
    if scores is None or scores.ndim != 1 or scores.size <= 1:
        return
    top_indices = np.argsort(scores)[::-1][: min(TOP_MATCH_COUNT, scores.size)]
    st.markdown("**Top Matches**")
    for idx in top_indices:
        label = classes[idx] if classes is not None and idx < len(classes) else idx
        st.write(f"- {prettify_label(label)}: {float(scores[idx]) * 100:.1f}%")


def render_prediction_result(
    raw_label,
    confidence: Optional[float],
    classes: Optional[np.ndarray],
    scores: Optional[np.ndarray],
) -> None:
    st.success(f"Prediction: {prettify_label(raw_label)}")
    if confidence is not None:
        bounded_confidence = min(max(confidence, 0.0), 1.0)
        st.progress(bounded_confidence)
        st.caption(f"Confidence: {bounded_confidence * 100:.1f}%")
        if bounded_confidence < 0.4:
            st.warning("Low confidence prediction. Try a clearer leaf photo.")
    render_top_matches(scores, classes)
    tips = get_solution_tips(raw_label)
    st.markdown("**Suggested Care**")
    for tip in tips:
        st.write(f"- {tip}")
    st.caption("General guidance only. Confirm with local experts for severe cases.")


def render_prediction(model, X, classes, model_kind: Optional[str]) -> None:
    if model_kind == "onnx":
        preds = model["session"].run(None, {model["input_name"]: X})[0]
        idx = int(np.argmax(preds[0]))
        raw_label = classes[idx] if classes is not None and idx < len(classes) else str(idx)
        scores = preds[0].astype(float)
        confidence = float(np.max(scores))
        render_prediction_result(raw_label, confidence, classes, scores)
        return
    if model_kind == "keras":
        preds = model.predict(X, verbose=0)
        idx = int(np.argmax(preds[0]))
        raw_label = classes[idx] if classes is not None and idx < len(classes) else str(idx)
        scores = preds[0].astype(float)
        confidence = float(np.max(scores))
        render_prediction_result(raw_label, confidence, classes, scores)
        return
    base_model = unwrap_model(model)
    if not hasattr(base_model, "predict"):
        raise ValueError("Loaded model.pkl does not contain a valid model with predict().")
    prediction = base_model.predict(X)[0]
    raw_label = resolve_label(prediction, classes)
    confidence = None
    scores = None
    if hasattr(base_model, "predict_proba"):
        try:
            scores = base_model.predict_proba(X)[0].astype(float)
        except Exception:
            scores = None
        if scores is not None:
            confidence = float(np.max(scores))
    render_prediction_result(raw_label, confidence, classes, scores)


st.set_page_config(page_title="AgroCare AI", page_icon=":seedling:", layout="wide")
inject_css()

available_model_files = discover_model_files()
meta_mtime = META_PATH.stat().st_mtime if META_PATH.exists() else 0.0
model_summaries = [
    inspect_model_file(str(path), path.stat().st_mtime, meta_mtime) for path in available_model_files
]
summary_by_name = {summary["name"]: summary for summary in model_summaries}
default_model_name = choose_default_model_name(model_summaries)

selected_model_name = ""
if model_summaries:
    model_names = [summary["name"] for summary in model_summaries]
    default_index = model_names.index(default_model_name) if default_model_name in model_names else 0
    selected_model_name = st.sidebar.selectbox(
        "Active model",
        options=model_names,
        index=default_index,
        format_func=lambda name: format_model_option(summary_by_name[name]),
    )

selected_model_path = Path(summary_by_name[selected_model_name]["path"]) if selected_model_name else None
selected_model_mtime = selected_model_path.stat().st_mtime if selected_model_path is not None else 0.0

model, model_error, model_path, model_meta = load_model(
    str(selected_model_path) if selected_model_path is not None else "",
    selected_model_mtime,
    meta_mtime,
)
model_kind = model_meta.get("kind") if model_meta else None
feature_count = get_feature_count(model, model_kind) if model is not None else None
classes = get_encoder_classes(model, model_meta) if model is not None else None
image_size = get_image_size(model, model_meta)
class_count = get_class_count(classes, model_meta) if model is not None else None

model_status = "Loaded" if model is not None else "Missing"
model_file = model_path.name if model_path is not None else "None"
model_type = (model_kind or "unknown").upper() if model is not None else "Unknown"
feature_value = str(feature_count) if feature_count is not None else "N/A" if model_kind in {"keras", "onnx"} else "Unknown"
class_value = str(class_count) if class_count is not None else "Unknown"
image_value = f"{image_size[0]}x{image_size[1]}" if model is not None else "Unknown"

st.markdown(
    """
<div class="hero">
  <div class="hero-card">
    <div class="badge">AgroCare AI</div>
    <h1>Harvest Health Intelligence</h1>
    <p>
      Plug in your trained classifier and get instant crop diagnostics from uploaded images.
      The app supports custom class sets through `model_meta.json` or labels bundled inside the saved model.
    </p>
  </div>
</div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="grid-cards">
  <div class="circle-card">
    <h4>Model Status</h4>
    <p>{model_status}</p>
  </div>
  <div class="circle-card">
    <h4>Model File</h4>
    <p>{model_file}</p>
  </div>
  <div class="circle-card">
    <h4>Model Type</h4>
    <p>{model_type}</p>
  </div>
  <div class="circle-card">
    <h4>Expected Features</h4>
    <p>{feature_value}</p>
  </div>
  <div class="circle-card">
    <h4>Active Classes</h4>
    <p>{class_value}</p>
  </div>
  <div class="circle-card">
    <h4>Image Size</h4>
    <p>{image_value}</p>
  </div>
  <div class="circle-card">
    <h4>Input Type</h4>
    <p>Leaf Image</p>
  </div>
</div>
    """.format(
        model_status=model_status,
        model_file=model_file,
        model_type=model_type,
        feature_value=feature_value,
        class_value=class_value,
        image_value=image_value,
    ),
    unsafe_allow_html=True,
)

if model is None:
    st.markdown(
        '<div class="callout">Model not found. Place `model.onnx`, `model.keras`, `model.h5`, `model.pkl`, or `model_full.pkl` in the project root and restart the app.</div>',
        unsafe_allow_html=True,
    )

tabs = st.tabs(["Predict"])

with tabs[0]:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Make a Prediction")
    st.write("Upload a plant image and the model will return its best prediction.")

    image_cols = st.columns([1.2, 1])
    with image_cols[0]:
        image_file = st.file_uploader("Upload a plant image", type=SUPPORTED_UPLOAD_TYPES)
        if image_file is not None:
            with Image.open(image_file) as uploaded_image:
                preview = uploaded_image.copy()
            st.image(preview, caption="Uploaded image", use_container_width=True)

        if st.button("Run Image Prediction"):
            if model is None:
                st.error("No model is loaded. Place `model.onnx`, `model.keras`, `model.h5`, `model.pkl`, or `model_full.pkl` in the project root and restart the app.")
            elif image_file is None:
                st.error("Please upload an image before running the prediction.")
            else:
                try:
                    X = prepare_image_features(
                        preview,
                        image_size=image_size,
                        raw_pixel_input=model_kind in {"keras", "onnx"},
                    )
                    if feature_count is not None and X.shape[1] != feature_count:
                        st.error(f"Model expects {feature_count} features, got {X.shape[1]}.")
                    else:
                        render_prediction(model, X, classes, model_kind)
                except Exception as exc:
                    st.error(f"Failed to predict: {exc}")
    with image_cols[1]:
        st.markdown(
            """
<div class="mini-card">
  <h4>Capture Guide</h4>
  <p>Use natural light, keep the plant area centered, and avoid blurry shots.</p>
  <p style="margin-top:8px;color:#9fd6ab;">The current model expects {image_value} images after resizing.</p>
</div>
            """.format(image_value=image_value),
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Status")
    if len(model_summaries) > 1:
        st.info("Multiple model files were found. Use the selector above to choose which one the app should use.")
    if model_error:
        st.error("Model load error. Please replace model.onnx, model.keras, model.h5, model.pkl, or model_full.pkl.")
    elif model is None:
        st.warning("Model missing. Add model.onnx, model.keras, model.h5, model.pkl, or model_full.pkl to the project root.")
    else:
        st.success(f"Model loaded successfully: {model_file}")
        st.caption(f"Model type: {model_type}")
        if selected_model_name:
            st.caption(f"Active selection: {selected_model_name}")
        if classes is None:
            st.info("No class labels were found in metadata. Predictions may use numeric class indices.")
        else:
            with st.expander("View detected classes"):
                preview_count = min(12, len(classes))
                for label in classes[:preview_count]:
                    st.write(f"- {prettify_label(label)}")
                if len(classes) > preview_count:
                    st.caption(f"+ {len(classes) - preview_count} more classes")
