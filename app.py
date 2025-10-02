import io
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
from streamlit_drawable_canvas import st_canvas
from keras.models import load_model
import requests

st.set_page_config(page_title="Clasificador de Dígitos", page_icon="🔢", layout="centered")

# ---------- Config ----------
MODEL_FILES = ["numerosD1.keras", "numerosC2.keras", "numerosC3.keras"]
IMG_SIZE = 28  # 28x28 para MNIST-like

# ---------- Helpers ----------
@st.cache_resource(show_spinner=False)
def get_model(path: str):
    return load_model(path)

def to_grayscale(img_pil: Image.Image) -> Image.Image:
    if img_pil.mode != "L":
        return ImageOps.grayscale(img_pil)
    return img_pil

def fetch_image_from_url(url: str) -> Image.Image:
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGBA")

def pil_from_bytes(file_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(file_bytes))

def normalize_0_1(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype("float32")
    if arr.max() > 1.0:
        arr /= 255.0
    return arr

def center_and_resize(img_gray: Image.Image, target=IMG_SIZE, pad=4, threshold=0.1, invert_auto=True):
    """Centra el dígito por bbox, aplica padding y reescala a 28x28.
       Si el fondo es oscuro y el dígito claro (o viceversa), intenta invertir automáticamente."""
    arr = np.array(img_gray).astype("float32")
    # Normaliza 0..1
    if arr.max() > 1:
        arr /= 255.0

    # Heurística: si el promedio es alto, probablemente fondo claro + dígito oscuro => invertimos para tener dígito claro sobre fondo negro.
    if invert_auto:
        mean_val = arr.mean()
        # Queremos dígito ~claro (alto) sobre fondo ~oscuro (bajo); si el promedio es muy bajo, quizá ya está correcto.
        # Si el dígito está oscuro (trazo negro) sobre blanco, invertimos.
        if mean_val > 0.5:
            arr = 1.0 - arr

    # Binarización suave para bbox
    mask = arr > threshold
    if not mask.any():
        # Si no detecta nada, devuelve imagen reescalada simple
        im = Image.fromarray((arr * 255).astype("uint8"))
        im = im.resize((target, target), Image.Resampling.LANCZOS)
        return im

    ys, xs = np.where(mask)
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()
    cropped = arr[y1 : y2 + 1, x1 : x2 + 1]

    # Padding proporcional
    h, w = cropped.shape
    pad_y = max(pad, int(0.15 * h))
    pad_x = max(pad, int(0.15 * w))
    padded = np.pad(
        cropped,
        ((pad_y, pad_y), (pad_x, pad_x)),
        mode="constant",
        constant_values=0.0,
    )

    # Ajuste a cuadrado manteniendo aspecto
    ph, pw = padded.shape
    side = max(ph, pw)
    square = np.zeros((side, side), dtype="float32")
    y_offset = (side - ph) // 2
    x_offset = (side - pw) // 2
    square[y_offset : y_offset + ph, x_offset : x_offset + pw] = padded

    # Resize final a 28x28
    im = Image.fromarray((square * 255).astype("uint8"))
    im = im.resize((target, target), Image.Resampling.LANCZOS)
    return im

def prepare_tensor(img_gray_28: Image.Image) -> np.ndarray:
    arr = np.array(img_gray_28).astype("float32")
    arr = normalize_0_1(arr)
    # (28,28) -> (28,28,1) -> (1,28,28,1)
    arr = np.expand_dims(arr, axis=-1)
    arr = np.expand_dims(arr, axis=0)
    return arr

def predict_digit(model, tensor: np.ndarray):
    preds = model.predict(tensor, verbose=0)[0]  # shape (10,)
    pred_class = int(np.argmax(preds))
    return pred_class, preds

def show_probs_chart(probs: np.ndarray):
    # probs shape (10,)
    st.write("### Probabilidades")
    st.bar_chart(
        data={str(i): float(probs[i]) for i in range(10)}
    )

# ---------- UI ----------
st.title("Santiago Arias")
st.title("🔢 Clasificador de dígitos (Streamlit + Keras)")
st.caption("Dibuja un número o sube una imagen / URL. Formato esperado: dígito estilo MNIST (28×28, gris).")

colM, colOpts = st.columns([1, 1])

with colM:
    model_name = st.selectbox("Modelo:", MODEL_FILES, index=0, help="Selecciona el .keras a usar")
    model = get_model(model_name)
    st.success(f"Modelo cargado: {model_name}")

with colOpts:
    invert_toggle = st.checkbox("Forzar invertir colores", value=False, help="Útil si tu dígito quedó negro sobre blanco")
    show_intermediate = st.checkbox("Mostrar preprocesado", value=True)

st.divider()
st.subheader("1) Dibuja tu número")

canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 1)",
    stroke_width=12,
    stroke_color="#ffffff",
    background_color="#000000",
    height=256,
    width=256,
    drawing_mode="freedraw",
    key="canvas",
)

st.caption("Sugerencia: traza el dígito en blanco sobre fondo negro para mejores resultados (tipo MNIST).")

st.subheader("2) O sube una imagen")
uploaded = st.file_uploader("Imagen (PNG/JPG)", type=["png", "jpg", "jpeg"])

st.subheader("3) O pega una URL de imagen")
url = st.text_input("Link (https://…)", value="", placeholder="https://ejemplo.com/digito.png")

st.divider()

btn_cols = st.columns([1,1,1])
with btn_cols[0]:
    run_canvas = st.button("🔮 Predecir desde el lienzo")
with btn_cols[1]:
    run_upload = st.button("📁 Predecir imagen subida")
with btn_cols[2]:
    run_url = st.button("🌐 Predecir desde URL")

def handle_prediction(img_source: Image.Image, label: str):
    st.write(f"### Origen: {label}")
    st.image(img_source, caption="Imagen original", use_container_width=True)

    # Convertir a L y centrar/re-escala
    img_gray = to_grayscale(img_source)
    proc = center_and_resize(img_gray, invert_auto=(not invert_toggle))
    if invert_toggle:
        proc = ImageOps.invert(proc)

    if show_intermediate:
        st.image(proc, caption="Preprocesado (28×28, gris)", width=200)

    tensor = prepare_tensor(proc)
    pred, probs = predict_digit(model, tensor)

    st.success(f"**Predicción:** {pred}")
    show_probs_chart(probs)

# --- Handlers ---
if run_canvas:
    if canvas_result and canvas_result.image_data is not None:
        # canvas devuelve RGBA numpy [H,W,4]
        arr = canvas_result.image_data.astype("uint8")
        img = Image.fromarray(arr).convert("RGBA")
        handle_prediction(img, "Lienzo")
    else:
        st.warning("El lienzo está vacío.")

if run_upload:
    if uploaded is not None:
        img = pil_from_bytes(uploaded.read()).convert("RGBA")
        handle_prediction(img, f"Archivo subido: {uploaded.name}")
    else:
        st.warning("No subiste ninguna imagen.")

if run_url:
    if url.strip():
        try:
            img = fetch_image_from_url(url.strip()).convert("RGBA")
            handle_prediction(img, "URL")
        except Exception as e:
            st.error(f"No pude leer la URL: {e}")
    else:
        st.warning("Pega una URL primero.")

st.divider()
with st.expander("Ajustes / Notas técnicas"):
    st.markdown(
        """
- Se intenta **invertir automáticamente** (dígito claro sobre fondo oscuro). Si tu imagen salió rara, activa *Forzar invertir colores*.
- Preprocesado:
  1) Escala de grises → normalización 0–1  
  2) **Bounding box** sobre píxeles > 0.1  
  3) **Padding** proporcional (≈15%)  
  4) Cuadrado y **resize a 28×28** (LANCZOS)  
- El tensor final es `shape=(1, 28, 28, 1)`.
- Coloca `numerosD1.keras`, `numerosC2.keras`, `numerosC3.keras` **en el mismo directorio** que `app.py`.
"""
    )