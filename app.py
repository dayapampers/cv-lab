import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import models, transforms

APP_DIR = Path(__file__).resolve().parent
CHECKPOINT = Path(os.environ.get("CVLAB_CHECKPOINT", APP_DIR / "mobilenetv2_cifar10.pth"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = [
    "Самолёт", "Автомобиль", "Птица", "Кошка", "Олень",
    "Собака", "Лягушка", "Лошадь", "Корабль", "Грузовик"
]
PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

st.set_page_config(
    page_title="CV Lab — анализ устойчивости нейросети",
    page_icon="🔬",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
.stApp { background: radial-gradient(ellipse at 50% -18%, #18383b 0%, #0b1419 52%); color: #edf4f5; }
.block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 2rem; }
.hero { padding: 32px 34px 27px; border: 1px solid #294248; border-radius: 24px; background: linear-gradient(125deg, #173639, #111d22); margin-bottom: 22px; }
.brand { color: #4de0c1; font-size: 11px; font-weight: 800; letter-spacing: 3px; }
.hero h1 { font-size: clamp(36px,5vw,54px); margin: 12px 0 10px; color: #f2fbfa; }
.hero p { color: #b5c8ca; max-width: 780px; line-height: 1.7; }
.section-title { color: #eaf4f4; font-weight: 800; font-size: 16px; margin: 0 0 12px; }
.hint { color: #91a5aa; font-size: 12px; line-height: 1.6; }
div.stButton > button[kind="primary"] { background: linear-gradient(90deg,#35cdb0,#59e5c4); color: #08211e; border: 0; font-weight: 800; min-height: 48px; border-radius: 13px; }
div[data-testid="stMetric"] { background: #13242a; border: 1px solid #2a4148; border-radius: 16px; padding: 15px; }
div[data-testid="stMetricValue"] { color: #55e2c3; }
.verdict { padding: 13px 15px; border-radius: 13px; margin: 10px 0 14px; font-size: 14px; font-weight: 700; }
.stable { background: #15332e; border: 1px solid #286454; color: #a7f0d8; }
.changed { background: #382b1c; border: 1px solid #79552c; color: #ffd59b; }
div[data-testid="stExpander"] { border: 1px solid #26383e; border-radius: 14px; background: rgba(17,29,34,.7); }
</style>
""", unsafe_allow_html=True)


def build_model():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, 10)
    return model


@st.cache_resource(show_spinner="Загружаем обученную MobileNetV2…")
def load_model():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError("Файл mobilenetv2_cifar10.pth не найден в корне проекта.")
    model = build_model()
    try:
        checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
    except TypeError:
        checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


def to_cifar_size(image):
    """Все входные изображения приводятся к размеру CIFAR-10: 32×32."""
    return image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)


def distort(image, kind, value):
    """Искажения применяются к изображению 32×32 — как в эксперименте."""
    image = image.convert("RGB")
    if kind == "Без искажения":
        return image.copy()
    if kind == "Яркость":
        return ImageEnhance.Brightness(image).enhance(float(value))
    if kind == "Размытие":
        return image.filter(ImageFilter.GaussianBlur(radius=float(value)))
    if kind == "Снижение разрешения":
        width, height = image.size
        small = image.resize(
            (max(1, round(width * float(value))), max(1, round(height * float(value)))),
            Image.Resampling.BILINEAR,
        )
        return small.resize((width, height), Image.Resampling.BILINEAR)
    return image.copy()


def display_image(image):
    # Увеличение только для просмотра; сама модель получает изображение 32×32.
    return image.resize((320, 320), Image.Resampling.NEAREST)


@torch.inference_mode()
def predict(model, image):
    tensor = PREPROCESS(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    index = int(np.argmax(probabilities))
    return CLASSES[index], float(probabilities[index]), probabilities


st.markdown("""
<div class="hero">
  <div class="brand">COMPUTER VISION · ИССЛЕДОВАТЕЛЬСКИЙ ПРОЕКТ</div>
  <h1>CV Lab<span style="color:#4de0c1">.</span></h1>
  <p>Исследуйте, как изменения изображения влияют на предсказания нейронной сети MobileNetV2.
  Загрузите картинку, выберите тип искажения и сравните результаты классификации.</p>
</div>
""", unsafe_allow_html=True)

try:
    model = load_model()
    st.caption(f"Модель загружена · устройство: {DEVICE.upper()}")
except Exception as error:
    st.error(f"Не удалось загрузить модель: {error}")
    st.stop()

left, right = st.columns(2, gap="large")

with left:
    st.markdown('<div class="section-title">01 / Исходное изображение</div>', unsafe_allow_html=True)
    upload = st.file_uploader("Загрузите изображение", type=["png", "jpg", "jpeg", "webp"])
    st.markdown(
        '<p class="hint">Для эксперимента изображение сначала приводится к размеру 32×32, '
        'как изображения в наборе CIFAR-10.</p>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-title">02 / Параметры эксперимента</div>', unsafe_allow_html=True)
    kind = st.radio(
        "Тип искажения",
        ["Без искажения", "Яркость", "Размытие", "Снижение разрешения"],
        index=1,
    )

    if kind == "Яркость":
        value = st.slider(
            "Интенсивность яркости", 0.5, 2.0, 1.5, 0.05,
            help="1,0 — исходная яркость; 1,5 — увеличение яркости на 50%, как в эксперименте.",
        )
    elif kind == "Размытие":
        value = st.slider(
            "Радиус размытия", 0.0, 3.0, 1.5, 0.25,
            help="Размытие применяется к изображению 32×32. Значение 1,5 соответствует эксперименту.",
        )
    elif kind == "Снижение разрешения":
        value = st.select_slider(
            "Доля исходного разрешения",
            options=[0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0],
            value=0.25,
            format_func=lambda x: f"{int(x * 100)}%",
            help="25% уменьшает изображение 32×32 до 8×8, затем увеличивает обратно до 32×32.",
        )
    else:
        value = 1.0

    run = st.button("Запустить сравнение", type="primary", use_container_width=True)

with right:
    st.markdown('<div class="section-title">03 / Результат эксперимента</div>', unsafe_allow_html=True)
    if upload is None:
        st.info("Загрузите изображение слева, чтобы начать анализ.")
    elif run:
        original = to_cifar_size(Image.open(upload))
        transformed = distort(original, kind, value)

        before, before_conf, before_scores = predict(model, original)
        after, after_conf, after_scores = predict(model, transformed)

        st.image(
            [display_image(original), display_image(transformed)],
            caption=["До искажения · 32×32", "После искажения · 32×32"],
            use_container_width=True,
        )

        changed = before != after
        delta = (after_conf - before_conf) * 100
        verdict_class = "changed" if changed else "stable"
        verdict_text = "Класс изменился" if changed else "Класс сохранился"
        st.markdown(
            f'<div class="verdict {verdict_class}">{verdict_text} · изменение уверенности: {delta:+.1f} п.п.</div>',
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns(2)
        col_a.metric("До искажения", before, f"Уверенность: {before_conf:.1%}")
        col_b.metric("После искажения", after, f"Уверенность: {after_conf:.1%}")
        st.caption("Уверенность — оценка модели, а не гарантия правильности ответа.")

        with st.expander("Подробные вероятности по всем классам"):
            score_col_a, score_col_b = st.columns(2)
            for column, scores, heading in [
                (score_col_a, before_scores, "До искажения"),
                (score_col_b, after_scores, "После искажения"),
            ]:
                with column:
                    st.markdown(f"**{heading}**")
                    for label, score in sorted(zip(CLASSES, scores), key=lambda pair: pair[1], reverse=True):
                        st.progress(float(score), text=f"{label}: {score:.1%}")
    elif upload is not None:
        preview = to_cifar_size(Image.open(upload))
        st.image(display_image(preview), caption="Изображение приведено к 32×32", use_container_width=True)
        st.info("Выбери тип искажения и нажми «Запустить сравнение».")

st.markdown(
    '<p style="text-align:center;color:#71878d;font-size:11px;padding:22px 0">'
    'CV Lab · MobileNetV2 · CIFAR-10<br>'
    'Инструмент для исследования устойчивости классификации к искажениям изображений.</p>',
    unsafe_allow_html=True,
)
