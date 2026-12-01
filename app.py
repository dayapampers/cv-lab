import os
from pathlib import Path
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import models, transforms

APP_DIR = Path(__file__).resolve().parent
CHECKPOINT = Path(os.environ.get('CVLAB_CHECKPOINT', APP_DIR / 'mobilenetv2_cifar10.pth'))
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CLASSES = ['Самолёт', 'Автомобиль', 'Птица', 'Кошка', 'Олень', 'Собака', 'Лягушка', 'Лошадь', 'Корабль', 'Грузовик']
PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

st.set_page_config(page_title='CV Lab — анализ устойчивости нейросети', page_icon='🔬', layout='wide')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:Manrope,sans-serif}.stApp{background:radial-gradient(ellipse at 50% -18%,#18383b 0%,#0b1419 52%);color:#edf4f5}
.block-container{max-width:1180px;padding-top:2rem}.hero{padding:32px 34px 27px;border:1px solid #294248;border-radius:24px;background:linear-gradient(125deg,#173639,#111d22);margin-bottom:22px}
.brand{color:#4de0c1;font-size:11px;font-weight:800;letter-spacing:3px}.hero h1{font-size:clamp(36px,5vw,54px);margin:12px 0 10px;color:#f2fbfa}.hero p{color:#b5c8ca;max-width:780px;line-height:1.7}
.panel{background:rgba(17,29,34,.88);border:1px solid #26383e;border-radius:20px;padding:20px 22px;min-height:100%}.section{color:#eaf4f4;font-weight:800;font-size:16px;margin:0 0 13px}
.hint{color:#91a5aa;font-size:12px;line-height:1.6}.stButton>button[kind="primary"]{background:linear-gradient(90deg,#35cdb0,#59e5c4);color:#08211e;border:0;font-weight:800;min-height:48px;border-radius:13px}
div[data-testid="stMetric"]{background:#13242a;border:1px solid #2a4148;border-radius:16px;padding:15px}div[data-testid="stMetricValue"]{color:#55e2c3}
.verdict{padding:13px 15px;border-radius:13px;margin:10px 0 14px;font-size:14px;font-weight:700}.stable{background:#15332e;border:1px solid #286454;color:#a7f0d8}.changed{background:#382b1c;border:1px solid #79552c;color:#ffd59b}
div[data-testid="stExpander"]{border:1px solid #26383e;border-radius:14px;background:rgba(17,29,34,.7)}
</style>''', unsafe_allow_html=True)


def build_model():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, 10)
    return model

@st.cache_resource(show_spinner='Загружаем обученную MobileNetV2…')
def load_model():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError('Файл mobilenetv2_cifar10.pth не найден. Добавьте его в корневую папку проекта.')
    model = build_model()
    try:
        checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
    except TypeError:
        checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
    state = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    return model.to(DEVICE).eval()

def distort(image, kind, value):
    if kind == 'Без искажения': return image.copy()
    if kind == 'Яркость': return ImageEnhance.Brightness(image).enhance(float(value))
    if kind == 'Размытие': return image.filter(ImageFilter.GaussianBlur(radius=float(value)))
    if kind == 'Снижение разрешения':
        w,h=image.size; small=image.resize((max(1,round(w*value)),max(1,round(h*value))),Image.Resampling.BILINEAR)
        return small.resize((w,h),Image.Resampling.NEAREST)
    return image.copy()

@torch.inference_mode()
def predict(model, image):
    x=PREPROCESS(image.convert('RGB')).unsqueeze(0).to(DEVICE)
    probs=torch.softmax(model(x),dim=1)[0].cpu().numpy(); idx=int(np.argmax(probs))
    return CLASSES[idx],float(probs[idx]),probs

st.markdown('''<div class="hero"><div class="brand">COMPUTER VISION · ИССЛЕДОВАТЕЛЬСКИЙ ПРОЕКТ</div>
<h1>CV Lab<span style="color:#4de0c1">.</span></h1><p>Исследуйте, как изменения изображения влияют на предсказания нейронной сети MobileNetV2. Загрузите картинку, выберите тип искажения и сравните результаты классификации.</p></div>''',unsafe_allow_html=True)
try:
    model=load_model(); st.caption(f'Модель загружена · устройство: {DEVICE.upper()}')
except Exception as exc:
    st.error(f'Не удалось загрузить модель: {exc}'); st.stop()

left,right=st.columns(2,gap='large')
with left:
    st.markdown('<div class="panel"><div class="section">01 / Исходное изображение</div>',unsafe_allow_html=True)
    upload=st.file_uploader('Загрузите изображение',type=['png','jpg','jpeg','webp'])
    st.markdown('<p class="hint">Лучше всего подходят объекты из десяти категорий CIFAR-10: транспорт, животные и птицы.</p><div class="section" style="margin-top:22px">02 / Параметры эксперимента</div>',unsafe_allow_html=True)
    kind=st.radio('Тип искажения',['Без искажения','Яркость','Размытие','Снижение разрешения'],index=1)
    if kind=='Яркость': value=st.slider('Интенсивность яркости',0.1,2.0,1.5,0.1,help='1,0 — исходная яркость.')
    elif kind=='Размытие': value=st.slider('Радиус размытия',0.0,5.0,1.5,0.1)
    elif kind=='Снижение разрешения': value=st.slider('Доля исходного разрешения',0.1,1.0,0.25,0.05,help='0,25 уменьшает ширину и высоту до четверти.')
    else: value=1.0
    run=st.button('Запустить сравнение',type='primary',use_container_width=True)
    st.markdown('</div>',unsafe_allow_html=True)
with right:
    st.markdown('<div class="panel"><div class="section">03 / Результат эксперимента</div>',unsafe_allow_html=True)
    if upload is None: st.info('Загрузите изображение слева, чтобы начать анализ.')
    if run:
        if upload is None: st.warning('Сначала загрузите изображение.')
        else:
            original=Image.open(upload).convert('RGB'); transformed=distort(original,kind,value)
            before,bconf,bs=predict(model,original); after,aconf,ass=predict(model,transformed)
            st.image([original,transformed],caption=['До искажения','После искажения'],use_container_width=True)
            changed=before!=after; delta=(aconf-bconf)*100
            st.markdown(f'<div class="verdict {"changed" if changed else "stable"}">{"Класс изменился" if changed else "Класс сохранился"} · изменение уверенности: {delta:+.1f} п.п.</div>',unsafe_allow_html=True)
            a,b=st.columns(2)
            a.metric('До искажения',before,f'Уверенность: {bconf:.1%}')
            b.metric('После искажения',after,f'Уверенность: {aconf:.1%}')
            st.caption('Уверенность — оценка модели, а не гарантия правильности ответа.')
            with st.expander('Подробные вероятности по всем классам'):
                c1,c2=st.columns(2)
                for col,scores,title in [(c1,bs,'До искажения'),(c2,ass,'После искажения')]:
                    with col:
                        st.markdown(f'**{title}**')
                        for label,score in sorted(zip(CLASSES,scores),key=lambda p:p[1],reverse=True): st.progress(float(score),text=f'{label}: {score:.1%}')
    st.markdown('</div>',unsafe_allow_html=True)
st.markdown('<p style="text-align:center;color:#71878d;font-size:11px;padding:22px 0">CV Lab · MobileNetV2 · CIFAR-10<br>Инструмент для исследования устойчивости классификации к искажениям изображений.</p>',unsafe_allow_html=True)
