from __future__ import annotations

import io
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from helmet_pipeline import (
    HelmetPipeline,
    PipelineConfig,
    PipelineResult,
    bgr_from_pil,
    pil_from_bgr,
)


APP_TITLE = "Helmet Detector (bikers)"


def _load_image(file) -> Image.Image:
    # Streamlit UploadedFile -> PIL
    data = file.read()
    return Image.open(io.BytesIO(data)).convert("RGB")


@st.cache_resource(show_spinner=False)
def _get_pipeline(cfg: PipelineConfig) -> HelmetPipeline:
    return HelmetPipeline(cfg)


def _results_to_df(res: PipelineResult) -> "pd.DataFrame":
    rows = [asdict(r) for r in res.detections]
    if not rows:
        return pd.DataFrame(columns=["person_idx", "label", "confidence", "x1", "y1", "x2", "y2"])
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)
    st.caption(
        "Загрузка изображения → поиск людей (YOLO pose) → crop головы → классификация шлем/без шлема → отрисовка."
    )

    with st.sidebar:
        st.subheader("Настройки")

        cls_weights_path = st.text_input(
            "Путь к весам классификатора (best.pt)",
            value=str(Path("models") / "helmet_cls_best.pt"),
            help="Файл весов классификации (2 класса: helmet/no_helmet). Положите сюда свой best.pt.",
        )
        pose_model = st.text_input(
            "Pose модель (Ultralytics)",
            value="yolo11l-pose.pt",
            help="Ultralytics сам скачает веса, если их нет локально.",
        )

        pose_conf = st.slider("Pose conf", min_value=0.05, max_value=0.80, value=0.25, step=0.05)
        kp_thr = st.slider("Keypoint threshold", min_value=0.05, max_value=0.95, value=0.35, step=0.05)
        pad = st.slider("Padding вокруг головы", min_value=0.0, max_value=1.5, value=0.55, step=0.05)
        fallback_top = st.slider(
            "Fallback: доля верхней части bbox человека",
            min_value=0.10,
            max_value=0.80,
            value=0.35,
            step=0.05,
        )
        imgsz = st.select_slider("imgsz (cls)", options=[160, 192, 224, 256, 320], value=224)

    uploaded = st.file_uploader("Загрузите изображение", type=["jpg", "jpeg", "png", "webp"])
    if not uploaded:
        st.info("Загрузите изображение, чтобы запустить детекцию.")
        return

    img_pil = _load_image(uploaded)
    img_bgr = bgr_from_pil(img_pil)

    cfg = PipelineConfig(
        pose_model=pose_model,
        cls_weights_path=cls_weights_path,
        pose_conf=float(pose_conf),
        kp_thr=float(kp_thr),
        pad=float(pad),
        fallback_top=float(fallback_top),
        cls_imgsz=int(imgsz),
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Входное изображение")
        st.image(img_pil, use_container_width=True)

    try:
        pipeline = _get_pipeline(cfg)
    except FileNotFoundError as e:
        st.error(
            "Не найден файл весов классификатора. "
            "Положите ваш `best.pt` в указанный путь или измените путь в сайдбаре."
        )
        st.code(str(e))
        return
    except Exception as e:
        st.error("Не удалось инициализировать модели.")
        st.code(repr(e))
        return

    with st.spinner("Обрабатываю изображение..."):
        try:
            res = pipeline.predict(img_bgr)
        except Exception as e:
            st.error("Ошибка во время инференса.")
            st.code(repr(e))
            return

    with col2:
        st.subheader("Результат")
        annotated_pil = pil_from_bgr(res.annotated_bgr)
        st.image(annotated_pil, use_container_width=True)

        st.subheader("Детекции")
        st.dataframe(_results_to_df(res), use_container_width=True)

        buf = io.BytesIO()
        annotated_pil.save(buf, format="PNG")
        st.download_button(
            "Скачать результат (PNG)",
            data=buf.getvalue(),
            file_name="helmet_result.png",
            mime="image/png",
        )

    if not res.detections:
        st.warning("Люди не найдены (или не удалось выделить голову). Попробуйте увеличить изображение или изменить пороги.")


if __name__ == "__main__":
    main()


