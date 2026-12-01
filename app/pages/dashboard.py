from __future__ import annotations

import streamlit as st
import torch

from app.ui.components import render_section_header, status_pill_html

HERO_SVG = """
<svg viewBox="0 0 360 240" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="10" width="340" height="220" rx="18" fill="#141F19" stroke="rgba(255,255,255,0.08)"/>
  <g stroke="rgba(53,211,153,0.16)" stroke-width="1">
    <line x1="30" y1="60" x2="330" y2="60"/><line x1="30" y1="120" x2="330" y2="120"/><line x1="30" y1="180" x2="330" y2="180"/>
    <line x1="90" y1="30" x2="90" y2="210"/><line x1="180" y1="30" x2="180" y2="210"/><line x1="270" y1="30" x2="270" y2="210"/>
  </g>
  <rect x="64" y="48" width="112" height="96" rx="8" fill="rgba(53,211,153,0.07)" stroke="#35D399" stroke-width="2"/>
  <rect x="64" y="34" width="84" height="16" rx="4" fill="#35D399"/>
  <text x="70" y="45" fill="#08120D" font-family="Inter,sans-serif" font-size="9" font-weight="700">PLASTIC · 0.94</text>
  <rect x="196" y="88" width="98" height="98" rx="8" fill="rgba(183,227,106,0.07)" stroke="#B7E36A" stroke-width="2"/>
  <rect x="196" y="74" width="78" height="16" rx="4" fill="#B7E36A"/>
  <text x="202" y="85" fill="#08120D" font-family="Inter,sans-serif" font-size="9" font-weight="700">METAL · 0.91</text>
  <circle cx="120" cy="96" r="16" fill="none" stroke="rgba(53,211,153,0.45)" stroke-width="1.5" stroke-dasharray="4 3"/>
  <circle cx="245" cy="137" r="14" fill="none" stroke="rgba(183,227,106,0.45)" stroke-width="1.5" stroke-dasharray="4 3"/>
</svg>
"""


def _navigate(page: str) -> None:
    st.session_state["active_page"] = page
    st.rerun()


def render(manager, analytics, detection_manager=None, comparison=None) -> None:
    cls_info = manager.discover()
    det_info = detection_manager.discover() if detection_manager is not None else {}
    cls_ready = sum(1 for item in cls_info.values() if item["available"])
    det_ready = sum(1 for item in det_info.values() if item["available"])
    active_det = detection_manager.default_model() if detection_manager is not None else "YOLO11s"

    # A. Hero Section
    hero_left, hero_right = st.columns([1.45, 1.0], gap="large")
    with hero_left:
        st.markdown(
            '<div class="sw-hero">'
            '<div class="sw-eyebrow">ECOVISION AI · INTELLIGENT COMPUTER VISION &amp; OBJECT DETECTION PLATFORM</div>'
            '<div class="sw-hero-title">Intelligent Vision. Smarter Insights.</div>'
            '<p class="sw-muted" style="font-size:1.02rem; max-width:600px;">'
            'Explore an AI-powered computer vision platform designed for waste classification, object detection, and intelligent video analysis.'
            '</p></div>',
            unsafe_allow_html=True,
        )
        st.caption("See Beyond Objects. Understand the World.")
        st.caption("AI-Powered Vision for Smarter Environmental Understanding.")
        cta1, cta2, _ = st.columns([1.0, 1.0, 1.4])
        with cta1:
            if st.button("Explore Detection", type="primary", use_container_width=True, key="hero_cta_analyze"):
                _navigate("Object Detection")
        with cta2:
            if st.button("Explore Models", use_container_width=True, key="hero_cta_models"):
                _navigate("Model Intelligence")
    with hero_right:
        st.markdown(HERO_SVG, unsafe_allow_html=True)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    # B. Model Intelligence Summary
    render_section_header(
        "Model Intelligence",
        "Active Model Registry",
        "Live readiness across classification, TACO waste detection, and COCO general object detection.",
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Classification Models", f"{cls_ready} / {len(cls_info)}")
    m2.metric("TACO Models Ready", f"{det_ready} / {len(det_info)}")
    m3.metric("Default TACO Model", active_det or "Unavailable")
    m4.metric("System Status", "GPU · CUDA Ready" if torch.cuda.is_available() else "CPU Mode")

    reg_cols = st.columns(5)
    friendly_registry = [
        ("ResNet50", "Garbage Classification · 12 classes", "Ready" if cls_info.get("ResNet50", {}).get("available") else "Missing"),
        ("EfficientNetB0", "Garbage Classification · 12 classes", "Ready" if cls_info.get("EfficientNetB0", {}).get("available") else "Missing"),
        ("YOLO11s", "TACO · 60 classes · Default", "Active" if det_info.get("YOLO11s", {}).get("available") else "Missing"),
        ("YOLO11n", "TACO · 60 classes · Lightweight", "Ready" if det_info.get("YOLO11n", {}).get("available") else "Missing"),
        ("YOLO11s COCO", "COCO · 80 classes · Pretrained", "On demand"),
    ]
    for col, (name, role, state) in zip(reg_cols, friendly_registry):
        with col:
            st.markdown(
                f'<div class="sw-card">'
                f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">'
                f'<strong style="font-size:1rem;">{name}</strong>{status_pill_html(state)}</div>'
                f'<div class="sw-muted" style="font-size:0.83rem;">{role}</div></div>',
                unsafe_allow_html=True,
            )

    # C. Performance Preview
    render_section_header(
        "Model Intelligence & Performance Analytics",
        "Verified Held-Out Test Benchmarks",
        "Classification metrics and custom TACO detection metrics are shown separately; the COCO detector uses official pretrained weights.",
    )
    p1, p2, p3, p4 = st.columns(4)
    cls_df = comparison.metrics() if comparison is not None else None
    det_df = comparison.detection_metrics() if comparison is not None else None

    if cls_df is not None and not cls_df.empty:
        res_acc = float(cls_df.loc["resnet50", "accuracy"]) if "resnet50" in cls_df.index else None
        eff_acc = float(cls_df.loc["efficientnet_b0", "accuracy"]) if "efficientnet_b0" in cls_df.index else None
        p1.metric("ResNet50 Test Accuracy", f"{res_acc:.2%}" if res_acc is not None else "—", "Default Classifier")
        p2.metric("EfficientNetB0 Test Acc", f"{eff_acc:.2%}" if eff_acc is not None else "—", "15.6 MB Compact")
    else:
        p1.metric("ResNet50 Test Accuracy", "—")
        p2.metric("EfficientNetB0 Test Acc", "—")

    if det_df is not None and not det_df.empty:
        by_model = det_df.set_index("model")
        if "yolo11s" in by_model.index:
            p3.metric("YOLO11s Test mAP50", f"{float(by_model.loc['yolo11s', 'test_map50']):.4f}", f"mAP50-95: {float(by_model.loc['yolo11s', 'test_map50_95']):.4f}")
        else:
            p3.metric("YOLO11s Test mAP50", "—")
        if "yolo11n" in by_model.index:
            p4.metric("YOLO11n Test mAP50", f"{float(by_model.loc['yolo11n', 'test_map50']):.4f}", f"mAP50-95: {float(by_model.loc['yolo11n', 'test_map50_95']):.4f}")
        else:
            p4.metric("YOLO11n Test mAP50", "—")
    else:
        p3.metric("YOLO11s Test mAP50", "—")
        p4.metric("YOLO11n Test mAP50", "—")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # D. Quick Actions
    render_section_header("Platform Workspaces", "Explore EcoVision AI", "Choose the vision workflow that fits your task.")
    actions = [
        ("Waste Classification", "Identify and classify waste materials using advanced deep learning models.", "Classification"),
        ("Waste Detection", "Detect and localize waste objects using custom-trained YOLO models based on the TACO dataset.", "Object Detection"),
        ("General Object Detection", "Recognize everyday objects using a pretrained YOLO model trained on the COCO dataset.", "Object Detection"),
        ("Batch Classification", "Process multiple images and generate classification results efficiently.", "Batch Analysis"),
        ("Video Analysis", "Analyze video content and detect objects across video frames.", "Video Analysis"),
        ("Model Intelligence", "Explore model performance, evaluation metrics, and comparative analytics.", "Model Intelligence"),
    ]
    for row_start in range(0, len(actions), 3):
        q_cols = st.columns(3)
        for col, (title, desc, target) in zip(q_cols, actions[row_start : row_start + 3]):
            with col:
                st.markdown(
                    f'<div class="sw-card" style="min-height:145px;">'
                    f'<strong style="font-size:1rem;">{title}</strong>'
                    f'<p class="sw-muted" style="font-size:0.84rem; margin-top:8px;">{desc}</p></div>',
                    unsafe_allow_html=True,
                )
                if st.button(f"Open {title}", key=f"qa_{row_start}_{title}", use_container_width=True):
                    _navigate(target)
