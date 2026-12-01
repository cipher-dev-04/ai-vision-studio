
import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO
from collections import Counter

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Vision Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080d19;
    color: #e5edf9;
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #0d1526;
    border-right: 1px solid #1c2a40;
}

[data-testid="stSidebar"] > div {
    padding-top: 25px;
}

h1, h2, h3 {
    color: #f1f5f9 !important;
    font-weight: 700 !important;
}

p, label, .stCaption {
    color: #91a3bd;
}

.brand {
    font-size: 23px;
    font-weight: 800;
    color: #f1f5f9;
    letter-spacing: -1px;
}

.brand span {
    color: #22d3ee;
}

.muted {
    color: #71839f;
    font-size: 11px;
    letter-spacing: 2px;
    margin-top: 5px;
}

.hero {
    background: linear-gradient(110deg, #14243d, #111a30 65%, #17203b);
    border: 1px solid #263c5c;
    border-radius: 18px;
    padding: 30px;
    margin-bottom: 25px;
}

.hero-tag {
    color: #22d3ee;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero h1 {
    font-size: 32px;
    margin: 10px 0 8px;
}

.hero p {
    color: #a2b2c9;
    margin: 0;
}

.status {
    display: inline-block;
    background: #12352f;
    border: 1px solid #176b58;
    color: #4adeb4;
    padding: 8px 13px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 600;
}

.metric {
    background: #111b2e;
    border: 1px solid #233550;
    border-radius: 15px;
    padding: 20px;
    min-height: 112px;
}

.metric-label {
    color: #8da1bc;
    font-size: 13px;
}

.metric-value {
    font-size: 29px;
    color: #f1f5f9;
    font-weight: 800;
    margin-top: 12px;
}

.metric-icon {
    font-size: 20px;
    color: #22d3ee;
    float: right;
}

.section-title {
    font-size: 17px;
    font-weight: 700;
    color: #e7effb;
    margin: 25px 0 15px;
}

.panel {
    background: #101a2c;
    border: 1px solid #233550;
    border-radius: 15px;
    padding: 20px;
}

.panel-title {
    color: #e5edf9;
    font-weight: 700;
    font-size: 15px;
    margin-bottom: 15px;
}

div[data-testid="stFileUploader"] {
    background: #101a2c;
    border: 1px dashed #315071;
    border-radius: 14px;
    padding: 15px;
}

.stButton button {
    background: linear-gradient(90deg, #0891b2, #2563eb);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

.stButton button:hover {
    border: 1px solid #38bdf8;
    color: white;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #263b57;
    border-radius: 10px;
}

hr {
    border-color: #23334c;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL ----------------
@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

model = load_model()


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("""
    <div class="brand">◈ AI<span>VISION</span></div>
    <div class="muted">INTELLIGENCE PLATFORM</div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### WORKSPACE")
    page = st.radio(
    "Navigation",
    ["Dashboard", "Image Detection", "Analytics", "About Project"],
    key="navigation",
    label_visibility="collapsed"
)

    st.divider()

    st.markdown("### MODEL STATUS")
    st.success("● YOLO11 Nano Online")
    st.caption("Engine: Ultralytics")
    st.caption("Framework: PyTorch")

    st.divider()

    confidence = st.slider(
        "Detection Confidence",
        min_value=0.1,
        max_value=1.0,
        value=0.4,
        step=0.05
    )

    st.caption("AI Vision Studio · v1.0")


# ---------------- SESSION DATA ----------------
if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <div class="hero-tag">COMPUTER VISION PLATFORM</div>
    <h1>AI Vision Studio</h1>
    <p>Transform images into intelligent insights with real-time
    object recognition powered by YOLO11.</p>
    <br>
    <span class="status">● SYSTEM OPERATIONAL</span>
</div>
""", unsafe_allow_html=True)


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    total_runs = len(st.session_state.history)

    total_objects = sum(
        x["Objects"] for x in st.session_state.history
    )

    avg_conf = (
        np.mean([
            float(x["Confidence"].replace("%", ""))
            for x in st.session_state.history
        ])
        if total_runs else 0
    )

    st.markdown("### Overview")

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (c1, "TOTAL SCANS", total_runs, "◉"),
        (c2, "OBJECTS FOUND", total_objects, "⌕"),
        (c3, "AVG CONFIDENCE", f"{avg_conf:.1f}%", "◎"),
        (c4, "AI MODEL", "YOLO11", "◈")
    ]

    for col, label, value, icon in metrics:
        with col:
            st.markdown(f"""
            <div class="metric">
                <span class="metric-icon">{icon}</span>
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Quick Start</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1.35, 1])

    with left:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">◈ Start a new detection</div>
            <p>Upload an image and let our AI model identify
            objects, calculate confidence scores and generate
            visual detection results.</p>
        </div>
        """, unsafe_allow_html=True)

        st.info("Select 'Image Detection' from the sidebar to start scanning.")

    with right:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Model Information</div>
            <p><b>Model:</b> YOLO11 Nano</p>
            <p><b>Task:</b> Object Detection</p>
            <p><b>Input:</b> JPG, PNG, JPEG</p>
            <p><b>Backend:</b> Python + PyTorch</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Recent Activity</div>',
        unsafe_allow_html=True
    )

    if st.session_state.history:
        st.dataframe(
            pd.DataFrame(st.session_state.history),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No scans yet. Start by uploading your first image.")



# ---------------- IMAGE DETECTION ----------------
elif page == "Image Detection":

    st.markdown("### Image Detection")
    st.caption("Upload an image to detect and classify objects.")

    uploaded_file = st.file_uploader(
        "Drop your image here or browse files",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        image_array = np.array(image)

        if st.button("✦ Analyse Image", use_container_width=True):

            with st.spinner("AI model is analysing your image..."):
                results = model.predict(
                    image_array,
                    conf=confidence,
                    verbose=False
                )

                result = results[0]
                annotated = cv2.cvtColor(
                    result.plot(), cv2.COLOR_BGR2RGB
                )

                classes = result.boxes.cls.tolist()
                scores = result.boxes.conf.tolist()

                names = [
                    model.names[int(cls)] for cls in classes
                ]

                counts = Counter(names)
                total = len(names)
                unique = len(counts)
                avg = np.mean(scores) * 100 if scores else 0

                st.session_state.last_result = {
                    "original": image_array,
                    "annotated": annotated,
                    "counts": counts,
                    "names": names,
                    "scores": scores,
                    "total": total,
                    "unique": unique,
                    "avg": avg
                }

                st.session_state.history.insert(0, {
                    "Image": uploaded_file.name,
                    "Objects": total,
                    "Unique Classes": unique,
                    "Confidence": f"{avg:.1f}%"
                })

    data = st.session_state.last_result

    if data:
        st.divider()
        st.markdown("### Detection Results")

        a, b, c = st.columns(3)

        for col, label, value in [
            (a, "OBJECTS FOUND", data["total"]),
            (b, "UNIQUE CLASSES", data["unique"]),
            (c, "AVG CONFIDENCE", f'{data["avg"]:.1f}%')
        ]:
            with col:
                st.markdown(f"""
                <div class="metric">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">Visual Comparison</div>',
                    unsafe_allow_html=True)

        original_col, detected_col = st.columns(2)

        with original_col:
            st.markdown("**Original Image**")
            st.image(data["original"], use_container_width=True)

        with detected_col:
            st.markdown("**AI Detection Output**")
            st.image(data["annotated"], use_container_width=True)

        st.markdown('<div class="section-title">Detected Objects</div>',
                    unsafe_allow_html=True)

        if data["counts"]:
            for name, count in data["counts"].items():
                st.write(f"◈ **{name.capitalize()}** — {count}")
        else:
            st.info("No objects detected. Try lowering the confidence threshold.")

        if data["total"]:
            rows = [
                {
                    "ID": i + 1,
                    "Object": name.capitalize(),
                    "Confidence": f"{score * 100:.2f}%"
                }
                for i, (name, score) in enumerate(
                    zip(data["names"], data["scores"])
                )
            ]

            st.markdown("### Detection Details")
            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True,
                hide_index=True
            )


# ---------------- ANALYTICS ----------------
elif page == "Analytics":

    st.markdown("### Detection Analytics")
    st.caption("A summary of your image detection activity.")

    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history)

        total = sum(x["Objects"] for x in st.session_state.history)

        st.metric("Total Objects Detected", total)

        st.markdown("#### Objects detected per scan")
        st.bar_chart(df.set_index("Image")["Objects"])

        st.markdown("#### Scan History")
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Analytics will appear after your first scan.")


# ---------------- ABOUT ----------------
elif page == "About Project":

    st.markdown("### About AI Vision Studio")

    st.markdown("""
    <div class="panel">
        <h3>Intelligent Object Detection</h3>
        <p>AI Vision Studio is a computer vision application
        that detects and identifies objects in images using
        a pre-trained YOLO11 Nano deep learning model.</p>
        <br>
        <p><b>Core Technologies</b></p>
        <p>Python · Streamlit · OpenCV · Ultralytics · YOLO11 · PyTorch</p>
        <br>
        <p><b>Key Features</b></p>
        <p>• AI-powered object detection</p>
        <p>• Confidence score analysis</p>
        <p>• Annotated image generation</p>
        <p>• Detection history and analytics</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- FOOTER ----------------
st.divider()
st.markdown(
    "<center style='color:#71839f;font-size:12px;'>"
    "AI VISION STUDIO · POWERED BY PYTHON & YOLO11"
    "</center>",
    unsafe_allow_html=True
)
