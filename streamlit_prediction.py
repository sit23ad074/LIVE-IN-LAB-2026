
# app.py
# ------------------------------------------------------------
# Cattle Disease Prediction System
# Fixed Geolocation Version
# ------------------------------------------------------------

import os
import io
from datetime import datetime
from typing import List, Tuple, Dict, Optional
import requests
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import folium
from streamlit_folium import st_folium
from streamlit_geolocation import streamlit_geolocation

# Sklearn
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ReportLab
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


# ------------------------------------------------------------
# App Config
# ------------------------------------------------------------

st.set_page_config(
    page_title="Cattle Disease Prediction",
    layout="wide"
)

DATA_PATH = "Training.csv"
IMAGES_DIR = "disease_images"
UNICODE_FONT_TTF = "NotoSans-Regular.ttf"

MODEL_NAME = "Random Forest"


# ------------------------------------------------------------
# Register Font
# ------------------------------------------------------------

def register_unicode_font(ttf_path: str) -> str:
    try:
        if os.path.exists(ttf_path):
            pdfmetrics.registerFont(TTFont("NotoSans", ttf_path))
            return "NotoSans"
        return "Helvetica"
    except Exception:
        return "Helvetica"


PDF_FONT = register_unicode_font(UNICODE_FONT_TTF)


# ------------------------------------------------------------
# Load Dataset
# ------------------------------------------------------------

@st.cache_data
def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def split_and_encode(df: pd.DataFrame):

    X = df.drop("prognosis", axis=1)
    y = df["prognosis"]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_enc,
        test_size=0.2,
        random_state=42,
        stratify=y_enc
    )

    return X_train, X_test, y_train, y_test, le, list(X.columns)


@st.cache_resource
def train_model(_X_train, _y_train):

    model = RandomForestClassifier(random_state=42)

    model.fit(_X_train, _y_train)

    return model


# ------------------------------------------------------------
# Utility Functions
# ------------------------------------------------------------

def make_input_vector(symptom_columns, selected):

    bits = [1 if c in selected else 0 for c in symptom_columns]

    return pd.DataFrame([bits], columns=symptom_columns)


def scale_image_for_pdf(
    img_path: str,
    max_w: int = 350,
    max_h: int = 260
):

    try:
        with Image.open(img_path) as im:
            w, h = im.size

        ratio = min(max_w / w, max_h / h)

        return int(w * ratio), int(h * ratio)

    except Exception:
        return None


def get_top3_from_probs(probs, label_encoder):

    top_idx = np.argsort(probs)[-3:][::-1]

    results = []

    for idx in top_idx:

        disease_name = label_encoder.inverse_transform([idx])[0]

        results.append(
            (disease_name, probs[idx] * 100.0)
        )

    return results


# ------------------------------------------------------------
# OpenStreetMap
# ------------------------------------------------------------

def build_osm_map(
    lat: float,
    lon: float,
    label: str,
    zoom: int = 13
):

    m = folium.Map(
        location=[lat, lon],
        zoom_start=zoom,
        tiles="OpenStreetMap"
    )

    folium.Marker(
        location=[lat, lon],
        popup=label,
        tooltip=label,
        icon=folium.Icon(color="red")
    ).add_to(m)

    return m

def get_nearby_vets(lat, lon, radius=5000):
    query = f""" [out:json]; ( node ["amenity"="veterinary"] (around:{radius},{lat},{lon}); ); out; """
    url = "https://overpass-api.de/api/interpreter"
    try:
        response = requests.get(url, params={"data": query}, timeout=15)
        data = response.json()
        vets = []
        for element in data.get("elements", []):
            vets.append({
                "name": element.get("tags", {}).get("name", "Unnamed Vet Hospital"),
                "lat": element["lat"],
                "lon": element["lon"]
            })
        return vets
    except Exception:
        return []

# ------------------------------------------------------------
# PDF Generator
# ------------------------------------------------------------

def build_pdf(
    vitals: Dict[str, str],
    symptoms: List[str],
    top3: List[Tuple[str, float]],
    top_image_path: Optional[str] = None
):

    buf = io.BytesIO()

    doc = SimpleDocTemplate(buf)

    styles = getSampleStyleSheet()

    for style_name in styles.byName:
        styles[style_name].fontName = PDF_FONT

    styles.add(
        ParagraphStyle(
            name="Section",
            fontName=PDF_FONT,
            fontSize=13,
            leading=16,
            spaceAfter=8,
            textColor=colors.HexColor("#1F3B4D"),
        )
    )

    elements = []

    elements.append(
        Paragraph(
            "Cattle Disease Prediction Report",
            styles["Title"]
        )
    )

    elements.append(Spacer(1, 14))

    if top_image_path and os.path.exists(top_image_path):

        dims = scale_image_for_pdf(top_image_path)

        if dims:

            elements.append(
                RLImage(
                    top_image_path,
                    width=dims[0],
                    height=dims[1]
                )
            )

            elements.append(Spacer(1, 12))

    elements.append(
        Paragraph(
            "Model Information",
            styles["Section"]
        )
    )

    elements.append(
        Paragraph(
            f"Model Used: {MODEL_NAME}",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 12))

    elements.append(
        Paragraph(
            "Vital Stats",
            styles["Section"]
        )
    )

    for k, v in vitals.items():

        elements.append(
            Paragraph(
                f"{k}: {v}",
                styles["Normal"]
            )
        )

    elements.append(Spacer(1, 12))

    elements.append(
        Paragraph(
            "Predictions",
            styles["Section"]
        )
    )

    data = [["Disease", "Probability (%)"]]

    for d, p in top3:
        data.append([d, f"{p:.2f}%"])

    table = Table(
        data,
        hAlign="LEFT",
        colWidths=[260, 140]
    )

    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F618D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ]
        )
    )

    elements.append(table)

    elements.append(Spacer(1, 12))

    elements.append(
        Paragraph(
            "Selected Symptoms",
            styles["Section"]
        )
    )

    for symptom in symptoms:

        elements.append(
            Paragraph(
                f"- {symptom}",
                styles["Normal"]
            )
        )

    elements.append(Spacer(1, 12))

    elements.append(
        Paragraph(
            f"Generated On: {datetime.now()}",
            styles["Italic"]
        )
    )

    doc.build(elements)

    buf.seek(0)

    return buf


# ------------------------------------------------------------
# Main UI
# ------------------------------------------------------------

st.markdown(
    """
    <h1 style='text-align:center;color:#1F618D;'>
    🐄 Cattle Disease Prediction System
    </h1>
    """,
    unsafe_allow_html=True
)

if not os.path.exists(DATA_PATH):

    st.error(
        "Training.csv not found."
    )

    st.stop()


df = load_dataset(DATA_PATH)

if "prognosis" not in df.columns:

    st.error(
        "Dataset must contain prognosis column."
    )

    st.stop()


X_train, X_test, y_train, y_test, label_encoder, symptom_columns = split_and_encode(df)

model = train_model(X_train, y_train)


# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------

st.sidebar.header("⚙️ Inputs")

selected_symptoms = st.sidebar.multiselect(
    "Select Symptoms",
    symptom_columns
)

st.sidebar.subheader("Vitals")

temperature = st.sidebar.number_input(
    "Temperature (°C)",
    30.0,
    45.0,
    38.5
)

weight = st.sidebar.number_input(
    "Weight (Kg)",
    50.0,
    800.0,
    250.0
)

pulse_rate = st.sidebar.number_input(
    "Pulse Rate (bpm)",
    40.0,
    180.0,
    70.0
)

predict_btn = st.sidebar.button(
    "🚀 Predict",
    use_container_width=True
)


# ------------------------------------------------------------
# Tabs
# ------------------------------------------------------------

tabs = st.tabs(
    [
        "🔍 Results",
        "📑 Report",
        "🗺️ My Location",
        "ℹ️ About"
    ]
)


# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------

if predict_btn:

    if len(selected_symptoms) == 0:

        st.error(
            "Please select at least one symptom."
        )

    else:

        input_df = make_input_vector(
            symptom_columns,
            selected_symptoms
        )

        probs = model.predict_proba(input_df)[0]

        top3 = get_top3_from_probs(
            probs,
            label_encoder
        )

        top_disease = top3[0][0]

        img_path = os.path.join(
            IMAGES_DIR,
            f"{top_disease}.jpg"
        )

        # Results Tab
        with tabs[0]:

            st.success(
                f"Most likely disease: {top_disease} ({top3[0][1]:.2f}%)"
            )

            prob_df = pd.DataFrame(
                {
                    "Disease": [d for d, _ in top3],
                    "Probability (%)": [p for _, p in top3]
                }
            )

            st.subheader("Prediction Probabilities")

            st.bar_chart(
                prob_df.set_index("Disease")
            )

            if os.path.exists(img_path):

                st.image(
                    Image.open(img_path),
                    caption=top_disease,
                    use_container_width=True
                )

            else:

                st.warning(
                    f"No image found for {top_disease}"
                )

        # Report Tab
        with tabs[1]:

            vitals_block = {
                "Temperature": f"{temperature} °C",
                "Weight": f"{weight} Kg",
                "Pulse Rate": f"{pulse_rate} bpm"
            }

            pdf_buffer = build_pdf(
                vitals=vitals_block,
                symptoms=selected_symptoms,
                top3=top3,
                top_image_path=img_path if os.path.exists(img_path) else None
            )

            st.download_button(
                "⬇️ Download PDF Report",
                data=pdf_buffer,
                file_name=f"{top_disease}_report.pdf",
                mime="application/pdf"
            )


# ------------------------------------------------------------
# Location Tab
# ------------------------------------------------------------
with tabs[2]:

    st.subheader("🗺️ Your Current Location")

    st.info(
        "Click the button below and allow location access."
    )

    location = streamlit_geolocation()

    if location:

        lat = location.get("latitude")
        lon = location.get("longitude")

        if lat is not None and lon is not None:

            lat = float(lat)
            lon = float(lon)

            col1, col2 = st.columns(2)

            col1.metric(
                "Latitude",
                f"{lat:.5f}"
            )

            col2.metric(
                "Longitude",
                f"{lon:.5f}"
            )

            # ------------------------------------------------
            # Create Main Map
            # ------------------------------------------------

            osm_map = folium.Map(
                location=[lat, lon],
                zoom_start=13,
                control_scale=True,
                tiles="OpenStreetMap"
            )

            # ------------------------------------------------
            # User Marker
            # ------------------------------------------------

            folium.Marker(
                [lat, lon],
                popup="Your Location",
                tooltip="Your Location",
                icon=folium.Icon(color="red")
            ).add_to(osm_map)

            # ------------------------------------------------
            # Nearby Veterinary Hospitals
            # ------------------------------------------------

            st.subheader("🐄 Nearby Veterinary Hospitals")

            vets = get_nearby_vets(lat, lon)

            if vets:

                for i, vet in enumerate(vets[:10], start=1):

                    vet_name = vet["name"]

                    st.write(
                        f"{i}. 🏥 {vet_name}"
                    )

                    folium.Marker(
                        [vet["lat"], vet["lon"]],
                        popup=vet_name,
                        tooltip=vet_name,
                        icon=folium.Icon(color="green")
                    ).add_to(osm_map)

            else:

                st.warning(
                    "No nearby veterinary hospitals found."
                )

            # ------------------------------------------------
            # Display Map
            # ------------------------------------------------

            st_folium(
                osm_map,
                width=None,
                height=500,
                returned_objects=[]
            )

            st.success(
                "Location fetched successfully ✅"
            )

        else:

            st.warning(
                "Waiting for location permission..."
            )
# ------------------------------------------------------------
# About
# ------------------------------------------------------------

with tabs[3]:

    st.markdown(
        """
        ### About this App

        This app predicts cattle diseases using
        Machine Learning.

        Features:
        - Disease prediction
        - PDF report generation
        - OpenStreetMap integration
        - Live GPS location

        Powered by:
        - Streamlit
        - Scikit-Learn
        - OpenStreetMap
        """
    )


# ------------------------------------------------------------
# Footer Cleanup
# ------------------------------------------------------------

st.markdown(
    '''
    <style>
    #MainMenu {visibility:hidden;}
    footer {visibility:hidden;}
    </style>
    ''',
    unsafe_allow_html=True
)
