# app.py
import os
import io
import base64
import streamlit as st
from datetime import datetime
from ocr_utils import analyze_image_bytes, get_easyocr_reader
from db_utils import init_db, save_record, fetch_recent

# Initialize DB
init_db()

st.set_page_config(page_title="Control Panel OCR", layout="centered")
st.title("🔍 Control Panel OCR - Deployable")

# Sidebar options
st.sidebar.header("Input Options")
category = st.sidebar.selectbox("Select Input Type", ["genset", "mri", "electrical"])
upload_mode = st.sidebar.radio("Provide image via", ["Upload", "Camera"])

# File input
uploaded = None
if upload_mode == "Upload":
    uploaded = st.file_uploader("Upload image (jpg/png)", type=["jpg", "jpeg", "png"])
else:
    uploaded = st.camera_input("Take photo with camera")

# Preview
if uploaded:
    st.image(uploaded, caption="Preview", use_column_width=True)

if st.button("Submit"):
    if not uploaded:
        st.warning("Please upload or capture an image first.")
    else:
        bytes_data = uploaded.getvalue()
        with st.spinner("Processing..."):
            out = analyze_image_bytes(bytes_data)
        if out.get("error"):
            st.error(out["error"])
        else:
            label = out.get("label")
            value = out.get("value")
            st.success(f"Detected → {label}: {value}")
            st.subheader("Annotated image")
            st.image(out["annotated_bytes"], use_column_width=True)
            st.subheader("Raw OCR text")
            st.text_area("OCR", out["raw_text"], height=200)

            # Save annotated image to uploads folder (for quick admin preview)
            os.makedirs("uploads", exist_ok=True)
            timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
            filename = f"{timestamp}_{category}.jpg"
            path = os.path.join("uploads", filename)
            with open(path, "wb") as f:
                f.write(out["annotated_bytes"])

            record = {
                "input_type": category,
                "filename": filename,
                "raw_text": out["raw_text"],
                "label": label,
                "value": value,
                "img_path": path
            }
            try:
                save_record(record)
                st.info("Saved record to database.")
            except Exception as e:
                st.error(f"Failed to save record: {e}")

# Admin view
st.markdown("---")
st.subheader("Recent records")
if st.button("Show recent records"):
    rows = fetch_recent(50)
    if rows:
        import pandas as pd
        df = pd.DataFrame(rows)
        st.dataframe(df)
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", csv, "ocr_records.csv", "text/csv")
    else:
        st.write("No records yet.")
