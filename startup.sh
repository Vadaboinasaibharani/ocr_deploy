#!/usr/bin/env bash
set -e

# Install system deps (if allowed by the host)
apt-get update
apt-get install -y tesseract-ocr libtesseract-dev libleptonica-dev

# Run streamlit on the assigned PORT
streamlit run app.py --server.port ${PORT:-10000} --server.address 0.0.0.0
