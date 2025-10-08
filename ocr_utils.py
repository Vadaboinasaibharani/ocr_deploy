# ocr_utils.py
import cv2
import numpy as np
import re
import os

# Try to import easyocr & pytesseract (these may raise if not installed)
try:
    import easyocr
    _EASY_AVAILABLE = True
except Exception:
    _EASY_AVAILABLE = False

try:
    import pytesseract
    _TESS_AVAILABLE = True
except Exception:
    _TESS_AVAILABLE = False

# Lazy-initialized easyocr reader
_reader = None
def get_easyocr_reader(lang_list=["en"], gpu=False):
    global _reader
    if not _EASY_AVAILABLE:
        return None
    if _reader is None:
        _reader = easyocr.Reader(lang_list, gpu=gpu)
    return _reader


def detect_display_bbox(img):
    """Detect likely display area. Returns x,y,w,h."""
    try:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower = np.array([35, 20, 20])
        upper = np.array([95, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            best, best_area = None, 0
            for c in cnts:
                x, y, w, h = cv2.boundingRect(c)
                area = w * h
                if area < 400:
                    continue
                ar = w / float(h) if h>0 else 0
                if 1.2 <= ar <= 12 and area > best_area:
                    best = (x, y, w, h)
                    best_area = area
            if best:
                return best
    except Exception:
        pass
    H, W = img.shape[:2]
    w = int(W * 0.7)
    h = int(H * 0.25)
    x = (W - w) // 2
    y = (H - h) // 2
    return (x, y, w, h)


def preprocess_roi(roi, upscale=2):
    if upscale != 1:
        roi = cv2.resize(roi, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced = cv2.bilateralFilter(enhanced, d=5, sigmaColor=75, sigmaSpace=75)
    th = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 9)
    return enhanced, th

def ocr_easyocr_image(img):
    reader = get_easyocr_reader()
    if reader is None:
        return []
    # easyocr can handle numpy array
    return reader.readtext(img, detail=1, paragraph=False)


def ocr_tesseract_image(img_gray):
    if not _TESS_AVAILABLE:
        return []
    data = pytesseract.image_to_data(img_gray, output_type=pytesseract.Output.DICT, config='--psm 6')
    out = []
    for i in range(len(data['text'])):
        txt = str(data['text'][i]).strip()
        if not txt:
            continue
        x, y, w, h = int(data['left'][i]), int(data['top'][i]), int(data['width'][i]), int(data['height'][i])
        conf_text = str(data['conf'][i])
        try:
            conf = float(conf_text)
        except:
            conf = -1.0
        bbox = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        out.append((bbox, txt, conf / 100.0))
    return out

def clean_token(tok):
    tok = tok.strip().replace(',', '.')
    if re.search(r'\d', tok):
        tok = tok.replace('O', '0').replace('o', '0').replace('l', '1').replace('I', '1').replace('B', '8')
    return tok

def reconstruct_from_bboxes(results):
    tokens = []
    for (bbox, text, prob) in results:
        try:
            xs = [p[0] for p in bbox]
            cx = int(sum(xs) / len(xs))
        except:
            cx = 0
        tokens.append((text, cx))
    tokens.sort(key=lambda t: t[1])
    return tokens

def parse_numeric(tokens, joined_raw):
    joined_raw = joined_raw.replace(',', '.')
    m = re.search(r'\d+\.\d+', joined_raw)
    if m:
        return float(m.group())
    nums = [clean_token(t) for t, _ in tokens if re.search(r'\d', t)]
    if not nums:
        return None
    joined = ''.join(nums)
    if '.' not in joined and len(joined) >= 4:
        val = float(joined[:-2] + '.' + joined[-2:])
        return round(val, 4)
    try:
        return float(joined)
    except:
        return None

def detect_label(joined, value):
    text = joined.lower()
    if any(k in text for k in ['he level', 'level', '%', 'leve1', 'heleve']):
        return 'Level'
    if any(k in text for k in ['he pressure', 'pressure', 'psi']):
        return 'Pressure'
    if value is not None:
        if value <= 100:
            return 'Level'
        elif value > 100:
            return 'Pressure'
    return None

def correct_numeric(value, label):
    if value is None:
        return None
    if label == 'Pressure' and value > 20:
        for d in (1000, 100, 10):
            v = value / d
            if 0 < v < 20:
                return round(v, 4)
    if label == 'Level' and value > 100:
        for d in (100, 10):
            v = value / d
            if 0 < v <= 100:
                return round(v, 4)
    return round(value, 4)


def analyze_image_bytes(file_bytes, prefer_easyocr=True):
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"error": "Could not decode image"}

    x, y, w, h = detect_display_bbox(img)
    roi = img[y:y+h, x:x+w]
    enhanced, th = preprocess_roi(roi)

    # Try easyocr then fallback to tesseract
    results = []
    joined = ""
    if prefer_easyocr and _EASY_AVAILABLE:
        try:
            e_results = ocr_easyocr_image(roi)
            # easyocr returns list of (bbox, text, prob) where bbox are numpy coordinates
            results = [( [(int(pt[0]), int(pt[1])) for pt in bbox], text, prob ) for bbox, text, prob in e_results]
        except Exception:
            results = []
    if not results and _TESS_AVAILABLE:
    # fallback to tesseract on thresholded image
        t_results = ocr_tesseract_image(th)
        results = t_results

    joined = " | ".join([r[1] for r in results])
    tokens = reconstruct_from_bboxes(results)
    value = parse_numeric(tokens, joined)
    label = detect_label(joined, value)
    value = correct_numeric(value, label)

    # annotate original
    annotated = img.copy()
    for (bbox, text, _) in results:
        try:
            tl, _, br, _ = bbox
            cv2.rectangle(annotated, tl, br, (0, 128, 255), 2)
            cv2.putText(annotated, text, (tl[0], max(10, tl[1]-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,128,255), 2)
        except Exception:
            continue

    _, im_buf = cv2.imencode(".jpg", annotated)
    return {
        "raw_text": joined,
        "label": label,
        "value": value,
        "annotated_bytes": im_buf.tobytes()
    }
