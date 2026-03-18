from __future__ import annotations

import base64
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from flask import Flask, jsonify, render_template, request
from ultralytics import YOLO

try:
    import easyocr
except Exception:
    easyocr = None


ROOT = Path(__file__).resolve().parent

MODEL_CANDIDATES = [
    "runs/detect/train/weights/best.pt",
    "runs/detect/train2/weights/best.pt",
    "license-plate/runs/detect/train/weights/best.pt",
    "license-plate/runs/detect/train2/weights/best.pt",
    "best.pt",
]

DATASET_YAML_CANDIDATES = [
    "dataset/license-plate.v2i.yolov11/data.yaml",
    "dataset/car.v1i.yolov11/data.yaml",
    "license-plate/data.yaml",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

DEFAULT_IMGSZ = 960
HIGHRES_IMGSZ = 1280
DEFAULT_CONF = 0.18
HIGHRES_CONF = 0.12
DEFAULT_IOU = 0.45
SMALL_OBJECT_DETECTIONS = 1
SMALL_OBJECT_AREA_RATIO = 0.008
OCR_MIN_CONF = 0.12
OCR_FULL_IMAGE_MAX_SIDE = 1280
OCR_STRONG_TEXT_CONF = 0.55
OCR_STRONG_PLATE_CONF = 0.38
MAX_RETURN_DETECTIONS = 120

THAI_DIGIT_MAP = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
THAI_RE = re.compile(r"[ก-ฮ]")
DIGIT_RE = re.compile(r"\d")
LATIN_RE = re.compile(r"[A-Za-z]")
THAI_ONLY_RE = re.compile(r"[^ก-ฮ0-9\s\-]")
THAI_MARK_RE = re.compile(r"[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]")
PLATE_PATTERN = re.compile(r"([ก-ฮ]{1,3})\s*[- ]?\s*([0-9]{1,4})")
PLATE_PATTERN_REV = re.compile(r"([0-9]{1,4})\s*[- ]?\s*([ก-ฮ]{1,3})")
URL_TEXT_RE = re.compile(r"(www|http|\.com|\.co|\.net|\.org|facebook|line|instagram|ig\b|shop)", re.IGNORECASE)

TYPE_LABEL_MAP = {
    "red": "ป้ายแดง",
    "white": "ป้ายขาว",
    "yellow": "ป้ายเหลือง",
    "auctioned": "ป้ายประมูล",
}

VEHICLE_LABEL_MAP = {
    "car": "รถยนต์",
    "motorcycle": "มอเตอร์ไซค์",
    "motocycle": "มอเตอร์ไซค์",
}

CODE_TO_PROVINCE = {
    "ATG": "อ่างทอง",
    "AYA": "พระนครศรีอยุธยา",
    "BKK": "กรุงเทพมหานคร",
    "BTG": "บึงกาฬ",
    "CBI": "ชลบุรี",
    "CCO": "ฉะเชิงเทรา",
    "CMI": "เชียงใหม่",
    "CNT": "ชัยนาท",
    "CPM": "ชัยภูมิ",
    "CPN": "ชุมพร",
    "CRI": "เชียงราย",
    "CTI": "จันทบุรี",
    "KBI": "กระบี่",
    "KKN": "ขอนแก่น",
    "KPT": "กำแพงเพชร",
    "KRI": "กาญจนบุรี",
    "KSN": "กาฬสินธุ์",
    "LPG": "ลำปาง",
    "LPN": "ลำพูน",
    "MDH": "มุกดาหาร",
    "MKM": "มหาสารคาม",
    "MSN": "แม่ฮ่องสอน",
    "NAN": "น่าน",
    "NBI": "นนทบุรี",
    "NMA": "นครราชสีมา",
    "NPT": "นครปฐม",
    "NSN": "นครสวรรค์",
    "NWT": "นราธิวาส",
    "PBI": "เพชรบุรี",
    "PCH": "เพชรบูรณ์",
    "PCT": "พิจิตร",
    "PKN": "ประจวบคีรีขันธ์",
    "PKT": "ภูเก็ต",
    "PLK": "พิษณุโลก",
    "PNA": "พังงา",
    "PNB": "ปัตตานี",
    "PRE": "แพร่",
    "PRI": "ปราจีนบุรี",
    "PTE": "ปทุมธานี",
    "PTN": "พัทลุง",
    "RBR": "ราชบุรี",
    "RET": "ร้อยเอ็ด",
    "RNG": "ระนอง",
    "RYG": "ระยอง",
    "SBR": "สระบุรี",
    "SKA": "สงขลา",
    "SKM": "สมุทรสาคร",
    "SKN": "สมุทรสงคราม",
    "SKW": "สระแก้ว",
    "SNI": "สุราษฎร์ธานี",
    "SNK": "สกลนคร",
    "SPB": "สุพรรณบุรี",
    "SPK": "สมุทรปราการ",
    "SRI": "สุรินทร์",
    "SRN": "ศรีสะเกษ",
    "SSK": "ศรีสะเกษ",
    "STI": "สตูล",
    "TAK": "ตาก",
    "TRG": "ตรัง",
    "TRT": "ตราด",
    "UBN": "อุบลราชธานี",
    "UDN": "อุดรธานี",
    "UTI": "อุทัยธานี",
    "UTT": "อุตรดิตถ์",
    "YLA": "ยะลา",
}

THAI_PROVINCES = [
    "กรุงเทพมหานคร", "กระบี่", "กาญจนบุรี", "กาฬสินธุ์", "กำแพงเพชร", "ขอนแก่น", "จันทบุรี",
    "ฉะเชิงเทรา", "ชลบุรี", "ชัยนาท", "ชัยภูมิ", "ชุมพร", "เชียงราย", "เชียงใหม่", "ตรัง",
    "ตราด", "ตาก", "นครนายก", "นครปฐม", "นครพนม", "นครราชสีมา", "นครศรีธรรมราช", "นครสวรรค์",
    "นนทบุรี", "นราธิวาส", "น่าน", "บึงกาฬ", "บุรีรัมย์", "ปทุมธานี", "ประจวบคีรีขันธ์", "ปราจีนบุรี",
    "ปัตตานี", "พระนครศรีอยุธยา", "พังงา", "พัทลุง", "พิจิตร", "พิษณุโลก", "เพชรบุรี", "เพชรบูรณ์",
    "แพร่", "ภูเก็ต", "มหาสารคาม", "มุกดาหาร", "แม่ฮ่องสอน", "ยโสธร", "ยะลา", "ร้อยเอ็ด",
    "ระนอง", "ระยอง", "ราชบุรี", "ลพบุรี", "ลำปาง", "ลำพูน", "เลย", "ศรีสะเกษ", "สกลนคร",
    "สงขลา", "สตูล", "สมุทรปราการ", "สมุทรสงคราม", "สมุทรสาคร", "สระแก้ว", "สระบุรี", "สิงห์บุรี",
    "สุโขทัย", "สุพรรณบุรี", "สุราษฎร์ธานี", "สุรินทร์", "หนองคาย", "หนองบัวลำภู", "อ่างทอง", "อำนาจเจริญ",
    "อุดรธานี", "อุตรดิตถ์", "อุทัยธานี", "อุบลราชธานี",
]

PROVINCE_SIGNATURES = {}


def resolve_model_path() -> Optional[Path]:
    candidates: List[Path] = []
    for rel in MODEL_CANDIDATES:
        path = ROOT / rel
        if path.exists():
            candidates.append(path)

    detect_dir = ROOT / "runs" / "detect"
    if detect_dir.exists():
        for path in sorted(detect_dir.glob("*/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
            if path.exists() and path not in candidates:
                candidates.append(path)

    return candidates[0] if candidates else None


def resolve_dataset_yaml() -> Optional[Path]:
    for rel in DATASET_YAML_CANDIDATES:
        path = ROOT / rel
        if path.exists():
            return path
    return None


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _count_images(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def load_dataset_info() -> Dict[str, int]:
    info = {
        "train_count": 0,
        "valid_count": 0,
        "test_count": 0,
        "class_count": 0,
    }

    dataset_yaml_path = resolve_dataset_yaml()
    if not dataset_yaml_path:
        return info

    try:
        data = _load_yaml(dataset_yaml_path)
        names = data.get("names", [])
        if isinstance(names, list):
            info["class_count"] = len(names)
        elif isinstance(names, dict):
            info["class_count"] = len(names.keys())

        base = dataset_yaml_path.parent
        train_dir = (base / str(data.get("train", ""))).resolve()
        val_dir = (base / str(data.get("val", ""))).resolve()
        test_dir = (base / str(data.get("test", ""))).resolve()

        info["train_count"] = _count_images(train_dir)
        info["valid_count"] = _count_images(val_dir)
        info["test_count"] = _count_images(test_dir)
    except Exception:
        return info

    return info

def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def normalize_ocr_text(text: str) -> str:
    raw = normalize_spaces(text).translate(THAI_DIGIT_MAP)
    raw = raw.replace("|", "1").replace("I", "1").replace("l", "1")
    raw = raw.replace("O", "0").replace("o", "0")
    raw = THAI_ONLY_RE.sub(" ", raw)
    return normalize_spaces(raw)


def is_noise_ocr_text(raw_text: str, cleaned_text: str) -> bool:
    raw = normalize_spaces(raw_text)
    compact = re.sub(r"\s+", "", raw)
    digits_only = re.sub(r"\D", "", raw)

    if URL_TEXT_RE.search(raw):
        return True
    if LATIN_RE.search(raw) and ("." in raw or "@" in raw or "_" in raw):
        return True
    if len(digits_only) >= 7:
        return True
    if cleaned_text.isdigit() and len(cleaned_text) > 4:
        return True
    if compact.startswith("www"):
        return True
    return False


def is_plate_like_text(text: str) -> bool:
    normalized = normalize_ocr_text(text)
    return bool(PLATE_PATTERN.search(normalized) or PLATE_PATTERN_REV.search(normalized))


def thai_signature(text: str) -> str:
    normalized = normalize_ocr_text(text)
    normalized = THAI_MARK_RE.sub("", normalized)
    normalized = re.sub(r"[^ก-ฮ]", "", normalized)
    return normalized


def contains_thai(text: str) -> bool:
    return bool(THAI_RE.search(text or ""))


def contains_digit(text: str) -> bool:
    return bool(DIGIT_RE.search(text or ""))


def image_to_base64(image: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Failed to encode image")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def build_province_signatures() -> None:
    if PROVINCE_SIGNATURES:
        return
    for province in THAI_PROVINCES:
        PROVINCE_SIGNATURES[province] = thai_signature(province)


def resolve_names_from_dataset() -> Dict[int, str]:
    dataset_yaml_path = resolve_dataset_yaml()
    if not dataset_yaml_path:
        return {}

    try:
        data = _load_yaml(dataset_yaml_path)
        names = data.get("names", [])
        if isinstance(names, list):
            return {i: str(v) for i, v in enumerate(names)}
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
    except Exception:
        return {}

    return {}


def load_model() -> Tuple[Optional[YOLO], Dict[int, str], bool, str]:
    model_path = resolve_model_path()
    if not model_path:
        return None, {}, False, "ไม่พบไฟล์โมเดล best.pt"

    try:
        model = YOLO(str(model_path))
        names = getattr(model, "names", None)
        if not names and hasattr(model, "model"):
            names = getattr(model.model, "names", None)

        resolved_names: Dict[int, str] = {}
        if isinstance(names, dict):
            resolved_names = {int(k): str(v) for k, v in names.items()}
        elif isinstance(names, list):
            resolved_names = {i: str(v) for i, v in enumerate(names)}

        if not resolved_names:
            resolved_names = resolve_names_from_dataset()

        return model, resolved_names, True, ""
    except Exception as exc:
        return None, {}, False, str(exc)


def load_ocr() -> Tuple[Optional[Any], bool, str]:
    if easyocr is None:
        return None, False, "ยังไม่ได้ติดตั้ง easyocr"

    try:
        reader = easyocr.Reader(["th", "en"], gpu=False, verbose=False)
        return reader, True, ""
    except Exception as exc:
        return None, False, str(exc)


app = Flask(__name__, template_folder="templates", static_folder="static")
DATASET_INFO = load_dataset_info()
MODEL, CLASS_NAMES, MODEL_READY, MODEL_ERROR = load_model()
OCR_READER, OCR_READY, OCR_ERROR = load_ocr()
build_province_signatures()


def parse_detections(result: Any) -> List[Dict[str, Any]]:
    parsed: List[Dict[str, Any]] = []
    if result is None or getattr(result, "boxes", None) is None:
        return parsed

    boxes = result.boxes
    for box in boxes:
        try:
            cls_id = int(box.cls.item()) if box.cls is not None else -1
            confidence = float(box.conf.item()) if box.conf is not None else 0.0
            xyxy = box.xyxy[0].tolist() if box.xyxy is not None else [0, 0, 0, 0]
            label = CLASS_NAMES.get(cls_id, str(cls_id))
            parsed.append(
                {
                    "class_id": cls_id,
                    "label": str(label),
                    "confidence": confidence,
                    "bbox": [float(v) for v in xyxy],
                }
            )
        except Exception:
            continue

    parsed.sort(key=lambda item: item["confidence"], reverse=True)
    return parsed


def detection_area_ratio(det: Dict[str, Any], width: int, height: int) -> float:
    x1, y1, x2, y2 = det.get("bbox", [0, 0, 0, 0])
    if width <= 0 or height <= 0:
        return 0.0
    area = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))
    return float(area / (width * height))


def need_highres_pass(detections: List[Dict[str, Any]], width: int, height: int) -> bool:
    if not detections:
        return True
    if len(detections) <= SMALL_OBJECT_DETECTIONS:
        return True

    top = detections[: min(8, len(detections))]
    if not top:
        return True

    largest_ratio = max(detection_area_ratio(det, width, height) for det in top)
    return largest_ratio < SMALL_OBJECT_AREA_RATIO


def detection_quality_score(detections: List[Dict[str, Any]]) -> float:
    if not detections:
        return 0.0
    conf_sum = sum(d["confidence"] for d in detections[:40])
    conf_count = len(detections[:40])
    avg_conf = conf_sum / conf_count if conf_count else 0.0
    medium_conf_count = sum(1 for d in detections if d["confidence"] >= 0.20)
    return medium_conf_count + (avg_conf * 2.5)


def run_adaptive_predict(image: np.ndarray) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    if not MODEL_READY or MODEL is None:
        return [], image.copy()

    h, w = image.shape[:2]
    best_detections: List[Dict[str, Any]] = []
    annotated = image.copy()

    try:
        base_result = MODEL.predict(
            source=image,
            conf=DEFAULT_CONF,
            iou=DEFAULT_IOU,
            imgsz=DEFAULT_IMGSZ,
            max_det=500,
            verbose=False,
        )[0]
        base_detections = parse_detections(base_result)
        best_result = base_result
        best_detections = base_detections

        if need_highres_pass(base_detections, w, h):
            high_result = MODEL.predict(
                source=image,
                conf=HIGHRES_CONF,
                iou=DEFAULT_IOU,
                imgsz=HIGHRES_IMGSZ,
                max_det=700,
                verbose=False,
            )[0]
            high_detections = parse_detections(high_result)

            if detection_quality_score(high_detections) > (detection_quality_score(base_detections) + 0.15):
                best_result = high_result
                best_detections = high_detections

        annotated = best_result.plot() if best_result is not None else image.copy()
    except Exception:
        return [], image.copy()

    return best_detections, annotated


def clamp_bbox(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = max(0, min(int(round(x1)), w - 1))
    y1 = max(0, min(int(round(y1)), h - 1))
    x2 = max(0, min(int(round(x2)), w))
    y2 = max(0, min(int(round(y2)), h))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


def merge_bboxes(boxes: Iterable[List[float]]) -> List[float]:
    box_list = [box for box in boxes if box and len(box) >= 4]
    if not box_list:
        return [0.0, 0.0, 0.0, 0.0]
    return [
        float(min(box[0] for box in box_list)),
        float(min(box[1] for box in box_list)),
        float(max(box[2] for box in box_list)),
        float(max(box[3] for box in box_list)),
    ]


def bbox_metrics(bbox: List[float]) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    cx = x1 + (width * 0.5)
    cy = y1 + (height * 0.5)
    return cx, cy, width, height


def extract_plate_roi(image: np.ndarray, detections: List[Dict[str, Any]]) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = image.shape[:2]
    if not detections:
        return image, (0, 0)

    filtered: List[Dict[str, Any]] = []
    for det in detections:
        label = str(det.get("label", "")).lower()
        conf = float(det.get("confidence", 0.0))
        ratio = detection_area_ratio(det, w, h)
        if conf < 0.12:
            continue
        if label in {"car", "motorcycle", "motocycle"}:
            continue
        if ratio > 0.35:
            continue
        filtered.append(det)

    if not filtered:
        filtered = [d for d in detections if detection_area_ratio(d, w, h) < 0.35]

    if not filtered:
        return image, (0, 0)

    filtered = filtered[: min(60, len(filtered))]
    xs1 = [d["bbox"][0] for d in filtered]
    ys1 = [d["bbox"][1] for d in filtered]
    xs2 = [d["bbox"][2] for d in filtered]
    ys2 = [d["bbox"][3] for d in filtered]

    min_x, min_y = min(xs1), min(ys1)
    max_x, max_y = max(xs2), max(ys2)

    bw = max_x - min_x
    bh = max_y - min_y
    if bw <= 0 or bh <= 0:
        return image, (0, 0)

    pad_x = max(10, int(bw * 0.20))
    pad_y = max(10, int(bh * 0.35))
    x1, y1, x2, y2 = clamp_bbox(min_x - pad_x, min_y - pad_y, max_x + pad_x, max_y + pad_y, w, h)

    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return image, (0, 0)
    return roi, (x1, y1)


def build_ocr_variants(image: np.ndarray, aggressive: bool = False) -> List[np.ndarray]:
    variants: List[np.ndarray] = [image]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if aggressive:
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
        variants.append(clahe)

        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            5,
        )
        variants.append(binary)

        # Sharpen only when contrast is low; it is one of the more expensive variants.
        if float(np.std(gray)) < 42.0:
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
            sharp = cv2.filter2D(image, -1, kernel)
            variants.append(sharp)

    return variants


def _parse_ocr_result(raw: List[Any], offset: Tuple[int, int], scale_back: float) -> List[Dict[str, Any]]:
    parsed: List[Dict[str, Any]] = []
    ox, oy = offset

    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            continue

        box, text, confidence = row[0], row[1], row[2]
        raw_text = str(text)
        cleaned = normalize_ocr_text(raw_text)
        conf = float(confidence) if confidence is not None else 0.0
        if not cleaned or conf < OCR_MIN_CONF or is_noise_ocr_text(raw_text, cleaned):
            continue

        try:
            pts = np.array(box, dtype=np.float32)
            x1 = float(np.min(pts[:, 0]))
            y1 = float(np.min(pts[:, 1]))
            x2 = float(np.max(pts[:, 0]))
            y2 = float(np.max(pts[:, 1]))
        except Exception:
            continue

        x1 = (x1 / scale_back) + ox
        y1 = (y1 / scale_back) + oy
        x2 = (x2 / scale_back) + ox
        y2 = (y2 / scale_back) + oy

        parsed.append(
            {
                "text": cleaned,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
            }
        )

    return parsed


def has_strong_ocr_signal(items: Iterable[Dict[str, Any]]) -> bool:
    strong_text = 0
    for item in items:
        conf = float(item.get("confidence", 0.0))
        text = str(item.get("text", ""))
        if is_plate_like_text(text) and conf >= OCR_STRONG_PLATE_CONF:
            return True
        if conf >= OCR_STRONG_TEXT_CONF and (contains_thai(text) or contains_digit(text)):
            strong_text += 1
            if strong_text >= 2:
                return True
    return False


def run_ocr_pass(image: np.ndarray, offset: Tuple[int, int] = (0, 0), aggressive: bool = False, scale: float = 1.0) -> List[Dict[str, Any]]:
    if not OCR_READY or OCR_READER is None:
        return []

    if image.size == 0:
        return []

    scaled = image
    if abs(scale - 1.0) > 0.01:
        interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        scaled = cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation)

    all_items: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    variants = build_ocr_variants(scaled, aggressive=aggressive)

    for variant in variants:
        try:
            rgb = cv2.cvtColor(variant, cv2.COLOR_BGR2RGB) if len(variant.shape) == 3 else variant
            raw = OCR_READER.readtext(
                rgb,
                detail=1,
                paragraph=False,
                decoder="beamsearch" if aggressive else "greedy",
                text_threshold=0.45 if aggressive else 0.60,
                low_text=0.20 if aggressive else 0.30,
                link_threshold=0.25 if aggressive else 0.40,
                width_ths=0.8,
            )
        except Exception:
            continue

        parsed = _parse_ocr_result(raw, offset=offset, scale_back=scale)
        for item in parsed:
            x1, y1, x2, y2 = item["bbox"]
            key = (
                item["text"],
                int(((x1 + x2) * 0.5) // 24),
                int(((y1 + y2) * 0.5) // 18),
            )
            current = all_items.get(key)
            if current is None or item["confidence"] > current["confidence"]:
                all_items[key] = item

        if aggressive and has_strong_ocr_signal(all_items.values()):
            break

    merged = list(all_items.values())
    merged.sort(key=lambda it: it["confidence"], reverse=True)
    return merged


def split_roi_bands(roi: np.ndarray, offset: Tuple[int, int]) -> List[Tuple[np.ndarray, Tuple[int, int]]]:
    h, _ = roi.shape[:2]
    if h < 60:
        return []

    top_h = int(h * 0.65)
    bottom_y = int(h * 0.25)

    slices = [
        (0, top_h),
        (bottom_y, h),
    ]

    bands: List[Tuple[np.ndarray, Tuple[int, int]]] = []
    ox, oy = offset
    for y1, y2 in slices:
        y1 = max(0, min(y1, h - 1))
        y2 = max(y1 + 1, min(y2, h))
        band = roi[y1:y2, :]
        if band.size == 0:
            continue
        bands.append((band, (ox, oy + y1)))

    return bands


def build_fallback_plate_regions(image: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int, int]]]:
    h, w = image.shape[:2]
    if h < 120 or w < 120:
        return []

    regions = [
        (0.18, 0.40, 0.82, 0.88),
        (0.08, 0.48, 0.92, 0.94),
    ]

    crops: List[Tuple[np.ndarray, Tuple[int, int]]] = []
    for x1f, y1f, x2f, y2f in regions:
        x1, y1, x2, y2 = clamp_bbox(w * x1f, h * y1f, w * x2f, h * y2f, w, h)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        crops.append((crop, (x1, y1)))

    return crops


def should_run_full_image_ocr(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    roi_ratio: float,
    roi_items: List[Dict[str, Any]],
) -> bool:
    if image.size == 0:
        return False
    if not detections:
        return True
    if not roi_items:
        return True
    if has_strong_ocr_signal(roi_items):
        return False
    if roi_ratio < 0.10:
        return True
    return len(roi_items) < 2


def collect_ocr_items(image: np.ndarray, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: Dict[Tuple[str, int, int], Dict[str, Any]] = {}

    def merge_items(items: Iterable[Dict[str, Any]]) -> None:
        for item in items:
            x1, y1, x2, y2 = item["bbox"]
            key = (
                item["text"],
                int(((x1 + x2) * 0.5) // 26),
                int(((y1 + y2) * 0.5) // 20),
            )
            current = merged.get(key)
            if current is None or item["confidence"] > current["confidence"]:
                merged[key] = item

    roi, offset = extract_plate_roi(image, detections)
    roi_h, roi_w = roi.shape[:2]
    roi_ratio = (roi_h * roi_w) / float(image.shape[0] * image.shape[1])
    roi_is_full_image = offset == (0, 0) and roi.shape[:2] == image.shape[:2]

    roi_scale = 1.0
    if max(roi_w, roi_h) < 360:
        roi_scale = 2.6
    elif max(roi_w, roi_h) < 640:
        roi_scale = 2.0
    elif max(roi_w, roi_h) < 900:
        roi_scale = 1.5

    roi_items: List[Dict[str, Any]] = []

    if roi_is_full_image:
        full_scale = min(1.0, OCR_FULL_IMAGE_MAX_SIDE / float(max(image.shape[:2])))
        merge_items(run_ocr_pass(image, aggressive=False, scale=full_scale))

        if not has_strong_ocr_signal(merged.values()):
            for crop, crop_offset in build_fallback_plate_regions(image):
                crop_h, crop_w = crop.shape[:2]
                crop_scale = 1.0
                if max(crop_w, crop_h) < 360:
                    crop_scale = 2.4
                elif max(crop_w, crop_h) < 720:
                    crop_scale = 1.8
                crop_items = run_ocr_pass(crop, offset=crop_offset, aggressive=True, scale=crop_scale)
                merge_items(crop_items)
                roi_items.extend(crop_items)
                if has_strong_ocr_signal(merged.values()):
                    break
    else:
        roi_items = run_ocr_pass(roi, offset=offset, aggressive=True, scale=roi_scale)
        merge_items(roi_items)

    if (
        not roi_is_full_image
        and (roi_ratio < 0.22 or len(detections) <= SMALL_OBJECT_DETECTIONS)
        and not has_strong_ocr_signal(merged.values())
    ):
        for band, band_offset in split_roi_bands(roi, offset):
            merge_items(run_ocr_pass(band, offset=band_offset, aggressive=True, scale=max(roi_scale, 1.8)))
            if has_strong_ocr_signal(merged.values()):
                break

    if not roi_is_full_image and should_run_full_image_ocr(image, detections, roi_ratio, roi_items):
        full_scale = min(1.0, OCR_FULL_IMAGE_MAX_SIDE / float(max(image.shape[:2])))
        merge_items(run_ocr_pass(image, aggressive=False, scale=full_scale))

    items = list(merged.values())
    items.sort(key=lambda it: it["confidence"], reverse=True)
    return items[:24]


def group_ocr_lines(ocr_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not ocr_items:
        return []

    records: List[Dict[str, Any]] = []
    heights: List[float] = []
    for item in ocr_items:
        x1, y1, x2, y2 = item["bbox"]
        h = max(1.0, y2 - y1)
        heights.append(h)
        records.append(
            {
                "item": item,
                "x": (x1 + x2) * 0.5,
                "y": (y1 + y2) * 0.5,
                "h": h,
            }
        )

    line_tol = max(12.0, float(np.median(heights) * 0.80))
    lines: List[Dict[str, Any]] = []

    for record in sorted(records, key=lambda r: r["y"]):
        target = None
        best_dist = 1e9
        for line in lines:
            dist = abs(record["y"] - line["y"])
            if dist <= line_tol and dist < best_dist:
                best_dist = dist
                target = line

        if target is None:
            target = {"y": record["y"], "items": []}
            lines.append(target)

        target["items"].append(record["item"])
        target["y"] = float(np.mean([((it["bbox"][1] + it["bbox"][3]) * 0.5) for it in target["items"]]))

    normalized_lines: List[Dict[str, Any]] = []
    for line in sorted(lines, key=lambda ln: ln["y"]):
        items = sorted(line["items"], key=lambda it: (it["bbox"][0] + it["bbox"][2]) * 0.5)
        text = normalize_spaces(" ".join(it["text"] for it in items))
        conf = float(np.mean([it["confidence"] for it in items])) if items else 0.0
        bbox = merge_bboxes([it["bbox"] for it in items])
        normalized_lines.append(
            {
                "text": text,
                "items": items,
                "confidence": conf,
                "bbox": bbox,
                "has_thai": contains_thai(text),
                "has_digit": contains_digit(text),
            }
        )

    return normalized_lines


def infer_vehicle_layout_hint(lines: List[Dict[str, Any]]) -> str:
    if not lines:
        return "unknown"

    stats: List[Dict[str, int]] = []
    for line in lines:
        text = normalize_ocr_text(line["text"])
        stats.append(
            {
                "thai": len(re.findall(r"[ก-ฮ]", text)),
                "digit": len(re.findall(r"\d", text)),
            }
        )

    has_same_line = any(item["thai"] >= 1 and item["digit"] >= 2 for item in stats)
    has_mixed_noise_line = any(item["thai"] >= 1 and item["digit"] == 1 for item in stats)
    has_thai_line = any(item["thai"] >= 1 and item["digit"] == 0 for item in stats)
    has_digit_line = any(item["digit"] >= 3 and item["thai"] == 0 for item in stats)

    if has_thai_line and has_digit_line:
        return "split_line"
    if has_digit_line and has_mixed_noise_line and len(lines) >= 2:
        return "split_line"
    if has_same_line:
        return "same_line"
    return "unknown"


def extract_plate_from_text(text: str) -> str:
    normalized = normalize_ocr_text(text)
    if not normalized:
        return ""

    m = PLATE_PATTERN.search(normalized)
    if m:
        return f"{m.group(1)} {m.group(2)}"

    m = PLATE_PATTERN_REV.search(normalized)
    if m:
        return f"{m.group(2)} {m.group(1)}"

    tokens = normalized.split()
    thai_parts = ["".join(re.findall(r"[ก-ฮ]", tok)) for tok in tokens if contains_thai(tok)]
    digit_parts = ["".join(re.findall(r"\d", tok)) for tok in tokens if contains_digit(tok)]
    if thai_parts and digit_parts:
        thai_text = max(thai_parts, key=len)[:3]
        digit_text = max(digit_parts, key=len)[:4]
        if thai_text and digit_text:
            return f"{thai_text} {digit_text}"

    return ""


def plate_geometry_score(bbox: List[float], image_shape: Tuple[int, ...]) -> float:
    if not bbox or len(bbox) < 4 or not image_shape:
        return 0.0

    h, w = image_shape[:2]
    if h <= 0 or w <= 0:
        return 0.0

    cx, cy, bw, bh = bbox_metrics(bbox)
    center_x = cx / float(w)
    center_y = cy / float(h)
    width_ratio = bw / float(w)
    height_ratio = bh / float(h)

    score = 0.0
    score += max(0.0, 0.16 - (abs(center_x - 0.5) * 0.30))
    score += min(0.20, width_ratio * 0.35)
    score += min(0.18, height_ratio * 1.35)

    if 0.22 <= center_y <= 0.72:
        score += 0.05
    if center_x < 0.16 or center_x > 0.84:
        score -= 0.32
    if width_ratio < 0.14 and height_ratio < 0.05:
        score -= 0.35

    return score


def plate_candidate_score(
    confidence: float,
    plate: str,
    bbox: Optional[List[float]] = None,
    image_shape: Optional[Tuple[int, ...]] = None,
    joined_bonus: float = 0.0,
) -> float:
    digit_count = len(re.findall(r"\d", plate))
    thai_count = len(re.findall(r"[ก-ฮ]", plate))
    geometry_bonus = plate_geometry_score(bbox or [0.0, 0.0, 0.0, 0.0], image_shape or ())
    digit_bonus = {
        0: 0.0,
        1: -0.10,
        2: 0.03,
        3: 0.18,
        4: 0.24,
    }.get(digit_count, 0.24)
    return float(confidence) + joined_bonus + geometry_bonus + digit_bonus + min(0.09, thai_count * 0.03)


def extract_plate_parts(text: str) -> Tuple[str, str]:
    normalized = normalize_ocr_text(text)
    if not normalized:
        return "", ""

    thai_parts = re.findall(r"[ก-ฮ]{1,3}", normalized)
    digit_parts = re.findall(r"\d{1,4}", normalized)
    thai_text = thai_parts[0] if thai_parts else ""
    digit_text = max(digit_parts, key=len) if digit_parts else ""
    return thai_text[:3], digit_text[:4]


def are_plate_parts_compatible(
    thai_bbox: List[float],
    digit_bbox: List[float],
    image_shape: Tuple[int, ...],
) -> bool:
    if not image_shape or not thai_bbox or not digit_bbox:
        return False

    h, w = image_shape[:2]
    thai_cx, thai_cy, thai_w, thai_h = bbox_metrics(thai_bbox)
    digit_cx, digit_cy, digit_w, digit_h = bbox_metrics(digit_bbox)
    avg_h = max(1.0, (thai_h + digit_h) * 0.5)

    vertical_gap = abs(digit_cy - thai_cy)
    horizontal_gap = abs(digit_cx - thai_cx)
    x_overlap = max(0.0, min(thai_bbox[2], digit_bbox[2]) - max(thai_bbox[0], digit_bbox[0]))

    if vertical_gap > max(avg_h * 2.8, h * 0.16):
        return False
    if horizontal_gap > max(w * 0.42, max(thai_w, digit_w) * 1.4):
        return False
    if x_overlap <= 0 and horizontal_gap > max(thai_w, digit_w):
        return False
    return True


def infer_plate_number(
    lines: List[Dict[str, Any]],
    ocr_items: List[Dict[str, Any]],
    layout_hint: str,
    image_shape: Tuple[int, ...],
) -> str:
    candidates: List[Tuple[float, str]] = []

    for line in lines:
        plate = extract_plate_from_text(line["text"])
        if plate:
            bonus = 0.35 if line["has_thai"] and line["has_digit"] else 0.0
            candidates.append(
                (
                    plate_candidate_score(
                        line["confidence"],
                        plate,
                        bbox=line.get("bbox"),
                        image_shape=image_shape,
                        joined_bonus=bonus,
                    ),
                    plate,
                )
            )

    for item in ocr_items:
        plate = extract_plate_from_text(item["text"])
        if plate:
            candidates.append(
                (
                    plate_candidate_score(
                        item["confidence"],
                        plate,
                        bbox=item.get("bbox"),
                        image_shape=image_shape,
                    ),
                    plate,
                )
            )

    part_rows: List[Dict[str, Any]] = []
    for row in [*lines, *ocr_items]:
        text = str(row.get("text", ""))
        conf = float(row.get("confidence", 0.0))
        bbox = row.get("bbox", [0.0, 0.0, 0.0, 0.0])
        thai_text, digit_text = extract_plate_parts(text)
        if thai_text or digit_text:
            part_rows.append(
                {
                    "thai": thai_text,
                    "digit": digit_text,
                    "confidence": conf,
                    "bbox": bbox,
                }
            )

    for thai_row in part_rows:
        if not thai_row["thai"]:
            continue
        for digit_row in part_rows:
            if not digit_row["digit"]:
                continue
            if not are_plate_parts_compatible(thai_row["bbox"], digit_row["bbox"], image_shape):
                continue

            combined_plate = f"{thai_row['thai']} {digit_row['digit']}"
            combined_bbox = merge_bboxes([thai_row["bbox"], digit_row["bbox"]])
            same_row_bonus = 0.22 if thai_row is digit_row else 0.12
            combined_conf = ((thai_row["confidence"] + digit_row["confidence"]) * 0.5) + same_row_bonus
            candidates.append(
                (
                    plate_candidate_score(
                        combined_conf,
                        combined_plate,
                        bbox=combined_bbox,
                        image_shape=image_shape,
                    ),
                    combined_plate,
                )
            )

    if candidates:
        candidates.sort(key=lambda row: row[0], reverse=True)
        return candidates[0][1]

    if layout_hint == "split_line":
        thai_best = ""
        digit_best = ""
        thai_conf = -1.0
        digit_conf = -1.0

        for line in lines:
            text = normalize_ocr_text(line["text"])
            thai_token = "".join(re.findall(r"[ก-ฮ]", text))
            digit_token = "".join(re.findall(r"\d", text))
            conf = float(line["confidence"])

            if thai_token and len(thai_token) <= 3 and conf > thai_conf:
                thai_best = thai_token
                thai_conf = conf
            if digit_token and 1 <= len(digit_token) <= 4 and conf > digit_conf:
                digit_best = digit_token
                digit_conf = conf

        if thai_best and digit_best:
            return f"{thai_best} {digit_best}"

    return "ไม่ระบุ"


def infer_province(lines: List[Dict[str, Any]], ocr_items: List[Dict[str, Any]], detections: List[Dict[str, Any]]) -> str:
    texts: List[str] = [line["text"] for line in lines]
    texts.extend(item["text"] for item in ocr_items[:16])

    for text in texts:
        normalized = normalize_ocr_text(text).replace(" ", "")
        if not normalized:
            continue
        for province in THAI_PROVINCES:
            if province in normalized:
                return province

    best_province = ""
    best_score = 0.0
    for text in texts:
        normalized = normalize_ocr_text(text)
        if contains_digit(normalized) and len(re.findall(r"[ก-ฮ]", normalized)) < 4:
            continue

        sig = thai_signature(normalized)
        if len(sig) < 3:
            continue
        for province, province_sig in PROVINCE_SIGNATURES.items():
            score = SequenceMatcher(None, sig, province_sig).ratio()
            if sig in province_sig or province_sig in sig:
                score += 0.12
            if score > best_score:
                best_score = score
                best_province = province

    if best_province and best_score >= 0.72:
        return best_province

    upper_labels = {str(det.get("label", "")).upper() for det in detections[:80]}
    for code, province in CODE_TO_PROVINCE.items():
        if code in upper_labels:
            return province

    for det in detections[:40]:
        label = normalize_ocr_text(str(det.get("label", ""))).replace(" ", "")
        if label in THAI_PROVINCES:
            return label

    return "ไม่ระบุ"


def infer_plate_type(detections: List[Dict[str, Any]], image: np.ndarray) -> str:
    labels = [str(det.get("label", "")).lower() for det in detections[:80]]

    for key in ("auctioned", "red", "yellow", "white"):
        if key in labels:
            return TYPE_LABEL_MAP[key]

    roi, _ = extract_plate_roi(image, detections)
    if roi.size == 0:
        return "ไม่ระบุ"
    if not detections:
        roi_ratio = (roi.shape[0] * roi.shape[1]) / float(image.shape[0] * image.shape[1])
        if roi_ratio > 0.65:
            return "ไม่ระบุ"

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    sat_mean = float(np.mean(sat))
    val_mean = float(np.mean(val))
    if sat_mean < 35 and val_mean > 80:
        return "ป้ายขาว"

    mask = sat > 55
    if int(np.count_nonzero(mask)) < 120:
        return "ไม่ระบุ"

    hue_values = hsv[:, :, 0][mask]
    hue_med = float(np.median(hue_values))

    if hue_med < 10 or hue_med > 170:
        return "ป้ายแดง"
    if 14 <= hue_med <= 42:
        return "ป้ายเหลือง"

    return "ไม่ระบุ"


def infer_vehicle_type(detections: List[Dict[str, Any]], layout_hint: str) -> str:
    labels = [str(det.get("label", "")).lower() for det in detections[:80]]
    for key in ("motorcycle", "motocycle", "car"):
        if key in labels:
            return VEHICLE_LABEL_MAP[key]

    # User rule: same line (letters+digits) => car, split lines => motorcycle
    if layout_hint == "split_line":
        return "มอเตอร์ไซค์"
    if layout_hint == "same_line":
        return "รถยนต์"

    return "ไม่ระบุ"


def infer_fields(detections: List[Dict[str, Any]], ocr_items: List[Dict[str, Any]], image: np.ndarray) -> Dict[str, str]:
    lines = group_ocr_lines(ocr_items)
    layout_hint = infer_vehicle_layout_hint(lines)

    plate_number = infer_plate_number(lines, ocr_items, layout_hint, image.shape)
    province = infer_province(lines, ocr_items, detections)
    plate_type = infer_plate_type(detections, image)
    vehicle_type = infer_vehicle_type(detections, layout_hint)

    return {
        "plate_number": plate_number or "ไม่ระบุ",
        "province": province or "ไม่ระบุ",
        "plate_type": plate_type or "ไม่ระบุ",
        "vehicle_type": vehicle_type or "ไม่ระบุ",
    }


def trim_detections_for_response(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for det in detections[:MAX_RETURN_DETECTIONS]:
        rows.append(
            {
                "label": str(det.get("label", "")),
                "confidence": float(det.get("confidence", 0.0)),
                "bbox": [float(v) for v in det.get("bbox", [0, 0, 0, 0])],
            }
        )
    return rows


def trim_ocr_for_response(ocr_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in ocr_items[:16]:
        rows.append(
            {
                "text": item["text"],
                "confidence": float(item["confidence"]),
            }
        )
    return rows


@app.get("/")
def index() -> Any:
    bootstrap_data = {
        "model_ready": MODEL_READY,
        "ocr_ready": OCR_READY,
        "dataset_info": DATASET_INFO,
    }
    if MODEL_ERROR:
        bootstrap_data["model_error"] = MODEL_ERROR
    if OCR_ERROR:
        bootstrap_data["ocr_error"] = OCR_ERROR

    return render_template("index.html", bootstrap_data=bootstrap_data)


@app.post("/api/predict")
def api_predict() -> Any:
    if "image" not in request.files:
        return jsonify({"ok": False, "error": "ไม่พบไฟล์ภาพ"}), 400

    uploaded = request.files["image"]
    raw = uploaded.read()
    if not raw:
        return jsonify({"ok": False, "error": "ไฟล์ภาพว่างเปล่า"}), 400

    np_buffer = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"ok": False, "error": "อ่านไฟล์ภาพไม่สำเร็จ"}), 400

    if not MODEL_READY and not OCR_READY:
        return jsonify({"ok": False, "error": "Model และ OCR ยังไม่พร้อมใช้งาน"}), 503

    detections, annotated = run_adaptive_predict(image)
    ocr_items = collect_ocr_items(image, detections)
    fields = infer_fields(detections, ocr_items, image)

    if annotated is None or annotated.size == 0:
        annotated = image

    response = {
        "ok": True,
        "plate_number": fields["plate_number"],
        "province": fields["province"],
        "plate_type": fields["plate_type"],
        "vehicle_type": fields["vehicle_type"],
        "plate_guess": fields["plate_number"],
        "detections": trim_detections_for_response(detections),
        "ocr_texts": trim_ocr_for_response(ocr_items),
        "total_detections": len(detections),
        "annotated_image": image_to_base64(annotated),
    }

    return jsonify(response)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
