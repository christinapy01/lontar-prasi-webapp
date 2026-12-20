import os
import io
import base64
import json
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image


# ============================================================
# PATH CONFIGURATION
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(BASE_DIR / "weights" / "best.pt"))
)
METADATA_PATH = Path(
    os.getenv("METADATA_PATH", str(BASE_DIR / "attribute_metadata.json"))
)


# ============================================================
# METADATA LOADING
# JSON schema: {"schema_version": "...", "attributes": [...]}
# ============================================================
def normalize_name(value: str) -> str:
    """Normalize class names so spaces, underscores and case do not matter."""
    return "".join(ch.lower() for ch in str(value) if ch.isalnum())


if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Metadata JSON tidak ditemukan: {METADATA_PATH}. "
        "Letakkan attribute_metadata.json sejajar dengan main.py."
    )

with METADATA_PATH.open("r", encoding="utf-8") as file:
    metadata_json = json.load(file)

metadata_records = metadata_json.get("attributes", [])
if not isinstance(metadata_records, list):
    raise ValueError(
        "Format JSON tidak sesuai: properti 'attributes' harus berupa array."
    )

metadata_by_key = {}
for record in metadata_records:
    if not isinstance(record, dict):
        continue
    class_name = record.get("class_name")
    if class_name:
        metadata_by_key[normalize_name(class_name)] = record


# Alias hanya digunakan jika nama kelas model tidak cocok langsung
# dengan class_name yang tersedia di attribute_metadata.json.
# Nilai alias harus menggunakan nama class_name PERSIS dari JSON.
CLASS_NAME_MAPPING = {
    "Akasa": "Dewa Akasa",
    "Ambara_Lion": "Ambara Lion",
    "Ankusa": "Ankusa",
    "Ardhacandra": "Ardhacandra",
    "Bajra": "Bajra",
    "Barong": "Barong Ket",
    "Bedawang_Nala": "Bedawang Nala",
    "Bhasma": "Vyaghracharma",
    "Vyaghracharma": "Vyaghracharma",
    "Bow": "Bow",
    "Brahma": "Brahma",
    "Buddha": "Buddha",
    "Cakra": "Cakra",
    "Dragon": "Dragon",
    "Dupa": "Dupa",
    "Ekadanta": "Ekadanta",
    "Elephant": "Elephant",
    "Gada": "Gada",
    "Ganesha": "Ganesha",
    "Garuda": "Garuda",
    "Gelung_Supit_Urang": "Gelung Supit Urang",
    "Gelungan": "Gelungan",
    "Genitri": "Genitri",
    "Hanoman": "Hanoman",
    "Iswara": "Iswara",
    "Jatamakuta": "Jatamakuta",
    "Kartika": "Kartika",
    "Lion": "Lion",
    "Lotus_Flower": "Lotus Flower",
    "Mahadewa": "Mahadewa",
    "Maheswara": "Maheswara",
    "Mayura": "Mayura",
    "Modaka": "Modaka",
    "Moksala": "Moksala",
    "Nagapasa": "Nagapasa",
    "Ox": "Ox",
    "Palm Leaf": "Palm leaf",
    "Parasu": "Parasu",
    "Pecut": "Pecut",
    "Prabhamandala": "Prabhamandala",
    "Pramana": "Pramana",
    "Pratiwi": "Dewi Pratiwi",
    "Rama": "Rama Sita",
    "Rangda": "Rangda",
    "Rhino": "Rhino",
    "Rudra": "Rudra",
    "Rudraksa": "Genitri",
    "Sambu": "Sambu",
    "Sangkara": "Sangkara",
    "Saput_Poleng": "Saput Poleng",
    "Saraswati": "Saraswati",
    "Sita": "Rama Sita",
    "Siwa": "Siwa",
    "Swan": "Swan",
    "Tapel": "Tapel",
    "Tedung": "Tedung",
    "Tiger": "Tiger",
    "Trisula": "Trisula",
    "Ushnisha": "Ushnisha",
    "Wina": "Wina",
    "Wisnu": "Wisnu"
}

CATEGORY_LABELS_ID = {
    "Character": "Tokoh",
    "God's Vehicle": "Kendaraan",
    "Attribute": "Atribut",
    "Weapon": "Senjata",
}


def lookup_metadata(model_class: str) -> tuple[Optional[dict[str, Any]], str]:
    """
    Find metadata for a YOLO class.

    Priority:
    1. Direct normalized match against JSON class_name.
    2. Explicit alias mapping, then normalized match.
    """
    direct_record = metadata_by_key.get(normalize_name(model_class))
    if direct_record is not None:
        return direct_record, direct_record.get("class_name", model_class)

    mapped_name = CLASS_NAME_MAPPING.get(model_class)
    if mapped_name:
        mapped_record = metadata_by_key.get(normalize_name(mapped_name))
        if mapped_record is not None:
            return mapped_record, mapped_record.get("class_name", mapped_name)

    # Case/underscore/space tolerant fallback for alias key itself.
    normalized_aliases = {
        normalize_name(alias): target
        for alias, target in CLASS_NAME_MAPPING.items()
    }
    mapped_name = normalized_aliases.get(normalize_name(model_class))
    if mapped_name:
        mapped_record = metadata_by_key.get(normalize_name(mapped_name))
        if mapped_record is not None:
            return mapped_record, mapped_record.get("class_name", mapped_name)

    return None, mapped_name or model_class


def get_model_names(yolo_model) -> dict[int, str]:
    """Ultralytics normally returns names as dict; support list as fallback."""
    names = yolo_model.names
    if isinstance(names, dict):
        return {int(class_id): str(name) for class_id, name in names.items()}
    return {index: str(name) for index, name in enumerate(names)}


# ============================================================
# FASTAPI APP
# ============================================================
app = FastAPI(
    title="Lontar Prasi Detection API",
    description="YOLOv11 Small object detection with Lontar Prasi metadata.",
    version="1.1.0",
)

origins = [
    item.strip()
    for item in os.getenv("CORS_ORIGINS", "*").split(",")
    if item.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if origins == ["*"] else origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None


def get_model():
    global model
    if model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"Model weights not found: {MODEL_PATH}. "
                "Tempatkan best.pt di backend/weights atau atur MODEL_PATH."
            )
        model = YOLO(str(MODEL_PATH))
    return model


@app.get("/")
def root():
    return {
        "service": "Lontar Prasi Detection API",
        "version": app.version,
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_file_exists": MODEL_PATH.exists(),
        "model_path": str(MODEL_PATH),
        "metadata_file_exists": METADATA_PATH.exists(),
        "metadata_classes": len(metadata_records),
        "model_loaded": model is not None,
    }


@app.get("/classes")
def classes():
    yolo = get_model()
    names = get_model_names(yolo)

    output = []
    for class_id, model_class in names.items():
        metadata, metadata_class = lookup_metadata(model_class)
        category = metadata.get("category", "") if metadata else ""

        output.append(
            {
                "class_id": class_id,
                "model_class": model_class,
                "metadata_class": metadata_class,
                "category": category,
                "category_label": CATEGORY_LABELS_ID.get(category, category),
                "metadata_found": metadata is not None,
                "metadata": metadata,
            }
        )

    matched_count = sum(1 for item in output if item["metadata_found"])
    return {
        "total_model_classes": len(output),
        "matched_metadata_classes": matched_count,
        "unmatched_metadata_classes": len(output) - matched_count,
        "classes": output,
    }


@app.post("/detect")
async def detect(
    image: UploadFile = File(...),
    confidence: float = Form(0.25),
    image_size: int = Form(800),
):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar.")

    if not 0.01 <= confidence <= 0.99:
        raise HTTPException(
            status_code=400,
            detail="Confidence harus antara 0.01 dan 0.99.",
        )

    if image_size not in (640, 800, 1024):
        raise HTTPException(
            status_code=400,
            detail="Image size harus 640, 800, atau 1024.",
        )

    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=400, detail="File gambar kosong.")
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Ukuran gambar maksimal 15 MB.")

    np_arr = np.frombuffer(raw, np.uint8)
    bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Gambar tidak dapat dibaca.")

    yolo = get_model()
    result = yolo.predict(
        source=bgr,
        conf=confidence,
        imgsz=image_size,
        verbose=False,
    )[0]

    # Generate annotated image returned to the frontend.
    plotted = result.plot()
    rgb = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=88)
    annotated_base64 = base64.b64encode(buffer.getvalue()).decode("ascii")

    model_names = get_model_names(yolo)
    detections = []
    unique_classes = {}

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            x1, y1, x2, y2 = [
                float(value) for value in box.xyxy[0].tolist()
            ]

            model_class = model_names.get(class_id, str(class_id))
            metadata, metadata_class = lookup_metadata(model_class)
            category = metadata.get("category", "") if metadata else ""

            detection = {
                "class_id": class_id,
                "model_class": model_class,
                "metadata_class": metadata_class,
                "category": category,
                "category_label": CATEGORY_LABELS_ID.get(category, category),
                "confidence": round(score, 4),
                "bbox": [
                    round(x1, 1),
                    round(y1, 1),
                    round(x2, 1),
                    round(y2, 1),
                ],
                "metadata": metadata,
                "metadata_found": metadata is not None,
            }
            detections.append(detection)

            # One metadata card per unique detected model class.
            unique_classes[model_class] = {
                "model_class": model_class,
                "metadata_class": metadata_class,
                "category": category,
                "category_label": CATEGORY_LABELS_ID.get(category, category),
                "metadata": metadata,
                "metadata_found": metadata is not None,
            }

    return {
        "annotated_image": f"data:image/jpeg;base64,{annotated_base64}",
        "detections": detections,
        "unique_classes": list(unique_classes.values()),
        "summary": {
            "object_count": len(detections),
            "unique_class_count": len(unique_classes),
            "image_size": image_size,
            "confidence_threshold": confidence,
            "metadata_matched_count": sum(
                1 for item in detections if item["metadata_found"]
            ),
            "metadata_unmatched_count": sum(
                1 for item in detections if not item["metadata_found"]
            ),
        },
    }
