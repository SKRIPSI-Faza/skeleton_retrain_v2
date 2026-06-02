"""
BISINDO Skeleton Transformer — REST API

Endpoint:
  GET  /health                  Status model & device
  GET  /classes                 Daftar 24 kelas BISINDO
  GET  /model/info              Info arsitektur model
  POST /predict/landmarks       Prediksi dari data landmark (JSON)
  POST /predict/video           Prediksi dari file video (multipart)

Jalankan:
  uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import tempfile
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── Konfigurasi ────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH   = os.path.join(SCRIPT_DIR, "best_skeleton.pth")
NUM_FRAMES  = 16
NUM_FEAT    = 225
NUM_CLASSES = 24

CLASSES = [
    "air",        "bagaimana", "belajar",     "berangkat", "cari",
    "datang",     "dengar",    "dimana",      "hijau",     "merah",
    "kapan",      "keluarga",  "kuning",      "lagi",      "maaf",
    "makan",      "mengapa",   "motor",       "rumah",     "saya",
    "siapa",      "teman",     "terimakasih", "tuli",
]

# ── Model ──────────────────────────────────────────────────────────────────────
class LearnablePE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.pe = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pe, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class SkeletonTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int = 225,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_ff: int = 512,
        num_classes: int = 24,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model), nn.LayerNorm(d_model)
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pos_enc = LearnablePE(d_model, max_len=NUM_FRAMES + 1, dropout=dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        x = self.input_proj(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_enc(x)
        x = self.transformer(x)
        return self.classifier(self.norm(x[:, 0]))


# ── Preprocessing ──────────────────────────────────────────────────────────────
def normalize_sequence(seq: np.ndarray) -> np.ndarray:
    """
    Normalisasi per-sekuens — identik dengan pipeline training.
    Input : (T, 225) float32
    Output: (T, 225) float32
    """
    T = seq.shape[0]
    seq3 = seq.reshape(T, 75, 3).copy()

    ls = seq3[:, 11, :2]
    rs = seq3[:, 12, :2]
    center = (ls + rs) / 2
    scale = np.linalg.norm(ls - rs, axis=1, keepdims=True) + 1e-6

    seq3[:, :, 0] = (seq3[:, :, 0] - center[:, 0:1]) / scale
    seq3[:, :, 1] = (seq3[:, :, 1] - center[:, 1:2]) / scale

    shoulder_ok = (np.abs(ls) + np.abs(rs)).sum(axis=1) > 1e-3
    bad = ~shoulder_ok
    if bad.any():
        raw_bad = seq[bad]
        mu = raw_bad.mean(axis=1, keepdims=True)
        sd = raw_bad.std(axis=1, keepdims=True) + 1e-6
        seq3[bad] = ((raw_bad - mu) / sd).reshape(-1, 75, 3)

    return seq3.reshape(T, 225).astype(np.float32)


def sample_frames(frames: List[np.ndarray], has_hand: List[bool]) -> np.ndarray:
    """Ambil 16 frame dengan prioritas frame yang memiliki deteksi tangan."""
    n = len(frames)
    if n == 0:
        return None

    if n >= NUM_FRAMES:
        hand_frames = [f for f, h in zip(frames, has_hand) if h]
        src = hand_frames if len(hand_frames) >= NUM_FRAMES else frames
        idx = np.linspace(0, len(src) - 1, NUM_FRAMES, dtype=int)
        return np.stack([src[i] for i in idx], axis=0)

    pad = [frames[-1]] * (NUM_FRAMES - n)
    return np.stack(frames + pad, axis=0)


def extract_features_from_results(results) -> Optional[np.ndarray]:
    """Ekstrak 225 fitur mentah dari hasil MediaPipe Holistic."""
    if results.pose_landmarks is None:
        return None
    pose = np.array(
        [[lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark], dtype=np.float32
    )
    left = (
        np.array(
            [[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark],
            dtype=np.float32,
        )
        if results.left_hand_landmarks
        else np.zeros((21, 3), dtype=np.float32)
    )
    right = (
        np.array(
            [[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark],
            dtype=np.float32,
        )
        if results.right_hand_landmarks
        else np.zeros((21, 3), dtype=np.float32)
    )
    return np.concatenate([pose.flatten(), left.flatten(), right.flatten()]).astype(np.float32)


def run_inference(seq_norm: np.ndarray, model: nn.Module, device: torch.device, top_k: int = 3):
    """Jalankan inferensi dan kembalikan top-k prediksi."""
    x = torch.from_numpy(seq_norm).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    k = min(top_k, NUM_CLASSES)
    vals, idxs = probs.topk(k)
    return [(CLASSES[i], float(v)) for i, v in zip(idxs.tolist(), vals.tolist())]


# ── State global (dimuat sekali saat startup) ──────────────────────────────────
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SkeletonTransformer(
        input_dim=NUM_FEAT, d_model=128, nhead=4,
        num_layers=3, dim_ff=512, num_classes=NUM_CLASSES, dropout=0.3,
    ).to(device)
    state_dict = torch.load(CKPT_PATH, map_location=device)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        model.load_state_dict(state_dict["model_state_dict"])
    else:
        model.load_state_dict(state_dict)
    model.eval()

    _state["model"]  = model
    _state["device"] = device
    _state["loaded"] = True
    print(f"[API] Model dimuat — device: {device}")
    yield
    _state.clear()


# ── Aplikasi FastAPI ───────────────────────────────────────────────────────────
app = FastAPI(
    title="BISINDO Skeleton Recognition API",
    description=(
        "REST API untuk pengenalan bahasa isyarat Indonesia (BISINDO) "
        "menggunakan Skeleton Transformer berbasis MediaPipe Holistic."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schema Request / Response ──────────────────────────────────────────────────
class LandmarkRequest(BaseModel):
    landmarks: List[List[float]] = Field(
        ...,
        description=(
            "Sekuens landmark berukuran (T, 225). T boleh berbeda dari 16; "
            "API akan melakukan sampling/padding secara otomatis. "
            "Setiap baris adalah 225 nilai: 33 pose + 21 left-hand + 21 right-hand, "
            "masing-masing dengan koordinat [x, y, z]."
        ),
    )
    has_hand: Optional[List[bool]] = Field(
        None,
        description="Boolean per-frame apakah tangan terdeteksi (panjang harus sama dengan landmarks). "
                    "Dipakai untuk prioritas sampling. Jika kosong, semua frame dianggap memiliki tangan.",
    )
    top_k: int = Field(3, ge=1, le=NUM_CLASSES, description="Jumlah prediksi teratas yang dikembalikan.")


class Prediction(BaseModel):
    label: str
    confidence: float


class PredictResponse(BaseModel):
    predicted: str
    confidence: float
    top_k: List[Prediction]
    inference_time_ms: float


# ── Endpoint ───────────────────────────────────────────────────────────────────
@app.get("/health", tags=["Umum"])
def health():
    """Cek status API dan model."""
    return {
        "status": "ok",
        "model_loaded": _state.get("loaded", False),
        "device": str(_state.get("device", "unknown")),
        "num_classes": NUM_CLASSES,
    }


@app.get("/classes", tags=["Umum"])
def get_classes():
    """Daftar seluruh kelas BISINDO yang didukung model."""
    return {"count": NUM_CLASSES, "classes": CLASSES}


@app.get("/model/info", tags=["Umum"])
def model_info():
    """Informasi arsitektur model."""
    return {
        "architecture": "SkeletonTransformer",
        "input_frames": NUM_FRAMES,
        "input_features_per_frame": NUM_FEAT,
        "d_model": 128,
        "nhead": 4,
        "num_layers": 3,
        "dim_feedforward": 512,
        "dropout": 0.3,
        "num_classes": NUM_CLASSES,
        "total_parameters": 629_656,
        "checkpoint": os.path.basename(CKPT_PATH),
        "dataset": "WL-BISINDO (24 kelas subset)",
        "test_accuracy": 1.0,
    }


@app.post("/predict/landmarks", response_model=PredictResponse, tags=["Prediksi"])
def predict_landmarks(req: LandmarkRequest):
    """
    Prediksi gestur dari data landmark pre-extracted.

    **Input**: Array (T, 225) koordinat skeleton dari MediaPipe Holistic:
    - 33 titik pose × 3 (x, y, z)
    - 21 titik tangan kiri × 3
    - 21 titik tangan kanan × 3

    **Catatan**: Jika T ≠ 16, API akan melakukan uniform sampling atau padding otomatis.
    """
    model  = _state["model"]
    device = _state["device"]

    arr = np.array(req.landmarks, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != NUM_FEAT:
        raise HTTPException(
            status_code=422,
            detail=f"landmarks harus berukuran (T, {NUM_FEAT}), diterima {arr.shape}",
        )

    T = arr.shape[0]
    if T == 0:
        raise HTTPException(status_code=422, detail="landmarks tidak boleh kosong.")

    has_hand = req.has_hand if req.has_hand else [True] * T
    if len(has_hand) != T:
        raise HTTPException(
            status_code=422,
            detail=f"Panjang has_hand ({len(has_hand)}) harus sama dengan jumlah frame ({T}).",
        )

    frames = [arr[i] for i in range(T)]
    seq = sample_frames(frames, has_hand)
    if seq is None:
        raise HTTPException(status_code=422, detail="Gagal membuat sekuens dari landmarks.")

    t0 = time.perf_counter()
    seq_norm = normalize_sequence(seq)
    predictions = run_inference(seq_norm, model, device, top_k=req.top_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    return PredictResponse(
        predicted=predictions[0][0],
        confidence=round(predictions[0][1], 4),
        top_k=[Prediction(label=l, confidence=round(c, 4)) for l, c in predictions],
        inference_time_ms=round(elapsed_ms, 2),
    )


@app.post("/predict/video", response_model=PredictResponse, tags=["Prediksi"])
async def predict_video(
    file: UploadFile = File(..., description="File video (mp4, avi, mov, mkv)"),
    top_k: int = 3,
):
    """
    Prediksi gestur dari file video.

    Pipeline lengkap:
    1. Baca setiap frame video
    2. Jalankan MediaPipe Holistic untuk ekstraksi landmark
    3. Lakukan uniform sampling / padding ke 16 frame
    4. Normalisasi sekuens
    5. Inferensi dengan Skeleton Transformer

    **Ukuran file maksimum**: ~50 MB (disesuaikan konfigurasi server).
    """
    ALLOWED_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(
            status_code=415,
            detail=f"Format tidak didukung: '{ext}'. Gunakan salah satu: {sorted(ALLOWED_EXT)}",
        )

    model  = _state["model"]
    device = _state["device"]

    # Simpan video ke file sementara
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=422, detail="Tidak dapat membuka file video.")

        mp_holistic = mp.solutions.holistic
        holistic = mp_holistic.Holistic(
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3,
            model_complexity=1,
            static_image_mode=False,
        )

        raw_frames: List[np.ndarray] = []
        hand_flags: List[bool]       = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_rgb.flags.writeable = False
            results = holistic.process(img_rgb)
            feat = extract_features_from_results(results)
            if feat is not None:
                has_hand = (
                    results.left_hand_landmarks is not None
                    or results.right_hand_landmarks is not None
                )
                raw_frames.append(feat)
                hand_flags.append(has_hand)

        cap.release()
        holistic.close()

        if len(raw_frames) == 0:
            raise HTTPException(
                status_code=422,
                detail="Tidak ada pose yang terdeteksi dalam video. "
                       "Pastikan tubuh bagian atas terlihat jelas.",
            )

        seq = sample_frames(raw_frames, hand_flags)
        if seq is None:
            raise HTTPException(status_code=422, detail="Gagal membuat sekuens dari video.")

        t0 = time.perf_counter()
        seq_norm    = normalize_sequence(seq)
        predictions = run_inference(seq_norm, model, device, top_k=min(top_k, NUM_CLASSES))
        elapsed_ms  = (time.perf_counter() - t0) * 1000

    finally:
        os.unlink(tmp_path)

    return PredictResponse(
        predicted=predictions[0][0],
        confidence=round(predictions[0][1], 4),
        top_k=[Prediction(label=l, confidence=round(c, 4)) for l, c in predictions],
        inference_time_ms=round(elapsed_ms, 2),
    )
