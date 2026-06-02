"""
Real-time BISINDO recognition menggunakan Skeleton Transformer.

Siklus prediksi:
  [KUMPUL 5 detik] -> [PREDIKSI] -> [TAHAN 5 detik] -> [KUMPUL 5 detik] -> ...

Kontrol keyboard:
  Q / ESC  : keluar
  R        : restart siklus
  SPACE    : pause / resume
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
import time
import os

# ── Konfigurasi ────────────────────────────────────────────────────────────
SCRIPT_DIR     = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH      = os.path.join(SCRIPT_DIR, 'best_skeleton.pth')
NUM_FRAMES     = 16
NUM_FEAT       = 225
COLLECT_SEC    = 5     # durasi kumpul gestur (detik)
HOLD_SEC       = 3    # durasi tahan hasil prediksi (detik)

CLASSES = [
    'air',        'bagaimana', 'belajar',     'berangkat', 'cari',
    'datang',     'dengar',    'dimana',      'hijau',     'merah',
    'kapan',      'keluarga',  'kuning',      'lagi',      'maaf',
    'makan',      'mengapa',   'motor',       'rumah',     'saya',
    'siapa',      'teman',     'terimakasih', 'tuli',
]
NUM_CLASSES = len(CLASSES)

# ── Model ──────────────────────────────────────────────────────────────────
class LearnablePE(nn.Module):
    def __init__(self, d_model, max_len=100, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.pe = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pe, std=0.02)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class SkeletonTransformer(nn.Module):
    def __init__(self, input_dim=225, d_model=128, nhead=4,
                 num_layers=3, dim_ff=512, num_classes=24, dropout=0.3):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model)
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pos_enc = LearnablePE(d_model, max_len=NUM_FRAMES + 1, dropout=dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm       = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x):
        B   = x.size(0)
        x   = self.input_proj(x)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)
        x   = self.pos_enc(x)
        x   = self.transformer(x)
        return self.classifier(self.norm(x[:, 0]))


# ── Normalisasi landmark ────────────────────────────────────────────────────
# PENTING: harus IDENTIK dengan extract_landmarks.py yang dipakai saat training.
#   - Shoulder width dihitung di 2D (xy saja), bukan 3D
#   - Hanya x dan y yang dinormalisasi; z dibiarkan mentah
#   - Frame tanpa bahu → fallback standardisasi global (mean/std per frame)
def normalize_sequence(seq):
    """
    Identik dengan extract_landmarks.normalize_sequence().
    Input : (T, 225) float32 — raw flatten pose+lhand+rhand
    Output: (T, 225) float32 — xy normalized rel bahu, z mentah
    """
    T    = seq.shape[0]
    seq3 = seq.reshape(T, 75, 3).copy()

    ls = seq3[:, 11, :2]                                            # (T,2) bahu kiri xy
    rs = seq3[:, 12, :2]                                            # (T,2) bahu kanan xy
    center = (ls + rs) / 2                                          # (T,2)
    scale  = np.linalg.norm(ls - rs, axis=1, keepdims=True) + 1e-6  # (T,1)

    seq3[:, :, 0] = (seq3[:, :, 0] - center[:, 0:1]) / scale
    seq3[:, :, 1] = (seq3[:, :, 1] - center[:, 1:2]) / scale
    # z DIBIARKAN MENTAH — sama dengan training

    # Frame tanpa bahu → fallback standardisasi global
    shoulder_ok = (np.abs(ls) + np.abs(rs)).sum(axis=1) > 1e-3
    bad = ~shoulder_ok
    if bad.any():
        raw_bad = seq[bad]
        mu = raw_bad.mean(axis=1, keepdims=True)
        sd = raw_bad.std(axis=1, keepdims=True) + 1e-6
        seq3[bad] = ((raw_bad - mu) / sd).reshape(-1, 75, 3)

    return seq3.reshape(T, 225).astype(np.float32)


def extract_raw_features(results):
    """
    Ambil landmark mentah (belum dinormalisasi) — flatten (225,).
    Normalisasi dilakukan per-sekuens setelah buffer 16 frame siap,
    karena training menormalisasi per-sekuens, bukan per-frame.
    """
    if results.pose_landmarks is None:
        return None
    pose = np.array([[lm.x, lm.y, lm.z]
                     for lm in results.pose_landmarks.landmark], dtype=np.float32)
    left = (np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark],
                     dtype=np.float32)
            if results.left_hand_landmarks else np.zeros((21, 3), dtype=np.float32))
    right = (np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark],
                      dtype=np.float32)
             if results.right_hand_landmarks else np.zeros((21, 3), dtype=np.float32))
    return np.concatenate([pose.flatten(), left.flatten(), right.flatten()]).astype(np.float32)


# ── Helper UI ──────────────────────────────────────────────────────────────
def draw_text_bg(img, text, pos, font_scale=0.6, color=(255, 255, 255),
                 bg_color=(0, 0, 0), thickness=1, padding=5):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(img, (x - padding, y - th - padding),
                  (x + tw + padding, y + padding), bg_color, -1)
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def draw_progress_bar(img, pct, x, y, w=300, h=22, color=(0, 200, 120), label=''):
    cv2.rectangle(img, (x, y), (x + w, y + h), (50, 50, 50), -1)
    fill = int(w * max(0.0, min(1.0, pct)))
    if fill > 0:
        cv2.rectangle(img, (x, y), (x + fill, y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (120, 120, 120), 1)
    if label:
        draw_text_bg(img, label, (x + w + 8, y + h - 3),
                     font_scale=0.5, color=(220, 220, 220), bg_color=(30, 30, 30))


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device : {device}')

    print(f'Memuat model: {CKPT_PATH}')
    model = SkeletonTransformer(
        input_dim=NUM_FEAT, d_model=128, nhead=4,
        num_layers=3, dim_ff=512, num_classes=NUM_CLASSES, dropout=0.3
    ).to(device)
    state = torch.load(CKPT_PATH, map_location=device)
    if isinstance(state, dict) and 'model_state_dict' in state:
        model.load_state_dict(state['model_state_dict'])
    else:
        model.load_state_dict(state)
    model.eval()
    print('Model siap.')

    mp_holistic = mp.solutions.holistic
    mp_drawing  = mp.solutions.drawing_utils
    mp_styles   = mp.solutions.drawing_styles
    holistic = mp_holistic.Holistic(
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3,
        model_complexity=1
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('ERROR: Kamera tidak ditemukan.')
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # ── State machine: 'collect' | 'hold' ─────────────────────────────────
    STATE           = 'collect'
    phase_start     = time.time()
    collected_all   = []   # (feat, has_hand) semua frame
    pred_label      = ''
    pred_conf       = 0.0
    top3            = []   # [(label, conf), ...] top-3 prediksi
    paused          = False
    fps_times       = []

    print('Q/ESC:Keluar | R:Restart siklus | SPACE:Pause')

    while True:
        ret, frame = cap.read()
        if not ret:
            print('Frame tidak terbaca.')
            break

        now = time.time()
        fps_times = [t for t in fps_times if now - t < 1.0]
        fps_times.append(now)
        fps = len(fps_times)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        if key == ord('r'):
            STATE         = 'collect'
            phase_start   = now
            collected_all = []
            pred_label    = ''
            pred_conf     = 0.0
        if key == ord(' '):
            paused = not paused
            if not paused:
                phase_start = now - elapsed

        if paused:
            draw_text_bg(frame, 'PAUSED  tekan SPACE untuk lanjut',
                         (20, 50), font_scale=0.9,
                         color=(0, 200, 255), bg_color=(0, 0, 0))
            cv2.imshow('BISINDO Real-Time (Skeleton)', frame)
            continue

        elapsed = now - phase_start

        # MediaPipe
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_rgb.flags.writeable = False
        results = holistic.process(img_rgb)
        img_rgb.flags.writeable = True

        # Skeleton overlay
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
        )
        mp_drawing.draw_landmarks(
            frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(121, 22, 76),  thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2),
        )
        mp_drawing.draw_landmarks(
            frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
        )

        h, w = frame.shape[:2]

        # ── FASE COLLECT ───────────────────────────────────────────────────
        if STATE == 'collect':
            feat     = extract_raw_features(results)
            has_hand = (results.left_hand_landmarks is not None or
                        results.right_hand_landmarks is not None)
            if feat is not None:
                collected_all.append((feat, has_hand))

            n_total = len(collected_all)
            n_hand  = sum(1 for _, h in collected_all if h)
            sisa    = max(0.0, COLLECT_SEC - elapsed)
            pct     = min(1.0, elapsed / COLLECT_SEC)

            if elapsed >= COLLECT_SEC:
                seq          = None
                window_info  = ''

                if n_total >= NUM_FRAMES:
                    # Sampling merata dari semua frame — prioritas frame dengan tangan
                    hand_all = [f for f, h in collected_all if h]
                    src      = hand_all if len(hand_all) >= NUM_FRAMES else [f for f, _ in collected_all]

                    idx = np.linspace(0, len(src) - 1, NUM_FRAMES, dtype=int)
                    seq = np.stack([src[i] for i in idx], axis=0)
                    window_info = f'total={n_total} tangan={len(hand_all)}'

                elif n_total > 0:
                    src = [f for f, _ in collected_all]
                    pad = [src[-1]] * (NUM_FRAMES - len(src))
                    seq = np.stack(src + pad, axis=0)
                    window_info = f'padded {n_total}→{NUM_FRAMES}'

                if seq is not None:
                    # PENTING: normalisasi per-sekuens — IDENTIK dengan training
                    seq_norm = normalize_sequence(seq)
                    x = torch.from_numpy(seq_norm).unsqueeze(0).to(device)
                    with torch.no_grad():
                        probs = torch.softmax(model(x), dim=1)[0]
                    top3_idx  = probs.topk(3).indices.tolist()
                    top3_conf = probs.topk(3).values.tolist()
                    top3      = [(CLASSES[i], c) for i, c in zip(top3_idx, top3_conf)]
                    pred_label, pred_conf = top3[0]
                    t3_str = '  |  '.join(f'{l} {c*100:.0f}%' for l, c in top3)
                    print(f'Top3: {t3_str}  [{window_info}]')
                else:
                    pred_label = 'Pose tidak terdeteksi'
                    pred_conf  = 0.0
                    top3       = []

                STATE         = 'hold'
                phase_start   = now
                collected_all = []

            # UI fase collect
            cv2.rectangle(frame, (0, 0), (460, 100), (20, 20, 20), -1)
            draw_text_bg(frame, 'BISINDO Real-Time  [Rekam Gestur]',
                         (10, 28), font_scale=0.65,
                         color=(0, 220, 255), bg_color=(20, 20, 20))
            draw_text_bg(frame, f'Lakukan gestur ...  {sisa:.1f}s',
                         (10, 65), font_scale=0.9,
                         color=(255, 220, 80), bg_color=(20, 20, 20), thickness=2)
            draw_progress_bar(frame, pct, 10, 78, w=300, h=18,
                              color=(0, 200, 120),
                              label=f'{n_hand} tangan/{n_total}')

            pose_ok = results.pose_landmarks is not None
            draw_text_bg(frame, 'Pose OK' if pose_ok else 'Pose Tidak Terdeteksi',
                         (10, h - 15), font_scale=0.55,
                         color=(0, 200, 80) if pose_ok else (0, 60, 220),
                         bg_color=(20, 20, 20))

            # Debug posisi tangan relatif wajah (pojok kanan)
            if pose_ok:
                lms = results.pose_landmarks.landmark
                nose   = np.array([lms[0].x,  lms[0].y])
                mouth  = np.array([(lms[9].x + lms[10].x)/2, (lms[9].y + lms[10].y)/2])
                sh_mid = np.array([(lms[11].x + lms[12].x)/2,
                                   (lms[11].y + lms[12].y)/2])
                sh_w   = np.linalg.norm([lms[11].x - lms[12].x,
                                         lms[11].y - lms[12].y]) + 1e-6

                for side, lm_idx, color in [('L', 15, (121, 44, 250)),
                                            ('R', 16, (245, 117, 66))]:
                    wr = np.array([lms[lm_idx].x, lms[lm_idx].y])
                    dy_nose  = (wr[1] - nose[1])  / sh_w   # + = di bawah hidung
                    dy_mouth = (wr[1] - mouth[1]) / sh_w   # + = di bawah mulut
                    dy_sh    = (wr[1] - sh_mid[1])/ sh_w   # + = di bawah bahu

                    if   dy_nose  < -0.3: pos = 'atas kepala'
                    elif dy_mouth < -0.1: pos = 'depan muka'
                    elif dy_mouth <  0.2: pos = 'depan mulut/dagu'
                    elif dy_sh    < -0.2: pos = 'depan dada'
                    else:                 pos = 'bawah bahu'

                    y_txt = h - 55 if side == 'L' else h - 35
                    draw_text_bg(frame, f'{side}: {pos}  ({dy_mouth:+.2f})',
                                 (w - 300, y_txt), font_scale=0.45,
                                 color=color, bg_color=(20, 20, 20))

        # ── FASE HOLD ──────────────────────────────────────────────────────
        else:
            sisa = max(0.0, HOLD_SEC - elapsed)
            pct  = 1.0 - min(1.0, elapsed / HOLD_SEC)

            if elapsed >= HOLD_SEC:
                STATE       = 'collect'
                phase_start = now

            conf_color = (0, 255, 100) if pred_conf >= 0.6 else (0, 180, 255)

            cv2.rectangle(frame, (0, 0), (520, 185), (20, 20, 20), -1)
            draw_text_bg(frame, 'BISINDO Real-Time  [Hasil Prediksi]',
                         (10, 28), font_scale=0.65,
                         color=(0, 220, 255), bg_color=(20, 20, 20))
            draw_text_bg(frame, pred_label,
                         (10, 82), font_scale=1.6,
                         color=conf_color, bg_color=(20, 20, 20), thickness=3)
            draw_text_bg(frame, f'Confidence: {pred_conf*100:.1f}%',
                         (10, 108), font_scale=0.6,
                         color=(200, 200, 200), bg_color=(20, 20, 20))
            draw_progress_bar(frame, pct, 10, 118, w=300, h=12,
                              color=(80, 160, 255), label=f'{sisa:.1f}s')
            # Top-3 kandidat
            for rank, (lbl, cf) in enumerate(top3):
                y_pos  = 142 + rank * 16
                color2 = (0, 255, 100) if rank == 0 else (160, 160, 160)
                draw_text_bg(frame, f'#{rank+1} {lbl}  {cf*100:.0f}%',
                             (10, y_pos), font_scale=0.5,
                             color=color2, bg_color=(20, 20, 20))

        # FPS pojok kanan atas
        draw_text_bg(frame, f'FPS: {fps}', (w - 110, 28),
                     font_scale=0.55, color=(200, 200, 200), bg_color=(0, 0, 0))
        draw_text_bg(frame, 'Q:Keluar  R:Reset  SPACE:Pause',
                     (w - 300, h - 15), font_scale=0.45,
                     color=(180, 180, 180), bg_color=(20, 20, 20))

        cv2.imshow('BISINDO Real-Time (Skeleton)', frame)

    cap.release()
    holistic.close()
    cv2.destroyAllWindows()
    print('Selesai.')


if __name__ == '__main__':
    main()
