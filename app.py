import cv2
import numpy as np
import mediapipe as mp
import shutil
import subprocess
import sys
from pathlib import Path

SOUND_FILE = Path(__file__).resolve().parent / "naruto_shadow_clones.mp3"


def play_jutsu_sound():
    """Play jutsu SFX once when the sign activates (non-blocking)."""
    if not SOUND_FILE.is_file():
        return
    path = str(SOUND_FILE)
    if sys.platform == "darwin":
        subprocess.Popen(
            ["afplay", path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return
    for cmd in (
        ["mpv", "--no-video", "--really-quiet", path],
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path],
    ):
        exe = cmd[0]
        if shutil.which(exe):
            subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return

cap = cv2.VideoCapture(0)

mp_selfie = mp.solutions.selfie_segmentation
segmentor = mp_selfie.SelfieSegmentation(model_selection=1)

mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# Smooth activation: require sign held for N frames
ACTIVATION_FRAMES = 8
DEACTIVATION_FRAMES = 12
sign_counter = 0
release_counter = 0
clones_active = False
alpha = 0.0  # fade in/out
fog_frame_counter = 0

# Cool white smoke (BGR) — only blended into the *background* layer, before clones
FOG_COLOR = np.array([198, 212, 228], dtype=np.float32)

# Temporal smoothing so fog drifts slowly instead of crawling on subjects
_fog_density_ema = None
_fog_ema_hw = (0, 0)


def build_volumetric_fog_field(h, w, t):
    """Low-frequency, resolution-normalized density; looks like haze, not a screen shader."""
    x = (np.arange(w, dtype=np.float32) / max(w, 1)) * (np.pi * 2)
    y = (np.arange(h, dtype=np.float32) / max(h, 1)) * (np.pi * 2)
    X, Y = np.meshgrid(x, y)
    p = (
        np.sin(1.0 * X + 0.7 * Y + t * 0.38)
        + 0.62 * np.sin(2.1 * X - 1.05 * Y - t * 0.48)
        + 0.38 * np.sin(1.55 * (X + Y) + t * 0.22)
    )
    k = max(5, int(min(h, w) * 0.11)) | 1
    p = cv2.GaussianBlur(p.astype(np.float32), (k, k), 0)
    pmin, pmax = float(p.min()), float(p.max())
    return np.clip((p - pmin) / (pmax - pmin + 1e-6), 0.0, 1.0)


def apply_fog_to_background(background_bgr, bg_mask_uint8, alpha, t):
    """
    Mist sits in the environment (blurred BG only). Clones and you are composited
    after this, so fog does not crawl on bodies.
    """
    global _fog_density_ema, _fog_ema_hw
    if alpha <= 0.01:
        return background_bgr

    h, w = background_bgr.shape[:2]
    raw = build_volumetric_fog_field(h, w, t)
    if _fog_density_ema is None or _fog_ema_hw != (h, w):
        _fog_density_ema = raw.copy()
        _fog_ema_hw = (h, w)
    else:
        _fog_density_ema = 0.9 * _fog_density_ema + 0.1 * raw

    pat = _fog_density_ema
    # More haze toward the floor / clone line (atmospheric perspective)
    grad = np.linspace(0.2, 1.0, h, dtype=np.float32)[:, np.newaxis]
    pat = np.clip(pat * grad, 0.0, 1.0)

    strength = float(alpha) * 0.38
    m = (bg_mask_uint8.astype(np.float32) / 255.0)[..., np.newaxis]
    blend = strength * pat[..., np.newaxis] * m
    out = background_bgr.astype(np.float32) * (1.0 - blend) + FOG_COLOR.reshape(1, 1, 3) * blend
    return np.clip(out, 0, 255).astype(np.uint8)


def detect_jutsu_sign(hand_landmarks_list):
    """
    Detect the Shadow Clone hand sign:
    One hand: index finger extended, thumb touching middle finger (OK-like),
    other fingers curled — the classic 'snake' seal pose.
    We detect: index extended + thumb & middle pinched + ring & pinky curled.
    Works with 1 or 2 hands detected.
    """
    for lm in hand_landmarks_list:
        pts = lm.landmark

        index_tip = pts[8]
        index_mcp = pts[5]
        middle_tip = pts[12]
        middle_mcp = pts[9]
        ring_tip = pts[16]
        ring_mcp = pts[13]
        pinky_tip = pts[20]
        pinky_mcp = pts[17]
        thumb_tip = pts[4]

        index_extended = index_tip.y < index_mcp.y - 0.04

        thumb_mid_dist = (
            (thumb_tip.x - middle_tip.x) ** 2 + (thumb_tip.y - middle_tip.y) ** 2
        ) ** 0.5
        thumb_pinched = thumb_mid_dist < 0.10

        ring_curled = ring_tip.y > ring_mcp.y - 0.01
        pinky_curled = pinky_tip.y > pinky_mcp.y - 0.01

        if index_extended and thumb_pinched and ring_curled and pinky_curled:
            return True

    return False


def place_clone(canvas, clone_img, cx, cy):
    ch, cw = clone_img.shape[:2]
    H, W = canvas.shape[:2]
    src_x1 = max(0, -cx)
    src_y1 = max(0, -cy)
    src_x2 = min(cw, W - cx)
    src_y2 = min(ch, H - cy)
    dst_x1 = max(0, cx)
    dst_y1 = max(0, cy)
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)
    if src_x2 <= src_x1 or src_y2 <= src_y1:
        return
    crop = clone_img[src_y1:src_y2, src_x1:src_x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, cmask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    roi = canvas[dst_y1:dst_y2, dst_x1:dst_x2]
    if roi.shape[:2] != crop.shape[:2]:
        return
    bg = cv2.bitwise_and(roi, roi, mask=cv2.bitwise_not(cmask))
    fg = cv2.bitwise_and(crop, crop, mask=cmask)
    canvas[dst_y1:dst_y2, dst_x1:dst_x2] = cv2.add(bg, fg)


while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --- Segmentation ---
    seg_result = segmentor.process(rgb)
    mask = seg_result.segmentation_mask
    person_mask = (mask > 0.6).astype(np.uint8) * 255
    person = cv2.bitwise_and(frame, frame, mask=person_mask)

    bg_mask = cv2.bitwise_not(person_mask)
    background = cv2.bitwise_and(frame, frame, mask=bg_mask)
    background = cv2.GaussianBlur(background, (21, 21), 0)

    # --- Hand detection ---
    hand_result = hands_detector.process(rgb)
    sign_detected = False
    if hand_result.multi_hand_landmarks:
        sign_detected = detect_jutsu_sign(hand_result.multi_hand_landmarks)

    # --- Activation state machine ---
    was_active = clones_active
    if sign_detected:
        sign_counter += 1
        release_counter = 0
        if sign_counter >= ACTIVATION_FRAMES:
            clones_active = True
    else:
        release_counter += 1
        sign_counter = 0
        if release_counter >= DEACTIVATION_FRAMES:
            clones_active = False

    if clones_active and not was_active:
        play_jutsu_sound()

    # Smooth fade
    if clones_active:
        alpha = min(1.0, alpha + 0.12)
    else:
        alpha = max(0.0, alpha - 0.10)

    # --- Build clone output ---
    coords = cv2.findNonZero(person_mask)

    if alpha > 0.01 and coords is not None:
        x, y, bw, bh = cv2.boundingRect(coords)
        center_x = x + bw // 2

        fogged_background = apply_fog_to_background(
            background, bg_mask, alpha, fog_frame_counter * 0.022
        )
        clone_canvas = fogged_background.copy()

        rows = [
            (0.13, int(h * 0.13), 14, False),
            (0.15, int(h * 0.18), 13, True),
            (0.17, int(h * 0.24), 13, False),
            (0.20, int(h * 0.30), 12, True),
            (0.24, int(h * 0.37), 11, False),
            (0.29, int(h * 0.45), 10, True),
            (0.35, int(h * 0.54), 9, False),
            (0.43, int(h * 0.64), 8, True),
            (0.54, int(h * 0.76), 7, False),
            (0.68, int(h * 0.92), 5, True),
            (0.72, int(h * 1.02), 5, False),
            (0.78, int(h * 1.08), 4, True),
        ]

        for scale, bottom_y, num_clones, stagger in rows:
            clone_resized = cv2.resize(person, None, fx=scale, fy=scale)
            ch2, cw2 = clone_resized.shape[:2]
            slot = w // num_clones
            shift = slot // 2 if stagger else 0

            for i in range(num_clones):
                cx = shift + i * slot + (slot - cw2) // 2
                cy = bottom_y - ch2
                clone_center_x = cx + cw2 // 2
                clone_center_y = cy + ch2 // 2
                too_close_x = abs(clone_center_x - center_x) < bw * 0.45
                too_close_y = abs(clone_center_y - (y + bh // 2)) < bh * 0.45
                if scale >= 0.45 and too_close_x and too_close_y:
                    continue
                place_clone(clone_canvas, clone_resized, cx, cy)

        person_mask_3ch = cv2.merge([person_mask, person_mask, person_mask])
        clone_canvas = np.where(person_mask_3ch > 0, person, clone_canvas)

        normal_view = frame.copy()
        output = cv2.addWeighted(normal_view, 1.0 - alpha, clone_canvas, alpha, 0)
    else:
        output = frame.copy()

    fog_frame_counter += 1

    # HUD
    if clones_active:
        cv2.putText(
            output,
            "SHADOW CLONE JUTSU!",
            (w // 2 - 200, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 100, 255),
            3,
        )
    elif alpha > 0:
        cv2.putText(
            output,
            "...",
            (w // 2 - 20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 100, 255),
            2,
        )
    else:
        cv2.putText(
            output,
            "Show hand sign to activate",
            (20, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (180, 180, 180),
            1,
        )

    cv2.imshow("Shadow Clone Jutsu", output)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
