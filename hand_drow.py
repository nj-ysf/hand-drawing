import cv2
import mediapipe as mp
import numpy as np
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# ─────────────────────────────────────────────
# PALETTE & BRUSH CONFIG
# ─────────────────────────────────────────────
COLORS = [
    ("Red",    (80,  80,  255)),
    ("Green",  (80,  220, 100)),
    ("Blue",   (255, 140,  60)),
    ("Yellow", (60,  230, 230)),
    ("Purple", (220,  80, 200)),
    ("White",  (240, 240, 240)),
]
BRUSH_SIZES = [4, 8, 14, 22]

# ─────────────────────────────────────────────
# GESTURE DEFINITIONS (shown in the UI)
# ─────────────────────────────────────────────
GESTURES = [
    ("☝",  "Draw"),
    ("✊",  "Clear All"),
    ("👍",  "Next Color"),
    ("🖐",  "Clear All"),
    ("🤙",  "Brush Size"),
]


def count_fingers(hand_landmarks, handedness):
    fingers_up = []
    if handedness == "Right":
        fingers_up.append(hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x)
    else:
        fingers_up.append(hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x)
    for tip_id in [8, 12, 16, 20]:
        fingers_up.append(
            hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[tip_id - 2].y
        )
    return fingers_up


def detect_gesture(fingers_up):
    count = sum(fingers_up)
    if fingers_up == [False, True, False, False, False]:
        return "draw"
    elif count == 0:
        return "clear"
    elif fingers_up == [True, False, False, False, False]:
        return "color"
    elif count == 5:
        return "clear"
    elif fingers_up == [True, False, False, False, True]:
        return "brush"
    elif fingers_up == [False, False, False, False, False]:
        return "none"
    return "idle"


# ─────────────────────────────────────────────
# DRAWING HELPERS
# ─────────────────────────────────────────────
def draw_rounded_rect(img, x, y, w, h, r, color, alpha=0.7):
    overlay = img.copy()
    cv2.rectangle(overlay, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(overlay, (x, y + r), (x + w, y + h - r), color, -1)
    for cx, cy in [(x + r, y + r), (x + w - r, y + r),
                   (x + r, y + h - r), (x + w - r, y + h - r)]:
        cv2.circle(overlay, (cx, cy), r, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def draw_ui(frame, color_idx, brush_idx, active_gesture, last_gesture_label, canvas_has_drawing):
    h, w = frame.shape[:2]
    panel_w = 200

    # ── LEFT PANEL background ──────────────────
    draw_rounded_rect(frame, 10, 10, panel_w, h - 20, 12, (20, 20, 20), alpha=0.65)

    # ── Title ──────────────────────────────────
    cv2.putText(frame, "FINGER PAINT", (22, 42),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.line(frame, (22, 52), (22 + panel_w - 24, 52), (80, 80, 80), 1)

    # ── Color swatches ─────────────────────────
    cv2.putText(frame, "COLOR", (22, 75),
                cv2.FONT_HERSHEY_DUPLEX, 0.38, (140, 140, 140), 1, cv2.LINE_AA)
    sw = 22
    for i, (name, bgr) in enumerate(COLORS):
        sx = 22 + i * (sw + 4)
        sy = 82
        cv2.rectangle(frame, (sx, sy), (sx + sw, sy + sw), bgr, -1)
        if i == color_idx:
            cv2.rectangle(frame, (sx - 2, sy - 2), (sx + sw + 2, sy + sw + 2), (255, 255, 255), 2)
    # Current color name
    cv2.putText(frame, COLORS[color_idx][0], (22, 122),
                cv2.FONT_HERSHEY_DUPLEX, 0.4, COLORS[color_idx][1], 1, cv2.LINE_AA)

    # ── Brush sizes ────────────────────────────
    cv2.putText(frame, "BRUSH", (22, 148),
                cv2.FONT_HERSHEY_DUPLEX, 0.38, (140, 140, 140), 1, cv2.LINE_AA)
    bx = 34
    for i, bs in enumerate(BRUSH_SIZES):
        by = 162 + i * 28
        col = COLORS[color_idx][1] if i == brush_idx else (70, 70, 70)
        cv2.circle(frame, (bx, by), bs // 2 + 2, col, -1)
        label = f"{bs}px"
        cv2.putText(frame, label, (bx + 20, by + 5),
                    cv2.FONT_HERSHEY_DUPLEX, 0.35,
                    (255, 255, 255) if i == brush_idx else (100, 100, 100), 1, cv2.LINE_AA)

    # ── Gestures legend ────────────────────────
    legend_y = 275
    cv2.putText(frame, "GESTURES", (22, legend_y),
                cv2.FONT_HERSHEY_DUPLEX, 0.38, (140, 140, 140), 1, cv2.LINE_AA)
    cv2.line(frame, (22, legend_y + 6), (22 + panel_w - 24, legend_y + 6), (50, 50, 50), 1)
    gesture_map = {
        "draw":  "☝  Draw",
        "clear": "✊  Clear All",
        "color": "👍  Next Color",
        "brush": "🤙  Brush Size",
        "idle":  "—  Waiting",
        "none":  "—  No hand",
    }
    g_entries = [
        ("☝", "Draw",       "draw"),
        ("✊", "Clear",      "clear"),
        ("👍", "Next Color", "color"),
        ("🤙", "Brush Size", "brush"),
    ]
    for i, (icon, label, key) in enumerate(g_entries):
        gy = legend_y + 24 + i * 22
        is_active = (active_gesture == key)
        color = COLORS[color_idx][1] if is_active else (90, 90, 90)
        prefix = "▶ " if is_active else "  "
        cv2.putText(frame, f"{prefix}{icon} {label}", (22, gy),
                    cv2.FONT_HERSHEY_DUPLEX, 0.38, color, 1, cv2.LINE_AA)

    # ── Active gesture BIG label (center top) ──
    if active_gesture in ("draw", "color", "brush", "clear"):
        labels = {
            "draw":  "DRAWING",
            "color": "COLOR CHANGED",
            "brush": "BRUSH CHANGED",
            "clear": "CLEARED",
        }
        tag = labels.get(active_gesture, "")
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)
        tx = (w - tw) // 2
        draw_rounded_rect(frame, tx - 12, h - 48, tw + 24, 36, 8, (20, 20, 20), alpha=0.75)
        cv2.putText(frame, tag, (tx, h - 24),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, COLORS[color_idx][1], 2, cv2.LINE_AA)

    # ── Keyboard hints bottom-left ─────────────
    hints = [("Q", "Quit"), ("S", "Save"), ("C", "Clear")]
    for i, (k, v) in enumerate(hints):
        hy = h - 75 + i * 22
        cv2.putText(frame, f"[{k}] {v}", (22, hy),
                    cv2.FONT_HERSHEY_DUPLEX, 0.32, (90, 90, 90), 1, cv2.LINE_AA)


def draw_cursor(frame, x, y, brush_size, color):
    cv2.circle(frame, (x, y), brush_size, color, -1)
    cv2.circle(frame, (x, y), brush_size + 4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(frame, (x, y), brush_size + 6, (0, 0, 0), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    if not ret:
        print("Cannot open webcam.")
        return

    h, w = frame.shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    color_idx = 1       # green to start
    brush_idx = 1       # medium brush
    last_x, last_y = None, None
    active_gesture = "none"

    # Debounce
    last_trigger_time = 0.0
    DEBOUNCE_SEC = 0.5

    print("🎨  Finger Paint — ready! Press Q to quit, S to save.")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.72,
        min_tracking_confidence=0.55,
    ) as hands:

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            display = frame.copy()
            gesture = "none"

            if results.multi_hand_landmarks:
                for hand_lm, handedness in zip(
                    results.multi_hand_landmarks, results.multi_handedness
                ):
                    label = handedness.classification[0].label
                    fingers_up = count_fingers(hand_lm, label)
                    gesture = detect_gesture(fingers_up)

                    # Index fingertip coords
                    tip = hand_lm.landmark[8]
                    x, y = int(tip.x * w), int(tip.y * h)

                    now = time.time()
                    can_trigger = (now - last_trigger_time) > DEBOUNCE_SEC

                    if gesture == "draw":
                        active_gesture = "draw"
                        if last_x is not None:
                            cv2.line(canvas,
                                     (last_x, last_y), (x, y),
                                     COLORS[color_idx][1],
                                     BRUSH_SIZES[brush_idx])
                        last_x, last_y = x, y

                    else:
                        last_x, last_y = None, None

                        if can_trigger:
                            if gesture == "clear":
                                canvas = np.zeros((h, w, 3), dtype=np.uint8)
                                active_gesture = "clear"
                                last_trigger_time = now

                            elif gesture == "color":
                                color_idx = (color_idx + 1) % len(COLORS)
                                active_gesture = "color"
                                last_trigger_time = now

                            elif gesture == "brush":
                                brush_idx = (brush_idx + 1) % len(BRUSH_SIZES)
                                active_gesture = "brush"
                                last_trigger_time = now

                            elif gesture == "idle":
                                active_gesture = "idle"
                        # keep showing active gesture for visual feedback even if debounced

                    # Landmarks
                    mp_drawing.draw_landmarks(
                        display, hand_lm, mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )

                    # Cursor (only show outside draw panel area)
                    if x > 220:
                        draw_cursor(display, x, y, BRUSH_SIZES[brush_idx], COLORS[color_idx][1])

            else:
                active_gesture = "none"
                last_x, last_y = None, None

            # ── Composite canvas over video ──────────
            mask = canvas.any(axis=2)
            blended = cv2.addWeighted(display, 0.35, canvas, 0.65, 0)
            display[mask] = blended[mask]

            # ── Draw UI ──────────────────────────────
            draw_ui(display, color_idx, brush_idx, active_gesture,
                    active_gesture, canvas.any())

            cv2.imshow("Finger Paint", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                fname = f"drawing_{int(time.time())}.png"
                cv2.imwrite(fname, canvas)
                print(f"💾  Saved → {fname}")
            elif key == ord("c"):
                canvas = np.zeros((h, w, 3), dtype=np.uint8)
                print("🧹  Canvas cleared")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()