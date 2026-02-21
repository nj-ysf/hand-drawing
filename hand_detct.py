
import cv2
import mediapipe as mp

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Finger tip landmark IDs
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]


def count_fingers(hand_landmarks, handedness):
    """Count raised fingers based on landmark positions."""
    fingers_up = []

    # Thumb: compare tip (4) with IP joint (3), considering hand orientation
    if handedness == "Right":
        fingers_up.append(
            hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x
        )
    else:
        fingers_up.append(
            hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x
        )

    # Other fingers: tip y < PIP joint y means finger is up
    for tip_id in FINGER_TIPS[1:]:
        fingers_up.append(
            hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[tip_id - 2].y
        )

    return fingers_up


def draw_hand_info(frame, hand_landmarks, handedness_label, fingers_up, hand_index):
    """Draw hand information on the frame."""
    h, w, _ = frame.shape

    # Get wrist position for text placement
    wrist = hand_landmarks.landmark[0]
    cx, cy = int(wrist.x * w), int(wrist.y * h)

    # Background box for text
    count = sum(fingers_up)
    offset_y = hand_index * 160

    # Draw finger status
    for i, (name, is_up) in enumerate(zip(FINGER_NAMES, fingers_up)):
        color = (0, 255, 0) if is_up else (0, 0, 255)
        status = "UP" if is_up else "DOWN"
        cv2.putText(
            frame,
            f"{name}: {status}",
            (10, 30 + offset_y + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    # Draw hand label and finger count near wrist
    cv2.putText(
        frame,
        f"{handedness_label} Hand",
        (cx - 40, cy - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        f"Fingers: {count}",
        (cx - 40, cy + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2,
    )


def main():
    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Hand Detection Started. Press 'q' to quit.")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ) as hands:

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Failed to read frame.")
                break

            # Flip for mirror effect
            frame = cv2.flip(frame, 1)

            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            # Draw FPS and instructions
            cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            if results.multi_hand_landmarks:
                for i, (hand_landmarks, handedness) in enumerate(
                    zip(results.multi_hand_landmarks, results.multi_handedness)
                ):
                    # Draw hand skeleton
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )

                    # Get handedness label
                    label = handedness.classification[0].label

                    # Count fingers
                    fingers_up = count_fingers(hand_landmarks, label)

                    # Draw info
                    draw_hand_info(frame, hand_landmarks, label, fingers_up, i)
            else:
                cv2.putText(
                    frame,
                    "No hands detected",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 165, 255),
                    2,
                )

            cv2.imshow("Hand Detection - OpenCV & MediaPipe", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Hand Detection Stopped.")


if __name__ == "__main__":
    main()