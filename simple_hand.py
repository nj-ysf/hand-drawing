import mediapipe as mp
import cv2 as cv 


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

fingers = {
    'thumb': list(range(1, 5)),      # Landmarks 1-4
    'index': list(range(5, 9)),      # Landmarks 5-8
    'middle': list(range(9, 13)),    # Landmarks 9-12
    'ring': list(range(13, 17)),     # Landmarks 13-16
    'pinky': list(range(17, 21))     # Landmarks 17-20
}




video = cv.VideoCapture(0)
# Initialize the hand model
with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.5) as hands:
        
        while True:
            ret, frame = video.read()
            if not ret:
                break
            
            #media pipe  work with RGB nt BGR 
            or_frame = frame
            frame  = cv.cvtColor(frame , cv.COLOR_BGR2RGB)
                # Process a frame
            results = hands.process(frame)
                
                # Draw the results with nice styling
            if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                       
                        for finger_name, landmark_indices in fingers.items():
                            print(f"\n{finger_name.upper()} FINGER:")
                            for idx in landmark_indices:
                                lm = hand_landmarks.landmark[idx]
                                print(f"  Landmark {idx}: ({lm.x:.3f}, {lm.y:.3f})")
                        mp_drawing.draw_landmarks(
                            or_frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                            mp_drawing_styles.get_default_hand_landmarks_style(),
                            mp_drawing_styles.get_default_hand_connections_style()
                        )
            cv.imshow("hand" , or_frame)
            if cv.waitKey(25) & 0xFF == ord('q'):
                break

video.release()
cv.destroyAllWindows()
