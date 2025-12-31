import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os

# Path to the hand landmarker model
model_path = os.path.join(os.path.dirname(__file__), '..', 'hand_landmarker.task')

# Create hand landmarker options
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5
)

# Create the hand landmarker
detector = vision.HandLandmarker.create_from_options(options)

# Landmark IDs for finger tips
tip_ids = [4, 8, 12, 16, 20]

cap = cv2.VideoCapture(0)
print("Starting Camera... Press 'q' to quit.")

while True:
    success, img = cap.read()
    
    if not success:
        continue

    
    h, w, c = img.shape
    
    # Convert to RGB for MediaPipe
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)
    
    # Detect hands
    results = detector.detect(mp_image)
    
    lm_list = []
    if results.hand_landmarks:
        for hand_landmarks in results.hand_landmarks:
            # Draw landmarks
            for idx, landmark in enumerate(hand_landmarks):
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(img, (cx, cy), 10, (0, 0, 255), cv2.FILLED)
                lm_list.append([idx, cx, cy])
            
            # Draw connections
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
                (0, 5), (5, 6), (6, 7), (7, 8),  # Index
                (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
                (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
                (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
                (5, 9), (9, 13), (13, 17)  # Palm
            ]
            for connection in connections:
                start_idx, end_idx = connection
                start = hand_landmarks[start_idx]
                end = hand_landmarks[end_idx]
                start_point = (int(start.x * w), int(start.y * h))
                end_point = (int(end.x * w), int(end.y * h))
                cv2.line(img, start_point, end_point, (0, 255, 0), 2)
    
    # Count fingers if hand is detected
    if len(lm_list) != 0:
        fingers = []
        
        # Thumb (special case - check x-coordinate against thumb base)
        # Compare thumb tip (4) with thumb MCP joint (2) for better accuracy
        if lm_list[tip_ids[0]][1] > lm_list[2][1]:
            fingers.append(1)
        else:
            fingers.append(0)
        
        # Other 4 fingers (check y-coordinate)
        for id in range(1, 5):
            if lm_list[tip_ids[id]][2] < lm_list[tip_ids[id] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)
        
        total_fingers = fingers.count(1)
        
        # Display finger count
        cv2.rectangle(img, (20, 20), (170, 100), (0, 255, 0), cv2.FILLED)
        cv2.putText(img, str(total_fingers), (45, 85), cv2.FONT_HERSHEY_PLAIN,
                    5, (255, 0, 0), 10)

    cv2.imshow("Finger Counter", img)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
