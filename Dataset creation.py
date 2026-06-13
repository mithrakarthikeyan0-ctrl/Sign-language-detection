import os
import pickle
import warnings
import mediapipe as mp
import cv2
import numpy as np
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

DATA_DIR = './data/asl'

print(f"Using data directory: {DATA_DIR}")

data = []
labels = []
expected_feature_length = 84
if not os.path.exists(DATA_DIR):
    print(f"Directory '{DATA_DIR}' does not exist.")
else:
    for dir_ in os.listdir(DATA_DIR):
        dir_path = os.path.join(DATA_DIR, dir_)
        if not os.path.isdir(dir_path):
            continue

        print(f"Processing directory: {dir_path}")
        for img_path in os.listdir(dir_path):
            img_full_path = os.path.join(dir_path, img_path)
            valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
            if not any(img_path.lower().endswith(ext) for ext in valid_extensions):
                print(f"Skipping non-image file: {img_path}")
                continue
            img = cv2.imread(img_full_path)
            if img is None:
                print(f"Failed to read image: {img_full_path}")
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            if results.multi_hand_landmarks:
                print(f"Landmarks detected in {img_full_path}")
                for hand_landmarks in results.multi_hand_landmarks:
                    x_coords = [landmark.x for landmark in hand_landmarks.landmark]
                    y_coords = [landmark.y for landmark in hand_landmarks.landmark]
                    data_aux = []
                    min_x, min_y = min(x_coords), min(y_coords)
                    for landmark in hand_landmarks.landmark:
                        data_aux.append(landmark.x - min_x) 
                        data_aux.append(landmark.y - min_y) 
                    if len(data_aux) < expected_feature_length:
                        data_aux = np.pad(data_aux, (0, expected_feature_length - len(data_aux)), mode='constant')
                    elif len(data_aux) > expected_feature_length:
                        data_aux = data_aux[:expected_feature_length]
                    labels.append(dir_) 
                    data.append(data_aux)
    with open('data.pickle', 'wb') as f:
        pickle.dump({'data': data, 'labels': labels}, f)

    print("Data collection and saving complete.")
