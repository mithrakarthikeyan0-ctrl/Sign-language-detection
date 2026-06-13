import os
import cv2
import time
import string
DATA_DIR = './data'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)
labels = list(string.ascii_uppercase) 
folder_name = input("Enter the name of the new folder for this dataset: ").strip()
lang_data_dir = os.path.join(DATA_DIR, folder_name)
if not os.path.exists(lang_data_dir):
    os.makedirs(lang_data_dir)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

print("Camera opened successfully.")
cap.set(3, 640)  
cap.set(4, 480)
for label in labels:
    class_dir = os.path.join(lang_data_dir, label)
    if not os.path.exists(class_dir):
        os.makedirs(class_dir)

    print(f"Preparing to collect data for class {label}. Press 'Q' to start!")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture image.")
            break
        message = f'Press "Q" to start data collection for class {label}'
        cv2.putText(frame, message, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow('frame', frame)

        if cv2.waitKey(1) == ord('q'):
            print(f"Starting data collection for class {label}")
            break

    counter = 0
    dataset_size = 500  
    while counter < dataset_size:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture image.")
            break
        cv2.imshow('frame', frame)
        image_path = os.path.join(class_dir, f'{counter}.jpg')
        cv2.imwrite(image_path, frame)

        print(f"Captured image {counter+1} for class {label}")
        counter += 1
        if cv2.waitKey(1) == ord('q'):
            print(f"Early exit from data collection for class {label}.")
            break

    print(f"Completed data collection for class {label}.")
    time.sleep(2) 

cap.release()
cv2.destroyAllWindows()
print("Data collection complete.")
