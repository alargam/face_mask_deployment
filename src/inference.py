# inference_strong.py
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import argparse

# Paths
model_path = "face_mask_model_strong.h5"
images_folder = "images"
output_folder = ""
# Load model
model = load_model(model_path)
print("Model loaded successfully.")

# Load OpenCV face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Predict function
def predict_mask(img):
    faces = face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5)
    results = []
    for (x, y, w, h) in faces:
        face_img = img[y:y+h, x:x+w]
        face_resized = cv2.resize(face_img, (128,128)) / 255.0
        face_input = np.reshape(face_resized, (1,128,128,3))
        probs = model.predict(face_input, verbose=0)[0]
        mask_prob = probs[1] * 100
        no_mask_prob = probs[0] * 100
        label = "Mask" if mask_prob > no_mask_prob else "No Mask"
        results.append((x, y, w, h, label, mask_prob, no_mask_prob))
    return results

# Predict images in folder
def predict_folder(folder_path, save_results=False):
    if save_results and not os.path.exists(output_folder):
        os.makedirs(output_folder)
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            if img is None:
                print(f"{filename} --> Cannot read image")
                continue
            faces = predict_mask(img)
            if not faces:
                print(f"{filename} --> No face detected")
                continue
            for (x, y, w, h, label, mask_prob, no_mask_prob) in faces:
                text = f"{label} ({mask_prob:.1f}%)"
                cv2.rectangle(img, (x, y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(img, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            print(f"{filename} --> {', '.join([f'{l} ({p:.1f}%)' for (_,_,_,_,l,p,_) in faces])}")
            if save_results:
                save_path = os.path.join(output_folder, filename)
                cv2.imwrite(save_path, img)

# Live camera prediction
def predict_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        faces = predict_mask(frame)
        for (x, y, w, h, label, mask_prob, _) in faces:
            text = f"{label} ({mask_prob:.1f}%)"
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.imshow("Face Mask Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

# Command line args
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face Mask Detection with Probability and Face Detection")
    parser.add_argument("--camera", action="store_true", help="Use webcam for live detection")
    parser.add_argument("--folder", type=str, default=images_folder, help="Folder containing images")
    parser.add_argument("--save", action="store_true", help="Save results with labels")
    args = parser.parse_args()

    if args.camera:
        predict_camera()
    else:
        predict_folder(args.folder, save_results=args.save)