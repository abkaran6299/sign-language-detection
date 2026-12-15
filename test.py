import math
import os
import threading
import cv2
import numpy as np
import pyttsx3
import tensorflow as tf
from cvzone.HandTrackingModule import HandDetector

# Initialize webcam and hand detector (detects 1 hand)
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

# Load TFLite model and labels from the Model folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
tflite_path = os.path.join(BASE_DIR, "Model", "model_unquant.tflite")
labels_path = os.path.join(BASE_DIR, "Model", "labels.txt")

interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

offset = 20
imgSize = 300

# Read class names automatically from labels.txt (e.g., "0 Hello" -> "Hello")
labels = []
with open(labels_path, "r") as f:
    for line in f:
        parts = line.strip().split(" ", 1)
        labels.append(parts[1] if len(parts) > 1 else parts[0])

# Track last spoken sign so voice does not repeat continuously
last_spoken = ""
is_speaking = False

def speak_text(text):
    global is_speaking
    is_speaking = True
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)  # Speaking speed
        engine.say(text)
        engine.runAndWait()
    finally:
        is_speaking = False

while True:
    success, img = cap.read()
    if not success:
        break

    imgOutput = img.copy()
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        x, y, w, h = hand["bbox"]

        h_img, w_img, _ = img.shape
        y1 = max(0, y - offset)
        y2 = min(h_img, y + h + offset)
        x1 = max(0, x - offset)
        x2 = min(w_img, x + w + offset)

        imgCrop = img[y1:y2, x1:x2]
        crop_h, crop_w = imgCrop.shape[:2]

        if crop_h > 0 and crop_w > 0:
            imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
            aspectRatio = crop_h / crop_w

            if aspectRatio > 1:
                k = imgSize / crop_h
                wCal = max(1, min(imgSize, math.ceil(k * crop_w)))
                imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                wGap = (imgSize - wCal) // 2
                imgWhite[:, wGap : wGap + wCal] = imgResize
            else:
                k = imgSize / crop_w
                hCal = max(1, min(imgSize, math.ceil(k * crop_h)))
                imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                hGap = (imgSize - hCal) // 2
                imgWhite[hGap : hGap + hCal, :] = imgResize

            # Prepare image for TFLite model (224x224, normalized between -1 and 1)
            imgInput = cv2.resize(imgWhite, (224, 224))
            imgInput = (np.asarray(imgInput, dtype=np.float32) / 127.5) - 1.0
            imgInput = np.expand_dims(imgInput, axis=0)

            # Run prediction
            interpreter.set_tensor(input_details[0]["index"], imgInput)
            interpreter.invoke()
            prediction = interpreter.get_tensor(output_details[0]["index"])[0]

            index = int(np.argmax(prediction))
            confidence = float(prediction[index])
            detected_sign = labels[index]

            # Show and speak only when confidence is above 80%
            if confidence > 0.80:
                display_text = f"{detected_sign} ({int(confidence * 100)}%)"

                if detected_sign != last_spoken and not is_speaking:
                    last_spoken = detected_sign
                    threading.Thread(target=speak_text, args=(detected_sign,), daemon=True).start()
            else:
                display_text = "Detecting..."

            # Draw bounding box and label on output window
            cv2.rectangle(imgOutput, (x1, y1 - 50), (x1 + 260, y1), (255, 0, 255), cv2.FILLED)
            cv2.putText(imgOutput, display_text, (x1 + 10, y1 - 12), cv2.FONT_HERSHEY_COMPLEX, 1.0, (255, 255, 255), 2)
            cv2.rectangle(imgOutput, (x1, y1), (x2, y2), (255, 0, 255), 3)
    else:
        # Reset when hand is removed so the same sign can be spoken again next time
        last_spoken = ""

    cv2.imshow("Sign Language Detection", imgOutput)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
