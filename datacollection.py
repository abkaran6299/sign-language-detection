import math
import os
import time
import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector

# Initialize webcam and hand detector (detects maximum 1 hand at a time)
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

# Set padding offset, output white image size (300x300), and image counter
offset = 20
imgSize = 300
counter = 0

# Define the output folder path and create it automatically if it does not exist
folder = "Data/Okay"
os.makedirs(folder, exist_ok=True)

# Pairs of landmark indices to draw lines connecting the 21 hand joints
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky finger
    (0, 17)                                # Palm base
]

while True:
  # Read a frame from the webcam
  success, img = cap.read()
  if not success:
    break

  # Detect hands and draw default landmarks on the frame
  hands, img = detector.findHands(img, draw=True)
  imgWhite = None

  if hands:
    # Extract bounding box and 21 landmark coordinates for the first detected hand
    hand = hands[0]
    x, y, w, h = hand["bbox"]
    lmList = hand.get("lmList", [])

    # Manually draw white skeleton lines and red landmark dots if all 21 points are present
    if len(lmList) == 21:
      for start_idx, end_idx in HAND_CONNECTIONS:
        p1 = (int(lmList[start_idx][0]), int(lmList[start_idx][1]))
        p2 = (int(lmList[end_idx][0]), int(lmList[end_idx][1]))
        cv2.line(img, p1, p2, (255, 255, 255), 2)

      for lm in lmList:
        cv2.circle(img, (int(lm[0]), int(lm[1])), 4, (0, 0, 255), cv2.FILLED)

    # Calculate safe crop boundaries around the hand within frame dimensions
    h_img, w_img, _ = img.shape
    y1 = max(0, y - offset)
    y2 = min(h_img, y + h + offset)
    x1 = max(0, x - offset)
    x2 = min(w_img, x + w + offset)

    # Crop the hand region from the main frame
    imgCrop = img[y1:y2, x1:x2]
    crop_h, crop_w = imgCrop.shape[:2]

    if crop_h > 0 and crop_w > 0:
      # Create a blank white square canvas (300x300)
      imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
      aspectRatio = crop_h / crop_w

      if aspectRatio > 1:
        # Height is greater than width: fit height to 300 and center horizontally
        k = imgSize / crop_h
        wCal = max(1, min(imgSize, math.ceil(k * crop_w)))
        imgResize = cv2.resize(imgCrop, (wCal, imgSize))
        wGap = (imgSize - wCal) // 2
        imgWhite[:, wGap : wGap + wCal] = imgResize
      else:
        # Width is greater than or equal to height: fit width to 300 and center vertically
        k = imgSize / crop_w
        hCal = max(1, min(imgSize, math.ceil(k * crop_h)))
        imgResize = cv2.resize(imgCrop, (imgSize, hCal))
        hGap = (imgSize - hCal) // 2
        imgWhite[hGap : hGap + hCal, :] = imgResize

      # Display the cropped hand and standardized white background image
      cv2.imshow("ImageCrop", imgCrop)
      cv2.imshow("ImageWhite", imgWhite)

  # Display the main webcam feed and listen for key presses
  cv2.imshow("Image", img)
  key = cv2.waitKey(1) & 0xFF

  # Press 's' to save the processed white background image
  if key == ord("s"):
    if imgWhite is not None:
      counter += 1
      save_path = os.path.join(folder, f"Image_{time.time()}.jpg")
      cv2.imwrite(save_path, imgWhite)
      print(f"Saved {counter}: {save_path}")
    else:
      print("Hand not detected—place your hand inside the frame before pressing 's'.")
  # Press 'q' to quit the application
  elif key == ord("q"):
    break

# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
