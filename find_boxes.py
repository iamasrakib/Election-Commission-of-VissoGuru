import cv2
import numpy as np

img = cv2.imread('Ballot-pad.jpeg')
h, w, c = img.shape

# Convert to HSV
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Define range for green color
lower_green = np.array([35, 40, 40])
upper_green = np.array([85, 255, 255])

# Threshold the HSV image to get only green colors in the top 15% of the image
top_h = int(h * 0.15)
mask = cv2.inRange(hsv[:top_h, :], lower_green, upper_green)

# Find green contours
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"Found {len(contours)} green contours in the top section.")
for idx, cnt in enumerate(contours):
    x, y, bw, bh = cv2.boundingRect(cnt)
    print(f"Green contour {idx}: x={x}, y={y}, w={bw}, h={bh}")
