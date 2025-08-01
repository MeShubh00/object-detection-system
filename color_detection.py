import cv2
import numpy as np

# Expanded color ranges (HSV format)
COLOR_RANGES = {
    # Red (two ranges to cover 0-10 and 160-180)
    "Red": [
        [[0, 100, 100], [10, 255, 255]],
        [[160, 100, 100], [179, 255, 255]]
    ],
    "Blue": [[100, 100, 100], [140, 255, 255]],
    "Green": [[40, 100, 100], [80, 255, 255]],
    "Yellow": [[20, 100, 100], [40, 255, 255]]
}

def detect_color(hsv_image, color_name):
    mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    
    # Get color ranges
    color_ranges = COLOR_RANGES[color_name]
    
    # Handle multi-range colors (e.g., Red)
    if isinstance(color_ranges[0][0], list):
        for lower, upper in color_ranges:
            lower = np.array(lower)
            upper = np.array(upper)
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv_image, lower, upper))
    else:
        lower = np.array(color_ranges[0])
        upper = np.array(color_ranges[1])
        mask = cv2.inRange(hsv_image, lower, upper)
    
    # Reduce noise
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=2)
    
    return mask