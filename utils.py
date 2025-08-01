import cv2
import pandas as pd

def draw_bounding_box(image, x, y, w, h, color=(0, 255, 0), thickness=2):
    """
    Draws a bounding box around the detected object.
    Args:
        image: Input image.
        x, y: Top-left corner of the bounding box.
        w, h: Width and height of the bounding box.
        color: Color of the bounding box (default: green).
        thickness: Thickness of the bounding box (default: 2).
    """
    cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness)

def log_data(color, width_cm, height_cm, filename="detection_log.csv"):
    """
    Logs detected object data to a CSV file.
    Args:
        color: Detected color.
        width_cm: Width of the object in centimeters.
        height_cm: Height of the object in centimeters.
        filename: Name of the CSV file (default: detection_log.csv).
    """
    data = {"Color": [color], "Width (cm)": [width_cm], "Height (cm)": [height_cm]}
    df = pd.DataFrame(data)
    df.to_csv(filename, mode="a", index=False, header=False)

def calculate_pixel_to_cm_ratio(known_width_cm, contour):
    """
    Calculates the pixel-to-centimeter ratio using a reference object.
    Args:
        known_width_cm: Known width of the reference object in centimeters.
        contour: Contour of the reference object.
    Returns:
        pixel_to_cm_ratio: Conversion ratio from pixels to centimeters.
    """
    x, y, w, h = cv2.boundingRect(contour)
    pixel_to_cm_ratio = w / known_width_cm
    return pixel_to_cm_ratio