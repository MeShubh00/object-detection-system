import cv2

def calculate_size(contour, pixel_to_cm_ratio):
    """
    Calculates the width and height of a detected object in centimeters.
    Args:
        contour: Contour of the detected object.
        pixel_to_cm_ratio: Conversion ratio from pixels to centimeters.
    Returns:
        width_cm, height_cm: Size of the object in centimeters.
    """
    rect = cv2.minAreaRect(contour)
    width_px = rect[1][0]
    height_px = rect[1][1]
    
    # Ensure width is always larger than height
    width_px, height_px = max(width_px, height_px), min(width_px, height_px)
    
    width_cm = width_px / pixel_to_cm_ratio
    height_cm = height_px / pixel_to_cm_ratio
    return round(width_cm, 2), round(height_cm, 2)