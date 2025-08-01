import cv2
import numpy as np
import mediapipe as mp
from color_detection import detect_color, COLOR_RANGES
from object_size import calculate_size
from utils import draw_bounding_box, log_data, calculate_pixel_to_cm_ratio 


# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils


def main():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Calibration phase
    print("Calibration: Place reference object (e.g., 5cm width card) in hand and press 'c'")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip the frame horizontally for a later selfie-view display
        frame = cv2.flip(frame, 1)

        # Convert the frame to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        # Draw hand landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cv2.imshow("Calibration", frame)
        if cv2.waitKey(1) & 0xFF == ord('c'):
            break

    # Find reference object using edge detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 100)
    
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("Error: No reference object found!")
        return

    # Calculate pixel-to-cm ratio
    ref_contour = max(contours, key=cv2.contourArea)
    known_width_cm = 5.0  # Change this to your reference object's actual width
    pixel_to_cm_ratio = calculate_pixel_to_cm_ratio(known_width_cm, ref_contour)
    print(f"Calibration complete: 1cm = {pixel_to_cm_ratio:.2f} pixels")

    # Main detection loop
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip the frame horizontally for a later selfie-view display
        frame = cv2.flip(frame, 1)

        # Convert the frame to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Get hand bounding box
                h, w, _ = frame.shape
                x_min = min([landmark.x for landmark in hand_landmarks.landmark]) * w
                y_min = min([landmark.y for landmark in hand_landmarks.landmark]) * h
                x_max = max([landmark.x for landmark in hand_landmarks.landmark]) * w
                y_max = max([landmark.y for landmark in hand_landmarks.landmark]) * h

                # Expand the bounding box slightly
                padding = 50
                x_min = max(0, int(x_min) - padding)
                y_min = max(0, int(y_min) - padding)
                x_max = min(w, int(x_max) + padding)
                y_max = min(h, int(y_max) + padding)

                # Crop the hand region
                hand_roi = frame[y_min:y_max, x_min:x_max]

                # Perform object detection in the hand ROI
                hsv_roi = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2HSV)
                
                for color_name in COLOR_RANGES.keys():
                    mask = detect_color(hsv_roi, color_name)
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    for contour in contours:
                        if cv2.contourArea(contour) < 500:  # Noise threshold
                            continue

                        # Calculate dimensions in cm
                        width_cm, height_cm = calculate_size(contour, pixel_to_cm_ratio)

                        # Draw rotated rectangle
                        rect = cv2.minAreaRect(contour)
                        box = cv2.boxPoints(rect)
                        box = np.intp(box)  # Use np.intp instead of np.int0
                        box[:, 0] += x_min  # Adjust coordinates to the full frame
                        box[:, 1] += y_min
                        cv2.drawContours(frame, [box], 0, (0, 255, 0), 2)

                        # Display text with proper formatting
                        text = f"{color_name}: {width_cm:.2f}x{height_cm:.2f}cm"
                        cv2.putText(frame, text, (int(rect[0][0] + x_min), int(rect[0][1] + y_min - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                        # Log data to CSV
                        log_data(color_name, width_cm, height_cm)

        cv2.imshow("Real-Time Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()