# src/main_grounding_dino.py (Corrected Counting Logic)

import cv2
import numpy as np
import os
from sort import Sort
from groundingdino.util.inference import Model

# --- Configuration ---
# Get the project's root directory
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# GroundingDINO paths (relative to the root directory)
CONFIG_PATH = os.path.join(ROOT_DIR, "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py")
WEIGHTS_PATH = os.path.join(ROOT_DIR, "weights/groundingdino_swint_ogc.pth")
DEVICE = "cuda"

# Object to detect
TEXT_PROMPT = "golden cylinder"
BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25

# Video source (relative to the root directory)
VIDEO_PATH = os.path.join(ROOT_DIR, 'videos/vdo.mp4')  # <-- Your video file

# --- Main Application ---
# Initialize the model
grounding_dino_model = Model(model_config_path=CONFIG_PATH, model_checkpoint_path=WEIGHTS_PATH)

# Initialize the tracker
tracker = Sort()

# Video capture
cap = cv2.VideoCapture(VIDEO_PATH)

# --- Vertical Counting line ---
line_x = 300
inventory_count = 0
counted_ids = set()
previous_positions = {}

# --- NEW: Buffer for resetting counted IDs ---
# This is the distance from the line an object needs to be before it can be counted again.
# Adjust this value based on the speed and size of objects in your video.
reset_buffer = 50 

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Perform detection with GroundingDINO
    detections, phrases = grounding_dino_model.predict_with_caption(
        image=frame,
        caption=TEXT_PROMPT,
        box_threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD
    )

    # Convert detections to the format required by SORT
    detections_for_sort = []
    h, w, _ = frame.shape
    for box, score in zip(detections.xyxy, detections.confidence):
        x1, y1, x2, y2 = box
        x1, y1, x2, y2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
        detections_for_sort.append([x1, y1, x2, y2, score])

    detections_for_sort = np.array(detections_for_sort)

    # Update the tracker
    if len(detections_for_sort) > 0:
        tracked_objects = tracker.update(detections_for_sort)
    else:
        tracked_objects = []

    # Draw the vertical counting line
    cv2.line(frame, (line_x, 0), (line_x, frame.shape[0]), (0, 255, 0), 2)

    for obj in tracked_objects:
        x1, y1, x2, y2, obj_id = obj
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        # Draw bounding box and ID
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, f"ID: {int(obj_id)}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # Counting logic
        center_x = (x1 + x2) // 2

        if obj_id in previous_positions:
            prev_x = previous_positions[obj_id]

            # Check for crossing (left to right is "in")
            if prev_x < line_x and center_x >= line_x and obj_id not in counted_ids:
                inventory_count += 1
                counted_ids.add(obj_id)

            # Check for crossing (right to left is "out")
            elif prev_x > line_x and center_x <= line_x and obj_id not in counted_ids:
                inventory_count -= 1
                counted_ids.add(obj_id)

        previous_positions[obj_id] = center_x
        
        # --- NEW: Logic to remove ID from counted_ids set ---
        # If an object is in counted_ids and has moved away from the line (outside the buffer),
        # remove its ID so it can be counted again if it re-crosses.
        if obj_id in counted_ids:
            distance_from_line = abs(center_x - line_x)
            if distance_from_line > reset_buffer:
                counted_ids.remove(obj_id)

    # Display the count
    cv2.putText(frame, f"Inventory: {inventory_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("Inventory Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()