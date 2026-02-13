import cv2
import os
import csv
from ultralytics import YOLO
from datetime import datetime

# 1. Setup CSV file and Header
csv_file = "activity_log.csv"

# If the file doesn't exist, create it and add the header
if not os.path.exists(csv_file):
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Timestamp", "Object_Name", "Count"])

# 2. Initialize Model and Camera
model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)

print(f"Logging data to '{csv_file}'... Press 'q' to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 3. Run Detection
    results = model(frame, conf=0.5)

    # 4. Process Detections for CSV
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # results[0].boxes.cls contains the ID of every object found in this frame
    # We use a dictionary to count how many of each object we see
    detected_classes = results[0].boxes.cls.cpu().numpy()
    counts = {}

    for class_id in detected_classes:
        name = model.names[int(class_id)]
        counts[name] = counts.get(name, 0) + 1

    # 5. Write to CSV if anything was detected
    if counts:
        with open(csv_file, mode='a', newline='') as file:
            writer = csv.writer(file)
            for name, count in counts.items():
                writer.writerow([current_time, name, count])

    # 6. Show the live video
    annotated_frame = results[0].plot()
    cv2.imshow("YOLOv8 Real-Time Logging", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllqWindows()