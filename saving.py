import cv2
import os
from ultralytics import YOLO

# 1. Setup: Create a folder to save detected images
output_folder = "detections"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 2. Initialize Model and Camera
model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)

# 3. Setup Video Writer to save the local video file
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for .mp4
out = cv2.VideoWriter('output.mp4', fourcc, 20.0, (frame_width, frame_height))

print("Recording... Press 'q' to stop and save.")

img_counter = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 4. Run Detection
    results = model(frame, conf=0.5)
    annotated_frame = results[0].plot()

    # 5. Save individual "crops" if objects are found
    # This saves a snippet of just the object detected
    if len(results[0].boxes) > 0:
        # Save the full frame with boxes when an object is detected
        img_name = os.path.join(output_folder, f"det_{img_counter}.jpg")
        cv2.imwrite(img_name, annotated_frame)
        img_counter += 1

    # 6. Write the frame to the video file
    out.write(annotated_frame)

    # Display the result
    cv2.imshow("Object Detection - Saving Mode", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
out.release() # This is critical to ensure the video file is saved correctly
cv2.destroyAllWindows()
print(f"Finished! Video saved as 'output.mp4' and {img_counter} images saved in '{output_folder}'.")q