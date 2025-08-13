import cv2
import torch
import pyttsx3
import numpy as np
from ultralytics import YOLO

# Load YOLO model for stair detection
yolo_model = YOLO("C:/Users/91977/Desktop/person and stair only detecting/runs/detect/train6/weights/best.pt")

# Load MobileNet SSD for person detection
net = cv2.dnn.readNetFromCaffe(cv2.samples.findFile("MobileNetSSD_deploy.prototxt"),
                               cv2.samples.findFile("MobileNetSSD_deploy.caffemodel"))

# Object classes in MobileNet SSD
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant",
           "sheep", "sofa", "train", "tvmonitor"]

# Initialize text-to-speech
engine = pyttsx3.init()

# Open webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Use YOLO to detect stairs
    results = yolo_model(frame)
    stair_detected = False
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = "stair"
            confidence = float(box.conf[0])
            if confidence > 0.5:
                stair_detected = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label}: {confidence:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Use MobileNet SSD to detect persons
    blob = cv2.dnn.blobFromImage(frame, 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    detections = net.forward()
    person_detected = False
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            class_id = int(detections[0, 0, i, 1])
            if CLASSES[class_id] == "person":
                person_detected = True
                box = detections[0, 0, i, 3:7] * np.array([frame.shape[1], frame.shape[0],
                                                            frame.shape[1], frame.shape[0]])
                (x1, y1, x2, y2) = box.astype("int")
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"Person: {confidence:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Speak out detections
    if stair_detected:
        engine.say("Stair is detected")
        engine.runAndWait()
    if person_detected:
        engine.say("Person detected")
        engine.runAndWait()

    # Show output
    cv2.imshow("Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
