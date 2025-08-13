import cv2
import torch
import pyttsx3
from ultralytics import YOLO

# Load MobileNetSSD for person detection
prototxt_path = "MobileNetSSD_deploy.prototxt"
model_path = "MobileNetSSD_deploy.caffemodel"
net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)

# Load YOLOv8 model for stair detection
stair_model = YOLO("stair_detection_model.pt")  # Change to your YOLOv8 model file

# Initialize text-to-speech
engine = pyttsx3.init()

# Open camera
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Person Detection using MobileNetSSD
    blob = cv2.dnn.blobFromImage(frame, 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    detections = net.forward()

    person_detected = False
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:  # Adjust confidence threshold if needed
            class_id = int(detections[0, 0, i, 1])
            if class_id == 15:  # Class ID 15 = Person in MobileNetSSD
                person_detected = True
                break

    # Stair Detection using YOLOv8
    results = stair_model(frame)
    stair_detected = any(result.boxes.cls == 0 for result in results)  # Adjust if needed

    # Speak detections
    if person_detected:
        engine.say("Person detected!")
    if stair_detected:
        engine.say("Stair detected!")
    engine.runAndWait()

    # Display the frame
    cv2.imshow("Person & Stair Detection", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
