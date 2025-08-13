from ultralytics import YOLO
import cv2

# Load YOLO model (Ensure this is the correct path)
model = YOLO("C:/Users/91977/Desktop/person and stair only detecting/runs/detect/train6/weights/best.pt")

# Load image
image_path = "C:/Users/91977/Desktop/person and stair only detecting/Screenshot 2025-03-08 221006.png"
image = cv2.imread(image_path)

# Check if image is loaded
if image is None:
    print("Error: Image not found. Check the path.")
else:
    # Run detection
    results = model(image)

    # Draw bounding boxes
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            label = result.names[int(box.cls[0])]  # Get class name

            if confidence > 0.3:  # Adjust threshold if needed
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Show result
    cv2.imshow("Stair Detection", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
