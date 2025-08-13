from ultralytics import YOLO

# Load your trained model
model = YOLO("C:/Users/91977/Desktop/person and stair only detecting/runs/detect/train6/weights/best.pt")

# Print the class names
print("Model Classes:", model.names)
