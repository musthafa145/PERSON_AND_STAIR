import cv2

cap = cv2.VideoCapture(0)  # Open the default camera

while True:
    ret, frame = cap.read()  # Read a frame
    if not ret:
        print("Failed to grab frame")
        break

    cv2.imshow("Camera Feed", frame)  # Show the live camera feed

    if cv2.waitKey(1) & 0xFF == ord('q'):  # Press 'q' to exit
        break

cap.release()
cv2.destroyAllWindows()
