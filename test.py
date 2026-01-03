import cv2

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    print("Frame:", ret, frame is None)
    if not ret or frame is None:
        print("Camera failed! Frame is None")
        break

    cv2.imshow("Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
