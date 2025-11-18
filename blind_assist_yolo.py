from ultralytics import YOLO
import cv2
import time
import pyttsx3

# Load COCO 80-class pretrained YOLO model
model = YOLO("yolov8s.pt")  # AUTO-DOWNLOADS

# Text-to-speech for blind assistance
engine = pyttsx3.init()
engine.setProperty("rate", 160)

cap = cv2.VideoCapture(0)  # webcam

last_spoken = {}
cooldown = 3  # seconds between repeat announcements

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.5)[0]
    
    for box in results.boxes:
        cls = int(box.cls[0])
        label = results.names[cls]

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        # Speak out object name
        now = time.time()
        if label not in last_spoken or now - last_spoken[label] > cooldown:
            engine.say(label)
            engine.runAndWait()
            last_spoken[label] = now

    # Show the output frame
    cv2.imshow("Blind Assistance System (COCO-80 YOLO)", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
