"""Standalone demo: show live emotion detection from your webcam in a window.

Runs locally only and sends nothing over the network. Press "q" to quit early.
Usage: python emotion.py
"""

import time
from collections import Counter

import cv2
from deepface import DeepFace

DURATION_SECONDS = 5


def main() -> None:
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0)
    emotion_counter: Counter = Counter()
    start_time = time.time()

    try:
        while time.time() - start_time < DURATION_SECONDS:
            ret, frame = cap.read()
            if not ret:
                print("Could not read a frame from the camera.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            for (x, y, w, h) in faces:
                result = DeepFace.analyze(frame[y:y + h, x:x + w], actions=["emotion"], enforce_detection=False)
                emotion = result[0].get("dominant_emotion") if result else None
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                if emotion:
                    emotion_counter[emotion] += 1
                    cv2.putText(frame, emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            cv2.imshow("Real-time Emotion Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if emotion_counter:
        print(f"Most detected emotion: {emotion_counter.most_common(1)[0][0]}")
    else:
        print("No face detected.")


if __name__ == "__main__":
    main()
