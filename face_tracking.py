import cv2
import numpy as np
import face_recognition
from deepface import DeepFace
import os

# Directory containing known faces
dataset_directory = "dataset/"

known_face_encodings = []
known_face_names = []

def load_known_faces():
    global known_face_encodings, known_face_names
    known_face_encodings = []
    known_face_names = []

    for filename in os.listdir(dataset_directory):
        if filename.endswith((".jpg", ".png")):
            image_path = os.path.join(dataset_directory, filename)
            image = face_recognition.load_image_file(image_path)
            encoding = face_recognition.face_encodings(image)
            if encoding:
                known_face_encodings.append(encoding[0])
                known_face_names.append(os.path.splitext(filename)[0])  

load_known_faces()

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_frame)

    if face_locations:
        face_encodings = [face_recognition.face_encodings(rgb_frame, [face_location])[0] for face_location in face_locations]
        face_landmarks_list = face_recognition.face_landmarks(rgb_frame)

        for (top, right, bottom, left), face_encoding, face_landmarks in zip(face_locations, face_encodings, face_landmarks_list):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"

            if True in matches:
                match_index = matches.index(True)
                name = known_face_names[match_index]

            face_region = frame[top:bottom, left:right]

            if face_region.size > 0:
                try:
                    # Resize and convert to RGB
                    face_resized = cv2.resize(face_region, (224, 224))
                    face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
                    face_rgb = face_rgb.astype(np.uint8)  

                    # Perform Gender & Age Analysis
                    analysis = DeepFace.analyze(
                        face_rgb,
                        actions=["age", "gender"],
                        enforce_detection=True,  # Avoid blurry faces
                        detector_backend="mtcnn"  # More accurate than OpenCV
                    )

                    if isinstance(analysis, list):
                        analysis = analysis[0]  # Extract first result

                    age = analysis.get("age", "Unknown")
                    gender = analysis.get("dominant_gender", "Unknown")

                    # Fix gender misclassification
                    if gender.lower() in ["man", "male"]:
                        gender = "Male"
                    elif gender.lower() in ["woman", "female"]:
                        gender = "Female"
                    else:
                        gender = "Unknown"

                    text = f"{name}, {age} yrs, {gender}"
                    cv2.putText(frame, text, (left, bottom + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                except Exception as e:
                    print(f"Error in DeepFace analysis: {e}")

            # Draw face mesh grid
            if face_landmarks:
                center_forehead = (face_landmarks["nose_bridge"][0][0], face_landmarks["nose_bridge"][0][1] - 40)
                left_forehead = (center_forehead[0] - 40, center_forehead[1])
                right_forehead = (center_forehead[0] + 40, center_forehead[1])
                chin = face_landmarks["chin"][len(face_landmarks["chin"]) // 2]
                nose_canal = face_landmarks["nose_bridge"][1]

                jawline_points = [
                    face_landmarks["chin"][0],
                    face_landmarks["chin"][int(len(face_landmarks["chin"]) / 4)],
                    face_landmarks["chin"][int(len(face_landmarks["chin"]) / 2)],
                    face_landmarks["chin"][int(3 * len(face_landmarks["chin"]) / 4)],
                    face_landmarks["chin"][-1]
                ]

                outer_points = [right_forehead, left_forehead] + jawline_points[:5]

                for i in range(len(outer_points) - 1):
                    cv2.line(frame, outer_points[i], outer_points[i + 1], (255, 255, 255), 2)

                cv2.line(frame, outer_points[-1], outer_points[0], (255, 255, 255), 2)

                for point in outer_points:
                    cv2.circle(frame, point, 3, (0, 255, 0), -1)

                upper_lip = face_landmarks["top_lip"][2]
                lower_lip = face_landmarks["bottom_lip"][2]
                left_eye = (face_landmarks["left_eye"][3][0], face_landmarks["left_eye"][3][1] + 10)
                right_eye = (face_landmarks["right_eye"][3][0], face_landmarks["right_eye"][3][1] + 10)

                inner_points = [upper_lip, lower_lip, nose_canal, left_eye, right_eye]

                for point in inner_points:
                    cv2.circle(frame, point, 3, (0, 255, 0), -1)

                cv2.line(frame, upper_lip, lower_lip, (255, 255, 255), 2)
                cv2.line(frame, upper_lip, nose_canal, (255, 255, 255), 2)
                cv2.line(frame, nose_canal, left_eye, (255, 255, 255), 2)
                cv2.line(frame, nose_canal, right_eye, (255, 255, 255), 2)

                cv2.circle(frame, left_forehead, 3, (0, 255, 0), -1)
                cv2.circle(frame, center_forehead, 3, (0, 255, 0), -1)
                cv2.circle(frame, right_forehead, 3, (0, 255, 0), -1)

                cv2.line(frame, left_forehead, center_forehead, (255, 255, 255), 2)
                cv2.line(frame, center_forehead, right_forehead, (255, 255, 255), 2)
                cv2.line(frame, nose_canal, center_forehead, (255, 255, 255), 2)
                cv2.line(frame, left_eye, jawline_points[0], (255, 255, 255), 2)
                cv2.line(frame, right_eye, jawline_points[-1], (255, 255, 255), 2)
                cv2.line(frame, upper_lip, jawline_points[-2], (255, 255, 255), 2)
                cv2.line(frame, upper_lip, jawline_points[1], (255, 255, 255), 2)
                cv2.line(frame, lower_lip, chin, (255, 255, 255), 2)

    cv2.imshow("Face Recognition & Age/Gender Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
