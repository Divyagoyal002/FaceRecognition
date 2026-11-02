from mtcnn import MTCNN
import cv2

# Open webcam
cap = cv2.VideoCapture(0)
detector = MTCNN()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    # Detect faces
    output = detector.detect_faces(frame)

    for single_output in output:
        x, y, width, height = single_output['box']
        cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 0, 0), 2)

        # Extract face landmarks
        keypoints = single_output['keypoints']
        left_eyeX, left_eyeY = keypoints['left_eye']
        right_eyeX, right_eyeY = keypoints['right_eye']
        noseX, noseY = keypoints['nose']
        mouth_leftX, mouth_leftY = keypoints['mouth_left']
        mouth_rightX, mouth_rightY = keypoints['mouth_right']

        # Draw landmarks
        cv2.circle(frame, (left_eyeX, left_eyeY), radius=3, color=(0, 255, 0), thickness=-1)
        cv2.circle(frame, (right_eyeX, right_eyeY), radius=3, color=(0, 255, 0), thickness=-1)
        cv2.circle(frame, (noseX, noseY), radius=3, color=(0, 255, 0), thickness=-1)
        cv2.circle(frame, (mouth_leftX, mouth_leftY), radius=3, color=(0, 255, 0), thickness=-1)
        cv2.circle(frame, (mouth_rightX, mouth_rightY), radius=3, color=(0, 255, 0), thickness=-1)

    # Show the frame
    cv2.imshow('Face & Landmark Detection', frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera and close windows
cap.release()
cv2.destroyAllWindows()
