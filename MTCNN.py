from mtcnn import MTCNN
import cv2

# Load the image
img = cv2.imread('images/grp1.jpeg')

# Ensure the image is loaded
if img is None:
    print("Error: Image not found! Check the path.")
    exit()

# Convert BGR (OpenCV format) to RGB (MTCNN expects RGB)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Initialize MTCNN detector
detector = MTCNN()

# Detect faces
faces = detector.detect_faces(img_rgb)

# Draw bounding boxes and keypoints
for face in faces:
    x, y, width, height = face['box']
    cv2.rectangle(img, (x, y), (x + width, y + height), (255, 0, 0), 2)

    # Extract face landmarks
    keypoints = face['keypoints']
    
    left_eyeX, left_eyeY = keypoints['left_eye']
    right_eyeX, right_eyeY = keypoints['right_eye']
    noseX, noseY = keypoints['nose']
    mouth_leftX, mouth_leftY = keypoints['mouth_left']
    mouth_rightX, mouth_rightY = keypoints['mouth_right']

    # Draw landmarks
    cv2.circle(img, (left_eyeX, left_eyeY), radius=3, color=(0, 255, 0), thickness=-1)
    cv2.circle(img, (right_eyeX, right_eyeY), radius=3, color=(0, 255, 0), thickness=-1)
    cv2.circle(img, (noseX, noseY), radius=3, color=(0, 255, 0), thickness=-1)
    cv2.circle(img, (mouth_leftX, mouth_leftY), radius=3, color=(0, 255, 0), thickness=-1)
    cv2.circle(img, (mouth_rightX, mouth_rightY), radius=3, color=(0, 255, 0), thickness=-1)

# Display the image using OpenCV
cv2.imshow('Detected Faces & Landmarks', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
