# Phase 1: Import OpenCV
import cv2 as cv 
# Phase 2: Load trained data
trained_face_data = cv.CascadeClassifier('haarcascade_frontalface_default.xml') 
# Phase 3: Image Processing for Detection
# Read image
img = cv.imread('outing.jpg') 
# resize image
width = 800
height = 600
scale = 1.4
# w = int(img.shape[1] * scale)
# h = int(img.shape[0] * scale)
img = cv.resize(img, (width, height)) 
# Change image to gray
gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY) 
# Phase 4: Face Detection
# Detect faces
face_coordinates = trained_face_data.detectMultiScale(gray_img, scaleFactor=scale, minNeighbors=8)

# To draw rectangle for each face
for (x, y, w, h) in face_coordinates:
    cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
# Phase 5: Show image
cv.imshow('Face Detector', img), cv.waitKey(0) , cv.destroyAllWindows()