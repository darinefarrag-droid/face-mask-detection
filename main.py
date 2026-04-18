import cv2
import numpy as np
from keras.models import load_model
from ultralytics import YOLO
from tkinter import Tk
from tkinter.filedialog import askopenfilename

mask_model = load_model("model/mask_model.h5")
yolo_model = YOLO("yolov8n.pt")

Tk().withdraw()
path = askopenfilename(initialdir="images")

img = cv2.imread(path)

results = yolo_model(img)[0]

best_box = None
best_area = 0

for box in results.boxes:
    cls = int(box.cls[0])

    if cls != 0:
        continue

    x1, y1, x2, y2 = map(int, box.xyxy[0])

    width = x2 - x1
    height = y2 - y1
    area = width * height

    if width < 150 or height < 150:
        continue

    face_y2 = y1 + int(height * 0.4)
    face = img[y1:face_y2, x1:x2]

    if face.size == 0:
        continue

    if area > best_area:
        best_area = area
        best_box = (x1, y1, x2, face_y2)

if best_box:
    x1, y1, x2, y2 = best_box

    face = img[y1:y2, x1:x2]

    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, (224, 224))
    face = face / 255.0
    face = np.expand_dims(face, axis=0)

    pred = mask_model.predict(face)[0][0]

    if pred > 0.5:
        label = "NO MASK"
        color = (0, 0, 255)
    else:
        label = "MASK"
        color = (0, 255, 0)

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

    cv2.putText(
        img,
        label,
        (x1, y1 - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        color,
        4
    )

cv2.namedWindow("Result", cv2.WINDOW_NORMAL)
cv2.imshow("Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()