# =========================================
# AR Marker Detection
# Classical vs CNN (MobileNet)
# =========================================

import cv2
import cv2.aruco as aruco
import numpy as np
import os
import random
import time
import tensorflow as tf
import matplotlib.pyplot as plt

# =========================================
# SETTINGS
# =========================================
NUM_MARKERS = 5
IMG_SIZE = 224
DATASET_PATH = "dataset"
MARKER_PATH = "markers"

# =========================================
# PART 1 — Generate ArUco markers
# =========================================
print("Generating markers...")

os.makedirs(MARKER_PATH, exist_ok=True)

aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

for i in range(NUM_MARKERS):
    marker_img = aruco.generateImageMarker(aruco_dict, i, 300)
    cv2.imwrite(f"{MARKER_PATH}/marker_{i}.png", marker_img)

print("Markers generated")


# =========================================
# PART 2 — Classical Detection Test
# =========================================
print("Testing classical detection...")

img = cv2.imread(f"{MARKER_PATH}/marker_2.png")  # already BGR
img_color = img.copy()   # ✅ FIXED (no cvtColor)

detector = aruco.ArucoDetector(aruco_dict)

corners, ids, _ = detector.detectMarkers(img_color)

if ids is not None:
    aruco.drawDetectedMarkers(img_color, corners, ids)

plt.imshow(cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB))
plt.title("Classical Detection")
plt.axis("off")
plt.show()


# =========================================
# PART 3 — Create CNN Dataset
# =========================================
print("Creating dataset...")

os.makedirs(DATASET_PATH, exist_ok=True)

for i in range(NUM_MARKERS):
    os.makedirs(f"{DATASET_PATH}/{i}", exist_ok=True)

    base = cv2.imread(f"{MARKER_PATH}/marker_{i}.png", 0)

    for j in range(150):

        img = base.copy()

        # rotation
        angle = random.randint(-40, 40)
        M = cv2.getRotationMatrix2D((150, 150), angle, 1)
        img = cv2.warpAffine(img, M, (300, 300))

        # noise
        noise = np.random.randint(0, 40, (300, 300), dtype='uint8')
        img = cv2.add(img, noise)

        cv2.imwrite(f"{DATASET_PATH}/{i}/{j}.png", img)

print("Dataset ready")


# =========================================
# PART 4 — Load dataset
# =========================================
print("Loading dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=32
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=32
)

num_classes = len(train_ds.class_names)


# =========================================
# PART 5 — MobileNet CNN Model
# =========================================
print("Building CNN...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255),
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# =========================================
# PART 6 — Train CNN
# =========================================
print("Training CNN...")

model.fit(train_ds, validation_data=val_ds, epochs=5)

model.save("marker_classifier.h5")

print("Model saved")


# =========================================
# PART 7 — CNN Prediction Test
# =========================================
print("Testing CNN prediction...")

test_img = cv2.imread(f"{MARKER_PATH}/marker_3.png")
test_img = cv2.resize(test_img, (IMG_SIZE, IMG_SIZE))
test_img = np.expand_dims(test_img, 0)

pred = model.predict(test_img)
print("Predicted marker:", np.argmax(pred))


# =========================================
# PART 8 — Speed Comparison
# =========================================
print("\nSpeed comparison...")

img = cv2.imread(f"{MARKER_PATH}/marker_1.png")

# Classical FPS
start = time.time()
for _ in range(200):
    detector.detectMarkers(img)
fps_classical = 200 / (time.time() - start)

# CNN FPS
img2 = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img2 = np.expand_dims(img2, 0)

start = time.time()
for _ in range(200):
    model.predict(img2, verbose=0)
fps_cnn = 200 / (time.time() - start)

print(f"Classical FPS: {fps_classical:.2f}")
print(f"CNN FPS: {fps_cnn:.2f}")


# =========================================
# PART 9 — Optional Webcam Demo
# =========================================
print("\nStarting webcam demo (Press ESC to exit)...")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    small = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    x = np.expand_dims(small, 0)

    pred = model.predict(x, verbose=0)
    label = np.argmax(pred)

    cv2.putText(frame, f"Marker: {label}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("CNN Marker Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
