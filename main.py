import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# Load Dataset
data = []
labels = []

normal_path = "dataset/NORMAL"
pneumonia_path = "dataset/PNEUMONIA"

# NORMAL images
for img in os.listdir(normal_path):
    img_path = os.path.join(normal_path, img)

    image = cv2.imread(img_path)

    if image is not None:
        image = cv2.resize(image, (150, 150))
        data.append(image)
        labels.append(0)

# PNEUMONIA images
for img in os.listdir(pneumonia_path):
    img_path = os.path.join(pneumonia_path, img)

    image = cv2.imread(img_path)

    if image is not None:
        image = cv2.resize(image, (150, 150))
        data.append(image)
        labels.append(1)

# Convert to NumPy arrays
data = np.array(data) / 255.0
labels = np.array(labels)

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42
)

# CNN Model
model = Sequential()

model.add(Conv2D(32, (3, 3), activation='relu',
                 input_shape=(150, 150, 3)))
model.add(MaxPooling2D(2, 2))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(2, 2))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

# Compile Model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train Model
model.fit(x_train, y_train, epochs=20)

# Evaluate Model
loss, accuracy = model.evaluate(x_test, y_test)

print("\nAccuracy:", accuracy)

# ----------------------------------
# Test Image
# ----------------------------------

test_image_path = "dataset/PNEUMONIA/pneumonia3.jpeg"

test_image = cv2.imread(test_image_path)

test_image_resized = cv2.resize(test_image, (150, 150))
test_image_resized = test_image_resized / 255.0

test_image_resized = np.expand_dims(
    test_image_resized,
    axis=0
)

prediction = model.predict(test_image_resized)

if prediction[0][0] > 0.5:
    result = "Pneumonia"
else:
    result = "Normal"

print("Prediction:", result)

# Display Image
display_image = cv2.cvtColor(
    test_image,
    cv2.COLOR_BGR2RGB
)

plt.imshow(display_image)
plt.title("Prediction: " + result)
plt.axis("off")
plt.show()
input("Press Enter to exit...")