# train_model_strong.py
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# Paths to dataset
with_mask_folder = r'/home/argam/face_mask_deployment/data/data/with_mask'
without_mask_folder = r'/home/argam/face_mask_deployment/data/data/without_mask'

# Load and resize images
def load_images(folder):
    images = []
    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)
        img = cv2.imread(path)
        if img is not None:
            img = cv2.resize(img, (128, 128))
            images.append(img)
        else:
            print(f"Warning: failed to load {path}")
    print(f"Loaded {len(images)} images from {folder}")
    return images

with_mask_images = load_images(with_mask_folder)
without_mask_images = load_images(without_mask_folder)

# Labels
with_mask_labels = np.ones(len(with_mask_images))
without_mask_labels = np.zeros(len(without_mask_images))

# Combine data
X = np.array(with_mask_images + without_mask_images, dtype='float32')
Y = np.concatenate((with_mask_labels, without_mask_labels), axis=0)

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)

# Scale images
X_train = X_train / 255.0
X_test = X_test / 255.0

# Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
datagen.fit(X_train)

# Build Strong CNN using MobileNetV2
base_model = MobileNetV2(input_shape=(128,128,3), include_top=False, weights='imagenet')
base_model.trainable = False  # Freeze base layers

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(2, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Compile
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train
history = model.fit(
    datagen.flow(X_train, Y_train, batch_size=32),
    validation_data=(X_test, Y_test),
    epochs=20
)

# Evaluate
loss, acc = model.evaluate(X_test, Y_test)
print("Test Accuracy:", acc)

# Save model
model.save("model/face_mask_model_strong.h5")
print("Model saved as face_mask_model_strong.h5")