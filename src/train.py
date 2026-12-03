import os
import json
import time
import psutil
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 8

train_dir = "data/train"
val_dir = "data/val"

# 1. Data Augmentation & Generators
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    horizontal_flip=True,
    rotation_range=15,
    zoom_range=0.1,
)
val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_ds = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",  # Changed from 'binary' to 'categorical' for 5 classes
)
val_ds = val_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False,
)

num_classes = train_ds.num_classes
class_names = list(train_ds.class_indices.keys())
print("Detected Classes:", class_names)

# 2. Build Multi-Class Transfer Learning Model
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False

inputs = layers.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
# Output layer has 5 neurons (one per eye condition) using Softmax
outputs = layers.Dense(num_classes, activation="softmax")(x)
model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",  # Multi-class loss formula
    metrics=["accuracy"],
)

# 3. Train & Save Full Keras Model
print("Starting training...")
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

val_loss, val_acc = model.evaluate(val_ds, verbose=0)

os.makedirs("models", exist_ok=True)
keras_path = "models/mobilenet_eye.keras"
model.save(keras_path)
keras_size_mb = os.path.getsize(keras_path) / (1024 * 1024)

# Save class names so app.py knows the exact label order
with open("models/class_names.json", "w") as f:
    json.dump(class_names, f)

# 4. Quantize to TensorFlow Lite (TFLite)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

tflite_path = "models/model_quant.tflite"
with open(tflite_path, "wb") as f:
    f.write(tflite_model)

tflite_size_mb = os.path.getsize(tflite_path) / (1024 * 1024)

# 5. Benchmark Latency & RAM
interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

sample_batch, _ = next(val_ds)
sample_img = sample_batch[0:1].astype(np.float32)

# Warm-up run
interpreter.set_tensor(input_details[0]["index"], sample_img)
interpreter.invoke()

process = psutil.Process(os.getpid())
t0 = time.perf_counter()
interpreter.set_tensor(input_details[0]["index"], sample_img)
interpreter.invoke()
_ = interpreter.get_tensor(output_details[0]["index"])
latency_ms = (time.perf_counter() - t0) * 1000
peak_ram_mb = process.memory_info().rss / (1024 * 1024)

print("\n--- Summary Metrics ---")
print(f"Validation Accuracy : {val_acc * 100:.2f}%")
print(f"Keras Model Size    : {keras_size_mb:.2f} MB")
print(f"TFLite Quant Size   : {tflite_size_mb:.2f} MB")
print(f"Sample Latency      : {latency_ms:.2f} ms")
print(f"Process RAM Usage   : {peak_ram_mb:.1f} MB")