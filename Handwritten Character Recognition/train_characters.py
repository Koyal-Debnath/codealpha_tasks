import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras import layers, models

# 1. Load EMNIST Balanced dataset (47 classes: 0-9, A-Z, and 11 distinct lowercase letters)
print("Loading EMNIST Balanced dataset...")
(ds_train, ds_test), ds_info = tfds.load(
    "emnist/balanced",
    split=["train", "test"],
    as_supervised=True,
    with_info=True
)

num_classes = ds_info.features["label"].num_classes
print(f"Number of classes: {num_classes}")

# 2. Preprocess images:
# Raw EMNIST images are stored transposed (X/Y coordinates swapped).
# Transposing axes [1, 0, 2] rotates and mirrors them to standard human upright orientation.
def preprocess(image, label):
    # Transpose to upright orientation
    image = tf.transpose(image, perm=[1, 0, 2])
    # Normalize to [0.0, 1.0]
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

# Prepare data pipelines
ds_train = ds_train.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
ds_test = ds_test.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)

batch_size = 128
ds_train = ds_train.shuffle(20000).batch(batch_size).prefetch(tf.data.AUTOTUNE)
ds_test = ds_test.batch(batch_size).prefetch(tf.data.AUTOTUNE)

# 3. Build a robust CNN model
model = models.Sequential([
    # Block 1
    layers.Conv2D(32, (3, 3), padding="same", activation="relu", input_shape=(28, 28, 1)),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Block 2
    layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Dense classifier
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(num_classes, activation="softmax")
])

# 4. Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 5. Train model
print("Starting training on upright EMNIST characters...")
history = model.fit(
    ds_train,
    epochs=8,
    validation_data=ds_test
)

# 6. Evaluate model
test_loss, test_accuracy = model.evaluate(ds_test, verbose=1)
print(f"\nFinal Character Test Loss: {test_loss:.4f}")
print(f"Final Character Test Accuracy: {test_accuracy * 100:.2f}%")

# 7. Save model
model.save("emnist_character_model.keras")
print("\nModel saved successfully as 'emnist_character_model.keras'!")