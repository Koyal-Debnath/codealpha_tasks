import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# Vocabulary for word / text recognition: Digits + Uppercase + Lowercase
VOCAB = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
CHAR_TO_NUM = {char: idx for idx, char in enumerate(VOCAB)}
NUM_TO_CHAR = {idx: char for idx, char in enumerate(VOCAB)}
NUM_CLASSES = len(VOCAB)  # 62 classes; class 62 will be the CTC blank token


def build_crnn_model(input_shape=(32, 128, 1), num_classes=NUM_CLASSES):
    """
    Builds a Convolutional Recurrent Neural Network (CRNN) for handwritten word recognition.
    
    Architecture:
      1. CNN Feature Extractor: Multiple Conv2D + BatchNorm + MaxPool layers to extract visual features.
      2. Map-to-Sequence: Reshapes 2D feature maps into a 1D time sequence (width axis).
      3. RNN Sequence Modeler: 2 Bidirectional LSTM layers to learn character sequence dependencies.
      4. Transcription Layer: Dense projection with softmax over character vocabulary + CTC blank.
    """
    inputs = layers.Input(shape=input_shape, name="image_input")

    # -------------------------
    # 1. Convolutional Layers (CNN)
    # -------------------------
    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool1")(x)  # -> (16, 64, 32)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool2")(x)  # -> (8, 32, 64)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    # Pool across height only so sequence width remains 32
    x = layers.MaxPooling2D(pool_size=(2, 1), name="pool3")(x)  # -> (4, 32, 128)

    # Block 4
    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu", name="conv4")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.MaxPooling2D(pool_size=(2, 1), name="pool4")(x)  # -> (2, 32, 256)

    # Block 5: Collapse height to 1
    x = layers.Conv2D(256, (2, 1), activation="relu", padding="valid", name="conv5")(x)  # -> (1, 32, 256)
    x = layers.BatchNormalization(name="bn5")(x)

    # -------------------------
    # 2. Reshape to Sequence (time_steps=32, feature_dim=256)
    # -------------------------
    x = layers.Reshape(target_shape=(32, 256), name="map_to_sequence")(x)
    x = layers.Dense(128, activation="relu", name="dense_proj")(x)
    x = layers.Dropout(0.25, name="dropout1")(x)

    # -------------------------
    # 3. Recurrent Layers (RNN)
    # -------------------------
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25), name="bilstm1")(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25), name="bilstm2")(x)

    # -------------------------
    # 4. Transcription Layer (Dense Softmax)
    # -------------------------
    # (num_classes + 1) where the last index is the CTC blank token
    outputs = layers.Dense(num_classes + 1, activation="softmax", name="dense_output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="CRNN_Word_Model")
    return model


def ctc_loss(y_true, y_pred):
    """
    Computes CTC Loss for variable-length word sequences.
    y_true: tensor of shape (batch_size, max_label_len), padded with -1
    y_pred: tensor of shape (batch_size, time_steps, num_classes + 1)
    """
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    
    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    
    # Compute actual label length by ignoring padding -1
    label_mask = tf.not_equal(y_true, -1)
    label_length = tf.reduce_sum(tf.cast(label_mask, dtype="int64"), axis=1, keepdims=True)
    
    # Replace negative padding with zero so CTC loss doesn't index out of bounds
    y_true_clean = tf.maximum(y_true, 0)
    
    return tf.keras.backend.ctc_batch_cost(y_true_clean, y_pred, input_length, label_length)


def decode_predictions(pred_probs, vocab=VOCAB):
    """
    Decodes softmax output probabilities from CRNN into human-readable text strings using CTC decoding.
    
    Args:
        pred_probs: numpy array or tensor of shape (batch_size, time_steps, num_classes + 1)
        vocab: string of character vocabulary
    Returns:
        List of decoded word strings.
    """
    pred_tensor = tf.convert_to_tensor(pred_probs, dtype=tf.float32)
    input_len = np.ones(pred_tensor.shape[0], dtype=np.int32) * pred_tensor.shape[1]
    
    # CTC Greedy Decoder
    decoded, _ = tf.keras.backend.ctc_decode(pred_tensor, input_length=input_len, greedy=True)
    decoded_indices = decoded[0].numpy()
    
    output_texts = []
    for seq in decoded_indices:
        text = "".join([vocab[idx] for idx in seq if 0 <= idx < len(vocab)])
        output_texts.append(text)
        
    return output_texts


if __name__ == "__main__":
    model = build_crnn_model()
    model.summary()
    print("CRNN Model built successfully with CTC output shape:", model.output_shape)
