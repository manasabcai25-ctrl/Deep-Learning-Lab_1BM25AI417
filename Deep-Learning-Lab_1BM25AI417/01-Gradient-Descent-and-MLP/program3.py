


import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model

tf.random.set_seed(42)
np.random.seed(42)

(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

x_train = x_train[:10000].astype("float32") / 255.0
y_train = y_train[:10000].flatten()

x_test = x_test[:2000].astype("float32") / 255.0
y_test = y_test[:2000].flatten()

class_names = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.1, 0.1)
])

def create_plain_cnn():
    inputs = layers.Input(shape=(32, 32, 3))
    x = augmentation(inputs)

    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(10, activation="softmax")(x)

    return Model(inputs, outputs, name="Plain_CNN")


def residual_block(x, filters, stride=1):
    shortcut = x

    x = layers.Conv2D(
        filters, 3, strides=stride, padding="same", use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        filters, 3, padding="same", use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)

    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(
            filters, 1, strides=stride, padding="same", use_bias=False
        )(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)

    return x


def create_residual_cnn():
    inputs = layers.Input(shape=(32, 32, 3))
    x = augmentation(inputs)

    x = layers.Conv2D(
        32, 3, padding="same", use_bias=False, name="initial_conv"
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = residual_block(x, 32)
    x = residual_block(x, 64, stride=2)
    x = residual_block(x, 128, stride=2)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(10, activation="softmax")(x)

    return Model(inputs, outputs, name="Residual_CNN")


def compile_model(model):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )


plain_model = create_plain_cnn()
residual_model = create_residual_cnn()

compile_model(plain_model)
compile_model(residual_model)

plain_history = plain_model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

residual_history = residual_model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

plain_loss, plain_accuracy = plain_model.evaluate(
    x_test, y_test, verbose=0
)

residual_loss, residual_accuracy = residual_model.evaluate(
    x_test, y_test, verbose=0
)

print("Plain CNN Accuracy:", plain_accuracy * 100)
print("Residual CNN Accuracy:", residual_accuracy * 100)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(plain_history.history["accuracy"], label="Plain CNN")
plt.plot(residual_history.history["accuracy"], label="Residual CNN")
plt.title("Training Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(plain_history.history["val_accuracy"], label="Plain CNN")
plt.plot(residual_history.history["val_accuracy"], label="Residual CNN")
plt.title("Validation Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.show()

plt.figure(figsize=(10, 5))
plt.bar(
    ["Plain CNN", "Residual CNN"],
    [plain_accuracy * 100, residual_accuracy * 100]
)
plt.ylabel("Test Accuracy (%)")
plt.title("Plain CNN vs Residual CNN")
plt.show()

(x_train_pre, y_train_pre), (x_test_pre, y_test_pre) = keras.datasets.cifar10.load_data()

x_train_pre = x_train_pre[:10000]
y_train_pre = y_train_pre[:10000].flatten()

x_test_pre = x_test_pre[:2000]
y_test_pre = y_test_pre[:2000].flatten()

x_train_pre = tf.image.resize(x_train_pre, (96, 96)).numpy()
x_test_pre = tf.image.resize(x_test_pre, (96, 96)).numpy()

base_model = keras.applications.MobileNetV2(
    input_shape=(96, 96, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = layers.Input(shape=(96, 96, 3))
x = keras.applications.mobilenet_v2.preprocess_input(inputs * 255.0)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(10, activation="softmax")(x)

transfer_model = Model(inputs, outputs)

transfer_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

frozen_history = transfer_model.fit(
    x_train_pre, y_train_pre,
    epochs=5,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

frozen_loss, frozen_accuracy = transfer_model.evaluate(
    x_test_pre, y_test_pre, verbose=0
)

print("Frozen Feature Extraction Accuracy:", frozen_accuracy * 100)

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

transfer_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

fine_tune_history = transfer_model.fit(
    x_train_pre, y_train_pre,
    epochs=5,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

fine_loss, fine_accuracy = transfer_model.evaluate(
    x_test_pre, y_test_pre, verbose=0
)

print("Partial Fine-Tuning Accuracy:", fine_accuracy * 100)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(frozen_history.history["accuracy"], label="Frozen")
plt.plot(fine_tune_history.history["accuracy"], label="Fine-Tuned")
plt.title("Training Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(frozen_history.history["val_accuracy"], label="Frozen")
plt.plot(fine_tune_history.history["val_accuracy"], label="Fine-Tuned")
plt.title("Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.show()

plt.figure(figsize=(8, 5))
plt.bar(
    ["Frozen Feature Extraction", "Partial Fine-Tuning"],
    [frozen_accuracy * 100, fine_accuracy * 100]
)
plt.ylabel("Test Accuracy (%)")
plt.title("Transfer Learning Comparison")
plt.show()

feature_model = Model(
    inputs=transfer_model.input,
    outputs=base_model.get_layer("block_3_expand_relu").output
)

sample_image = x_test_pre[0:1]

feature_maps = feature_model.predict(sample_image, verbose=0)

plt.figure(figsize=(12, 8))

for i in range(16):
    plt.subplot(4, 4, i + 1)
    plt.imshow(feature_maps[0, :, :, i], cmap="viridis")
    plt.axis("off")

plt.suptitle("CNN Feature Maps")
plt.show()

grad_model = Model(
    inputs=transfer_model.inputs,
    outputs=[
        base_model.get_layer("out_relu").output,
        transfer_model.output
    ]
)

def make_gradcam(image):
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image, training=False)
        class_index = tf.argmax(predictions[0])
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    weights = tf.reduce_mean(grads, axis=(1, 2))

    cam = tf.reduce_sum(
        conv_outputs[0] * weights[0],
        axis=-1
    )

    cam = tf.maximum(cam, 0)
    cam = cam / (tf.reduce_max(cam) + 1e-8)

    cam = tf.image.resize(
        cam[..., tf.newaxis],
        (96, 96)
    ).numpy().squeeze()

    return cam, int(class_index.numpy())

for i in range(5):
    sample = x_test_pre[i:i+1]
    heatmap, predicted_class = make_gradcam(sample)

    original = sample[0].astype("uint8")
    colored_heatmap = plt.get_cmap("jet")(heatmap)[:, :, :3]

    overlay = np.clip(
        0.5 * original / 255.0 + 0.5 * colored_heatmap,
        0,
        1
    )

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(original)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(heatmap, cmap="jet")
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title("Predicted: " + class_names[predicted_class])
    plt.axis("off")

    plt.show()

print("Plain CNN Accuracy:", plain_accuracy * 100)
print("Residual CNN Accuracy:", residual_accuracy * 100)
print("Frozen Model Accuracy:", frozen_accuracy * 100)
print("Fine-Tuned Model Accuracy:", fine_accuracy * 100)

plain_model.save("plain_cnn.keras")
residual_model.save("residual_cnn.keras")
transfer_model.save("mobilenetv2_finetuned.keras")

print("All models saved successfully")
