
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from datasets import load_dataset
from huggingface_hub import HfApi

api = HfApi()

models = api.list_models(search="image classification", limit=5)

for model_info in models:
    print(model_info.id)

dataset = load_dataset("zalando-datasets/fashion_mnist")

print(dataset)

plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(dataset["train"][i]["image"], cmap="gray")
    plt.title(dataset["train"][i]["label"])
    plt.axis("off")

plt.show()

model_id = "google/vit-base-patch16-224"

info = api.model_info(model_id)

print("Model Name:", info.id)
print("Model Author:", info.author)
print("Model Tags:", info.tags)
print("Model Pipeline:", info.pipeline_tag)
print("Model Library:", info.library_name)

def convolution(image, kernel, stride=1, padding=0):
    image = np.pad(image, ((padding, padding), (padding, padding)))

    h, w = image.shape
    kh, kw = kernel.shape

    output_h = (h - kh) // stride + 1
    output_w = (w - kw) // stride + 1

    output = np.zeros((output_h, output_w))

    for i in range(output_h):
        for j in range(output_w):
            region = image[
                i * stride:i * stride + kh,
                j * stride:j * stride + kw
            ]
            output[i, j] = np.sum(region * kernel)

    return output

image = np.array([
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20],
    [21, 22, 23, 24, 25]
])

kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])

result = convolution(image, kernel)

print("Convolution Output:")
print(result)

def max_pooling(image, pool_size=2, stride=2):
    h, w = image.shape

    output_h = (h - pool_size) // stride + 1
    output_w = (w - pool_size) // stride + 1

    output = np.zeros((output_h, output_w))

    for i in range(output_h):
        for j in range(output_w):
            region = image[
                i * stride:i * stride + pool_size,
                j * stride:j * stride + pool_size
            ]
            output[i, j] = np.max(region)

    return output

pooled = max_pooling(result)

print("Max Pooling Output:")
print(pooled)

image = np.random.randint(0, 10, (8, 8))

kernels = [
    np.ones((2, 2)),
    np.ones((3, 3)),
    np.ones((5, 5))
]

for kernel in kernels:
    for stride in [1, 2]:
        for padding in [0, 1]:
            output = convolution(
                image,
                kernel,
                stride=stride,
                padding=padding
            )

            print(
                "Kernel:", kernel.shape,
                "Stride:", stride,
                "Padding:", padding,
                "Output Shape:", output.shape
            )

(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

print("Training Data:", x_train.shape)
print("Testing Data:", x_test.shape)

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

y_train = y_train.flatten()
y_test = y_test.flatten()

class_names = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i])
    plt.title(class_names[y_train[i]])
    plt.axis("off")

plt.show()

model = keras.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax")
])

model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2
)

test_loss, test_accuracy = model.evaluate(x_test, y_test)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("CNN Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("CNN Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.show()

predictions = model.predict(x_test[:10])

plt.figure(figsize=(12, 5))

for i in range(10):
    predicted_label = np.argmax(predictions[i])

    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i])
    plt.title(
        "Pred: " + class_names[predicted_label] +
        "\nActual: " + class_names[y_test[i]]
    )
    plt.axis("off")

plt.tight_layout()
plt.show()

model.save("cifar10_cnn_model.keras")

print("Model saved successfully")