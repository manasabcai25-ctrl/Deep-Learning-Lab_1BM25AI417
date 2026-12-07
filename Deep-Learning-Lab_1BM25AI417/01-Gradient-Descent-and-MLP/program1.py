
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.model_selection import train_test_split

np.random.seed(42)
tf.random.set_seed(42)

(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

x_train = x_train[:12000]
y_train = y_train[:12000]
x_test = x_test[:2000]
y_test = y_test[:2000]

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train, x_val, y_train, y_val = train_test_split(
    x_train, y_train, test_size=0.2, random_state=42,
    stratify=y_train
)

x_train = x_train.reshape(-1, 784)
x_val = x_val.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

print(x_train.shape, x_val.shape, x_test.shape)

class_names = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i].reshape(28, 28), cmap="gray")
    plt.title(class_names[y_train[i]])
    plt.axis("off")

plt.tight_layout()
plt.show()


def create_mlp(dropout_rate=0, l2_value=0):
    return keras.Sequential([
        layers.Input(shape=(784,)),
        layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(l2_value)),
        layers.Dropout(dropout_rate),
        layers.Dense(128, activation="relu",
                     kernel_regularizer=regularizers.l2(l2_value)),
        layers.Dropout(dropout_rate),
        layers.Dense(10, activation="softmax")
    ])


def run_gradient_descent(batch_size, name):
    model = create_mlp()

    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=0.01),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=5,
        batch_size=batch_size,
        verbose=1
    )

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(name, "Test Accuracy:", accuracy)

    return history, accuracy


batch_history, batch_accuracy = run_gradient_descent(
    len(x_train), "Batch Gradient Descent"
)

stochastic_history, stochastic_accuracy = run_gradient_descent(
    1, "Stochastic Gradient Descent"
)

minibatch_history, minibatch_accuracy = run_gradient_descent(
    64, "Mini-Batch Gradient Descent"
)

gd_results = {
    "Batch": batch_accuracy,
    "Stochastic": stochastic_accuracy,
    "Mini-Batch": minibatch_accuracy
}

plt.figure(figsize=(8, 5))
plt.bar(gd_results.keys(), gd_results.values())
plt.title("Gradient Descent Comparison")
plt.ylabel("Test Accuracy")
plt.show()


optimizers = {
    "SGD": keras.optimizers.SGD(learning_rate=0.01),
    "Momentum": keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    "NAG": keras.optimizers.SGD(
        learning_rate=0.01, momentum=0.9, nesterov=True
    ),
    "RMSprop": keras.optimizers.RMSprop(learning_rate=0.001),
    "Adam": keras.optimizers.Adam(learning_rate=0.001),
    "Adagrad": keras.optimizers.Adagrad(learning_rate=0.01)
}

optimizer_results = {}

for name, optimizer in optimizers.items():
    model = create_mlp()

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=5,
        batch_size=64,
        verbose=0
    )

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    optimizer_results[name] = accuracy
    print(name, "Accuracy:", accuracy)

plt.figure(figsize=(10, 5))
plt.bar(optimizer_results.keys(), optimizer_results.values())
plt.xticks(rotation=30)
plt.ylabel("Test Accuracy")
plt.title("Optimizer Comparison")
plt.tight_layout()
plt.show()


def train_learning_rate(schedule=False):
    if schedule:
        lr = keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=0.001,
            decay_steps=100,
            decay_rate=0.9
        )
        optimizer = keras.optimizers.Adam(learning_rate=lr)
    else:
        optimizer = keras.optimizers.Adam(learning_rate=0.001)

    model = create_mlp()

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=8,
        batch_size=64,
        verbose=0
    )

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    return history, accuracy


constant_history, constant_accuracy = train_learning_rate(False)
scheduled_history, scheduled_accuracy = train_learning_rate(True)

print("Constant LR Accuracy:", constant_accuracy)
print("Scheduled LR Accuracy:", scheduled_accuracy)

plt.figure(figsize=(8, 5))
plt.plot(constant_history.history["val_accuracy"], label="Constant LR")
plt.plot(scheduled_history.history["val_accuracy"], label="Scheduled LR")
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.title("Learning Rate Comparison")
plt.show()


overfit_model = create_mlp()

overfit_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

overfit_history = overfit_model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=30,
    batch_size=64,
    verbose=1
)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(overfit_history.history["accuracy"], label="Training")
plt.plot(overfit_history.history["val_accuracy"], label="Validation")
plt.title("Overfitting: Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(overfit_history.history["loss"], label="Training")
plt.plot(overfit_history.history["val_loss"], label="Validation")
plt.title("Overfitting: Loss")
plt.legend()

plt.tight_layout()
plt.show()


dropout_model = create_mlp(dropout_rate=0.3)

dropout_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

dropout_history = dropout_model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=10,
    batch_size=64,
    verbose=1
)

dropout_loss, dropout_accuracy = dropout_model.evaluate(
    x_test, y_test, verbose=0
)

print("Dropout Test Accuracy:", dropout_accuracy)


l2_model = create_mlp(l2_value=0.001)

l2_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

l2_history = l2_model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=10,
    batch_size=64,
    verbose=1
)

l2_loss, l2_accuracy = l2_model.evaluate(
    x_test, y_test, verbose=0
)

print("L2 Test Accuracy:", l2_accuracy)


augmentation = keras.Sequential([
    layers.RandomRotation(0.05),
    layers.RandomTranslation(0.05, 0.05)
])

augmentation_model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    augmentation,
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax")
])

x_train_images = x_train.reshape(-1, 28, 28, 1)
x_val_images = x_val.reshape(-1, 28, 28, 1)
x_test_images = x_test.reshape(-1, 28, 28, 1)

augmentation_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

augmentation_history = augmentation_model.fit(
    x_train_images, y_train,
    validation_data=(x_val_images, y_val),
    epochs=10,
    batch_size=64,
    verbose=1
)

aug_loss, aug_accuracy = augmentation_model.evaluate(
    x_test_images, y_test, verbose=0
)

print("Data Augmentation Test Accuracy:", aug_accuracy)


early_model = create_mlp(dropout_rate=0.2)

early_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

early_history = early_model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=30,
    batch_size=64,
    callbacks=[early_stopping],
    verbose=1
)

early_loss, early_accuracy = early_model.evaluate(
    x_test, y_test, verbose=0
)

print("Early Stopping Test Accuracy:", early_accuracy)
print("Epochs Completed:", len(early_history.history["loss"]))


def create_plain_mlp():
    inputs = keras.Input(shape=(784,))
    x = layers.Dense(256, activation="relu")(inputs)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inputs, outputs)


plain_model = create_plain_mlp()

plain_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

plain_history = plain_model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=10,
    batch_size=64,
    verbose=1
)

plain_loss, plain_accuracy = plain_model.evaluate(
    x_test, y_test, verbose=0
)

print("Plain MLP Accuracy:", plain_accuracy)


def create_residual_mlp():
    inputs = keras.Input(shape=(784,))

    x = layers.Dense(256, activation="relu")(inputs)
    residual = x

    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dense(256)(x)

    x = layers.Add()([x, residual])
    x = layers.Activation("relu")(x)

    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(10, activation="softmax")(x)

    return keras.Model(inputs, outputs)


residual_model = create_residual_mlp()

residual_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

residual_history = residual_model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=10,
    batch_size=64,
    verbose=1
)

residual_loss, residual_accuracy = residual_model.evaluate(
    x_test, y_test, verbose=0
)

print("Residual MLP Accuracy:", residual_accuracy)


plt.figure(figsize=(8, 5))

plt.plot(
    plain_history.history["val_accuracy"],
    label="Plain MLP"
)

plt.plot(
    residual_history.history["val_accuracy"],
    label="Residual MLP"
)

plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.title("Plain vs Residual MLP")
plt.legend()
plt.show()


final_results = {
    "Batch GD": batch_accuracy,
    "Stochastic GD": stochastic_accuracy,
    "Mini-Batch GD": minibatch_accuracy,
    "Dropout": dropout_accuracy,
    "L2 Regularization": l2_accuracy,
    "Data Augmentation": aug_accuracy,
    "Early Stopping": early_accuracy,
    "Plain MLP": plain_accuracy,
    "Residual MLP": residual_accuracy
}

print("\nFINAL RESULTS\n")

for name, accuracy in final_results.items():
    print(f"{name:25s}: {accuracy:.4f}")

plt.figure(figsize=(12, 6))
plt.bar(final_results.keys(), final_results.values())
plt.xticks(rotation=45, ha="right")
plt.ylabel("Test Accuracy")
plt.title("Final Fashion-MNIST Model Comparison")
plt.tight_layout()
plt.show()

print("EXPERIMENT COMPLETED SUCCESSFULLY!")
