
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
import librosa

np.random.seed(42)
tf.random.set_seed(42)

input_size = 3
hidden_size = 4
output_size = 2
sequence_length = 5

Wx = np.random.randn(hidden_size, input_size) * 0.1
Wh = np.random.randn(hidden_size, hidden_size) * 0.1
Wy = np.random.randn(output_size, hidden_size) * 0.1
bh = np.zeros((hidden_size, 1))
by = np.zeros((output_size, 1))

X = np.random.randn(sequence_length, input_size, 1)
target = np.array([[1.0], [0.0]])

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)

def rnn_forward(X, Wx, Wh, Wy, bh, by):
    h = np.zeros((hidden_size, 1))
    hidden_states = []

    for t in range(X.shape[0]):
        h = np.tanh(Wx @ X[t] + Wh @ h + bh)
        hidden_states.append(h.copy())

    output = Wy @ h + by
    probabilities = softmax(output)

    loss = -np.sum(target * np.log(probabilities + 1e-8))

    return loss, probabilities, hidden_states

def rnn_backward(X, target, Wx, Wh, Wy, bh, by):
    loss, probabilities, hidden_states = rnn_forward(
        X, Wx, Wh, Wy, bh, by
    )

    dWx = np.zeros_like(Wx)
    dWh = np.zeros_like(Wh)
    dWy = np.zeros_like(Wy)
    dbh = np.zeros_like(bh)
    dby = np.zeros_like(by)

    dy = probabilities - target
    dWy = dy @ hidden_states[-1].T
    dby = dy

    dh = Wy.T @ dy

    for t in reversed(range(X.shape[0])):
        h = hidden_states[t]
        h_prev = hidden_states[t - 1] if t > 0 else np.zeros_like(h)

        dtanh = dh * (1 - h * h)

        dWx += dtanh @ X[t].T
        dWh += dtanh @ h_prev.T
        dbh += dtanh

        dh = Wh.T @ dtanh

    gradients = {
        "Wx": dWx,
        "Wh": dWh,
        "Wy": dWy,
        "bh": dbh,
        "by": dby
    }

    return gradients

loss, probabilities, hidden_states = rnn_forward(
    X, Wx, Wh, Wy, bh, by
)

gradients = rnn_backward(
    X, target, Wx, Wh, Wy, bh, by
)

print("Initial Loss:", loss)
print("Predicted Probabilities:", probabilities)
print("Target:", target)

def numerical_gradient(param_name, param, epsilon=1e-5):
    numerical_grad = np.zeros_like(param)

    for index in np.ndindex(param.shape):
        original = param[index]

        param[index] = original + epsilon
        loss1 = rnn_forward(X, Wx, Wh, Wy, bh, by)[0]

        param[index] = original - epsilon
        loss2 = rnn_forward(X, Wx, Wh, Wy, bh, by)[0]

        numerical_grad[index] = (loss1 - loss2) / (2 * epsilon)

        param[index] = original

    return numerical_grad

parameters = {
    "Wx": Wx,
    "Wh": Wh,
    "Wy": Wy,
    "bh": bh,
    "by": by
}

for name, parameter in parameters.items():
    numerical_grad = numerical_gradient(name, parameter)
    analytical_grad = gradients[name]

    difference = np.linalg.norm(
        numerical_grad - analytical_grad
    ) / (
        np.linalg.norm(numerical_grad) +
        np.linalg.norm(analytical_grad) + 1e-8
    )

    print(name, "Gradient Difference:", difference)

hidden_array = np.array(hidden_states).squeeze()

plt.figure(figsize=(10, 5))

for i in range(hidden_size):
    plt.plot(hidden_array[:, i], marker="o", label=f"Hidden Unit {i+1}")

plt.title("RNN Hidden State Evolution")
plt.xlabel("Time Step")
plt.ylabel("Hidden State Value")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(8, 5))
plt.imshow(hidden_array, cmap="viridis", aspect="auto")
plt.colorbar()
plt.title("Hidden State Heatmap")
plt.xlabel("Hidden Units")
plt.ylabel("Time Steps")
plt.show()

dataset_path = keras.utils.get_file(
    "free-spoken-digit-dataset.zip",
    origin="https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip",
    extract=True
)

audio_folder = os.path.join(
    os.path.dirname(dataset_path),
    "free-spoken-digit-dataset-master",
    "recordings"
)

features = []
labels = []

for filename in os.listdir(audio_folder):
    if filename.endswith(".wav"):
        digit = int(filename.split("_")[0])

        audio_path = os.path.join(audio_folder, filename)

        audio, sr = librosa.load(audio_path, sr=8000)

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=13,
            n_fft=256,
            hop_length=128
        )

        mfcc = mfcc.T

        if len(mfcc) > 100:
            mfcc = mfcc[:100]

        elif len(mfcc) < 100:
            padding = np.zeros((100 - len(mfcc), 13))
            mfcc = np.vstack([mfcc, padding])

        features.append(mfcc)
        labels.append(digit)

X_data = np.array(features, dtype=np.float32)
y_data = np.array(labels, dtype=np.int64)

print("MFCC Dataset Shape:", X_data.shape)
print("Labels Shape:", y_data.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X_data,
    y_data,
    test_size=0.2,
    random_state=42,
    stratify=y_data
)

scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train.reshape(-1, 13)
).reshape(X_train.shape)

X_test = scaler.transform(
    X_test.reshape(-1, 13)
).reshape(X_test.shape)

model = keras.Sequential([
    layers.Input(shape=(100, 13)),
    layers.SimpleRNN(64, return_sequences=True),
    layers.Dropout(0.2),
    layers.SimpleRNN(32),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

predictions = model.predict(X_test)
predicted_labels = np.argmax(predictions, axis=1)

print("Classification Report:")
print(
    classification_report(
        y_test,
        predicted_labels,
        labels=np.arange(10),
        zero_division=0
    )
)

cm = confusion_matrix(y_test, predicted_labels, labels=np.arange(10))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.arange(10)
)

display.plot(cmap="Blues")
plt.title("Spoken Digit Classification Confusion Matrix")
plt.show()

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("RNN Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("RNN Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 5))

for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.plot(X_test[i])
    plt.title(
        "Actual: " + str(y_test[i]) +
        "\nPredicted: " + str(predicted_labels[i])
    )
    plt.xlabel("Time Steps")

plt.tight_layout()
plt.show()

model.save("spoken_digit_rnn.keras")

print("RNN model saved successfully")
