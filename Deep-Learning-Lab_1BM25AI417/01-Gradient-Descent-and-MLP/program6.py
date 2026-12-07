import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

np.random.seed(42)
tf.random.set_seed(42)

sequence_length = 30
memory_position = 2
num_samples = 6000

X_memory = np.random.randint(0, 2, (num_samples, sequence_length, 1)).astype(np.float32)
y_memory = X_memory[:, memory_position, 0].astype(np.int32)

X_train_mem, X_test_mem, y_train_mem, y_test_mem = train_test_split(
    X_memory, y_memory, test_size=0.2, random_state=42, stratify=y_memory
)

def build_memory_model(cell_type):
    model = keras.Sequential([
        layers.Input(shape=(sequence_length, 1)),
        cell_type(64),
        layers.Dense(32, activation="relu"),
        layers.Dense(2, activation="softmax")
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

memory_models = {}
memory_results = {}

for name, cell in [
    ("SimpleRNN", layers.SimpleRNN),
    ("LSTM", layers.LSTM),
    ("GRU", layers.GRU)
]:
    model = build_memory_model(cell)
    start_time = time.time()
    history = model.fit(
        X_train_mem,
        y_train_mem,
        epochs=12,
        batch_size=64,
        validation_split=0.2,
        verbose=0
    )
    training_time = time.time() - start_time
    test_loss, test_accuracy = model.evaluate(X_test_mem, y_test_mem, verbose=0)
    memory_models[name] = model
    memory_results[name] = {
        "Accuracy": test_accuracy,
        "Parameters": model.count_params(),
        "Training Time": training_time,
        "History": history.history
    }
    print(name)
    print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
    print("Parameters:", model.count_params())
    print("Training Time:", round(training_time, 2), "seconds")

memory_comparison = pd.DataFrame([
    {
        "Model": name,
        "Accuracy": values["Accuracy"],
        "Parameters": values["Parameters"],
        "Training Time": values["Training Time"]
    }
    for name, values in memory_results.items()
])

print("\nMemory Task Comparison")
print(memory_comparison)

plt.figure(figsize=(10, 5))
for name, values in memory_results.items():
    plt.plot(values["History"]["val_accuracy"], label=name)
plt.title("Memory Task Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.show()

def gradient_experiment(cell_type, clip_value=None):
    model = keras.Sequential([
        layers.Input(shape=(100, 8)),
        cell_type(64),
        layers.Dense(1, activation="sigmoid")
    ])

    optimizer = keras.optimizers.Adam(
        learning_rate=0.01,
        clipnorm=clip_value
    )

    loss_function = keras.losses.BinaryCrossentropy()

    X = tf.random.normal((32, 100, 8)) * 5
    y = tf.cast(tf.random.uniform((32,)) > 0.5, tf.float32)

    gradient_norms = []
    losses = []

    for step in range(30):
        with tf.GradientTape() as tape:
            predictions = model(X, training=True)
            loss = loss_function(y, tf.squeeze(predictions))

        gradients = tape.gradient(loss, model.trainable_variables)

        global_norm = tf.linalg.global_norm(gradients)
        gradient_norms.append(float(global_norm))
        losses.append(float(loss))

        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    return gradient_norms, losses

gradient_results = {}

for name, cell in [
    ("SimpleRNN", layers.SimpleRNN),
    ("LSTM", layers.LSTM),
    ("GRU", layers.GRU)
]:
    gradient_results[name + " Without Clipping"] = gradient_experiment(cell, None)
    gradient_results[name + " With Clipping"] = gradient_experiment(cell, 1.0)

plt.figure(figsize=(12, 6))
for name, values in gradient_results.items():
    plt.plot(values[0], label=name)
plt.title("Gradient Norm Comparison")
plt.xlabel("Training Step")
plt.ylabel("Gradient Global Norm")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(12, 6))
for name, values in gradient_results.items():
    plt.plot(values[1], label=name)
plt.title("Training Loss During Gradient Experiment")
plt.xlabel("Training Step")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

vocab_size = 10000
max_length = 200
num_sentiment_samples = 10000

positive_words = [
    "good", "great", "excellent", "amazing", "wonderful",
    "love", "enjoy", "happy", "best", "beautiful",
    "perfect", "fantastic", "awesome", "brilliant", "fun"
]

negative_words = [
    "bad", "terrible", "awful", "horrible", "hate",
    "boring", "worst", "poor", "sad", "disappointing",
    "waste", "ugly", "dull", "annoying", "painful"
]

neutral_words = [
    "movie", "film", "story", "actor", "scene",
    "character", "music", "plot", "time", "screen",
    "watch", "people", "day", "place", "thing"
]

all_words = positive_words + negative_words + neutral_words
word_index = {word: i + 1 for i, word in enumerate(all_words)}

sentences = []
sentiment_labels = []

for i in range(num_sentiment_samples):
    sentiment = np.random.randint(0, 2)
    selected = positive_words if sentiment == 1 else negative_words
    sentence_length = np.random.randint(8, 35)
    words = []

    for j in range(sentence_length):
        if j % 4 == 0:
            words.append(np.random.choice(selected))
        else:
            words.append(np.random.choice(neutral_words + selected))

    sentences.append([word_index[word] for word in words])
    sentiment_labels.append(sentiment)

X_sentiment = keras.utils.pad_sequences(
    sentences,
    maxlen=max_length,
    padding="post",
    truncating="post"
)

y_sentiment = np.array(sentiment_labels, dtype=np.int32)

X_train, X_test, y_train, y_test = train_test_split(
    X_sentiment,
    y_sentiment,
    test_size=0.2,
    random_state=42,
    stratify=y_sentiment
)

def build_sentiment_model(model_type):
    inputs = keras.Input(shape=(max_length,))
    embedding = layers.Embedding(
        input_dim=vocab_size,
        output_dim=64,
        mask_zero=True
    )(inputs)

    if model_type == "SimpleRNN":
        x = layers.SimpleRNN(64)(embedding)

    elif model_type == "LSTM":
        x = layers.LSTM(64)(embedding)

    elif model_type == "GRU":
        x = layers.GRU(64)(embedding)

    elif model_type == "Stacked LSTM":
        x = layers.LSTM(64, return_sequences=True)(embedding)
        x = layers.LSTM(32)(x)

    elif model_type == "Bidirectional LSTM":
        x = layers.Bidirectional(layers.LSTM(64))(embedding)

    elif model_type == "Bidirectional GRU":
        x = layers.Bidirectional(layers.GRU(64))(embedding)

    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model

sentiment_models = {}
sentiment_results = {}

model_types = [
    "SimpleRNN",
    "LSTM",
    "GRU",
    "Stacked LSTM",
    "Bidirectional LSTM",
    "Bidirectional GRU"
]

for model_type in model_types:
    model = build_sentiment_model(model_type)

    start_time = time.time()

    history = model.fit(
        X_train,
        y_train,
        epochs=5,
        batch_size=64,
        validation_split=0.2,
        verbose=0
    )

    training_time = time.time() - start_time

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    predictions = model.predict(X_test, verbose=0).ravel()
    predicted_labels = (predictions >= 0.5).astype(int)

    sentiment_models[model_type] = model

    sentiment_results[model_type] = {
        "Accuracy": test_accuracy,
        "Parameters": model.count_params(),
        "Training Time": training_time,
        "History": history.history,
        "Predictions": predicted_labels
    }

    print("\n", model_type)
    print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
    print("Parameters:", model.count_params())
    print("Training Time:", round(training_time, 2), "seconds")

    print(classification_report(
        y_test,
        predicted_labels,
        zero_division=0
    ))

sentiment_comparison = pd.DataFrame([
    {
        "Model": name,
        "Accuracy": values["Accuracy"],
        "Parameters": values["Parameters"],
        "Training Time": values["Training Time"]
    }
    for name, values in sentiment_results.items()
])

print("\nSentiment Classification Comparison")
print(sentiment_comparison.to_string(index=False))

plt.figure(figsize=(12, 6))
plt.bar(
    sentiment_comparison["Model"],
    sentiment_comparison["Accuracy"]
)
plt.title("Sentiment Model Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Test Accuracy")
plt.xticks(rotation=30)
plt.grid(axis="y")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
plt.bar(
    sentiment_comparison["Model"],
    sentiment_comparison["Parameters"]
)
plt.title("Model Parameter Count Comparison")
plt.xlabel("Model")
plt.ylabel("Number of Parameters")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
plt.bar(
    sentiment_comparison["Model"],
    sentiment_comparison["Training Time"]
)
plt.title("Model Training Time Comparison")
plt.xlabel("Model")
plt.ylabel("Seconds")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
for name, values in sentiment_results.items():
    plt.plot(values["History"]["val_accuracy"], label=name)
plt.title("Sentiment Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.show()

best_model_name = sentiment_comparison.sort_values(
    "Accuracy",
    ascending=False
).iloc[0]["Model"]

best_model = sentiment_models[best_model_name]
best_model.save("best_recurrent_sentiment_model.keras")

print("\nBest Sentiment Model:", best_model_name)
print("Best Model Saved Successfully")