
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import re
import string
from datasets import load_dataset
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

np.random.seed(42)
tf.random.set_seed(42)

dataset = load_dataset("fancyzhx/ag_news")

train_texts = dataset["train"]["text"][:12000]
train_labels = np.array(dataset["train"]["label"][:12000])

test_texts = dataset["test"]["text"][:3000]
test_labels = np.array(dataset["test"]["label"][:3000])

class_names = ["World", "Sports", "Business", "Sci/Tech"]

max_words = 20000
max_length = 150
char_length = 500

word_vectorizer = layers.TextVectorization(
    max_tokens=max_words,
    output_mode="int",
    output_sequence_length=max_length,
    standardize="lower_and_strip_punctuation"
)

word_vectorizer.adapt(train_texts)

char_vectorizer = layers.TextVectorization(
    max_tokens=100,
    output_mode="int",
    output_sequence_length=char_length,
    standardize=None,
    split="character"
)

char_vectorizer.adapt(train_texts)

X_train_word = word_vectorizer(np.array(train_texts))
X_test_word = word_vectorizer(np.array(test_texts))

X_train_char = char_vectorizer(np.array(train_texts))
X_test_char = char_vectorizer(np.array(test_texts))

def create_mean_model():
    inputs = keras.Input(shape=(max_length,))
    x = layers.Embedding(max_words, 128, mask_zero=True)(inputs)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(4, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="Mean_Pooled_Baseline")

def create_multi_kernel_cnn():
    inputs = keras.Input(shape=(max_length,))
    x = layers.Embedding(max_words, 128)(inputs)

    conv3 = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    conv4 = layers.Conv1D(128, 4, padding="same", activation="relu")(x)
    conv5 = layers.Conv1D(128, 5, padding="same", activation="relu")(x)

    pool3 = layers.GlobalMaxPooling1D()(conv3)
    pool4 = layers.GlobalMaxPooling1D()(conv4)
    pool5 = layers.GlobalMaxPooling1D()(conv5)

    x = layers.Concatenate()([pool3, pool4, pool5])
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(4, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="Multi_Kernel_CNN")

def create_fusion_model():
    word_input = keras.Input(shape=(max_length,), name="word_input")
    char_input = keras.Input(shape=(char_length,), name="char_input")

    word_embedding = layers.Embedding(max_words, 128)(word_input)
    word_conv = layers.Conv1D(128, 3, padding="same", activation="relu")(word_embedding)
    word_pool = layers.GlobalMaxPooling1D()(word_conv)

    char_embedding = layers.Embedding(100, 64)(char_input)
    char_conv = layers.Conv1D(64, 5, padding="same", activation="relu")(char_embedding)
    char_pool = layers.GlobalMaxPooling1D()(char_conv)

    combined = layers.Concatenate()([word_pool, char_pool])
    x = layers.Dense(128, activation="relu")(combined)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(4, activation="softmax")(x)

    return keras.Model(
        inputs=[word_input, char_input],
        outputs=outputs,
        name="Character_Word_Fusion"
    )

def compile_model(model):
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

mean_model = create_mean_model()
compile_model(mean_model)

mean_history = mean_model.fit(
    X_train_word,
    train_labels,
    epochs=5,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

mean_loss, mean_accuracy = mean_model.evaluate(
    X_test_word,
    test_labels,
    verbose=0
)

print("Mean Pooled Baseline Accuracy:", mean_accuracy * 100)

cnn_model = create_multi_kernel_cnn()
compile_model(cnn_model)

cnn_history = cnn_model.fit(
    X_train_word,
    train_labels,
    epochs=5,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

cnn_loss, cnn_accuracy = cnn_model.evaluate(
    X_test_word,
    test_labels,
    verbose=0
)

print("Multi-Kernel CNN Accuracy:", cnn_accuracy * 100)

fusion_model = create_fusion_model()
compile_model(fusion_model)

fusion_history = fusion_model.fit(
    [X_train_word, X_train_char],
    train_labels,
    epochs=5,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

fusion_loss, fusion_accuracy = fusion_model.evaluate(
    [X_test_word, X_test_char],
    test_labels,
    verbose=0
)

print("Character-Word Fusion Accuracy:", fusion_accuracy * 100)

models = ["Mean Pooled", "Multi-Kernel CNN", "Character-Word Fusion"]
accuracies = [
    mean_accuracy * 100,
    cnn_accuracy * 100,
    fusion_accuracy * 100
]

losses = [mean_loss, cnn_loss, fusion_loss]

plt.figure(figsize=(10, 5))
plt.bar(models, accuracies)
plt.title("AG News Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.xticks(rotation=15)
plt.show()

plt.figure(figsize=(10, 5))
plt.bar(models, losses)
plt.title("AG News Model Loss Comparison")
plt.ylabel("Loss")
plt.xticks(rotation=15)
plt.show()

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(mean_history.history["val_accuracy"], label="Mean Pooled")
plt.plot(cnn_history.history["val_accuracy"], label="Multi-Kernel CNN")
plt.plot(fusion_history.history["val_accuracy"], label="Character-Word Fusion")
plt.title("Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(mean_history.history["val_loss"], label="Mean Pooled")
plt.plot(cnn_history.history["val_loss"], label="Multi-Kernel CNN")
plt.plot(fusion_history.history["val_loss"], label="Character-Word Fusion")
plt.title("Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

predictions = fusion_model.predict(
    [X_test_word, X_test_char],
    verbose=0
)

predicted_labels = np.argmax(predictions, axis=1)

print("Classification Report:")
print(
    classification_report(
        test_labels,
        predicted_labels,
        target_names=class_names
    )
)

cm = confusion_matrix(test_labels, predicted_labels)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", xticks_rotation=45)
plt.title("Character-Word Fusion Confusion Matrix")
plt.show()

def introduce_spelling_errors(text):
    words = text.split()
    result = []

    for word in words:
        if len(word) > 4 and np.random.random() < 0.15:
            position = np.random.randint(1, len(word) - 1)
            word = word[:position] + word[position + 1] + word[position] + word[position + 2:]
        result.append(word)

    return " ".join(result)

noisy_test_texts = [
    introduce_spelling_errors(text)
    for text in test_texts
]

noisy_word = word_vectorizer(np.array(noisy_test_texts))
noisy_char = char_vectorizer(np.array(noisy_test_texts))

word_noisy_accuracy = mean_model.evaluate(
    noisy_word,
    test_labels,
    verbose=0
)[1]

cnn_noisy_accuracy = cnn_model.evaluate(
    noisy_word,
    test_labels,
    verbose=0
)[1]

fusion_noisy_accuracy = fusion_model.evaluate(
    [noisy_word, noisy_char],
    test_labels,
    verbose=0
)[1]

print("Mean Pooled Noisy Accuracy:", word_noisy_accuracy * 100)
print("Multi-Kernel CNN Noisy Accuracy:", cnn_noisy_accuracy * 100)
print("Character-Word Fusion Noisy Accuracy:", fusion_noisy_accuracy * 100)

plt.figure(figsize=(10, 5))
plt.bar(
    ["Mean Pooled", "Multi-Kernel CNN", "Character-Word Fusion"],
    [
        word_noisy_accuracy * 100,
        cnn_noisy_accuracy * 100,
        fusion_noisy_accuracy * 100
    ]
)
plt.title("Robustness to Spelling Errors")
plt.ylabel("Accuracy (%)")
plt.show()

mean_model.save("ag_news_mean_model.keras")
cnn_model.save("ag_news_multikernel_cnn.keras")
fusion_model.save("ag_news_character_word_fusion.keras")

print("All models saved successfully")
