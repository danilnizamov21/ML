import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models

MODEL_PATH = "mnist_cnn.keras"


def load_data():
    # Keras автоматически скачает MNIST при первом запуске.
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Нормализация: значения пикселей из [0, 255] переводим в [0, 1].
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Добавляем канал яркости: (28, 28) -> (28, 28, 1).
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    return (x_train, y_train), (x_test, y_test)


def build_model():
    model = models.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(10, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )
    return model


def main():
    print("Загрузка датасета MNIST...")
    (x_train, y_train), (x_test, y_test) = load_data()

    print("Обучающая выборка:", x_train.shape)
    print("Тестовая выборка:", x_test.shape)

    model = build_model()
    model.summary()

    early_stopping = callbacks.EarlyStopping(
        monitor="val_accuracy", patience=2, restore_best_weights=True
    )

    print("\nОбучение модели...")
    model.fit(
        x_train,
        y_train,
        epochs=8,
        batch_size=128,
        validation_split=0.1,
        callbacks=[early_stopping],
        verbose=1,
    )

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nТочность на тестовой выборке: {accuracy:.4f}")

    model.save(MODEL_PATH)
    print(f"Модель сохранена в файл: {MODEL_PATH}")


if __name__ == "__main__":
    main()
