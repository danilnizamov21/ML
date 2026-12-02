import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_PATH = "mnist_cnn.keras"

# Загрузка модели
model = tf.keras.models.load_model(MODEL_PATH)

# Загрузка изображения
path = input("Введите путь к изображению: ")

image = Image.open(path).convert("L")

# Инверсия, если фон белый
if np.asarray(image).mean() > 127:
    image = ImageOps.invert(image)

# Изменение размера и подготовка изображения
image.thumbnail((20, 20))

canvas = Image.new("L", (28, 28), 0)
canvas.paste(image, ((28 - image.width) // 2, (28 - image.height) // 2))

image = np.asarray(canvas, dtype="float32") / 255.0
image = image.reshape(1, 28, 28, 1)

# Предсказание
prediction = model.predict(image, verbose=0)
digit = np.argmax(prediction)

print(f"Распознанная цифра: {digit}")
print(f"Точность предсказания: {prediction[0][digit] * 100:.2f}%")
