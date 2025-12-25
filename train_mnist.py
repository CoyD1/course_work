# train_mnist.py
import tensorflow as tf
import os

# Создаём папки, если их нет
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Загружаем MNIST
print("Загружаем MNIST...")
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Сохраняем СЫРЫЕ данные (0–255) в .bin — для C++
print("Сохраняем данные в data/...")
x_train.tofile("data/train_images.bin")
y_train.tofile("data/train_labels.bin")
x_test.tofile("data/test_images.bin")
y_test.tofile("data/test_labels.bin")

# Нормализуем данные (0.0–1.0) — для обучения
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Создаём простую нейросеть
print("Создаём модель...")
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),      # вход: картинка 28x28
    tf.keras.layers.Flatten(),                  # превращаем в список из 784 чисел
    tf.keras.layers.Dense(128, activation="relu"),  # первый слой
    tf.keras.layers.Dense(10, activation="softmax") # выход: 10 цифр (0–9)
])

# Говорим модели, как учиться
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",  # как измерять ошибку
    metrics=["accuracy"]                     # как считать точность
)

# Учим модель (2 раза показываем все 60 000 картинок)
print("Обучаем модель...")
model.fit(x_train, y_train, epochs=2, batch_size=32, validation_data=(x_test, y_test))

# Сохраняем модель для C++
print("Экспортируем модель в models/mnist_model...")
model.export("models/mnist_model")

print("\n Готово!")
print("- Данные: data/*.bin")
print("- Модель: models/mnist_model/")