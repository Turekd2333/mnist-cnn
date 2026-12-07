from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

from drawapp import DrawApp


def main():
    # Načteme obrázky a jejich správné číslice.
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Přidáme jeden šedotónový kanál a převedeme pixely na rozsah 0 až 1.
    x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255
    x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255

    # Například číslice 1 má jedničku na druhé pozici, protože začínáme od 0.
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])

    model.compile(optimizer="adam", loss="categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(x_train, y_train, epochs=5, batch_size=64, validation_split=0.1)

    _, accuracy = model.evaluate(x_test, y_test)
    print(f"Testovací přesnost: {accuracy:.2%}")
    DrawApp(model)


if __name__ == "__main__":
    main()
