import tensorflow as tf
from keras import layers, models
import matplotlib.pyplot as plt

# ==============================
# Dataset Handler
# ==============================
class DatasetHandler:
    def __init__(self, dataset="cifar10"):
        self.dataset = dataset

    def load_data(self):
        if self.dataset == "cifar10":
            (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        elif self.dataset == "mnist":
            (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
            # expand channel dimension
            x_train = x_train[..., tf.newaxis]
            x_test = x_test[..., tf.newaxis]
        else:
            raise ValueError("Dataset not supported!")

        # normalize
        x_train = x_train.astype("float32") / 255.0
        x_test = x_test.astype("float32") / 255.0
        return (x_train, y_train), (x_test, y_test)


# ==============================
# Model Builder
# ==============================
class ImageClassifierModel:
    def __init__(self, input_shape, num_classes):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None

    def build(self):
        self.model = models.Sequential([
            layers.Conv2D(32, (3, 3), activation="relu", input_shape=self.input_shape),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dense(self.num_classes, activation="softmax")
        ])
        return self.model

    def compile(self, lr=0.001):
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )


# ==============================
# Trainer
# ==============================
class Trainer:
    def __init__(self, model, x_train, y_train, x_test, y_test, epochs=10, batch_size=64):
        self.model = model
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test
        self.epochs = epochs
        self.batch_size = batch_size
        self.history = None

    def train(self):
        self.history = self.model.fit(
            self.x_train, self.y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=(self.x_test, self.y_test)
        )
        return self.history

    def evaluate(self):
        return self.model.evaluate(self.x_test, self.y_test, verbose=2)

    def plot_history(self):
        if self.history:
            plt.plot(self.history.history["accuracy"], label="train acc")
            plt.plot(self.history.history["val_accuracy"], label="val acc")
            plt.legend()
            plt.show()


# ==============================
# Main Runner
# ==============================
if __name__ == "__main__":
    # 1. Load dataset
    dataset_handler = DatasetHandler("cifar10")
    (x_train, y_train), (x_test, y_test) = dataset_handler.load_data()

    # 2. Build model
    num_classes = 10
    input_shape = x_train.shape[1:]
    classifier = ImageClassifierModel(input_shape, num_classes)
    model = classifier.build()
    classifier.compile()

    # 3. Train & evaluate
    trainer = Trainer(model, x_train, y_train, x_test, y_test, epochs=5)
    trainer.train()
    trainer.plot_history()
    trainer.evaluate()

