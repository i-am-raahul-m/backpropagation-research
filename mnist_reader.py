import numpy as np
import struct
from os.path import join
import math

from visualization import Visual


class MnistDataloader:
    def __init__(
        self,
        training_images_filepath,
        training_labels_filepath,
        test_images_filepath,
        test_labels_filepath,
    ):
        self.training_images_filepath = training_images_filepath
        self.training_labels_filepath = training_labels_filepath
        self.test_images_filepath = test_images_filepath
        self.test_labels_filepath = test_labels_filepath

    @staticmethod
    def read_images_labels(images_filepath, labels_filepath):
        with open(labels_filepath, "rb") as file:
            magic, num_labels = struct.unpack(">II", file.read(8))
            if magic != 2049:
                raise ValueError(f"Expected label magic number 2049, got {magic}")
            labels = np.fromfile(file, dtype=np.uint8)#.reshape(-1, 1)

        with open(images_filepath, "rb") as file:
            magic, num_images, rows, cols = struct.unpack(">IIII", file.read(16))
            if magic != 2051:
                raise ValueError(f"Expected image magic number 2051, got {magic}")
            pixels = np.fromfile(file, dtype=np.uint8)

        if labels.size != num_labels or num_labels != num_images:
            raise ValueError("Label count does not match the MNIST headers")

        images = pixels.reshape(num_images, rows * cols) / 256.0
        return images, labels


    def load_data(self):
        train = self.read_images_labels(
            self.training_images_filepath, self.training_labels_filepath
        )
        test = self.read_images_labels(
            self.test_images_filepath, self.test_labels_filepath
        )
        return train, test


    def load_alldata(self):
        train = self.read_images_labels(
            self.training_images_filepath, self.training_labels_filepath
        )
        test = self.read_images_labels(
            self.test_images_filepath, self.test_labels_filepath
        )
        
        features = np.concatenate((train[0], test[0]), axis=0)
        labels = np.concatenate((train[1], test[1]), axis=0)

        return features, labels


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Set file paths based on added MNIST Datasets
    input_path = './mnist'
    training_images_filepath = join(input_path, 'train-images-idx3-ubyte/train-images-idx3-ubyte')
    training_labels_filepath = join(input_path, 'train-labels-idx1-ubyte/train-labels-idx1-ubyte')
    test_images_filepath = join(input_path, 't10k-images-idx3-ubyte/t10k-images-idx3-ubyte')
    test_labels_filepath = join(input_path, 't10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte')


    # Load MNIST dataset
    mnist_dataloader = MnistDataloader(training_images_filepath, training_labels_filepath, test_images_filepath, test_labels_filepath)

    (x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()

    # Training dataset length
    train_L = y_train.shape[0]

    # Show some random training and test images
    examples_2_show = np.random.randint(0, train_L, size=21)
    example_images = x_train[examples_2_show, :]
    example_labels = y_train[examples_2_show]

    Visual.show_examples(example_images, example_labels)
    plt.show()