import numpy as np
from os.path import join
from pathlib import Path
import random

from mnist_reader import MnistDataloader

rng = np.random.default_rng()


class Initialization:
    @staticmethod
    def xavier(fan_in: int, fan_out: int):
        return np.sqrt(2 / (fan_in + fan_out)) * rng.standard_normal((fan_in, fan_out))

    @staticmethod
    def he(fan_in: int, fan_out: int):
        return np.sqrt(2 / fan_in) * rng.standard_normal((fan_in, fan_out))


class MLP:
    @staticmethod
    def onehot(X: np.ndarray, vec_size: int) -> np.ndarray:
        batch_size = X.shape[0]
        assert len(X.shape) == 1 or len(X.shape) == 2 and X.shape[1] == 1, "Onehot encoding: Invalid input dimenions."

        if len(X.shape) == 1:
            X = X.reshape((batch_size, 1))

        result = np.zeros((batch_size, vec_size))
        np.put_along_axis(result, X, 1, axis=-1)

        return result

    @staticmethod
    def rev_onehot(X: np.ndarray) -> np.ndarray:
        return X.argmax(axis=-1)


    @staticmethod
    def relu(X: np.ndarray) -> np.ndarray:
        return np.maximum(X, 0)

    @staticmethod
    def d_relu(X: np.ndarray) -> np.ndarray:
        return X > 0

    @staticmethod
    def softmax(X: np.ndarray) -> np.ndarray:
        X_shifted = X - X.max(axis=-1, keepdims=True)
        X_exp = np.exp(X_shifted)
        denoms = X_exp.sum(axis=-1, keepdims=True)
        return X_exp / denoms

    @staticmethod
    def cross_entropy(Z: np.ndarray, Y: np.ndarray) -> float:
        Z_shifted = Z - Z.max(axis=-1, keepdims=True)

        log_probs = Z_shifted - np.log(
            np.exp(Z_shifted).sum(axis=-1, keepdims=True)
        )

        return -float((Y * log_probs).sum(axis=-1).mean())

    @staticmethod
    def d_softmax_cross_entropy(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return (P - Y) / Y.shape[0]


    @staticmethod
    def train_shuffle(X_train: np.ndarray, Y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        L = len(Y_train)

        shuffle_idx = [idx for idx in range(L)]
        random.shuffle(shuffle_idx)

        return X_train[shuffle_idx], Y_train[shuffle_idx]


    def save(self, model_file="mlp_1.npz", dir="models/"):
        dir_path = Path(dir)
        model_file = dir_path / model_file

        params = {}

        for l in range(1, self.N):
            params[f"W_{l}"] = self.W[l-1]
            params[f"B_{l}"] = self.B[l-1]

        np.savez(model_file, **params)


    def __init__(self, neuron_counts: list[int], W: list[np.ndarray], B: list[np.ndarray]):
        self.N = len(neuron_counts)
        assert all(n > 0 for n in neuron_counts), "MLP Constructor: neuron counts must be positive."
        assert self.N >= 2, "MLP Constructor: Total no. of layers in MLP must be atleast 2."

        # Order flag
        forward_available = False
        gradients_available = False

        # architecture constants
        self.neuron_counts = neuron_counts
        self.input_dims = neuron_counts[0]
        self.output_dims = neuron_counts[-1]

        # trainable params
        self.W = W
        self.B = B

        # pre-activations and activations
        self.Z = [np.empty((0, 0)) for _ in range(1, self.N)]
        self.A = [np.empty((0, 0)) for _ in range(self.N)]

        # gradients
        self.dZ = [np.empty((0, 0)) for _ in range(1, self.N)]
        self.dW = [np.empty((0, 0)) for _ in range(1, self.N)]
        self.dB = [np.empty((0, 0)) for _ in range(1, self.N)]


    @classmethod
    def init(cls, neuron_counts: list[int]):
        N = len(neuron_counts)

        W = [Initialization.he(neuron_counts[l-1], neuron_counts[l]) for l in range(1, N-1)]
        W.append(Initialization.xavier(neuron_counts[-2], neuron_counts[-1]))
        B = [np.zeros((1, neuron_counts[l])) for l in range(1, N)]

        return cls(neuron_counts, W, B)


    @classmethod
    def load(cls, model_file="mlp_1.npz", dir="models/"):
        dir_path = Path(dir)
        model_file = dir_path / model_file

        with np.load(model_file) as params:
            N = len(params.files) // 2 + 1

            # trainable params
            W = [params[f"W_{l}"] for l in range(1, N)]
            B = [params[f"B_{l}"] for l in range(1, N)]

        neuron_counts = [layer_weights.shape[0] for layer_weights in W]
        neuron_counts.append(W[-1].shape[1])

        return cls(neuron_counts, W, B)


    def forward(self, X: np.ndarray):
        assert len(X.shape) in (1, 2), "MLP forward: input array X must be 1D or 2D numpy array."
        assert X.shape[-1] == self.input_dims, "MLP forward: Dimension of input array X must be same as input_dims."

        if len(X.shape) == 1:
            X = np.expand_dims(X, axis=0)

        self.A[0] = X

        for l in range(1, self.N-1):
            self.Z[l-1] = self.A[l-1] @ self.W[l-1] + self.B[l-1]
            self.A[l] = self.relu(self.Z[l-1])

        self.Z[-1] = self.A[-2] @ self.W[-1] + self.B[-1]
        self.A[-1] = self.softmax(self.Z[-1])

        self.forward_available = True
        return self.A[-1]


    def backward(self, Y: np.ndarray):
        assert self.forward_available, "MLP backward: call MLP.forward() before MLP.backward()"
        assert Y.shape == self.A[-1].shape, "MLP backward: Dimension of labels array Y must be same as output_dims."

        self.dZ[-1] = self.d_softmax_cross_entropy(self.A[-1], Y)
        self.dW[-1] = self.A[-2].T @ self.dZ[-1]
        self.dB[-1] = self.dZ[-1].sum(axis=0, keepdims=True)

        for l in range(-2, -self.N, -1):
            self.dZ[l] = (self.dZ[l+1] @ self.W[l+1].T) * self.d_relu(self.Z[l])
            self.dW[l] = self.A[l-1].T @ self.dZ[l]
            self.dB[l] = self.dZ[l].sum(axis=0, keepdims=True)

        self.forward_available = False
        self.gradients_available = True


    def step(self, lr: float):
        assert self.gradients_available, "MLP step: call MLP.backward() before MLP.step()"

        for l in range(0, self.N-1):
            self.W[l] -= lr * self.dW[l]
            self.B[l] -= lr * self.dB[l]

        self.gradients_available = False


    def train(self, 
        X_train: np.ndarray, 
        Y_train: np.ndarray, 
        batch_size: int=8, 
        epochs: int=20, 
        lr: float=1e-3,
        shuffle: bool=False,
        model_file="mlp_1.npz",
        dir="models/"
    ):
        L = len(Y_train)
        num_batches = L // batch_size + (1 if L % batch_size else 0)

        best_acc = 0.0

        for epoch in range(1, epochs+1):
            if shuffle:
                X_train, Y_train = self.train_shuffle(X_train, Y_train)
            
            epoch_loss = 0.0
            total_correct = 0

            for batch in range(1, num_batches+1):
                st_idx = (batch - 1) * batch_size
                end_idx = st_idx + batch_size

                X_batch = X_train[st_idx: end_idx]
                Y_batch = Y_train[st_idx: end_idx]
                Y_batch_onehot = self.onehot(Y_batch, self.output_dims)

                Y_pred = self.rev_onehot(self.forward(X_batch))
                batch_loss = self.cross_entropy(self.Z[-1], Y_batch_onehot)

                self.backward(Y_batch_onehot)
                self.step(lr)

                epoch_loss += batch_loss * len(Y_batch)
                total_correct += np.count_nonzero(Y_batch == Y_pred)

            epoch_acc = total_correct / L
            if epoch_acc > best_acc:
                best_acc = epoch_acc
                self.save(model_file, dir)

            print(f"epoch {epoch}/{epochs}: Loss = {epoch_loss / L :.4f}, Acc = {epoch_acc: .4f}")


    def test(self, 
            X_test: np.ndarray, 
            Y_test: np.ndarray, 
            batch_size: int=8, 
        ):
            L = len(Y_test)
            num_batches = L // batch_size + (1 if L % batch_size else 0)

            total_correct = 0
    
            for batch in range(1, num_batches+1):
                st_idx = (batch - 1) * batch_size
                end_idx = st_idx + batch_size

                X_batch = X_test[st_idx: end_idx]
                Y_batch = Y_test[st_idx: end_idx]

                Y_pred = self.rev_onehot(self.forward(X_batch))
                total_correct += np.count_nonzero(Y_batch == Y_pred)

            return total_correct / L


if __name__ == "__main__":
    # Set file paths based on added MNIST Datasets
    input_path = './mnist'
    training_images_filepath = join(input_path, 'train-images-idx3-ubyte/train-images-idx3-ubyte')
    training_labels_filepath = join(input_path, 'train-labels-idx1-ubyte/train-labels-idx1-ubyte')
    test_images_filepath = join(input_path, 't10k-images-idx3-ubyte/t10k-images-idx3-ubyte')
    test_labels_filepath = join(input_path, 't10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte')


    # Load MNIST dataset
    mnist_dataloader = MnistDataloader(training_images_filepath, training_labels_filepath, test_images_filepath, test_labels_filepath)

    (x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()

    # architecture = [28*28, 256, 128, 10]
    # mlp = MLP.init(architecture)

    # mlp.train(
    #     x_train,
    #     y_train,
    #     batch_size=16,
    #     epochs=15,
    #     lr=1e-2,
    #     shuffle=True,
    #     model_file="mlp_1.npz",
    #     dir="models/"
    # )

    mlp = MLP.load(
        model_file="mlp_1.npz",
        dir="models/"
    )

    accuracy = mlp.test(
        x_test,
        y_test,
        batch_size=16
    )

    print(f"Accuracy: {accuracy: .4f}")
