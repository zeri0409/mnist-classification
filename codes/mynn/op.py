from abc import abstractmethod
import numpy as np


class Layer:
    def __init__(self) -> None:
        self.optimizable = True
        self.training = True

    @abstractmethod
    def forward(self, *args, **kwargs):
        pass

    @abstractmethod
    def backward(self, *args, **kwargs):
        pass

    def train(self):
        self.training = True

    def eval(self):
        self.training = False


class Linear(Layer):
    """
    Fully-connected layer with manual forward/backward propagation.
    """

    def __init__(
        self,
        in_dim,
        out_dim,
        initialize_method=None,
        weight_decay=False,
        weight_decay_lambda=1e-8,
    ) -> None:
        super().__init__()
        scale = np.sqrt(2.0 / max(1, in_dim))
        if initialize_method is None:
            self.W = np.random.randn(in_dim, out_dim).astype(np.float32) * scale
            self.b = np.zeros((1, out_dim), dtype=np.float32)
        else:
            self.W = initialize_method(size=(in_dim, out_dim)).astype(np.float32)
            self.b = initialize_method(size=(1, out_dim)).astype(np.float32)
        self.grads = {"W": None, "b": None}
        self.input = None
        self.params = {"W": self.W, "b": self.b}
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        self.input = X.astype(np.float32, copy=False)
        return self.input @ self.params["W"] + self.params["b"]

    def backward(self, grad: np.ndarray):
        grad = grad.astype(np.float32, copy=False)
        self.grads["W"] = self.input.T @ grad
        self.grads["b"] = np.sum(grad, axis=0, keepdims=True)
        return grad @ self.params["W"].T

    def clear_grad(self):
        self.grads = {"W": None, "b": None}


class conv2D(Layer):
    """
    Naive-but-vectorized 2D convolution layer.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        initialize_method=None,
        weight_decay=False,
        weight_decay_lambda=1e-8,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        scale = np.sqrt(2.0 / max(1, in_channels * kernel_size * kernel_size))
        if initialize_method is None:
            self.W = (
                np.random.randn(out_channels, in_channels, kernel_size, kernel_size).astype(np.float32)
                * scale
            )
            self.b = np.zeros((out_channels,), dtype=np.float32)
        else:
            self.W = initialize_method(
                size=(out_channels, in_channels, kernel_size, kernel_size)
            ).astype(np.float32)
            self.b = initialize_method(size=(out_channels,)).astype(np.float32)
        self.params = {"W": self.W, "b": self.b}
        self.grads = {"W": None, "b": None}
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda
        self.input = None
        self.input_padded = None
        self.windows = None

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        X = X.astype(np.float32, copy=False)
        self.input = X
        if self.padding > 0:
            X_pad = np.pad(
                X,
                ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
                mode="constant",
            )
        else:
            X_pad = X
        self.input_padded = X_pad

        k = self.kernel_size
        s = self.stride
        windows = np.lib.stride_tricks.sliding_window_view(X_pad, (k, k), axis=(2, 3))
        windows = windows[:, :, ::s, ::s, :, :]
        self.windows = windows
        out = np.einsum("ncxykl,ockl->noxy", windows, self.params["W"], optimize=True)
        out += self.params["b"][None, :, None, None]
        return out

    def backward(self, grads):
        grads = grads.astype(np.float32, copy=False)
        self.grads["b"] = np.sum(grads, axis=(0, 2, 3))
        self.grads["W"] = np.einsum("noxy,ncxykl->ockl", grads, self.windows, optimize=True)

        n, _, out_h, out_w = grads.shape
        _, in_channels, padded_h, padded_w = self.input_padded.shape
        dx_padded = np.zeros((n, in_channels, padded_h, padded_w), dtype=np.float32)
        s = self.stride

        for kh in range(self.kernel_size):
            for kw in range(self.kernel_size):
                contrib = np.einsum("noxy,oc->ncxy", grads, self.params["W"][:, :, kh, kw], optimize=True)
                dx_padded[:, :, kh : kh + s * out_h : s, kw : kw + s * out_w : s] += contrib

        if self.padding > 0:
            return dx_padded[:, :, self.padding : -self.padding, self.padding : -self.padding]
        return dx_padded

    def clear_grad(self):
        self.grads = {"W": None, "b": None}


class ReLU(Layer):
    """
    ReLU activation.
    """

    def __init__(self) -> None:
        super().__init__()
        self.input = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        return np.where(X < 0, 0, X)

    def backward(self, grads):
        assert self.input.shape == grads.shape
        return np.where(self.input < 0, 0, grads)


class Dropout(Layer):
    """
    Inverted dropout layer.
    """

    def __init__(self, p=0.5) -> None:
        super().__init__()
        self.p = p
        self.mask = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        if not self.training or self.p <= 0:
            self.mask = None
            return X
        keep_prob = 1.0 - self.p
        self.mask = (np.random.rand(*X.shape) < keep_prob).astype(np.float32) / keep_prob
        return X * self.mask

    def backward(self, grads):
        if self.mask is None:
            return grads
        return grads * self.mask


class MultiCrossEntropyLoss(Layer):
    """
    Cross-entropy loss for multi-class classification.
    """

    def __init__(self, model=None, max_classes=10) -> None:
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True
        self.predicts = None
        self.labels = None
        self.grads = None
        self.optimizable = False

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)

    def forward(self, predicts, labels):
        self.labels = labels.astype(np.int64, copy=False)
        if self.has_softmax:
            self.predicts = softmax(predicts)
        else:
            self.predicts = predicts.astype(np.float32, copy=False)
        idx = np.arange(self.labels.shape[0])
        return float(-np.mean(np.log(self.predicts[idx, self.labels] + 1e-12)))

    def backward(self):
        batch_size = self.labels.shape[0]
        grads = self.predicts.copy()
        grads[np.arange(batch_size), self.labels] -= 1.0
        grads /= batch_size
        self.grads = grads
        if self.model is not None:
            self.model.backward(self.grads)
        return self.grads

    def cancel_soft_max(self):
        self.has_softmax = False
        return self


class L2Regularization(Layer):
    """
    Simple helper for reporting regularization loss when needed.
    """

    def __init__(self, weight_decay_lambda=1e-4) -> None:
        super().__init__()
        self.weight_decay_lambda = weight_decay_lambda
        self.optimizable = False

    def forward(self, params):
        return 0.5 * self.weight_decay_lambda * sum(np.sum(p * p) for p in params)

    def backward(self, params):
        return [self.weight_decay_lambda * p for p in params]


def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition
