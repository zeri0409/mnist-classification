import pickle
import numpy as np

from .op import Layer, Linear, ReLU, Dropout, conv2D


class Model_MLP(Layer):
    """
    Baseline MLP for MNIST classification.
    """

    def __init__(self, hidden_dim=None, dropout=0.0, size_list=None, act_func="ReLU", lambda_list=None):
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.size_list = None
        self.act_func = act_func
        self.lambda_list = lambda_list
        self.layers = []
        self.input_shape = None

        if size_list is not None:
            self._build_from_size_list(size_list, act_func, lambda_list)
        elif isinstance(hidden_dim, (list, tuple)):
            self._build_from_size_list(list(hidden_dim), act_func, lambda_list)
        elif hidden_dim is not None:
            self._build_from_size_list([28 * 28, int(hidden_dim), 10], act_func, lambda_list)

    def _build_from_size_list(self, size_list, act_func, lambda_list=None):
        self.size_list = list(size_list)
        self.act_func = act_func
        self.layers = []
        for i in range(len(self.size_list) - 1):
            layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
            if lambda_list is not None and i < len(lambda_list):
                layer.weight_decay = True
                layer.weight_decay_lambda = lambda_list[i]
            self.layers.append(layer)
            if i < len(self.size_list) - 2:
                if act_func == "ReLU":
                    self.layers.append(ReLU())
                    if self.dropout and self.dropout > 0:
                        self.layers.append(Dropout(self.dropout))
                else:
                    raise NotImplementedError(f"Unsupported activation: {act_func}")

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.layers, "Model has not been initialized yet."
        self.input_shape = X.shape
        outputs = X.reshape(X.shape[0], -1).astype(np.float32, copy=False)
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads.reshape(self.input_shape)

    def clear_grads(self):
        for layer in self.layers:
            if getattr(layer, "optimizable", False):
                layer.clear_grad()

    def params_and_grads(self):
        return self

    def train(self):
        for layer in self.layers:
            layer.train()

    def eval(self):
        for layer in self.layers:
            layer.eval()

    def save_model(self, save_path):
        payload = {
            "type": "mlp",
            "size_list": self.size_list,
            "act_func": self.act_func,
            "dropout": self.dropout,
            "layers": [],
        }
        for layer in self.layers:
            if getattr(layer, "optimizable", False):
                payload["layers"].append(
                    {
                        "class": "Linear",
                        "W": layer.params["W"],
                        "b": layer.params["b"],
                        "weight_decay": layer.weight_decay,
                        "lambda": layer.weight_decay_lambda,
                    }
                )
        with open(save_path, "wb") as f:
            pickle.dump(payload, f)

    def load_model(self, save_path):
        with open(save_path, "rb") as f:
            payload = pickle.load(f)
        self.hidden_dim = None
        self.dropout = payload.get("dropout", 0.0)
        self._build_from_size_list(payload["size_list"], payload.get("act_func", "ReLU"))
        linear_idx = 0
        for layer in self.layers:
            if getattr(layer, "optimizable", False):
                info = payload["layers"][linear_idx]
                layer.params["W"][...] = info["W"]
                layer.params["b"][...] = info["b"]
                layer.weight_decay = info.get("weight_decay", False)
                layer.weight_decay_lambda = info.get("lambda", 1e-8)
                linear_idx += 1

    def load(self, save_path):
        self.load_model(save_path)


class Model_CNN(Layer):
    """
    Simple CNN for MNIST:
    Conv(1->C, 3x3, stride=2) -> ReLU -> Conv(C->2C, 3x3, stride=2) -> ReLU
    -> Flatten -> Linear -> ReLU -> Linear
    """

    def __init__(self, channels=None, hidden_dim=128, dropout=0.0):
        self.channels = channels
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.layers = []
        self.feature_layers = []
        self.classifier_layers = []
        self.feature_shape = None
        self.input_shape = None

        if channels is not None:
            self._build(int(channels), int(hidden_dim))

    def _build(self, channels, hidden_dim):
        self.channels = channels
        self.hidden_dim = hidden_dim
        conv1 = conv2D(1, channels, kernel_size=3, stride=2, padding=1)
        relu1 = ReLU()
        conv2 = conv2D(channels, channels * 2, kernel_size=3, stride=2, padding=1)
        relu2 = ReLU()
        drop1 = Dropout(self.dropout) if self.dropout and self.dropout > 0 else None
        fc1 = Linear(channels * 2 * 7 * 7, hidden_dim)
        relu3 = ReLU()
        drop2 = Dropout(self.dropout) if self.dropout and self.dropout > 0 else None
        fc2 = Linear(hidden_dim, 10)

        self.feature_layers = [conv1, relu1, conv2, relu2]
        if drop1 is not None:
            self.feature_layers.append(drop1)
        self.classifier_layers = [fc1, relu3]
        if drop2 is not None:
            self.classifier_layers.append(drop2)
        self.classifier_layers.append(fc2)
        self.layers = self.feature_layers + self.classifier_layers

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.layers, "Model has not been initialized yet."
        self.input_shape = X.shape
        outputs = X.astype(np.float32, copy=False)
        for layer in self.feature_layers:
            outputs = layer(outputs)
        self.feature_shape = outputs.shape
        outputs = outputs.reshape(outputs.shape[0], -1)
        for layer in self.classifier_layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.classifier_layers):
            grads = layer.backward(grads)
        grads = grads.reshape(self.feature_shape)
        for layer in reversed(self.feature_layers):
            grads = layer.backward(grads)
        return grads.reshape(self.input_shape)

    def clear_grads(self):
        for layer in self.layers:
            if getattr(layer, "optimizable", False):
                layer.clear_grad()

    def params_and_grads(self):
        return self

    def train(self):
        for layer in self.layers:
            layer.train()

    def eval(self):
        for layer in self.layers:
            layer.eval()

    def save_model(self, save_path):
        payload = {
            "type": "cnn",
            "channels": self.channels,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "layers": [],
        }
        for layer in self.layers:
            if getattr(layer, "optimizable", False):
                payload["layers"].append(
                    {
                        "class": layer.__class__.__name__,
                        "W": layer.params["W"],
                        "b": layer.params["b"],
                        "weight_decay": layer.weight_decay,
                        "lambda": layer.weight_decay_lambda,
                    }
                )
        with open(save_path, "wb") as f:
            pickle.dump(payload, f)

    def load_model(self, save_path):
        with open(save_path, "rb") as f:
            payload = pickle.load(f)
        self.dropout = payload.get("dropout", 0.0)
        self._build(payload["channels"], payload["hidden_dim"])
        opt_layers = [layer for layer in self.layers if getattr(layer, "optimizable", False)]
        for layer, info in zip(opt_layers, payload["layers"]):
            layer.params["W"][...] = info["W"]
            layer.params["b"][...] = info["b"]
            layer.weight_decay = info.get("weight_decay", False)
            layer.weight_decay_lambda = info.get("lambda", 1e-8)

    def load(self, save_path):
        self.load_model(save_path)
