from abc import abstractmethod
import numpy as np


class Optimizer:
    def __init__(self, init_lr, model, weight_decay=0.0) -> None:
        self.init_lr = init_lr
        self.model = model
        self.weight_decay = weight_decay

    @abstractmethod
    def step(self):
        pass


class SGD(Optimizer):
    def __init__(self, init_lr, model, weight_decay=0.0):
        super().__init__(init_lr, model, weight_decay)

    def step(self):
        for layer in self.model.layers:
            if getattr(layer, "optimizable", False):
                for key in layer.params.keys():
                    grad = layer.grads[key]
                    if grad is None:
                        continue
                    if key == "W":
                        decay = self.weight_decay if self.weight_decay > 0 else (
                            layer.weight_decay_lambda if layer.weight_decay else 0.0
                        )
                        if decay > 0:
                            grad = grad + decay * layer.params[key]
                    layer.params[key] -= self.init_lr * grad


class MomentGD(Optimizer):
    def __init__(self, init_lr, model, mu, weight_decay=0.0):
        super().__init__(init_lr, model, weight_decay)
        self.mu = mu
        self.velocity = {}
        for layer_idx, layer in enumerate(self.model.layers):
            if getattr(layer, "optimizable", False):
                for key, value in layer.params.items():
                    self.velocity[(layer_idx, key)] = np.zeros_like(value)

    def step(self):
        for layer_idx, layer in enumerate(self.model.layers):
            if getattr(layer, "optimizable", False):
                for key in layer.params.keys():
                    grad = layer.grads[key]
                    if grad is None:
                        continue
                    if key == "W":
                        decay = self.weight_decay if self.weight_decay > 0 else (
                            layer.weight_decay_lambda if layer.weight_decay else 0.0
                        )
                        if decay > 0:
                            grad = grad + decay * layer.params[key]
                    v_key = (layer_idx, key)
                    self.velocity[v_key] = self.mu * self.velocity[v_key] - self.init_lr * grad
                    layer.params[key] += self.velocity[v_key]
