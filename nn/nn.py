"""A small, from-scratch multilayer perceptron for 1D regression."""

import argparse
import json
from pathlib import Path

import numpy as np


DEFAULT_DATA = Path(__file__).resolve().parent.parent / 'no consecutive criteria' / 'dataset.txt'
ACTIVATIONS = ('tanh', 'relu', 'sigmoid', 'leaky_relu', 'elu', 'selu', 'gelu', 'swish', 'softplus')
# Approximate per-neuron forward/derivative costs and initialization scale cost.
ACTIVATION_COSTS = {
    'tanh': (1, 2, 3), 'relu': (1, 0, 2), 'sigmoid': (4, 2, 3),
    'leaky_relu': (2, 1, 2), 'elu': (5, 2, 3), 'selu': (6, 3, 3),
    'gelu': (9, 10, 3), 'swish': (6, 4, 3), 'softplus': (5, 4, 3),
}
SELU_ALPHA = 1.6732632423543772
SELU_SCALE = 1.0507009873554805


def parse_table(text):
    """Read two finite columns, allowing whitespace or commas and # comments."""
    rows = []
    for number, line in enumerate(str(text).lstrip('\ufeff').splitlines(), 1):
        fields = line.split('#', 1)[0].replace(',', ' ').split()
        if not fields:
            continue
        try:
            if len(fields) != 2:
                raise ValueError
            row = [float(value) for value in fields]
            if not np.isfinite(row).all():
                raise ValueError
        except ValueError as exc:
            raise ValueError(f'Expected two finite numbers on line {number}') from exc
        rows.append(row)
    data = np.asarray(rows, dtype=float)
    if len(data) < 2 or np.ptp(data[:, 0]) == 0:
        raise ValueError('At least two points with distinct x values are required')
    return data[:, :1], data[:, 1:2]


def load_data(path):
    return parse_table(Path(path).read_text(encoding='utf-8-sig'))


def sigmoid(z):
    exp = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + exp), exp / (1 + exp))


def gelu_tanh(z):
    return np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3))


def activate(z, name):
    if name == 'tanh':
        return np.tanh(z)
    if name == 'relu':
        return np.maximum(z, 0)
    if name == 'sigmoid':
        return sigmoid(z)
    if name == 'leaky_relu':
        return np.where(z > 0, z, 0.01 * z)
    if name in ('elu', 'selu'):
        alpha = SELU_ALPHA if name == 'selu' else 1.0
        scale = SELU_SCALE if name == 'selu' else 1.0
        return scale * np.where(z > 0, z, alpha * np.expm1(np.minimum(z, 0)))
    if name == 'gelu':
        return 0.5 * z * (1 + gelu_tanh(z))
    if name == 'swish':
        return z * sigmoid(z)
    if name == 'softplus':
        return np.logaddexp(0, z)
    raise ValueError('Unknown activation')


def derivative(z, a, name):
    if name == 'tanh':
        return 1 - a * a
    if name == 'relu':
        return (z > 0).astype(float)
    if name == 'sigmoid':
        return a * (1 - a)
    if name == 'leaky_relu':
        return np.where(z > 0, 1.0, 0.01)
    if name in ('elu', 'selu'):
        alpha = SELU_ALPHA if name == 'selu' else 1.0
        scale = SELU_SCALE if name == 'selu' else 1.0
        return scale * np.where(z > 0, 1.0, alpha * np.exp(np.minimum(z, 0)))
    if name == 'gelu':
        t = gelu_tanh(z)
        return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * np.sqrt(2 / np.pi) * (1 + 3 * 0.044715 * z ** 2)
    if name == 'swish':
        s = sigmoid(z)
        return s + z * s * (1 - s)
    if name == 'softplus':
        return sigmoid(z)
    raise ValueError('Unknown activation')


class Network:
    """Dense hidden layers and a linear output, trained with Adam."""

    def __init__(self, width=32, depth=2, activation='tanh', seed=42):
        if width < 1 or depth < 1 or activation not in ACTIVATIONS:
            raise ValueError('Invalid network configuration')
        self.activation = activation
        rng = np.random.default_rng(seed)
        sizes = [1] + [width] * depth + [1]
        self.weights = []
        self.biases = []
        for i, (fan_in, fan_out) in enumerate(zip(sizes, sizes[1:])):
            if i < depth and activation == 'relu':
                scale = np.sqrt(2 / fan_in)
            elif i < depth and activation == 'leaky_relu':
                scale = np.sqrt(2 / ((1 + 0.01 ** 2) * fan_in))
            elif i < depth and activation == 'selu':
                scale = np.sqrt(1 / fan_in)
            else:
                scale = np.sqrt(2 / (fan_in + fan_out))
            self.weights.append(rng.normal(0, scale, (fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out)))

    def forward(self, x):
        activations = [x]
        preactivations = []
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = activations[-1] @ w + b
            preactivations.append(z)
            activations.append(activate(z, self.activation) if i < len(self.weights) - 1 else z)
        return activations[-1], (activations, preactivations)

    def gradients(self, x, y):
        prediction, (a, z) = self.forward(x)
        loss = float(np.mean((prediction - y) ** 2))
        delta = 2 * (prediction - y) / y.size
        dw = [None] * len(self.weights)
        db = [None] * len(self.weights)
        for i in reversed(range(len(self.weights))):
            dw[i] = a[i].T @ delta
            db[i] = np.sum(delta, axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.weights[i].T) * derivative(z[i-1], a[i], self.activation)
        return loss, dw, db

    def train_steps(self, x, y, epochs, learning_rate, optimizer='adam', interval=None,
                    batch_size=None, seed=42, include_predictions=False):
        if epochs < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('Epochs and learning rate must be positive')
        if optimizer not in ('adam', 'sgd'):
            raise ValueError('Unknown optimizer')
        batch_size = len(x) if batch_size is None else batch_size
        if type(batch_size) is not int or not 1 <= batch_size <= len(x):
            raise ValueError('Batch size must be an integer from 1 to the number of samples')
        params = self.weights + self.biases
        first = [np.zeros_like(p) for p in params] if optimizer == 'adam' else None
        second = [np.zeros_like(p) for p in params] if optimizer == 'adam' else None
        rng = np.random.default_rng(seed)
        update = 0
        interval = interval or max(1, epochs // 100)
        prediction = self.forward(x)[0]
        loss = float(np.mean((prediction - y) ** 2))
        yield (0, loss, prediction) if include_predictions else (0, loss)
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch_size):
                indices = order[start:start + batch_size]
                loss, dw, db = self.gradients(x[indices], y[indices])
                if not np.isfinite(loss):
                    raise ValueError('Training diverged. Try a smaller learning rate.')
                update += 1
                if optimizer == 'sgd':
                    for p, g in zip(params, dw + db):
                        p -= learning_rate * g
                else:
                    correction1 = 1 - 0.9 ** update
                    correction2 = 1 - 0.999 ** update
                    for p, g, m, v in zip(params, dw + db, first, second):
                        m *= 0.9
                        m += 0.1 * g
                        v *= 0.999
                        v += 0.001 * g * g
                        p -= learning_rate * (m / correction1) / (np.sqrt(v / correction2) + 1e-8)
            if epoch % interval == 0 or epoch == epochs:
                prediction = self.forward(x)[0]
                current_loss = float(np.mean((prediction - y) ** 2))
                if not np.isfinite(current_loss):
                    raise ValueError('Training diverged. Try a smaller learning rate.')
                yield ((epoch, current_loss, prediction) if include_predictions
                       else (epoch, current_loss))

    def train(self, x, y, epochs, learning_rate, optimizer='adam', batch_size=None, seed=42):
        history = list(self.train_steps(x, y, epochs, learning_rate, optimizer,
                                        batch_size=batch_size, seed=seed))
        return history


def fit(path=DEFAULT_DATA, epochs=2000, activation='tanh', width=32, depth=2,
        learning_rate=0.01, seed=42, points=201, batch_size=None):
    if points < 2:
        raise ValueError('At least two output points are required')
    x, y = load_data(path)
    x_center = (x.min() + x.max()) / 2
    x_scale = (x.max() - x.min()) / 2
    y_center = float(y.mean())
    y_scale = float(y.std()) or 1.0
    xn = (x - x_center) / x_scale
    yn = (y - y_center) / y_scale
    net = Network(width, depth, activation, seed)
    batch_size = len(xn) if batch_size is None else batch_size
    history = net.train(xn, yn, epochs, learning_rate, batch_size=batch_size, seed=seed)
    grid = np.linspace(x.min(), x.max(), points).reshape(-1, 1)
    curve = net.forward((grid - x_center) / x_scale)[0] * y_scale + y_center
    fitted = net.forward(xn)[0] * y_scale + y_center
    mse = float(np.mean((fitted - y) ** 2))
    return {
        'method': 'Neural network',
        'config': {'epochs': epochs, 'activation': activation, 'width': width,
                   'depth': depth, 'learning_rate': learning_rate, 'seed': seed,
                   'batch_size': batch_size},
        'mse': mse, 'rmse': float(np.sqrt(mse)),
        'curve': [{'x': float(a), 'y': float(b)} for a, b in zip(grid[:, 0], curve[:, 0])],
        'history': [{'epoch': e, 'mse': float(loss * y_scale ** 2)} for e, loss in history],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--epochs', type=int, default=2000)
    parser.add_argument('--activation', choices=ACTIVATIONS, default='tanh')
    parser.add_argument('--width', type=int, default=32, help='Neurons per hidden layer')
    parser.add_argument('--depth', type=int, default=2, help='Number of hidden layers')
    parser.add_argument('--batch-size', type=int, help='Samples per optimizer update (default: full dataset)')
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--points', type=int, default=201)
    parser.add_argument('--output', type=Path, help='Write JSON here instead of stdout')
    args = parser.parse_args()
    try:
        result = fit(args.data, args.epochs, args.activation, args.width, args.depth,
                     args.lr, args.seed, args.points, args.batch_size)
        payload = json.dumps(result, allow_nan=False)
        if args.output:
            args.output.write_text(payload + '\n', encoding='utf-8')
        else:
            print(payload)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
