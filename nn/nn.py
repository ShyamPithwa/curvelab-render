"""A small, from-scratch multilayer perceptron for 1D regression."""

import argparse
import json
from pathlib import Path

import numpy as np


DEFAULT_DATA = Path(__file__).resolve().parent.parent / 'no consecutive criteria' / 'dataset.txt'
ACTIVATIONS = ('tanh', 'relu', 'sigmoid')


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


def activate(z, name):
    if name == 'tanh':
        return np.tanh(z)
    if name == 'relu':
        return np.maximum(z, 0)
    # Clipping avoids overflow in exp for large negative inputs.
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def derivative(z, a, name):
    if name == 'tanh':
        return 1 - a * a
    if name == 'relu':
        return (z > 0).astype(float)
    return a * (1 - a)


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
            scale = np.sqrt(2 / fan_in) if activation == 'relu' and i < depth else np.sqrt(2 / (fan_in + fan_out))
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

    def train_steps(self, x, y, epochs, learning_rate, optimizer='adam', interval=None):
        if epochs < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('Epochs and learning rate must be positive')
        if optimizer not in ('adam', 'sgd'):
            raise ValueError('Unknown optimizer')
        params = self.weights + self.biases
        first = [np.zeros_like(p) for p in params]
        second = [np.zeros_like(p) for p in params]
        interval = interval or max(1, epochs // 100)
        yield 0, float(np.mean((self.forward(x)[0] - y) ** 2))
        for step in range(1, epochs + 1):
            loss, dw, db = self.gradients(x, y)
            if not np.isfinite(loss):
                raise ValueError('Training diverged. Try a smaller learning rate.')
            for p, g, m, v in zip(params, dw + db, first, second):
                if optimizer == 'sgd':
                    p -= learning_rate * g
                    continue
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                p -= learning_rate * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
            if step % interval == 0 or step == epochs:
                current_loss = float(np.mean((self.forward(x)[0] - y) ** 2))
                if not np.isfinite(current_loss):
                    raise ValueError('Training diverged. Try a smaller learning rate.')
                yield step, current_loss

    def train(self, x, y, epochs, learning_rate, optimizer='adam'):
        history = list(self.train_steps(x, y, epochs, learning_rate, optimizer))
        return history


def fit(path=DEFAULT_DATA, epochs=2000, activation='tanh', width=32, depth=2,
        learning_rate=0.01, seed=42, points=201):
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
    history = net.train(xn, yn, epochs, learning_rate)
    grid = np.linspace(x.min(), x.max(), points).reshape(-1, 1)
    curve = net.forward((grid - x_center) / x_scale)[0] * y_scale + y_center
    fitted = net.forward(xn)[0] * y_scale + y_center
    mse = float(np.mean((fitted - y) ** 2))
    return {
        'method': 'Neural network',
        'config': {'epochs': epochs, 'activation': activation, 'width': width,
                   'depth': depth, 'learning_rate': learning_rate, 'seed': seed},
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
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--points', type=int, default=201)
    parser.add_argument('--output', type=Path, help='Write JSON here instead of stdout')
    args = parser.parse_args()
    try:
        result = fit(args.data, args.epochs, args.activation, args.width, args.depth,
                     args.lr, args.seed, args.points)
        payload = json.dumps(result, allow_nan=False)
        if args.output:
            args.output.write_text(payload + '\n', encoding='utf-8')
        else:
            print(payload)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
