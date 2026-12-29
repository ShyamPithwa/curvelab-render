"""Export fitted models as standalone NumPy functions."""


def polynomial_source(method, model):
    coefficients, h, center, scale, n = model
    name = 'f_' + method
    lines = ['import numpy as np', '', f'def {name}(x):',
             f'    z = (np.asarray(x, dtype=float) - ({center!r})) / {scale!r}',
             f'    c = {coefficients!r}']
    if method == 'qr':
        lines += ['    result = np.zeros_like(z)', '    for coefficient in reversed(c):',
                  '        result = result * z + coefficient', '    return result']
    elif method == 'chebyshev':
        lines += ['    p = [np.ones_like(z), z]',
                  '    for k in range(2, len(c)):',
                  '        p.append(2 * z * p[k-1] - p[k-2])',
                  '    return sum(c[k] * p[k] for k in range(len(c)))']
    elif method == 'arnoldi':
        lines += [f'    h = {h!r}', f'    p = [np.ones_like(z) / np.sqrt({n})]',
                  '    for k in range(len(c) - 1):',
                  '        v = z * p[k]',
                  '        for j in range(k + 1):',
                  '            v = v - h[j][k] * p[j]',
                  '        p.append(v / h[k+1][k])',
                  '    return sum(c[k] * p[k] for k in range(len(c)))']
    else:
        raise ValueError('Unknown polynomial method')
    return '\n'.join(lines) + '\n'


def neural_source(model):
    activation = model['activation']
    expressions = {
        'tanh': 'np.tanh(z)',
        'relu': 'np.maximum(z, 0)',
        'sigmoid': 'sigmoid(z)',
        'leaky_relu': 'np.where(z > 0, z, 0.01 * z)',
        'elu': 'np.where(z > 0, z, np.expm1(np.minimum(z, 0)))',
        'selu': '1.0507009873554805 * np.where(z > 0, z, 1.6732632423543772 * np.expm1(np.minimum(z, 0)))',
        'gelu': '0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))',
        'swish': 'z * sigmoid(z)',
        'softplus': 'np.logaddexp(0, z)',
    }
    lines = ['import numpy as np', '', 'def f_nn(x):',
             '    def sigmoid(z):',
             '        e = np.exp(-np.abs(z))',
             '        return np.where(z >= 0, 1 / (1 + e), e / (1 + e))',
             f"    a = np.expand_dims((np.asarray(x, dtype=float) - ({model['xcenter']!r})) / {model['xscale']!r}, -1)",
             f"    weights = {model['weights']!r}",
             f"    biases = {model['biases']!r}",
             '    for layer in range(len(weights)):',
             '        z = a @ np.asarray(weights[layer]) + np.asarray(biases[layer])',
             '        if layer < len(weights) - 1:',
             f'            a = {expressions[activation]}',
             '        else:',
             '            a = z',
             f"    return a[..., 0] * {model['yscale']!r} + ({model['ycenter']!r})"]
    return '\n'.join(lines) + '\n'
