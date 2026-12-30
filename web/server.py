"""Local website and streaming experiment endpoint. Run with python web/server.py."""
import argparse
import ast
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from uuid import uuid4
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / 'web'
sys.path.insert(0, str(ROOT / 'nn'))
sys.path.insert(0, str(WEB))
import numpy as np
from nn import Network, load_data, parse_table, activate, ACTIVATIONS, ACTIVATION_COSTS
from model_source import neural_source, polynomial_source
from model_math import neural_math, polynomial_math
from latex_export import full_latex
from analysis_report import build_report


def model_event(method, model):
    if method == 'nn':
        return {'type': 'model', 'method': method, 'source': neural_source(model),
                'math': neural_math(model), 'latex_full': full_latex(method, model)}
    return {'type': 'model', 'method': method, 'source': polynomial_source(method, model),
            'math': polynomial_math(method, model), 'latex_full': full_latex(method, model)}

try:
    import approx_native
except ImportError as exc:
    raise SystemExit('Native module unavailable. Install requirements and run python web/build_native.py. '
                     + str(exc)) from exc

DATA_ROOT = ROOT / 'Data-set-for-polynomial-regression-main'
FILES = {p.relative_to(DATA_ROOT).as_posix(): p for p in sorted(DATA_ROOT.rglob('*'))
         if p.is_file() and p.suffix.lower() in ('.csv', '.txt')}
UPLOADS = {}
DATA_LOCK = threading.Lock()
RUN_SLOTS = threading.BoundedSemaphore(2)
NN_CACHE_LOCK = threading.Lock()
NN_CACHE = OrderedDict()
NN_CACHE_MAX_MODELS = 64
NN_CACHE_MAX_PARAMETERS = 2_000_000
REPORT_CACHE_LOCK = threading.Lock()
REPORT_CACHE = OrderedDict()
REPORT_CACHE_MAX = 8
POLY_CACHE_LOCK = threading.Lock()
POLY_CACHE = OrderedDict()
POLY_CACHE_MAX = 96
MAX_UPLOAD_BYTES = 1_000_000
MAX_UPLOAD_POINTS = 20000
MAX_DEGREE = 20
OPTIMIZERS = ('adam', 'sgd')

# Presets are paired only with datasets whose underlying function is known.
FUNCTION_PRESETS = [
    {'id': 'sine', 'label': 'Sine · sin(x)', 'expression': 'np.sin(x)',
     'datasets': [k for k in FILES if k.startswith('sine/')]},
    {'id': 'gaussian', 'label': 'Gaussian · exp(−x²/2) / √(2π)',
     'expression': 'np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)',
     'datasets': [k for k in FILES if k.startswith('gaussian/')]},
    {'id': 'exponential', 'label': 'Exponential · exp(x)', 'expression': 'np.exp(x)',
     'datasets': [k for k in FILES if k.startswith('exponential/')]},
    {'id': 'sine_pi', 'label': 'Sine · sin(πx)', 'expression': 'np.sin(np.pi * x)',
     'datasets': [k for k in FILES if k.startswith('stress_tests/basic/sine_')]},
    {'id': 'runge', 'label': 'Runge · 1 / (1 + 25x²)', 'expression': '1 / (1 + 25 * x**2)',
     'datasets': [k for k in FILES if k.endswith(('1_runge_50_points.txt',
                  '5_noisy_runge_50_points.txt', 'x7_runge_21.txt'))]},
    {'id': 'absolute', 'label': 'Absolute value · |x|', 'expression': 'np.abs(x)',
     'datasets': [k for k in FILES if k.endswith('2_abs_50_points.txt')]},
    {'id': 'sign', 'label': 'Sign · sign(x)', 'expression': 'np.sign(x)',
     'datasets': [k for k in FILES if k.endswith('3_sign_50_points.txt')]},
    {'id': 'highfreq', 'label': 'High-frequency sine · sin(25πx)',
     'expression': 'np.sin(25 * np.pi * x)',
     'datasets': [k for k in FILES if k.endswith('x1_highfreq_400.txt')]},
    {'id': 'sine_gap', 'label': 'Sine · sin(3πx)', 'expression': 'np.sin(3 * np.pi * x)',
     'datasets': [k for k in FILES if k.endswith('x5_gap_100.txt')]},
    {'id': 'chebyshev', 'label': 'Chebyshev · 10 T₁₅(x)',
     'expression': '10 * cheb15(x)',
     'datasets': [k for k in FILES if k.endswith('chebyshev_T15_50_points.txt')]},
    {'id': 'needle', 'label': 'Narrow Gaussian · exp(−2000x²)',
     'expression': 'np.exp(-2000 * x**2)',
     'datasets': [k for k in FILES if k.endswith('x2_needle_201.txt')]},
    {'id': 'nearpole', 'label': 'Near pole · 1 / (1.01 − x)',
     'expression': '1 / (1.01 - x)',
     'datasets': [k for k in FILES if k.endswith('x4_nearpole_100.txt')]},
    {'id': 'outliers', 'label': 'Sine · sin(πx), underlying outlier data',
     'expression': 'np.sin(np.pi * x)',
     'datasets': [k for k in FILES if k.endswith('x6_outliers_50.txt')]},
    *[{'id': f'wilkinson{n}', 'label': f'Wilkinson · degree {n}',
       'expression': ' * '.join(f'(x - {j})' for j in range(1, n + 1)),
       'datasets': [k for k in FILES if k == f'wilkinson_perturbation/wilkinson{n}.txt']}
      for n in (8, 12, 16, 20)],
    {'id': 'repeated8', 'label': 'Repeated root · (x − 1)⁸',
     'expression': '(x - 1)**8',
     'datasets': [k for k in FILES if k == 'wilkinson_perturbation/repeated8.txt']},
    {'id': 'clustered8', 'label': 'Clustered roots · degree 8',
     'expression': ' * '.join(f'(x - {1 + j / 100:.2f})' for j in range(8)),
     'datasets': [k for k in FILES if k == 'wilkinson_perturbation/clustered8.txt']},
    {'id': 'chebyshev20', 'label': 'Chebyshev · T₂₀(x)',
     'expression': 'cheb20(x)',
     'datasets': [k for k in FILES if k == 'wilkinson_perturbation/chebyshev20.txt']},
    {'id': 'interpolated', 'label': 'Dataset interpolation (estimated reference)',
     'expression': 'dataset_interp(x)', 'datasets': []},
]


def function_presets():
    return [{**p, 'source': 'def f_true(x):\n    return ' + p['expression']}
            for p in FUNCTION_PRESETS]


def true_function_values(source, grid, dataset=None):
    """Evaluate a single mathematical expression or a one-return Python function."""
    if not isinstance(source, str) or not source.strip() or len(source) > 2000:
        raise ValueError('Enter a true-function expression or function definition (up to 2000 characters).')
    functions = {name: getattr(np, name) for name in (
        'sin', 'cos', 'tan', 'exp', 'log', 'log10', 'sqrt', 'abs', 'tanh',
        'sinh', 'cosh', 'arctan', 'arcsin', 'arccos', 'sign')}
    # Evaluate T_15 as a polynomial, including for real x outside [-1, 1].
    functions['cheb15'] = lambda x: np.polynomial.chebyshev.chebval(x, [0] * 15 + [1])
    functions['cheb20'] = lambda x: np.polynomial.chebyshev.chebval(x, [0] * 20 + [1])
    constants = {'pi': np.pi, 'e': np.e}
    try:
        tree = ast.parse(source.strip(), mode='exec')
        if len(tree.body) != 1:
            raise ValueError('Use one expression or one function with a return statement.')
        node = tree.body[0]
        if isinstance(node, ast.FunctionDef):
            args = node.args
            if (node.decorator_list or node.returns or len(args.args) != 1 or
                    args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or
                    args.defaults or args.args[0].arg != 'x' or args.args[0].annotation or
                    len(node.body) != 1 or not isinstance(node.body[0], ast.Return)):
                raise ValueError('Use def f_true(x): followed by a single return expression.')
            node = node.body[0].value
        elif isinstance(node, ast.Expr):
            node = node.value
        else:
            raise ValueError('Use one expression or a function with a return statement.')
        allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load,
                   ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
                   ast.UAdd, ast.USub, ast.Attribute)
        callable_names = set(functions) | ({'dataset_interp'} if dataset is not None else set())
        nodes = list(ast.walk(node))
        if len(nodes) > 150 or any(not isinstance(n, allowed) for n in nodes):
            raise ValueError('Only mathematical expressions are supported.')
        for n in nodes:
            if isinstance(n, ast.Constant) and (type(n.value) not in (int, float) or
                                               abs(n.value) > 1e100):
                raise ValueError('Use finite numeric constants.')
            if isinstance(n, ast.Name) and n.id not in {'x', 'np', 'math', *callable_names, *constants}:
                raise ValueError('Unknown name: ' + n.id)
            if isinstance(n, ast.Attribute) and not (
                    isinstance(n.value, ast.Name) and n.value.id in ('np', 'math') and
                    n.attr in {**functions, **constants}):
                raise ValueError('Unsupported mathematical function.')
            if isinstance(n, ast.Call) and (n.keywords or len(n.args) != 1 or not (
                    isinstance(n.func, ast.Name) and n.func.id in callable_names or
                    isinstance(n.func, ast.Attribute) and n.func.attr in functions)):
                raise ValueError('Use supported mathematical functions with positional arguments.')
        from types import SimpleNamespace
        namespace = {'x': grid, **functions, **constants,
                     'np': SimpleNamespace(**functions, **constants),
                     'math': SimpleNamespace(**functions, **constants)}
        if dataset is not None:
            x, y = (np.asarray(v).reshape(-1) for v in dataset)
            # Average repeated x values before constructing the interpolant.
            unique, inverse = np.unique(x, return_inverse=True)
            means = np.bincount(inverse, weights=y) / np.bincount(inverse)
            namespace['dataset_interp'] = lambda values: np.interp(values, unique, means)
        class FloatConstants(ast.NodeTransformer):
            def visit_Constant(self, value):
                return ast.copy_location(ast.Constant(float(value.value)), value)
        node = FloatConstants().visit(node)
        with np.errstate(all='ignore'):
            expression = ast.fix_missing_locations(ast.Expression(node))
            values = eval(compile(expression, '<true function>', 'eval'),
                          {'__builtins__': {}}, namespace)
            values = np.broadcast_to(np.asarray(values, dtype=float), grid.shape)
        if not np.isfinite(values).all():
            raise ValueError('The true function must be finite throughout the dataset range.')
        return values.tolist()
    except (SyntaxError, TypeError, ArithmeticError, OverflowError) as exc:
        raise ValueError('Invalid true function. Check the Python expression and its domain.') from exc


def plot_grid(config, x):
    """Use the requested viewing range for evaluation, independently of training."""
    limits = config.get('plot_range')
    if limits is None:
        lo, hi = float(x.min()), float(x.max())
    else:
        if not isinstance(limits, list) or len(limits) != 2 or any(
                type(v) not in (int, float) for v in limits):
            raise ValueError('Enter two finite x-range limits.')
        lo, hi = limits
        if not math.isfinite(lo) or not math.isfinite(hi) or lo >= hi or not math.isfinite(hi - lo):
            raise ValueError('The x-range must have finite limits with minimum less than maximum.')
    return np.linspace(lo, hi, 241)


def datasets():
    result = []
    for key in FILES:
        path = Path(key)
        if path.parts[0] == 'stress_tests':
            group = 'Stress tests · ' + path.parts[1].replace('_', ' ').title()
            label = path.stem.replace('_', ' ').title()
        elif path.parts[0] == 'wilkinson_perturbation':
            group = 'Wilkinson & perturbation'
            stem = path.stem.removesuffix('_perturbed')
            if stem.startswith('wilkinson'):
                stem = 'Wilkinson ' + stem[len('wilkinson'):]
            elif stem == 'chebyshev20':
                stem = 'Chebyshev 20'
            elif stem == 'clustered8':
                stem = 'Clustered 8'
            elif stem == 'repeated8':
                stem = 'Repeated 8'
            label = stem + (' · Perturbed' if path.stem.endswith('_perturbed') else ' · Clean')
        else:
            group = 'Gaussian' if path.parts[0].lower().startswith('ga') else path.parts[0].capitalize()
            category = path.parts[1]
            label = 'Clean' if category == 'clean' else (
                'Heteroscedastic noise' if 'hetero' in category else
                'Noise · variance ' + path.stem.split('var')[-1])
        result.append({'id': key, 'group': group, 'label': label})
    with DATA_LOCK:
        result.extend({'id': key, 'group': 'Uploaded', 'label': item['label']} for key, item in UPLOADS.items())
    return result


def read_points(key):
    with DATA_LOCK:
        uploaded = UPLOADS.get(key)
    if uploaded is not None:
        return uploaded['x'], uploaded['y']
    if key not in FILES:
        raise ValueError('Unknown dataset')
    x, y = load_data(FILES[key])
    return x, y


def add_dataset(name, text):
    if not isinstance(name, str) or not isinstance(text, str):
        raise ValueError('Choose a .txt dataset')
    filename = Path(name.replace('\\', '/')).name
    if not filename.lower().endswith('.txt'):
        raise ValueError('Choose a .txt dataset')
    if len(text.encode('utf-8')) > MAX_UPLOAD_BYTES:
        raise ValueError('Dataset file is too large')
    x, y = parse_table(text)
    if len(x) > MAX_UPLOAD_POINTS:
        raise ValueError(f'A dataset can contain at most {MAX_UPLOAD_POINTS} points')
    label = Path(filename).stem.strip() or 'Dataset'
    label = ' '.join(label.split())[:80] or 'Dataset'
    with DATA_LOCK:
        taken = {item['label'] for item in UPLOADS.values()}
        base = label
        suffix = 2
        while label in taken:
            label = f'{base} ({suffix})'
            suffix += 1
        key = 'upload/' + uuid4().hex
        UPLOADS[key] = {'label': label, 'x': x, 'y': y}
    return {'id': key, 'group': 'Uploaded', 'label': label}


def validate(config):
    if not isinstance(config, dict):
        raise ValueError('Select a valid dataset')
    with DATA_LOCK:
        known = config.get('dataset') in FILES or config.get('dataset') in UPLOADS
    if not known:
        raise ValueError('Select a valid dataset')
    for key in ('epochs', 'width', 'depth'):
        value = config.get(key)
        if type(value) is not int or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    batch_size = config.get('batch_size')
    if type(batch_size) is not int or not 1 <= batch_size <= len(read_points(config['dataset'])[0]):
        raise ValueError('Batch size must be from 1 to the number of samples in the selected dataset')
    if config.get('activation') not in (*ACTIVATIONS, 'all'):
        raise ValueError('Unsupported activation. Available options: ' + ', '.join(ACTIVATIONS))
    if config.get('optimizer') not in (*OPTIMIZERS, 'all'):
        raise ValueError('Unsupported optimizer. Available options: ' + ', '.join(OPTIMIZERS))
    degree_mode = config.get('degree_mode', 'cost')
    if degree_mode not in ('cost', 'full'):
        raise ValueError('Degree selection must be cost limited or best from 1–20')
    config['degree_mode'] = degree_mode
    if type(config.get('search_activations', False)) is not bool:
        raise ValueError('Invalid activation search setting')
    criterion = config.get('activation_selection', 'true' if 'true_function' in config else 'train')
    if criterion not in ('true', 'train') or (criterion == 'true' and 'true_function' not in config):
        raise ValueError('Invalid model selection criterion')
    if type(config.get('sample_metrics', False)) is not bool:
        raise ValueError('Invalid sampling setting')
    if config.get('sample_metrics'):
        fraction = config.get('sample_fraction', 0.25)
        seed = config.get('sample_seed')
        if ('true_function' not in config or type(fraction) not in (int, float) or
                not math.isfinite(fraction) or fraction <= 0):
            raise ValueError('Sampling requires a true function and a positive extrapolation distance.')
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError('The sampling seed must be an integer from 0 to 4294967295.')
    return config


def neural_network_flops(config, sample_count):
    """Theoretical training budget from the supplied dense-NN cost model."""
    width, depth = config['width'], config['depth']
    inputs = outputs = 1
    weights = inputs * width + (depth - 1) * width ** 2 + width * outputs
    parameters = weights + depth * width + outputs
    activation_cost, derivative_cost, init_scale_cost = ACTIVATION_COSTS[config['activation']]
    random_sample_cost = 4
    sample_cost = (6 * weights - 2 * inputs * width + depth * width + 2 * outputs
                   + depth * width * (activation_cost + derivative_cost))
    updates = config['epochs'] * math.ceil(sample_count / config['batch_size'])
    if config['optimizer'] == 'adam':
        optimizer_cost, scalar_cost, constants = 15, 4, 3
    else:
        optimizer_cost, scalar_cost, constants = 3, 0, 1
    init_cost = weights * random_sample_cost + (depth + 2) * init_scale_cost
    return (init_cost + constants + config['epochs'] * sample_count * sample_cost
            + updates * (optimizer_cost * parameters + scalar_cost))


def polynomial_flops(method, sample_count, degree):
    """Generation-cost estimates transcribed from the supplied comparison."""
    n, d = sample_count, degree
    if method == 'chebyshev':
        return (-2 / 3) * d ** 3 + 2 * n * d ** 2 - d ** 2 + 11 * n * d + 13 * n + 1 / 3
    if method == 'arnoldi':
        return 2 * n * d ** 2 + d ** 2 + 10 * n * d + 2 * d + 7 * n + 1
    if method == 'qr':
        return (d ** 3 / 3 - n * d ** 2 + 2 * d ** 2 + 2 * n ** 2 * d
                + n * d + 3 * d + 2 * n ** 2 + 6 * n + 4 / 3)
    raise ValueError('Unknown polynomial method')


def maximum_sweep_degree(method, sample_count, budget):
    total_cost = 0.0
    maximum = 0
    for degree in range(1, sample_count):
        candidate_cost = polynomial_flops(method, sample_count, degree)
        if total_cost + candidate_cost > budget:
            break
        total_cost += candidate_cost
        maximum = degree
    return maximum


def neural_network_fits(config, x, y, grid, nn_budget, model_sink=None, final_only=False):
    xcenter, xscale = (x.min() + x.max()) / 2, (x.max() - x.min()) / 2
    ycenter, yscale = float(y.mean()), float(y.std()) or 1.0
    xn, yn = (x - xcenter) / xscale, (y - ycenter) / yscale
    net = Network(config['width'], config['depth'], config['activation'], seed=42)
    work_per_epoch = len(x) * config['width'] ** 2 * config['depth']
    if work_per_epoch >= 10_000_000:
        interval = 1
    else:
        interval = max(1, math.ceil(config['epochs'] / 100))
    grid_normalized = ((grid - xcenter) / xscale).reshape(-1, 1)
    steps = net.train_steps(xn, yn, config['epochs'], 0.01 if config['optimizer'] == 'adam' else 0.03,
                            config['optimizer'], interval, batch_size=config['batch_size'],
                            include_predictions=True)
    elapsed = 0.0
    best_rmse = float('inf')
    best_checkpoint = None
    while True:
        start = time.perf_counter()
        try:
            step, _, normalized_prediction = next(steps)
        except StopIteration:
            break
        elapsed += (time.perf_counter() - start) * 1000
        if step == 0:
            continue
        prediction = normalized_prediction * yscale + ycenter
        rmse = float(np.sqrt(np.mean((prediction - y) ** 2)))
        if (model_sink is not None or final_only) and math.isfinite(rmse) and rmse < best_rmse:
            best_rmse = rmse
            best_checkpoint = (step, rmse, elapsed, [w.copy() for w in net.weights],
                               [b.copy() for b in net.biases])
        if not final_only:
            curve = net.forward(grid_normalized)[0][:, 0] * yscale + ycenter
            yield {'type': 'fit', 'method': 'nn', 'step': step, 'rmse': rmse,
                   'time_ms': elapsed, 'cost_flops': nn_budget, 'curve': curve.tolist()}
    if best_checkpoint is not None:
        step, rmse, best_time, weights, biases = best_checkpoint
        if model_sink is not None:
            model_sink.update(activation=config['activation'], xcenter=float(xcenter),
                              xscale=float(xscale), ycenter=ycenter, yscale=yscale,
                              weights=[w.tolist() for w in weights], biases=[b[0].tolist() for b in biases])
        if final_only:
            net.weights, net.biases = weights, biases
            curve = net.forward(grid_normalized)[0][:, 0] * yscale + ycenter
            yield {'type': 'fit', 'method': 'nn', 'step': step, 'rmse': rmse,
                   'time_ms': best_time, 'cost_flops': nn_budget, 'curve': curve.tolist()}


def nn_cache_key(config):
    return tuple(config[k] for k in ('dataset', 'epochs', 'width', 'depth', 'batch_size',
                                     'activation', 'optimizer'))


def cached_nn_result(config):
    key = nn_cache_key(config)
    with NN_CACHE_LOCK:
        entry = NN_CACHE.get(key)
        if entry is not None:
            NN_CACHE.move_to_end(key)
        return entry


def cached_neural_network_fits(config, x, y, grid, nn_budget, model_sink, final_only=False):
    """Reuse the best training checkpoint, evaluating it on the requested grid."""
    entry = cached_nn_result(config)
    if entry is not None:
        model_sink.update(entry['model'])
        curve = evaluate_model('nn', entry['model'], grid)
        yield {**entry['fit'], 'curve': curve.tolist(), 'reused': True,
               'original_time_ms': entry['fit']['time_ms'], 'time_ms': 0.0}
        return
    best = None
    for event in neural_network_fits(config, x, y, grid, nn_budget, model_sink, final_only):
        if math.isfinite(event['rmse']) and (best is None or event['rmse'] < best['rmse']):
            best = {k: v for k, v in event.items() if k != 'curve'}
        yield event
    if not best or not model_sink:
        return
    parameter_count = sum(len(row) for layer in model_sink['weights'] for row in layer)
    parameter_count += sum(len(b) for b in model_sink['biases'])
    if parameter_count > NN_CACHE_MAX_PARAMETERS:
        return
    key = nn_cache_key(config)
    with NN_CACHE_LOCK:
        NN_CACHE[key] = {'model': dict(model_sink), 'fit': best, 'parameters': parameter_count}
        NN_CACHE.move_to_end(key)
        while (len(NN_CACHE) > NN_CACHE_MAX_MODELS or
               sum(v['parameters'] for v in NN_CACHE.values()) > NN_CACHE_MAX_PARAMETERS):
            NN_CACHE.popitem(last=False)


def evaluate_model(method, model, points):
    if method == 'nn':
        a = ((points - model['xcenter']) / model['xscale']).reshape(-1, 1)
        for i, (weights, biases) in enumerate(zip(model['weights'], model['biases'])):
            a = a @ np.asarray(weights) + np.asarray(biases)
            if i < len(model['weights']) - 1:
                a = activate(a, model['activation'])
        return a[:, 0] * model['yscale'] + model['ycenter']
    c, h, center, scale, n = model
    z = (points - center) / scale
    if method == 'qr':
        return np.polynomial.polynomial.polyval(z, c)
    if method == 'chebyshev':
        return np.polynomial.chebyshev.chebval(z, c)
    basis = [np.ones_like(z) / np.sqrt(n)]
    for k in range(len(c) - 1):
        v = z * basis[k]
        for j in range(k + 1):
            v = v - h[j][k] * basis[j]
        basis.append(v / h[k+1][k])
    return sum(c[j] * basis[j] for j in range(len(c)))


def cached_polynomial(key, nn_budget):
    with POLY_CACHE_LOCK:
        entry = POLY_CACHE.get(key)
        if entry is not None:
            POLY_CACHE.move_to_end(key)
    if entry is None:
        return None
    event = dict(entry['event'])
    event.update(reused=True, original_time_ms=event['time_ms'], time_ms=0.0,
                 nn_budget_flops=nn_budget)
    return event, entry['model']


def remember_polynomial(key, event, model):
    with POLY_CACHE_LOCK:
        POLY_CACHE[key] = {'event': dict(event), 'model': model}
        POLY_CACHE.move_to_end(key)
        while len(POLY_CACHE) > POLY_CACHE_MAX:
            POLY_CACHE.popitem(last=False)


def sample_evaluations(config, x, y, models):
    seed = config.get('sample_seed')
    if seed is None:
        seed = int.from_bytes(os.urandom(4), 'big')
    rng = np.random.default_rng(seed)
    lo, hi = float(x.min()), float(x.max())
    distance = (hi - lo) * config.get('sample_fraction', 0.25)
    if not math.isfinite(distance) or not math.isfinite(lo - distance) or not math.isfinite(hi + distance):
        raise ValueError('Extrapolation sampling range exceeds the numerical range.')
    inside = rng.uniform(lo, hi, 10)
    outside = np.concatenate((rng.uniform(lo - distance, lo, 5), rng.uniform(hi, hi + distance, 5)))
    outside[:5] = np.minimum(outside[:5], np.nextafter(lo, -np.inf))
    outside[5:] = np.maximum(outside[5:], np.nextafter(hi, np.inf))
    rng.shuffle(outside)
    result = {'type': 'sample_metrics', 'seed': str(seed), 'range': [lo, hi],
              'estimated_reference': 'dataset_interp(' in config['true_function']}
    for name, points in (('interpolation', inside), ('extrapolation', outside)):
        rows = []
        for point in points:
            try:
                truth = true_function_values(config['true_function'], np.array([point]), (x, y))[0]
            except ValueError:
                truth = None
            rows.append({'x': float(point), 'reference': truth, 'methods': {}})
        for method, model in models.items():
            with np.errstate(all='ignore'):
                predictions = evaluate_model(method, model, points)
            for row, prediction in zip(rows, predictions):
                value = float(prediction) if np.isfinite(prediction) else None
                error = abs(value - row['reference']) if value is not None and row['reference'] is not None else None
                row['methods'][method] = {'value': value, 'error': error if error is None or math.isfinite(error) else None}
        metrics = {}
        for method in models:
            errors = [r['methods'][method]['error'] for r in rows if r['methods'][method]['error'] is not None]
            scale = max(errors, default=0)
            rmse = scale * math.sqrt(sum((v / scale) ** 2 for v in errors) / len(errors)) if scale else (0.0 if errors else None)
            metrics[method] = {'rmse': rmse, 'count': len(errors)}
        result[name] = {'rows': rows, 'metrics': metrics}
    return result


def decision_scores(fits, samples):
    """Min-max normalize each metric across all four fitted methods."""
    methods = ('nn', 'arnoldi', 'chebyshev', 'qr')
    weights = {'C': 0.15, 'R': 0.25, 'I': 0.25, 'E': 0.35}
    raw = {}
    for method in methods:
        fit = fits.get(method)
        interpolation = samples['interpolation']['metrics'].get(method, {})
        extrapolation = samples['extrapolation']['metrics'].get(method, {})
        if (not fit or interpolation.get('count') != 10 or extrapolation.get('count') != 10):
            return {'type': 'decision', 'available': False,
                    'message': 'All four fits and 10 valid samples per region are required for comparison.'}
        raw[method] = {'C': fit.get('cost_flops'), 'R': fit.get('rmse'),
                       'I': interpolation.get('rmse'), 'E': extrapolation.get('rmse')}
        if any(v is None or not math.isfinite(v) for v in raw[method].values()):
            return {'type': 'decision', 'available': False, 'message': 'A required metric is non-finite.'}
    bounds = {metric: [min(raw[m][metric] for m in methods), max(raw[m][metric] for m in methods)]
              for metric in weights}
    results = {}
    for method in methods:
        normalized = {}
        for metric, (lo, hi) in bounds.items():
            normalized[metric] = 1.0 if hi == lo else (hi - raw[method][metric]) / (hi - lo)
        score = math.fsum(weights[k] * normalized[k] for k in weights)
        results[method] = {'raw': raw[method], 'normalized': normalized, 'score': score}
    minimum = min(r['score'] for r in results.values())
    winners = [m for m in methods if results[m]['score'] == minimum]
    return {'type': 'decision', 'available': True, 'bounds': bounds, 'weights': weights,
            'results': results, 'winners': winners,
            'estimated_reference': samples['estimated_reference']}


def experiment(config):
    x, y = read_points(config['dataset'])
    grid = plot_grid(config, x)
    xs, ys = x[:, 0].tolist(), y[:, 0].tolist()
    sample_models = {}
    fit_metrics = {}
    if config.get('search_activations') or config['activation'] == 'all' or config['optimizer'] == 'all':
        reference = (np.asarray(true_function_values(config['true_function'], grid, (x, y)))
                     if 'true_function' in config else None)
        criterion = config.get('activation_selection', 'true' if reference is not None else 'train')
        activations = ACTIVATIONS if config.get('search_activations') or config['activation'] == 'all' else (config['activation'],)
        optimizers = OPTIMIZERS if config['optimizer'] == 'all' else (config['optimizer'],)
        combinations = [(a, o) for a in activations for o in optimizers]
        winner = None
        results = []
        total_cost = 0
        executed_cost = 0
        reused_count = 0
        for index, (activation, optimizer) in enumerate(combinations, 1):
            candidate_config = {**config, 'activation': activation, 'optimizer': optimizer}
            reused = cached_nn_result(candidate_config) is not None
            yield {'type': 'activation_progress', 'activation': activation,
                   'optimizer': optimizer, 'index': index, 'count': len(combinations), 'reused': reused}
            cost = neural_network_flops(candidate_config, len(x))
            total_cost += cost
            if reused:
                reused_count += 1
            else:
                executed_cost += cost
            best = None
            model = {}
            try:
                for event in cached_neural_network_fits(candidate_config, x, y, grid, cost, model, final_only=True):
                    if (math.isfinite(event['rmse']) and np.isfinite(event['curve']).all() and
                            (best is None or event['rmse'] < best['rmse'])):
                        best = event
                if best is None:
                    raise ValueError('No finite checkpoint')
                true_rmse = None
                if reference is not None:
                    delta = np.asarray(best['curve']) - reference
                    scale = float(np.max(np.abs(delta)))
                    true_rmse = scale * float(np.sqrt(np.mean((delta / scale) ** 2))) if scale else 0.0
                    if not math.isfinite(true_rmse):
                        raise ValueError('Non-finite convergence error')
                results.append({'activation': activation, 'optimizer': optimizer, 'reused': reused, 'train_rmse': best['rmse'],
                                'true_rmse': true_rmse})
                score = true_rmse if criterion == 'true' else best['rmse']
                if winner is None or score < winner['score']:
                    winner = {'score': score, 'fit': best, 'budget': cost,
                              'activation': activation, 'optimizer': optimizer, 'model': model}
            except (ValueError, FloatingPointError) as exc:
                results.append({'activation': activation, 'optimizer': optimizer, 'reused': reused, 'error': str(exc)})
        if winner is None:
            raise ValueError('No activation/optimizer combination produced a finite fit.')
        nn_budget = winner['budget']
        yield {'type': 'budget', 'nn_budget_flops': nn_budget}
        yield {'type': 'activation_search', 'selected': winner['activation'], 'criterion': criterion,
               'selected_optimizer': winner['optimizer'],
               'results': results, 'total_cost_flops': total_cost,
               'executed_cost_flops': executed_cost, 'reused_count': reused_count}
        yield {**winner['fit'], 'activation': winner['activation'], 'optimizer': winner['optimizer']}
        fit_metrics['nn'] = winner['fit']
        sample_models['nn'] = winner['model']
        yield model_event('nn', winner['model'])
    else:
        nn_budget = neural_network_flops(config, len(x))
        yield {'type': 'budget', 'nn_budget_flops': nn_budget}
        model = {}
        for event in cached_neural_network_fits(config, x, y, grid, nn_budget, model,
                                               final_only='true_function' in config):
            if 'nn' not in fit_metrics or event['rmse'] < fit_metrics['nn']['rmse']:
                fit_metrics['nn'] = event
            yield event
        if model:
            sample_models['nn'] = model
            yield model_event('nn', model)

    for method in ('qr', 'chebyshev', 'arnoldi'):
        degree_mode = config.get('degree_mode', 'cost')
        cost_limited = degree_mode == 'cost'
        max_degree = (maximum_sweep_degree(method, len(x), nn_budget) if cost_limited
                      else min(MAX_DEGREE, len(x) - 1))
        cache_key = (config['dataset'], method, degree_mode, max_degree, float(grid[0]), float(grid[-1]))
        cached = cached_polynomial(cache_key, nn_budget)
        if cached is not None:
            event, model = cached
            fit_metrics[method] = {'rmse': event['rmse'], 'cost_flops': event['cost_flops']}
            sample_models[method] = model
            yield event
            yield model_event(method, model)
            continue
        degrees = range(1, max_degree + 1)
        best = None
        generation_ms = 0.0
        generation_cost = 0.0
        skipped_degrees = []
        reached_tolerance = False
        for degree in degrees:
            yield {'type': 'progress', 'method': method, 'step': degree,
                   'max_degree': max_degree, 'degree_mode': degree_mode}
            candidate_cost = polynomial_flops(method, len(x), degree)
            start = time.perf_counter()
            try:
                fitted, curve, *model = approx_native.fit_model(method, xs, ys, degree, grid.tolist())
            except RuntimeError as exc:
                message = str(exc)
                if 'Back substitution failed' not in message and 'Arnoldi basis stopped growing' not in message:
                    raise
                generation_ms += (time.perf_counter() - start) * 1000
                generation_cost += candidate_cost
                skipped_degrees.append({'degree': degree, 'reason': message})
                continue
            generation_ms += (time.perf_counter() - start) * 1000
            generation_cost += candidate_cost
            rmse = float(np.sqrt(np.mean((np.asarray(fitted) - ys) ** 2)))
            if not np.isfinite(curve).all() or not math.isfinite(rmse):
                skipped_degrees.append({'degree': degree, 'reason': 'Non-finite fit values'})
                continue
            candidate = {'degree': degree, 'curve': curve, 'rmse': rmse, 'model': model}
            if best is None or rmse < best['rmse']:
                best = candidate
            if rmse <= 0.01:
                reached_tolerance = True
                if cost_limited:
                    break
        if best is None:
            yield {'type': 'unavailable', 'method': method,
                   'message': ('No numerically solvable degree was generated.' if skipped_degrees
                               else 'The NN budget cannot cover a degree-1-to-1 polynomial sweep.'),
                   'nn_budget_flops': nn_budget, 'max_degree': max_degree,
                   'cost_flops': generation_cost,
                   'degree_mode': degree_mode,
                   'skipped_degrees': skipped_degrees}
            continue
        fit_event = {'type': 'fit', 'method': method, 'step': best['degree'], 'rmse': best['rmse'],
               'time_ms': generation_ms, 'cost_flops': generation_cost,
               'nn_budget_flops': nn_budget, 'max_degree': max_degree,
               'degree_mode': degree_mode,
               'reached_tolerance': reached_tolerance,
               'skipped_degrees': skipped_degrees,
               'curve': best['curve']}
        if best['model'] is not None:
            remember_polynomial(cache_key, fit_event, best['model'])
        yield fit_event
        fit_metrics[method] = {'rmse': best['rmse'], 'cost_flops': generation_cost}
        if best['model'] is not None:
            sample_models[method] = best['model']
            yield model_event(method, best['model'])
    if config.get('sample_metrics'):
        samples = sample_evaluations(config, x, y, sample_models)
        yield samples
        yield decision_scores(fit_metrics, samples)


def experiment_with_report(config):
    if not config.get('full_report') or 'true_function' not in config:
        yield from experiment(config)
        return
    fits, models = {}, {}
    search = samples = decision = None
    for event in experiment(config):
        kind = event['type']
        if kind == 'fit':
            method = event['method']
            if method not in fits or event['rmse'] < fits[method]['rmse']:
                fits[method] = event
        elif kind == 'model':
            models[event['method']] = {'full': event['latex_full'], 'dashboard': event['math']['latex']}
        elif kind == 'activation_search':
            search = event
        elif kind == 'sample_metrics':
            samples = event
        elif kind == 'decision':
            decision = event
        yield event
    report_id = uuid4().hex
    context = (dict(config), fits, models, search, samples, decision)
    with REPORT_CACHE_LOCK:
        REPORT_CACHE[report_id] = context
        while len(REPORT_CACHE) > REPORT_CACHE_MAX:
            REPORT_CACHE.popitem(last=False)
    yield {'type': 'report_ready', 'id': report_id}


def make_cached_report(report_id):
    with REPORT_CACHE_LOCK:
        context = REPORT_CACHE.get(report_id)
        if context is not None:
            REPORT_CACHE.move_to_end(report_id)
    if context is None:
        raise ValueError('This report has expired. Run convergence again to regenerate it.')
    config, fits, models, search, samples, decision = context
    x, y = read_points(config['dataset'])
    grid = plot_grid(config, x)
    reference = np.asarray(true_function_values(config['true_function'], grid, (x, y)))
    return build_report(config, x, y, grid, reference, fits, models, search, samples, decision)


class Handler(BaseHTTPRequestHandler):
    def send_json(self, value, status=200):
        body = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        try:
            if url.path == '/health':
                return self.send_json({'status': 'ok'})
            if url.path == '/api/options':
                return self.send_json({'activations': ACTIVATIONS, 'optimizers': OPTIMIZERS,
                                       'combination_search': True})
            if url.path == '/api/functions':
                return self.send_json(function_presets())
            if url.path == '/api/report':
                report_id = parse_qs(url.query).get('id', [''])[0]
                return self.send_json({'source': make_cached_report(report_id)})
            if url.path == '/api/datasets':
                return self.send_json(datasets())
            if url.path == '/api/data':
                x, y = read_points(parse_qs(url.query).get('id', [''])[0])
                return self.send_json({'x': x[:, 0].tolist(), 'y': y[:, 0].tolist()})
            files = {'/': ('index.html', 'text/html'), '/style.css': ('style.css', 'text/css'),
                     '/app.js': ('app.js', 'text/javascript'),
                     '/convergence.js': ('convergence.js', 'text/javascript')}
            if url.path not in files:
                return self.send_json({'error': 'Not found'}, 404)
            filename, content_type = files[url.path]
            body = (WEB / filename).read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', content_type + '; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (ValueError, OSError) as exc:
            self.send_json({'error': str(exc)}, 400)

    def do_POST(self):
        if self.path == '/api/datasets':
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= MAX_UPLOAD_BYTES + 4096:
                    raise ValueError('Dataset file is too large')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError('Invalid dataset')
                return self.send_json(add_dataset(payload.get('name', ''), payload.get('text', '')))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return self.send_json({'error': 'Invalid dataset'}, 400)
            except (ValueError, TypeError) as exc:
                return self.send_json({'error': str(exc)}, 400)
        if self.path != '/api/run':
            return self.send_json({'error': 'Not found'}, 404)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 4096:
                raise ValueError('Invalid request size')
            config = validate(json.loads(self.rfile.read(length)))
            reference = None
            if 'true_function' in config:
                x, y = read_points(config['dataset'])
                grid = plot_grid(config, x)
                reference = true_function_values(config['true_function'], grid, (x, y))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self.send_json({'error': 'Invalid experiment request'}, 400)
        except (ValueError, TypeError) as exc:
            return self.send_json({'error': str(exc)}, 400)
        if not RUN_SLOTS.acquire(blocking=False):
            return self.send_json({'error': 'Two experiments are already running. Please try again shortly.'}, 429)
        self.send_response(200)
        self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            if reference is not None:
                self.wfile.write((json.dumps({'type': 'reference', 'values': reference}) + '\n').encode())
                self.wfile.flush()
            for event in experiment_with_report(config):
                self.wfile.write((json.dumps(event, allow_nan=False, separators=(',', ':')) + '\n').encode())
                self.wfile.flush()
            self.wfile.write(b'{"type":"done"}\n')
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            try:
                self.wfile.write((json.dumps({'type': 'error', 'error': str(exc)}) + '\n').encode())
                self.wfile.flush()
            except OSError:
                pass
        finally:
            RUN_SLOTS.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=int(os.environ.get('PORT', '8000')))
    parser.add_argument('--host', default='0.0.0.0' if 'PORT' in os.environ else '127.0.0.1')
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'Listening on {args.host}:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
