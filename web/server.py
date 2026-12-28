"""Local website and streaming experiment endpoint. Run with python web/server.py."""
import argparse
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
from nn import Network, load_data, parse_table, ACTIVATIONS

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
MAX_UPLOAD_BYTES = 1_000_000
MAX_UPLOAD_POINTS = 20000
MAX_DEGREE = 20


def datasets():
    result = []
    for key in FILES:
        path = Path(key)
        if path.parts[0] == 'stress_tests':
            group = 'Stress tests · ' + path.parts[1].replace('_', ' ').title()
            label = path.stem.replace('_', ' ').title()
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
    if config.get('activation') not in ACTIVATIONS or config.get('optimizer') not in ('adam', 'sgd'):
        raise ValueError('Invalid activation or optimizer')
    degree_mode = config.get('degree_mode', 'cost')
    if degree_mode not in ('cost', 'full'):
        raise ValueError('Degree selection must be cost limited or best from 1–20')
    config['degree_mode'] = degree_mode
    return config


def neural_network_flops(config, sample_count):
    """Theoretical training budget from the supplied dense-NN cost model."""
    width, depth = config['width'], config['depth']
    inputs = outputs = 1
    weights = inputs * width + (depth - 1) * width ** 2 + width * outputs
    parameters = weights + depth * width + outputs
    if config['activation'] == 'relu':
        activation_cost, derivative_cost, init_scale_cost = 1, 0, 2
    elif config['activation'] == 'sigmoid':
        activation_cost, derivative_cost, init_scale_cost = 4, 2, 3
    else:
        activation_cost, derivative_cost, init_scale_cost = 1, 2, 3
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


def experiment(config):
    x, y = read_points(config['dataset'])
    grid = np.linspace(x.min(), x.max(), 241)
    xs, ys = x[:, 0].tolist(), y[:, 0].tolist()
    xcenter, xscale = (x.min() + x.max()) / 2, (x.max() - x.min()) / 2
    ycenter, yscale = float(y.mean()), float(y.std()) or 1.0
    xn, yn = (x - xcenter) / xscale, (y - ycenter) / yscale
    net = Network(config['width'], config['depth'], config['activation'], seed=42)
    nn_budget = neural_network_flops(config, len(x))
    yield {'type': 'budget', 'nn_budget_flops': nn_budget}
    work_per_epoch = len(x) * config['width'] ** 2 * config['depth']
    if work_per_epoch >= 10_000_000:
        interval = 1
    else:
        interval = max(1, math.ceil(config['epochs'] / 100))
    steps = net.train_steps(xn, yn, config['epochs'], 0.01 if config['optimizer'] == 'adam' else 0.03,
                            config['optimizer'], interval, batch_size=config['batch_size'])
    elapsed = 0.0
    while True:
        start = time.perf_counter()
        try:
            step, _ = next(steps)
        except StopIteration:
            break
        elapsed += (time.perf_counter() - start) * 1000
        if step == 0:
            continue
        curve = net.forward(((grid - xcenter) / xscale).reshape(-1, 1))[0][:, 0] * yscale + ycenter
        prediction = net.forward(xn)[0] * yscale + ycenter
        rmse = float(np.sqrt(np.mean((prediction - y) ** 2)))
        yield {'type': 'fit', 'method': 'nn', 'step': step, 'rmse': rmse,
               'time_ms': elapsed, 'cost_flops': nn_budget, 'curve': curve.tolist()}

    for method in ('qr', 'chebyshev', 'arnoldi'):
        degree_mode = config.get('degree_mode', 'cost')
        cost_limited = degree_mode == 'cost'
        max_degree = (maximum_sweep_degree(method, len(x), nn_budget) if cost_limited
                      else min(MAX_DEGREE, len(x) - 1))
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
                fitted, curve = approx_native.fit(method, xs, ys, degree, grid.tolist())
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
            candidate = {'degree': degree, 'curve': curve, 'rmse': rmse}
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
        yield {'type': 'fit', 'method': method, 'step': best['degree'], 'rmse': best['rmse'],
               'time_ms': generation_ms, 'cost_flops': generation_cost,
               'nn_budget_flops': nn_budget, 'max_degree': max_degree,
               'degree_mode': degree_mode,
               'reached_tolerance': reached_tolerance,
               'skipped_degrees': skipped_degrees,
               'curve': best['curve']}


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
            if url.path == '/api/datasets':
                return self.send_json(datasets())
            if url.path == '/api/data':
                x, y = read_points(parse_qs(url.query).get('id', [''])[0])
                return self.send_json({'x': x[:, 0].tolist(), 'y': y[:, 0].tolist()})
            files = {'/': ('index.html', 'text/html'), '/style.css': ('style.css', 'text/css'),
                     '/app.js': ('app.js', 'text/javascript')}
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
            for event in experiment(config):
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
