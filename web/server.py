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
FILES = {p.relative_to(DATA_ROOT).as_posix(): p for p in sorted(DATA_ROOT.rglob('*.csv'))}
UPLOADS = {}
DATA_LOCK = threading.Lock()
RUN_SLOTS = threading.BoundedSemaphore(2)
MAX_UPLOAD_BYTES = 1_000_000
MAX_UPLOAD_POINTS = 20000


def datasets():
    result = []
    for key in FILES:
        path = Path(key)
        group = 'Gaussian' if path.parts[0].lower().startswith('ga') else path.parts[0].capitalize()
        label = 'Clean' if path.parts[1] == 'clean' else (
            'Heteroscedastic noise' if 'hetero' in path.parts[1] else 'Noise · variance ' + path.stem.split('var')[-1])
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
    for key, low, high in [('epochs', 1, 20000000), ('width', 1, 128), ('depth', 1, 100)]:
        value = config.get(key)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f'{key} must be an integer from {low} to {high}')
    if config.get('activation') not in ACTIVATIONS or config.get('optimizer') not in ('adam', 'sgd'):
        raise ValueError('Invalid activation or optimizer')
    if os.environ.get('RENDER') and config['epochs'] * config['width'] ** 2 * config['depth'] > 30_000_000:
        raise ValueError('This configuration is too large for the hosted demo. Reduce epochs, width or depth.')
    return config


def experiment(config):
    x, y = read_points(config['dataset'])
    grid = np.linspace(x.min(), x.max(), 241)
    xs, ys = x[:, 0].tolist(), y[:, 0].tolist()
    xcenter, xscale = (x.min() + x.max()) / 2, (x.max() - x.min()) / 2
    ycenter, yscale = float(y.mean()), float(y.std()) or 1.0
    xn, yn = (x - xcenter) / xscale, (y - ycenter) / yscale
    net = Network(config['width'], config['depth'], config['activation'], seed=42)
    interval = max(1, math.ceil(config['epochs'] / 20))
    steps = net.train_steps(xn, yn, config['epochs'], 0.01 if config['optimizer'] == 'adam' else 0.03,
                            config['optimizer'], interval)
    elapsed = 0.0
    degree = 0
    times = {name: 0.0 for name in ('qr', 'chebyshev', 'arnoldi')}

    def poly_round(d):
        for method in times:
            start = time.perf_counter()
            fitted, curve = approx_native.fit(method, xs, ys, d, grid.tolist())
            rmse = float(np.sqrt(np.mean((np.asarray(fitted) - ys) ** 2)))
            times[method] += (time.perf_counter() - start) * 1000
            if not np.isfinite(curve).all() or not math.isfinite(rmse):
                raise ValueError(f'{method} produced a non-finite fit at degree {d}')
            yield {'type': 'fit', 'method': method, 'step': d, 'rmse': rmse,
                   'time_ms': times[method], 'curve': curve}

    while True:
        start = time.perf_counter()
        try:
            step, _ = next(steps)
        except StopIteration:
            break
        if step == 0:
            continue
        curve = net.forward(((grid - xcenter) / xscale).reshape(-1, 1))[0][:, 0] * yscale + ycenter
        prediction = net.forward(xn)[0] * yscale + ycenter
        rmse = float(np.sqrt(np.mean((prediction - y) ** 2)))
        elapsed += (time.perf_counter() - start) * 1000
        yield {'type': 'fit', 'method': 'nn', 'step': step, 'rmse': rmse,
               'time_ms': elapsed, 'curve': curve.tolist()}
        if degree < 20:
            degree += 1
            yield from poly_round(degree)
    while degree < 20:
        degree += 1
        yield from poly_round(degree)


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
            except json.JSONDecodeError:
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
