"""Build a self-contained LaTeX report from one completed convergence run."""
from latex_export import number

METHODS = ('nn', 'qr', 'chebyshev', 'arnoldi')
LABELS = {'nn': 'Neural network', 'qr': 'Householder QR',
          'chebyshev': 'Chebyshev', 'arnoldi': 'Arnoldi'}
COLORS = {'nn': 'nncolor', 'qr': 'qrcolor', 'chebyshev': 'chebcolor', 'arnoldi': 'arncolor'}


def text(value):
    chars = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
             '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}',
             '^': r'\textasciicircum{}'}
    return ''.join(chars.get(c, c if ord(c) < 128 else '?') for c in str(value))


def val(value):
    return r'\text{--}' if value is None else number(value)


def coords(x, y):
    return '\n'.join(f'({float(a):.17g},{float(b):.17g})' for a, b in zip(x, y))


def plot_line(x, y, style, label):
    return ('\\addplot[' + style + '] coordinates {\n' + coords(x, y) + '\n};\n'
            + '\\addlegendentry{' + label + '}\n')


def axis(body, ylabel):
    return (r'\begin{center}\begin{tikzpicture}' + '\n'
            + r'\begin{axis}[width=0.92\linewidth,height=0.48\linewidth,'
              r'xlabel={$x$},ylabel={' + ylabel + r'},grid=major,'
              r'legend style={font=\small,at={(0.5,-0.18)},anchor=north},'
              r'legend columns=2,scaled ticks=false,unbounded coords=jump]' + '\n'
            + body + r'\end{axis}\end{tikzpicture}\end{center}' + '\n')


def long_table(columns, rows, heading):
    return ('\\subsection*{' + heading + '}\n'
            + r'{\scriptsize\setlength{\tabcolsep}{3pt}' + '\n'
            + '\\begin{longtable}{' + 'l' + 'r' * (len(columns)-1) + '}\n'
            + r'\toprule ' + ' & '.join(columns) + r' \\ \midrule\endhead' + '\n'
            + ''.join(' & '.join(row) + r' \\' + '\n' for row in rows)
            + r'\bottomrule\end{longtable}}' + '\n')


def build_report(config, x, y, grid, reference, fits, models, search, samples, decision):
    out = [r'\documentclass{article}', r'\usepackage[T1]{fontenc}',
           r'\usepackage[margin=1in]{geometry}', r'\usepackage{amsmath,amssymb,booktabs,longtable}',
           r'\usepackage{pgfplots}', r'\pgfplotsset{compat=1.18}', r'\allowdisplaybreaks[4]',
           r'\definecolor{nncolor}{RGB}{0,140,105}', r'\definecolor{qrcolor}{RGB}{45,105,200}',
           r'\definecolor{chebcolor}{RGB}{135,80,200}', r'\definecolor{arncolor}{RGB}{205,120,35}',
           r'\begin{document}', r'\title{CurveLab approximation analysis}\date{}\maketitle',
           r'\section{Experiment settings}']
    settings = ('dataset', 'epochs', 'width', 'depth', 'batch_size', 'activation',
                'optimizer', 'degree_mode', 'search_activations', 'activation_selection',
                'plot_range', 'sample_metrics', 'sample_fraction', 'sample_seed')
    out.append(r'\begin{description}')
    for key in settings:
        if key in config:
            out.append(r'\item[' + text(key) + '] ' + text(config[key]))
    out.append(r'\end{description}')
    nn_fit = fits.get('nn', {})
    optimizer = search['selected_optimizer'] if search else config['optimizer']
    activation = search['selected'] if search else config['activation']
    learning_rate = {'adam': 0.01, 'sgd': 0.03}.get(optimizer)
    out.append(r'\subsection*{Selected neural-network hyperparameters}')
    out.append(r'\begin{description}' +
               ''.join(r'\item[' + text(k) + '] ' + text(v) for k, v in (
                   ('Activation', activation), ('Optimizer', optimizer),
                   ('Hidden layers', config['depth']), ('Width', config['width']),
                   ('Epoch limit', config['epochs']), ('Batch size', config['batch_size']),
                   ('Learning rate', learning_rate), ('Initialization and shuffle seed', 42),
                   ('Selected checkpoint epoch', nn_fit.get('step', '--')))) + r'\end{description}')
    out.append(long_table(['Method', 'Selected step / degree', 'Time (ms)'],
        [[LABELS[m], str(fits[m]['step']), '$' + val(fits[m]['time_ms']) + '$']
         for m in METHODS if m in fits], 'Selected fit settings'))
    out.append(r'\subsection*{Reference function or estimated reference}')
    # The function input is restricted to mathematical expressions.
    out.append(r'\begin{verbatim}' + '\n' + config['true_function'].replace(r'\end{verbatim}', '') +
               '\n' + r'\end{verbatim}')
    if samples and samples.get('estimated_reference'):
        out.append('The reference is a dataset interpolation estimate. Outside the data range it holds endpoint values.')
    out.append(r'\section{Approximation plots}')
    for method in METHODS:
        if method not in fits:
            out.append(r'\subsection*{' + LABELS[method] + '} Fit unavailable.')
            continue
        out.append(r'\subsection*{' + LABELS[method] + '}')
        body = plot_line(x[:, 0], y[:, 0], 'only marks,mark=*,mark size=0.7pt,black', 'Data')
        body += plot_line(grid, fits[method]['curve'], 'thick,' + COLORS[method], 'Fit')
        out.append(axis(body, '$f(x)$'))
    out.append(r'\section{Convergence error}')
    body = ''
    for method in METHODS:
        if method in fits:
            delta = fits[method]['curve'] - reference
            body += plot_line(grid, delta, 'thick,' + COLORS[method], LABELS[method])
    out.append(axis(body, '$f_{\\mathrm{approx}}(x)-f_{\\mathrm{ref}}(x)$'))
    out.append('The error plot uses raw signed differences. Any dashboard rounding-to-zero display threshold is not applied here.')
    out.append(r'\section{Performance metrics}')
    rows = [[LABELS[m], '$' + val(fits[m]['cost_flops']) + '$', '$' + val(fits[m]['rmse']) + '$']
            for m in METHODS if m in fits]
    out.append(long_table(['Method', 'Estimated FLOPs', 'Training RMSE'], rows, 'Selected fits'))
    if search:
        out.append(r'\section{Activation and optimizer search}')
        out.append('Selected ' + text(search['selected']) + ' / ' + text(search['selected_optimizer']) +
                   '. New estimated training FLOPs $=' + val(search['executed_cost_flops']) + '$.')
        rows = [[text(r['activation']), text(r['optimizer']),
                 '$' + val(r.get('train_rmse')) + '$', '$' + val(r.get('true_rmse')) + '$',
                 'Yes' if r.get('reused') else 'No'] for r in search['results']]
        out.append(long_table(['Activation', 'Optimizer', 'Train RMSE', 'Reference RMSE', 'Reused'],
                              rows, 'Search results'))
    out.append(r'\section{Interpolation and extrapolation}')
    if samples:
        out.append('Random seed $=' + str(samples['seed']) + '$. Absolute errors are reported at shared points.')
        for region in ('interpolation', 'extrapolation'):
            rows = []
            for row in samples[region]['rows']:
                for m in METHODS:
                    r = row['methods'].get(m, {})
                    rows.append(['$' + val(row['x']) + '$', '$' + val(row['reference']) + '$',
                                 LABELS[m], '$' + val(r.get('value')) + '$', '$' + val(r.get('error')) + '$'])
            out.append(long_table(['$x$', 'Reference', 'Method', 'Prediction', 'Absolute error'],
                                  rows, region.title()))
            metrics = samples[region]['metrics']
            out.append(long_table(['Method', 'RMSE', 'Valid points'],
                [[LABELS[m], '$' + val(metrics[m]['rmse']) + '$', str(metrics[m]['count'])]
                 for m in METHODS if m in metrics], region.title() + ' RMSE'))
    else:
        out.append('Sampling was disabled.')
    out.append(r'\section{Decision matrix}')
    if decision and decision.get('available'):
        out.append(r'\[S_m=0.15\,N_C(m)+0.25\,N_R(m)+0.25\,N_I(m)+0.35\,N_E(m),\quad '
                   r'N_K(m)=\frac{K_{\max}-K_m}{K_{\max}-K_{\min}}.\]')
        out.append('For identical metric values, $N_K(m)=1$. The lowest weighted score is selected.')
        results = decision['results']
        out.append(long_table(['Method', '$C$', '$R$', '$I$', '$E$', '$S$'],
            [[LABELS[m], *['$' + val(results[m]['raw'][k]) + '$' for k in ('C','R','I','E')],
              '$' + val(results[m]['score']) + '$'] for m in METHODS], 'Raw metrics and scores'))
        out.append(long_table(['Method', '$N_C$', '$N_R$', '$N_I$', '$N_E$'],
            [[LABELS[m], *['$' + val(results[m]['normalized'][k]) + '$' for k in ('C','R','I','E')]]
             for m in METHODS], 'Normalized metrics'))
        out.append(long_table(['Metric', 'Minimum', 'Maximum'],
            [[k, '$' + val(decision['bounds'][k][0]) + '$', '$' + val(decision['bounds'][k][1]) + '$']
             for k in ('C','R','I','E')], 'Normalization bounds'))
        out.append('Selected: ' + ', '.join(LABELS[m] for m in decision['winners']) + '.')
        out.append('The stated normalization assigns higher values to smaller raw metrics, so minimizing the weighted score reverses that preference.')
    else:
        out.append(text(decision.get('message', 'Decision score unavailable.') if decision else
                        'Decision score unavailable. Enable sampling and ensure all four fits are valid.'))
    out.append(r'\section{Dashboard equations}')
    out.append('The following equations use the dashboard notation and displayed precision.')
    for m in METHODS:
        if m in models:
            out.append(r'\subsection*{' + LABELS[m] + '}')
            out.append(r'\[' + models[m]['dashboard'] + r'\]')
    out.append(r'\section{Full fitted functions and parameters}')
    for m in METHODS:
        if m in models:
            out.append(models[m]['full'])
    out.append(r'\end{document}')
    return '\n'.join(out) + '\n'
