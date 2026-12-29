"""LaTeX and native MathML views of the fitted models."""
from html import escape


def atom(tex, tag='mi', text=None):
    return tex, f'<{tag}>{escape(str(tex if text is None else text))}</{tag}>'


def op(tex, text=None):
    return atom(tex, 'mo', text)


def row(*items):
    return ''.join(i[0] for i in items), '<mrow>' + ''.join(i[1] for i in items) + '</mrow>'


def sub(a, b):
    return '{' + a[0] + '}_{' + b[0] + '}', '<msub>' + a[1] + b[1] + '</msub>'


def power(a, b):
    return '{' + a[0] + '}^{' + b[0] + '}', '<msup>' + a[1] + b[1] + '</msup>'


def frac(a, b):
    return r'\frac{' + a[0] + '}{' + b[0] + '}', '<mfrac>' + a[1] + b[1] + '</mfrac>'


def par(a):
    return row(op('('), a, op(')'))


def num(v):
    s = format(float(v), '.8g')
    if 'e' in s:
        a, b = s.split('e')
        return row(atom(a, 'mn'), op(r'\times', '×'), power(atom('10', 'mn'), atom(str(int(b)), 'mn')))
    return atom(s, 'mn')


def matrix(values):
    if values and isinstance(values[0], list):
        rows = values
    else:
        rows = [values]
    tex = r'\begin{bmatrix}' + r'\\'.join('&'.join(num(v)[0] for v in r) for r in rows) + r'\end{bmatrix}'
    xml = '<mtable>' + ''.join('<mtr>' + ''.join('<mtd>' + num(v)[1] + '</mtd>' for v in r) + '</mtr>' for r in rows) + '</mtable>'
    return tex, '<mrow><mo>[</mo>' + xml + '<mo>]</mo></mrow>'


def summation(term, last):
    limit = row(atom('j'), op('='), atom('0', 'mn'))
    sigma = (r'\sum_{j=0}^{' + last[0] + '}', '<munderover><mo>∑</mo>' + limit[1] + last[1] + '</munderover>')
    return row(sigma, term)


def equations(items):
    latex = r'\begin{aligned}' + r'\\'.join(a[0] for a in items) + r'\end{aligned}'
    body = '<mtable>' + ''.join('<mtr><mtd>' + a[1] + '</mtd></mtr>' for a in items) + '</mtable>'
    return {'latex': latex, 'mathml': '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">' + body + '</math>'}


def call(name, argument):
    return row(atom('\\' + name, 'mi', name), par(argument))


def activation_formula(name, u):
    zero, one = atom('0', 'mn'), atom('1', 'mn')
    positive = call('max', row(u, op(','), zero))
    negative = call('min', row(u, op(','), zero))
    sigmoid = frac(one, row(one, op('+'), call('exp', row(op('-'), u))))
    if name == 'tanh':
        return call('tanh', u)
    if name == 'relu':
        return positive
    if name == 'sigmoid':
        return sigmoid
    if name == 'leaky_relu':
        return row(positive, op('+'), num(0.01), negative)
    if name in ('elu', 'selu'):
        alpha = 1.6732632423543772 if name == 'selu' else 1
        value = row(positive, op('+'), num(alpha), par(row(call('exp', negative), op('-'), one)))
        return row(num(1.0507009873554805), par(value)) if name == 'selu' else value
    if name == 'swish':
        return row(u, sigmoid)
    if name == 'softplus':
        return call('log', row(one, op('+'), call('exp', u)))
    if name == 'gelu':
        root = (r'\sqrt{2/\pi}', '<msqrt><mfrac><mn>2</mn><mi>π</mi></mfrac></msqrt>')
        inside = row(root, par(row(u, op('+'), num(0.044715), power(u, atom('3', 'mn')))))
        return row(frac(u, atom('2', 'mn')), par(row(one, op('+'), call('tanh', inside))))
    raise ValueError('Unknown activation')


def polynomial_math(method, model):
    coefficients, h, center, scale, n = model
    x, z, j, k = atom('x'), atom('z'), atom('j'), atom('k')
    eq = op('=')
    zdef = row(z, eq, frac(row(x, op('-'), par(num(center))), num(scale)))
    c_j = sub(atom('c'), j)
    name = {'qr': 'QR', 'chebyshev': 'Cheb', 'arnoldi': 'Arnoldi'}[method]
    lhs = row(sub(atom('f'), atom(r'\mathrm{' + name + '}', 'mi', name)), par(x), eq)
    if method == 'qr':
        basis = power(z, j)
    elif method == 'chebyshev':
        basis = row(sub(atom('T'), j), par(z))
    else:
        basis = sub(atom('p'), j)
    formula = row(lhs, summation(row(c_j, basis), atom(str(len(coefficients)-1), 'mn')))
    lines = [zdef, formula, row(atom('c'), eq, matrix(coefficients))]
    if method == 'chebyshev':
        lines += [row(sub(atom('T'), atom('0', 'mn')), par(z), eq, atom('1', 'mn')),
                  row(sub(atom('T'), atom('1', 'mn')), par(z), eq, z),
                  row(sub(atom('T'), row(k, op('+'), atom('1', 'mn'))), par(z), eq,
                      atom('2', 'mn'), z, sub(atom('T'), k), par(z), op('-'),
                      sub(atom('T'), row(k, op('-'), atom('1', 'mn'))), par(z))]
    if method == 'arnoldi':
        lines += [row(sub(atom('p'), atom('0', 'mn')), eq, frac(atom('1', 'mn'), power(atom('n'), atom(r'\frac12', 'mn', '½')))),
                  row(sub(atom('p'), row(k, op('+'), atom('1', 'mn'))), eq,
                      frac(row(z, sub(atom('p'), k), op('-'),
                               summation(row(sub(atom('h'), row(j, op(','), k)), sub(atom('p'), j)), k)),
                           sub(atom('h'), row(k, op('+'), atom('1', 'mn'), op(','), k)))),
                  row(atom('n'), eq, atom(str(n), 'mn'))]
    result = equations(lines)
    if method == 'arnoldi':
        result['parameters'] = equations([row(atom('H'), eq, matrix(h))])
    return result


def neural_math(model):
    x, a, ell = atom('x'), atom('a'), atom(r'\ell', 'mi', 'ℓ')
    prev = sub(a, row(ell, op('-'), atom('1', 'mn')))
    current = sub(a, ell)
    w, b = sub(atom('W'), ell), sub(atom('b'), ell)
    phi = atom(r'\phi', 'mi', 'ϕ')
    eq = op('=')
    activation = model['activation']
    lines = [row(sub(a, atom('0', 'mn')), eq, frac(row(x, op('-'), par(num(model['xcenter']))), num(model['xscale']))),
             row(current, eq, phi, par(row(power(w, atom(r'\mathsf T', 'mi', 'T')), prev, op('+'), b)),
                 op(','), atom(r'\ell', 'mi', 'ℓ'), op('='), atom('1', 'mn'), op(','),
                 atom(r'\ldots', 'mo', '…'), op(','), atom(str(len(model['weights']) - 1), 'mn')),
             row(phi, par(atom('u')), eq, activation_formula(activation, atom('u'))),
             row(atom('f'), par(x), eq, num(model['yscale']),
                 row(power(sub(atom('W'), atom(str(len(model['weights'])), 'mn')), atom(r'\mathsf T', 'mi', 'T')),
                     sub(a, atom(str(len(model['weights'])-1), 'mn')), op('+'),
                     sub(atom('b'), atom(str(len(model['weights'])), 'mn'))),
                 op('+'), par(num(model['ycenter'])))]
    # The output layer is linear. The preceding layers use phi.
    result = equations(lines)
    params = []
    for i, (wval, bval) in enumerate(zip(model['weights'], model['biases']), 1):
        params += [row(sub(atom('W'), atom(str(i), 'mn')), eq, matrix(wval)),
                   row(sub(atom('b'), atom(str(i), 'mn')), eq, matrix([[v] for v in bval]))]
    result['parameters'] = equations(params)
    return result
