"""Full-precision, page-breakable LaTeX exports for fitted models."""


def number(value):
    """Use Python's shortest round-trip float representation."""
    s = repr(float(value))
    if 'e' in s.lower():
        mantissa, exponent = s.lower().split('e')
        return mantissa + r'\times 10^{' + str(int(exponent)) + '}'
    return s


def aligned(lines):
    # align* permits page breaks with \allowdisplaybreaks in the preamble.
    return '\\begin{align*}\n' + ' \\\\\n'.join(lines) + '\n\\end{align*}\n'


def assignment(name, value):
    return name + ' &= ' + number(value)


def polynomial_latex(method, model):
    coefficients, h, center, scale, n = model
    title = {'qr': 'QR', 'chebyshev': 'Chebyshev', 'arnoldi': 'Arnoldi'}[method]
    symbol = r'\mathrm{' + title + '}'
    degree = len(coefficients) - 1
    lines = [r'z &= \frac{x-(' + number(center) + r')}{' + number(scale) + '}']
    if method == 'qr':
        basis = 'z^j'
    elif method == 'chebyshev':
        basis = 'T_j(z)'
    else:
        basis = 'p_j(z)'
    lines.append(r'f_{' + symbol + r'}(x) &= \sum_{j=0}^{' + str(degree) + r'} c_j ' + basis)
    if method == 'chebyshev':
        lines += [r'T_0(z) &= 1', r'T_1(z) &= z',
                  r'T_{k+1}(z) &= 2zT_k(z)-T_{k-1}(z)']
    if method == 'arnoldi':
        lines += [r'p_0(z) &= \frac{1}{\sqrt{' + str(n) + '}}',
                  r'p_{k+1}(z) &= \frac{zp_k(z)-\sum_{j=0}^{k}h_{j,k}p_j(z)}{h_{k+1,k}},'
                  + r'\quad 0\le k<' + str(degree)]
    lines += [assignment('c_{' + str(j) + '}', v) for j, v in enumerate(coefficients)]
    if method == 'arnoldi':
        lines += [assignment('h_{' + str(j) + ',' + str(k) + '}', h[j][k])
                  for k in range(degree) for j in range(k + 2)]
    return '\\section{' + title + ' approximation}\n' + aligned(lines)


def neural_latex(model):
    activations = {
        'tanh': r'\tanh(u)',
        'relu': r'\max(u,0)',
        'sigmoid': r'\frac{1}{1+\exp(-u)}',
        'leaky_relu': r'\max(u,0)+0.01\min(u,0)',
        'elu': r'\max(u,0)+\exp(\min(u,0))-1',
        'selu': number(1.0507009873554805) + r'\left[\max(u,0)+' +
                number(1.6732632423543772) + r'(\exp(\min(u,0))-1)\right]',
        'gelu': r'\frac{u}{2}\left[1+\tanh\left(\sqrt{2/\pi}(u+0.044715u^3)\right)\right]',
        'swish': r'\frac{u}{1+\exp(-u)}',
        'softplus': r'\log(1+\exp(u))',
    }
    layers = len(model['weights'])
    lines = [
        r'a^{(0)} &= \frac{x-(' + number(model['xcenter']) + ')}{' + number(model['xscale']) + '}',
        r'\phi(u) &= ' + activations[model['activation']],
        r'a^{(\ell)} &= \phi\!\left((W^{(\ell)})^\mathsf{T}a^{(\ell-1)}+b^{(\ell)}\right),'
        + r'\quad 1\le\ell<' + str(layers),
        r'f_{\mathrm{NN}}(x) &= ' + number(model['yscale']) +
        r'\left[(W^{(' + str(layers) + r')})^\mathsf{T}a^{(' + str(layers-1) +
        r')}+b^{(' + str(layers) + r')}\right]+(' + number(model['ycenter']) + ')',
    ]
    for layer, (weights, biases) in enumerate(zip(model['weights'], model['biases']), 1):
        lines += [assignment('W^{(' + str(layer) + ')}_{' + str(i+1) + ',' + str(j+1) + '}', value)
                  for i, row in enumerate(weights) for j, value in enumerate(row)]
        lines += [assignment('b^{(' + str(layer) + ')}_{' + str(j+1) + '}', value)
                  for j, value in enumerate(biases)]
    return '\\section{Neural network approximation}\n' + aligned(lines)


def full_latex(method, model):
    return neural_latex(model) if method == 'nn' else polynomial_latex(method, model)
