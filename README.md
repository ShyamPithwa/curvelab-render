# CurveLab

This is the self-contained Render deployment package for CurveLab. Render builds the Python application and C++ pybind11 extension from the included Dockerfile.

Create a Render Blueprint from this repository, or create a Docker Web Service using the root Dockerfile. The included Blueprint selects the Free plan and checks `/health`.

For local Docker testing, build this directory with `docker build -t curvelab .` and run `docker run --rm -e PORT=10000 -p 10000:10000 curvelab`.

The hosted demo runs at most two experiments concurrently. Neural-network epochs, width, and depth have no configured upper limit. Degree selection defaults to Cost limited, which sweeps upward from degree 1 while the cumulative theoretical FLOP estimate fits the neural-network training budget, stopping early at training RMSE 0.01. Best from 1–20 evaluates every valid degree through 20 without the cost limit or early stopping and retains the lowest training RMSE for each method. Degrees must be smaller than the dataset row count. The final graph reports the best degree and search maximum. The dataset row count is used as N.

The dataset selector includes the repository's CSV datasets and the additional `.txt` cases under `stress_tests/`, grouped by test category.

The **Wilkinson & perturbation** group contains 14 supplied datasets, including
clean and perturbed Wilkinson, repeated-root, clustered-root and Chebyshev cases.
Convergence selects matching formulas for the clean cases. Perturbed cases
default to the estimated interpolation reference until a formula is provided.

Polynomial sweeps continue after a degree produces a solver breakdown or non-finite values. The graph lists skipped degrees and their reasons. Attempted degrees still count toward the theoretical sweep budget.

## Convergence

The Convergence section accepts a built-in dataset or an uploaded two-column
`.txt` file. The Python function preset selector includes known functions.
Changing the Experiment setup dataset synchronizes the Convergence dataset and
reference. Automatic convergence runs are enabled by default and can be
disabled in the Convergence settings.
Selecting a known dataset fills in its matching function automatically.
Datasets without a verified formula, including uploads, default to
`dataset_interp(x)`, a linear interpolation of the samples. Repeated x values
are averaged and values outside the data range use the nearest endpoint.
This estimated reference can be replaced with the original function.
Enter a Python expression such as `np.sin(x) + x**2`, or a
function with a single return statement, for example

```python
def f_true(x):
    return np.sin(x)
```

Run convergence to fit the four methods using the settings in Experiment setup.
The graph overlays the signed errors `f(x) - f_true(x)` on 241 evenly spaced
points across the dataset's x range by default. Choose Custom range to evaluate
outside that range, then run convergence again. Training still uses the original
dataset. The true function must be defined across the selected range.
Use the legend checkboxes to show or hide methods. The error y-range can also
be set manually for viewing. The legend reports RMSE against the true
function on that grid. Fits are selected by training RMSE as in the main
experiment. The batch size is reduced to the convergence dataset size if needed.
Only mathematical expressions are supported in the function input.
The `cheb15(x)` helper evaluates the degree-15 Chebyshev polynomial directly
for real x, including outside `[-1, 1]`.

Convergence can train all nine activations sequentially using the same network
settings. Choose the winner by true-function RMSE on the graph grid or by
training RMSE. Each activation's checkpoint is selected by training RMSE.
The winning network appears in the graph, and the results panel lists both
scores and the total search cost. Polynomial cost limits use the winning
network's training budget. Uncheck the search option to use the single
activation selected in Experiment setup.

The main Approximation graphs and Convergence both export each available fitted
model as a standalone NumPy function. Expand the function to inspect its coefficients or network weights,
or download the combined `.py` file. QR uses scaled monomial coefficients,
Chebyshev uses its polynomial basis, and Arnoldi uses its fitted recurrence.
The neural-network export includes normalization, weights, biases and the
selected activation. Rebuild the native extension after updating `web/native.cpp`
with `python3 web/build_native.py` when running locally. Docker builds it
automatically.

Once all four fits are available, **Download all .tex** exports one complete
LaTeX document. It includes round-trip numerical precision for the coefficients,
network weights and biases, and Arnoldi recurrence values. Parameter assignments
are placed on separate lines with page breaks enabled.

Convergence can also evaluate 10 random interpolation points and 10
extrapolation points shared by all fitted methods. The extrapolation distance
is a percentage of the training x-span, with five points on each side.
Set the seed for reproducible sampling or generate a new seed. The tables
show reference values, predictions, absolute errors and per-method RMSE.
Undefined values are shown as a dash and excluded from RMSE counts.
Interpolated references are estimates and hold their endpoint values outside
the training range.

The Convergence decision matrix uses weights 0.15, 0.25, 0.25 and 0.35 for
estimated FLOPs, training RMSE, interpolation RMSE and extrapolation RMSE.
Each metric is independently normalized as `(max - value) / (max - min)`;
identical values receive 1. Green cells identify column minima, including ties.
The lowest weighted score is selected. Green marks column minima.
The supplied normalization gives lower raw metrics higher normalized values.
All four fits and ten
valid samples per region are required.

After a Convergence run, **Download full analysis .tex** exports the four
approximation plots and convergence plot, dashboard equations, full-precision
parameters, hyperparameters, search results, sampling tables and decision
matrix. Enable sampling for interpolation, extrapolation and decision scores.
The standalone document uses `pgfplots`, `booktabs`, `longtable` and
`amsmath`.

## Neural network activations

The activation selector and `nn/nn.py --activation` support tanh, ReLU,
sigmoid, Leaky ReLU, ELU, SELU, GELU, Swish, and Softplus. GELU uses the
tanh approximation. Leaky ReLU uses a negative slope of 0.01. SELU uses
its standard scale and alpha constants and LeCun initialization for hidden
layers.

In Experiment setup, choose a specific activation and optimizer, or select
**All activations** and/or **All optimizers**. CurveLab trains the resulting
combinations sequentially and uses the lowest training-RMSE checkpoint.
The search results show the selected combination and total estimated cost.
Convergence can also choose by true-function RMSE.

Trained neural-network checkpoints are reused between Experiment setup and
Convergence when the dataset, epochs, width, depth, batch size, activation and
optimizer match. Convergence evaluates the cached checkpoints on its own grid
and can select a different winner by true-function RMSE. The in-memory cache
holds up to 64 models or two million parameters and is cleared on restart.
Search results identify reused fits and report the estimated cost of new training.
Polynomial sweeps are also reused for the same dataset, degree selection and
plot range. Cached runs retain their original theoretical FLOP costs.

The full analysis report is generated on download. Report contexts are held
in memory for the eight most recent convergence runs and expire on restart
or eviction.

The theoretical cost model uses the following per-neuron forward and
derivative estimates. These are assumptions for comparing experiments and
can be adjusted in `ACTIVATION_COSTS` in `nn/nn.py`.

| Activation | Forward | Derivative |
| --- | ---: | ---: |
| Tanh | 1 | 2 |
| ReLU | 1 | 0 |
| Sigmoid | 4 | 2 |
| Leaky ReLU | 2 | 1 |
| ELU | 5 | 2 |
| SELU | 6 | 3 |
| GELU | 9 | 10 |
| Swish | 6 | 4 |
| Softplus | 5 | 4 |
