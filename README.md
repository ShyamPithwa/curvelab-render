# CurveLab

This is the self-contained Render deployment package for CurveLab. Render builds the Python application and C++ pybind11 extension from the included Dockerfile.

Create a Render Blueprint from this repository, or create a Docker Web Service using the root Dockerfile. The included Blueprint selects the Free plan and checks `/health`.

For local Docker testing, build this directory with `docker build -t curvelab .` and run `docker run --rm -e PORT=10000 -p 10000:10000 curvelab`.

The hosted demo runs at most two experiments concurrently. Neural-network epochs, width, and depth have no configured upper limit. Degree selection defaults to Cost limited, which sweeps upward from degree 1 while the cumulative theoretical FLOP estimate fits the neural-network training budget, stopping early at training RMSE 0.01. Best from 1–20 evaluates every valid degree through 20 without the cost limit or early stopping and retains the lowest training RMSE for each method. Degrees must be smaller than the dataset row count. The final graph reports the best degree and search maximum. The dataset row count is used as N.

The dataset selector includes the repository's CSV datasets and the additional `.txt` cases under `stress_tests/`, grouped by test category.

Polynomial sweeps continue after a degree produces a solver breakdown or non-finite values. The graph lists skipped degrees and their reasons. Attempted degrees still count toward the theoretical sweep budget.
