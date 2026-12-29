/*python3 -m pip install -r web/requirements.txt
python3 web/build_native.py
python3 web/server.py*/

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "factorizations.h"
#include "Arnoldi_iteration.h"
#include "NLA_FUNCTIONS.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;
using std::vector;
Matrix chebyshev_design(const vector<double>& scaledX, int degree);

// Degree-specific adapters for the repository's Householder_QR and
// Arnoldi_iteration classes. Evaluate in the scaled basis for stability.
using ModelFit = std::tuple<vector<double>, vector<double>, vector<double>,
                            vector<vector<double>>, double, double, int>;
ModelFit fit_model(
    const std::string& method, const vector<double>& x, const vector<double>& y,
    int degree, const vector<double>& grid)
{
    if (x.size() != y.size() || x.size() < 2 || degree < 1 || degree >= (int)x.size())
        throw std::invalid_argument("Invalid data or degree");
    auto bounds = std::minmax_element(x.begin(), x.end());
    double center = (*bounds.first + *bounds.second) / 2;
    double scale = (*bounds.second - *bounds.first) / 2;
    if (!(scale > 0)) throw std::invalid_argument("x must have a nonzero range");
    int n = (int)x.size();
    vector<double> t(n);
    for (int i = 0; i < n; ++i) t[i] = (x[i] - center) / scale;
    vector<double> coefficients(degree + 1);
    Matrix h;
    if (method == "arnoldi") {
        Matrix diagonal(n, n, 0.0), q0(n, 1, 1.0 / std::sqrt((double)n));
        for (int i = 0; i < n; ++i) diagonal(i, i) = t[i];
        Arnoldi_iteration iteration(diagonal, q0, degree);
        h = iteration.H;
        for (int j = 0; j <= degree; ++j) {
            if (j > 0 && std::abs(h(j, j-1)) < 1e-12)
                throw std::runtime_error("Arnoldi basis stopped growing");
            for (int i = 0; i < n; ++i) coefficients[j] += iteration.Q(i, j) * y[i];
        }
    } else if (method == "qr" || method == "chebyshev") {
        Matrix a = method == "chebyshev" ? chebyshev_design(t, degree) : Matrix(n, degree + 1, 0.0);
        Matrix rhs(n, 1, 0.0);
        for (int i = 0; i < n; ++i) {
            rhs(i, 0) = y[i];
            if (method == "qr") {
                a(i, 0) = 1;
                a(i, 1) = t[i];
                for (int j = 2; j <= degree; ++j) a(i, j) = a(i, j-1) * t[i];
            }
        }
        Householder_QR qr(a);
        Matrix b = qr.Q.transpose() * rhs;
        Matrix r = Sub_Matrix(qr.R, 0, degree, 0, degree);
        coefficients = back_substitution(r, b);
    } else throw std::invalid_argument("Unknown method");

    auto evaluate = [&](double value) {
        double z = (value - center) / scale;
        if (method == "qr") {
            double result = 0;
            for (int j = degree; j >= 0; --j) result = result * z + coefficients[j];
            return result;
        }
        vector<double> basis(degree + 1, 0.0);
        basis[0] = method == "arnoldi" ? 1.0 / std::sqrt((double)n) : 1.0;
        if (method == "chebyshev") {
            basis[1] = z;
            for (int j = 2; j <= degree; ++j) basis[j] = 2*z*basis[j-1] - basis[j-2];
        } else {
            for (int k = 0; k < degree; ++k) {
                double v = z * basis[k];
                for (int j = 0; j <= k; ++j) v -= h(j, k) * basis[j];
                basis[k+1] = v / h(k+1, k);
            }
        }
        double result = 0;
        for (int j = 0; j <= degree; ++j) result += coefficients[j] * basis[j];
        return result;
    };
    vector<double> training, curve;
    for (double value : x) training.push_back(evaluate(value));
    for (double value : grid) curve.push_back(evaluate(value));
    vector<vector<double>> recurrence;
    if (method == "arnoldi") {
        recurrence.resize(degree + 1, vector<double>(degree, 0.0));
        for (int j = 0; j <= degree; ++j)
            for (int k = 0; k < degree; ++k)
                if (j <= k + 1) recurrence[j][k] = h(j, k);
    }
    return {training, curve, coefficients, recurrence, center, scale, n};
}

PYBIND11_MODULE(approx_native, m) {
    m.def("fit_model", &fit_model, py::call_guard<py::gil_scoped_release>());
    m.def("fit", [](const std::string& method, const vector<double>& x,
                    const vector<double>& y, int degree, const vector<double>& grid) {
        auto result = fit_model(method, x, y, degree, grid);
        return std::make_pair(std::move(std::get<0>(result)), std::move(std::get<1>(result)));
    }, py::call_guard<py::gil_scoped_release>());
}
