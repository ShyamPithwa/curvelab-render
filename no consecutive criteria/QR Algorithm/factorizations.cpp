#include "factorizations.h"
#include "../Headers/PolynomialDataset.h"
#include "NLA_FUNCTIONS.h"
#include <iostream>
#include <chrono>
#include <fstream>
#include<cfloat>
#include <algorithm>

using namespace std;

Householder_QR::Householder_QR(const Matrix &A)
    : R(A), Q(identity(A.getRows()))
{
    const int n = A.getCols(), m = A.getRows();
    // Apply each reflector as a rank-one update without forming a dense H.
    for (int i = 0; i < std::min(m - 1, n); ++i) {
        vector<double> v(m - i);
        double norm = 0;
        for (int r = i; r < m; ++r) {
            v[r-i] = R(r, i);
            norm = std::hypot(norm, v[r-i]);
        }
        if (norm == 0) continue;
        v[0] += std::copysign(norm, v[0]);
        double vnorm = 0;
        for (double value : v) vnorm = std::hypot(vnorm, value);
        for (double &value : v) value /= vnorm;
        for (int c = i; c < n; ++c) {
            double dot = 0;
            for (int r = i; r < m; ++r) dot += v[r-i] * R(r, c);
            for (int r = i; r < m; ++r) R(r, c) -= 2 * v[r-i] * dot;
        }
        for (int r = 0; r < m; ++r) {
            double dot = 0;
            for (int c = i; c < m; ++c) dot += Q(r, c) * v[c-i];
            for (int c = i; c < m; ++c) Q(r, c) -= 2 * dot * v[c-i];
        }
    }
}

vector<double> back_substitution(const Matrix &R, const Matrix &b)
{
    int n = R.getCols();
    vector<double> x(n, 0.0);

    for (int i = n - 1; i >= 0; i--)
    {
        double sum = 0.0;

        for (int j = i + 1; j < n; j++)
        {
            sum += R(i, j) * x[j];
        }

        if (fabs(R(i, i)) < 1e-12)
        {
            throw runtime_error("Back substitution failed: zero diagonal element.");
        }

        x[i] = (b(i, 0) - sum) / R(i, i);
    }

    return x;
}

double maximumApproximationError(const vector<double>& x,
                                 const vector<double>& y,
                                 const vector<double>& coefficients)
{
    if (x.size() != y.size())
    {
        throw invalid_argument("x and y must contain the same number of points.");
    }

    double maximumError = 0.0;
    for (size_t i = 0; i < x.size(); ++i)
    {
        double approximation = 0.0;
        for (auto coefficient = coefficients.rbegin();
             coefficient != coefficients.rend(); ++coefficient)
        {
            approximation = approximation * x[i] + *coefficient;
        }

        maximumError = max(maximumError, fabs(approximation - y[i]));
    }

    return maximumError;
}

vector<double> Polynomial_Approximator(const vector<double> &x, const vector<double> &y)
{
    const double tolerance = 1e-5;
    double bestResidual = numeric_limits<double>::max();
    double totalCandidateTimeMs = 0.0;
    int iterationCount = 0;
    int bestDegree = 2;
    vector<double> bestCoeff;
    Matrix u = vectorToMatrix(y);
    vector<double> c;
    const double dataNorm = tnorm(u);
    const double residualDenominator = dataNorm == 0.0 ? 1.0 : dataNorm;
    int degree = 2;
    while (degree < x.size() && degree <= 50)
    {
        const auto candidateStart = chrono::steady_clock::now();
        Matrix A = vandermonde(x, degree);
        Householder_QR qr(A);
        int k = degree + 1;
        Matrix R1 = Sub_Matrix(qr.R, 0, k - 1, 0, k - 1);
        Matrix Qt = qr.Q.transpose();
        Matrix b = Qt * u;
        Matrix rhs = Sub_Matrix(b, 0, k - 1, 0, 0);
        c = back_substitution(R1, rhs);
        double r = 0;
        Matrix z = MV_multiplication(A, c) - u;
        r = tnorm(z) / residualDenominator;
        cout << "Degree = " << degree
             << "  Residual Error = " << setprecision(9) << r << endl;
        printPolynomial(c);
        const auto candidateEnd = chrono::steady_clock::now();
        const double candidateTimeMs = chrono::duration<double, milli>(candidateEnd - candidateStart).count();
        totalCandidateTimeMs += candidateTimeMs;
        ++iterationCount;
        cout << "Candidate calculation time: "
             << candidateTimeMs
             << " ms" << endl;
        cout << endl;
        if (r < bestResidual)
        {
            bestResidual = r;
            bestDegree = degree;
            bestCoeff = c;
        }

        if (r <= tolerance)
        {
            break;
        }

        degree++;
    }
    const double averageTimePerIterationMs = iterationCount > 0
        ? totalCandidateTimeMs / iterationCount : 0.0;
    cout << "Average time per iteration: " << averageTimePerIterationMs
         << " ms (" << iterationCount << " degree iterations)" << endl;
    cout << endl
         << endl;
    cout << "Best Degree    : " << bestDegree << endl;
    cout << "Residual Error : " << setprecision(9) << bestResidual << endl;
    cout << "Maximum Error  : " << setprecision(9)
         << maximumApproximationError(x, y, bestCoeff) << endl;

    ofstream resultFile(polynomial_results_path(), ios::app);
    if (!resultFile)
        throw runtime_error("Unable to open best_polynomial_results.txt.");
    resultFile << setprecision(17)
               << "Algorithm: QR-based\n"
               << "Best degree: " << bestDegree << "\n"
               << "Average time per iteration (ms): " << averageTimePerIterationMs << "\n"
               << "Coefficients (ascending powers):";
    for (double coefficient : bestCoeff)
        resultFile << " " << coefficient;
    resultFile << "\n\n";

    return bestCoeff;
}

void printPolynomial(const vector<double> &coeff)
{
    cout << "P(x) = ";

    bool first = true;

    for (int i = 0; i < coeff.size(); i++)
    {
        if (fabs(coeff[i]) < 1e-12)
            continue;

        if (!first)
        {
            if (coeff[i] >= 0)
                cout << " + ";
            else
                cout << " - ";
        }
        else
        {
            if (coeff[i] < 0)
                cout << "-";
            first = false;
        }

        cout << fixed << setprecision(6) << fabs(coeff[i]);

        if (i >= 1)
            cout << "x";

        if (i >= 2)
            cout << "^" << i;
    }

    cout << endl;
}

void readDataPoints(const char *fileName, vector<double> &x, vector<double> &y)
{
    ifstream file(fileName);

    if (!file)
    {
        throw runtime_error("Unable to open file.");
    }

    double xi, yi;

    while (file >> xi >> yi)
    {
        x.push_back(xi);
        y.push_back(yi);
    }

    file.close();

    if (x.empty())
    {
        throw runtime_error("No data found in file.");
    }
}

Householder_Hessenberg::Householder_Hessenberg(const Matrix &input)
    : H(input), Q(identity(static_cast<int>(input.getRows())))
{
    if (H.getRows() != H.getCols())
        throw runtime_error("Matrix must be square for Hessenberg transformation.");

    const int n = static_cast<int>(H.getRows());
    if (n < 3)
        return;

    for (int k = 0; k < n - 2; ++k)
    {
        Matrix x = Sub_Matrix(H, k + 1, n - 1, k, k);
        Matrix e1(x.getRows(), 1, 0.0);
        e1(0, 0) = 1.0;

        const double xNorm = tnorm(x);
        if (xNorm == 0.0)
            continue;

        const double sign = (x(0, 0) >= 0.0) ? 1.0 : -1.0;
        Matrix v = e1 * (sign * xNorm) + x;
        const double vNorm = tnorm(v);
        if (vNorm == 0.0)
            continue;
        v = v / vNorm;
        Matrix vTranspose = v.transpose();

        // H(k+1:n, k:n) <- H(k+1:n, k:n) - 2v(v^T H(k+1:n, k:n)).
        Matrix leftBlock = Sub_Matrix(H, k + 1, n - 1, k, n - 1);
        Matrix leftUpdate = (v * (vTranspose * leftBlock)) * 2.0;
        InsertSubMatrix(H, leftBlock - leftUpdate, k + 1, k);

        // H(1:n, k+1:n) <- H(1:n, k+1:n) - 2(H(1:n, k+1:n)v)v^T.
        Matrix rightBlock = Sub_Matrix(H, 0, n - 1, k + 1, n - 1);
        Matrix rightUpdate = ((rightBlock * v) * vTranspose) * 2.0;
        InsertSubMatrix(H, rightBlock - rightUpdate, 0, k + 1);

        // Accumulate Q <- Q P so H = Q^T A Q.
        Matrix qBlock = Sub_Matrix(Q, 0, n - 1, k + 1, n - 1);
        Matrix qUpdate = ((qBlock * v) * vTranspose) * 2.0;
        InsertSubMatrix(Q, qBlock - qUpdate, 0, k + 1);
    }
}
