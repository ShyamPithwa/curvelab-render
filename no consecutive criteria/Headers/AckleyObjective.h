#pragma once
#ifndef ACKLEY_OBJECTIVE_H
#define ACKLEY_OBJECTIVE_H

#include "ObjectiveFunction.h"
#include <vector>

// Modified 2-D Ackley function:
//
//   f(x, y) = -20 * exp(-0.2 * sqrt(0.5 * (x^2 + y^2)))
//             - exp(0.5 * (cos(pi*x) + cos(pi*y)))
//             + e + 20
//
// Domain: x in [-2, 2], y in [-2, 2].
// Global minimum f = 0 at (x, y) = (0, 0).
class AckleyObjective : public ObjectiveFunction
{
public:
    AckleyObjective() = default;

    double evaluate(
        const std::vector<double>& theta) const override;

    static std::vector<double> lowerBounds();
    static std::vector<double> upperBounds();
};

#endif