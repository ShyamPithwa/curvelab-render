#pragma once

#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>

// Drivers can be launched from the workspace root or a polynomial folder.
inline std::string polynomial_dataset_path()
{
    for (const char* path : {"dataset.txt", "../dataset.txt"})
    {
        std::ifstream input(path);
        if (input) return path;
    }
    throw std::runtime_error("Cannot find the shared dataset.txt in the workspace root.");
}

inline std::string polynomial_results_path()
{
    return polynomial_dataset_path() == "dataset.txt"
        ? "best_polynomial_results.txt" : "../best_polynomial_results.txt";
}
