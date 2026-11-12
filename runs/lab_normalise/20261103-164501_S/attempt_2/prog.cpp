#include "npy.hpp"
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <limits>

static double median_of(std::vector<double> v) {
    size_t n = v.size();
    if (n == 0) return std::numeric_limits<double>::quiet_NaN();
    for (double x : v) if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(), v.end());
    if (n % 2 == 1) return v[n / 2];
    return (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2) {
            std::cerr << "X must be 2-d\n";
            return 1;
        }
        size_t n = X.shape[0], m = X.shape[1];
        std::vector<double> med(m), scale(m);
        const double c = 0.6744897501960817; // norm.ppf(0.75)
        for (size_t j = 0; j < m; ++j) {
            std::vector<double> col(n);
            for (size_t i = 0; i < n; ++i) col[i] = X.data[i * m + j];
            double md = median_of(col);
            std::vector<double> dev(n);
            for (size_t i = 0; i < n; ++i) dev[i] = std::fabs(col[i] - md);
            double mad = median_of(dev);
            med[j] = md;
            scale[j] = mad / c;
        }
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j)
                out.data[i * m + j] = (X.data[i * m + j] - med[j]) / scale[j];
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
