#include "npy.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// Assumed behaviour of labnorm.normalise (source not shown):
// per column, astropy-style sigma clipping (sigma=3, maxiters=5, cenfunc=median,
// stdfunc=std), then (X - clipped_mean) / clipped_std applied to all values.

static double median_of(std::vector<double> v) {
    std::size_t n = v.size();
    if (n == 0) return NAN;
    std::sort(v.begin(), v.end());
    if (n % 2 == 1) return v[n / 2];
    return (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

static double mean_of(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return s / (double)v.size();
}

static double std_of(const std::vector<double>& v) {
    double m = mean_of(v);
    double s = 0.0;
    for (double x : v) {
        double d = x - m;
        s += d * d;
    }
    return std::sqrt(s / (double)v.size());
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
        std::size_t n = X.shape[0], m = X.shape[1];
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (std::size_t j = 0; j < m; ++j) {
            std::vector<double> kept(n);
            for (std::size_t i = 0; i < n; ++i) kept[i] = X.data[i * m + j];
            int iter = 0;
            std::size_t nchanged = 1;
            while (nchanged != 0 && iter < 5 && !kept.empty()) {
                ++iter;
                std::size_t size = kept.size();
                double cen = median_of(kept);
                double sd = std_of(kept);
                double lo = cen - 3.0 * sd, hi = cen + 3.0 * sd;
                std::vector<double> nk;
                nk.reserve(size);
                for (double x : kept)
                    if (x >= lo && x <= hi) nk.push_back(x);
                nchanged = size - nk.size();
                kept.swap(nk);
            }
            double mu = kept.empty() ? NAN : mean_of(kept);
            double sd = kept.empty() ? NAN : std_of(kept);
            for (std::size_t i = 0; i < n; ++i)
                out.data[i * m + j] = (X.data[i * m + j] - mu) / sd;
        }
        npy::save(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
