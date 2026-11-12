#include "npy.hpp"
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <limits>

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
        std::vector<double> mu(m), sd(m);
        for (size_t j = 0; j < m; ++j) {
            // full-sample mean / std (ddof=0)
            double s = 0.0;
            for (size_t i = 0; i < n; ++i) s += X.data[i * m + j];
            double mean = s / (double)n;
            double ss = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double d = X.data[i * m + j] - mean;
                ss += d * d;
            }
            double sdev = std::sqrt(ss / (double)n);
            // inliers: |z| <= 3
            std::vector<double> in;
            for (size_t i = 0; i < n; ++i) {
                double v = X.data[i * m + j];
                double z = (v - mean) / sdev;
                if (std::fabs(z) <= 3.0) in.push_back(v);
            }
            double s2 = 0.0;
            for (double v : in) s2 += v;
            double mi = s2 / (double)in.size();
            double ss2 = 0.0;
            for (double v : in) { double d = v - mi; ss2 += d * d; }
            mu[j] = mi;
            sd[j] = std::sqrt(ss2 / (double)in.size());
        }
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j)
                out.data[i * m + j] = (X.data[i * m + j] - mu[j]) / sd[j];
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
