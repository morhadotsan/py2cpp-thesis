```cpp
#include "npy.hpp"
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>
#include <string>
#include <iostream>

// numpy-style pairwise summation (as used by add.reduce for float64)
static double pairwise_sum(const double* a, long n) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        long i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

int main(int argc, char** argv) {
    if (argc != 3) { std::cerr << "usage: prog <in_dir> <out_dir>\n"; return 1; }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        npy::Array<std::int64_t> L = npy::load<std::int64_t>(in_dir + "/in_labels.npy");
        if (X.ndim() != 2) throw std::runtime_error("X must be 2-d");
        size_t n = X.shape[0], f = X.shape[1];
        size_t nl;
        if (L.ndim() == 1) nl = L.shape[0];
        else if (L.ndim() == 2 && L.shape[1] == 1) nl = L.shape[0];
        else throw std::runtime_error("labels must be 1-d");
        if (n < 1) throw std::runtime_error("need at least 1 sample");
        if (f < 1) throw std::runtime_error("need at least 1 feature");
        if (nl != n) throw std::runtime_error("inconsistent lengths");
        for (size_t i = 0; i < X.data.size(); i++)
            if (!std::isfinite(X.data[i])) throw std::runtime_error("X contains NaN or inf");

        // LabelEncoder
        std::vector<std::int64_t> uniq(L.data.begin(), L.data.end());
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        size_t K = uniq.size();
        std::vector<size_t> lab(n);
        for (size_t i = 0; i < n; i++)
            lab[i] = std::lower_bound(uniq.begin(), uniq.end(), L.data[i]) - uniq.begin();
        std::vector<long> freq(K, 0);
        for (size_t i = 0; i < n; i++) freq[lab[i]]++;
        if (!(1 < K && K < n)) throw std::runtime_error("Number of labels invalid");

        // row norms
        std::vector<double> XX(n);
        for (size_t i = 0; i < n; i++) {
            double s = 0.0;
            for (size_t k = 0; k < f; k++) { double v = X.data[i * f + k]; s += v * v; }
            XX[i] = s;
        }

        std::vector<double> intra(n), inter(n);
        std::vector<double> cd(K);
        std::vector<double> drow(n);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double d;
                if (i == j) d = 0.0;
                else {
                    double dot = 0.0;
                    for (size_t k = 0; k < f; k++) dot += X.data[i * f + k] * X.data[j * f + k];
                    d = -2.0 * dot;
                    d += XX[i];
                    d += XX[j];
                    if (!(d >= 0.0)) d = (std::isnan(d) ? d : 0.0);
                    d = std::sqrt(d);
                }
                drow[j] = d;
            }
            std::fill(cd.begin(), cd.end(), 0.0);
            for (size_t j = 0; j < n; j++) cd[lab[j]] += drow[j];
            intra[i] = cd[lab[i]];
            cd[lab[i]] = std::numeric_limits<double>::infinity();
            double mn = std::numeric_limits<double>::infinity();
            bool first = true;
            for (size_t c = 0; c < K; c++) {
                double v = cd[c] / (double)freq[c];
                if (first) { mn = v; first = false; }
                else if (std::isnan(mn) || std::isnan(v)) mn = std::numeric_limits<double>::quiet_NaN();
                else if (v < mn) mn = v;
            }
            inter[i] = mn;
        }

        std::vector<double> sil(n);
        const double dmax = std::numeric_limits<double>::max();
        for (size_t i = 0; i < n; i++) {
            double denom = (double)(freq[lab[i]] - 1);
            double a = intra[i] / denom;
            double b = inter[i];
            double s = b - a;
            double m;
            if (std::isnan(a) || std::isnan(b)) m = std::numeric_limits<double>::quiet_NaN();
            else m = (a > b) ? a : b;
            s /= m;
            if (std::isnan(s)) s = 0.0;
            else if (std::isinf(s)) s = (s > 0) ? dmax : -dmax;
            sil[i] = s;
        }
        double mean = pairwise_sum(sil.data(), (long)n) / (double)n;
        npy::save_scalar<double>(out_dir + "/out_0.npy", mean);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```