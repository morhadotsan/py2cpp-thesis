```cpp
#include "npy.hpp"
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <map>
#include <limits>
#include <string>
#include <iostream>
#include <algorithm>

// NumPy-style pairwise summation, as used by np.mean.
static double pairwise_sum(const double* a, size_t n) {
    if (n < 8) {
        double res = 0.0;
        for (size_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        size_t i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        size_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

int main(int argc, char** argv) {
    if (argc != 3) { std::cerr << "usage: prog in_dir out_dir\n"; return 1; }
    std::string in = argv[1], out = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in + "/in_X.npy");
        npy::Array<std::int64_t> L = npy::load<std::int64_t>(in + "/in_labels.npy");
        if (X.ndim() != 2) throw std::runtime_error("X must be 2-d");
        if (L.ndim() != 1) throw std::runtime_error("labels must be 1-d");
        size_t n = X.shape[0], d = X.shape[1];
        if (n < 1) throw std::runtime_error("0 samples");
        if (d < 1) throw std::runtime_error("0 features");
        if (L.shape[0] != n) throw std::runtime_error("inconsistent lengths");
        for (size_t i = 0; i < X.size(); i++)
            if (!std::isfinite(X.data[i])) throw std::runtime_error("X contains NaN or inf");

        // Label encoding
        std::map<std::int64_t, size_t> enc;
        for (size_t i = 0; i < n; i++) enc[L.data[i]] = 0;
        size_t k = 0;
        for (auto& p : enc) p.second = k++;
        size_t nl = enc.size();
        if (!(1 < nl && nl < n))
            throw std::runtime_error("Number of labels is invalid. Valid values are 2 to n_samples - 1 (inclusive)");
        std::vector<size_t> lab(n);
        std::vector<double> freq(nl, 0.0);
        for (size_t i = 0; i < n; i++) { lab[i] = enc[L.data[i]]; freq[lab[i]] += 1.0; }

        // Squared norms
        std::vector<double> XX(n);
        for (size_t i = 0; i < n; i++) {
            double s = 0.0;
            for (size_t j = 0; j < d; j++) { double v = X.data[i * d + j]; s += v * v; }
            XX[i] = s;
        }

        std::vector<double> sil(n);
        std::vector<double> row(n), cd(nl);
        const double inf = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double dot = 0.0;
                for (size_t t = 0; t < d; t++) dot += X.data[i * d + t] * X.data[j * d + t];
                double v = -2.0 * dot;
                v += XX[i];
                v += XX[j];
                if (!(v >= 0.0)) v = std::max(v, 0.0);
                if (i == j) v = 0.0;
                row[j] = std::sqrt(v);
            }
            std::fill(cd.begin(), cd.end(), 0.0);
            for (size_t j = 0; j < n; j++) cd[lab[j]] += row[j];
            double intra = cd[lab[i]];
            cd[lab[i]] = inf;
            double inter = inf;
            for (size_t c = 0; c < nl; c++) {
                double v = cd[c] / freq[c];
                if (c == 0 || v < inter) inter = v;
            }
            double denom = freq[lab[i]] - 1.0;
            intra = intra / denom;
            double s = inter - intra;
            double m;
            if (std::isnan(intra) || std::isnan(inter)) m = std::nan("");
            else m = std::max(intra, inter);
            s = s / m;
            if (std::isnan(s)) s = 0.0;
            else if (std::isinf(s)) s = s > 0 ? std::numeric_limits<double>::max() : -std::numeric_limits<double>::max();
            sil[i] = s;
        }
        double res = pairwise_sum(sil.data(), n) / (double)n;
        npy::save_scalar<double>(out + "/out_0.npy", res);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```