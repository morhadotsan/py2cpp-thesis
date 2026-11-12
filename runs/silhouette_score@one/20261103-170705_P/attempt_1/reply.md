```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

static double pairwise_sum(const double* a, std::ptrdiff_t n) {
    if (n < 8) {
        double res = -0.0;
        for (std::ptrdiff_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        std::ptrdiff_t i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        std::ptrdiff_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    try {
        std::string in = argv[1], out = argv[2];
        npy::Array<double> X = npy::load<double>(in + "/in_X.npy");
        npy::Array<std::int64_t> L = npy::load<std::int64_t>(in + "/in_labels.npy");
        if (X.ndim() != 2) throw std::runtime_error("X must be 2-d");
        size_t n = X.shape[0], d = X.shape[1];
        if (n < 1) throw std::runtime_error("X has 0 samples");
        if (d < 1) throw std::runtime_error("X has 0 features");
        size_t nl;
        if (L.ndim() == 1) nl = L.shape[0];
        else if (L.ndim() == 2 && L.shape[1] == 1) nl = L.shape[0];
        else throw std::runtime_error("labels must be 1-d");
        if (nl != n) throw std::runtime_error("inconsistent lengths");
        for (size_t i = 0; i < X.data.size(); i++)
            if (!std::isfinite(X.data[i])) throw std::runtime_error("X contains NaN or inf");

        // Label encoding
        std::map<std::int64_t, std::int64_t> uniq;
        for (size_t i = 0; i < n; i++) uniq[L.data[i]] = 0;
        std::int64_t k = 0;
        for (auto& p : uniq) p.second = k++;
        std::vector<std::int64_t> lab(n);
        for (size_t i = 0; i < n; i++) lab[i] = uniq[L.data[i]];
        size_t nlab = uniq.size();
        std::vector<std::int64_t> freq(nlab, 0);
        for (size_t i = 0; i < n; i++) freq[lab[i]]++;
        if (!(1 < nlab && nlab < n))
            throw std::runtime_error("Number of labels is " + std::to_string(nlab) +
                                     ". Valid values are 2 to n_samples - 1 (inclusive)");

        // Chunking check
        long long chunk = (long long)((1024.0 * 1048576.0) / (8.0 * (double)n));
        chunk = (long long)((1024LL * 1048576LL) / (8LL * (long long)n));
        if (chunk > (long long)n) chunk = (long long)n;
        if (chunk < 1) chunk = 1;
        if (chunk < (long long)n) throw std::runtime_error("unsupported: chunked computation");

        // Row norms
        std::vector<double> XX(n);
        for (size_t i = 0; i < n; i++) {
            double s = 0.0;
            for (size_t j = 0; j < d; j++) s += X.data[i * d + j] * X.data[i * d + j];
            XX[i] = s;
        }
        std::vector<double> intra(n), inter(n);
        std::vector<double> row(n);
        std::vector<double> cd(nlab);
        const double inf = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double g = 0.0;
                for (size_t t = 0; t < d; t++) g += X.data[i * d + t] * X.data[j * d + t];
                double v = (-2.0 * g + XX[i]) + XX[j];
                if (v < 0.0) v = 0.0;
                if (i == j) v = 0.0;
                row[j] = std::sqrt(v);
            }
            for (size_t c = 0; c < nlab; c++) cd[c] = 0.0;
            for (size_t j = 0; j < n; j++) cd[lab[j]] += row[j];
            intra[i] = cd[lab[i]];
            cd[lab[i]] = inf;
            double mn = inf;
            for (size_t c = 0; c < nlab; c++) {
                double v = cd[c] / (double)freq[c];
                if (v < mn) mn = v;
            }
            inter[i] = mn;
        }
        std::vector<double> sil(n);
        const double maxf = std::numeric_limits<double>::max();
        for (size_t i = 0; i < n; i++) {
            double a = intra[i] / (double)(freq[lab[i]] - 1);
            double b = inter[i];
            double s = b - a;
            double m;
            if (std::isnan(a) || std::isnan(b)) m = std::nan("");
            else m = a > b ? a : b;
            s = s / m;
            if (std::isnan(s)) s = 0.0;
            else if (std::isinf(s)) s = s > 0 ? maxf : -maxf;
            sil[i] = s;
        }
        double total = pairwise_sum(sil.data(), (std::ptrdiff_t)n);
        double result = total / (double)n;
        npy::save_scalar<double>(out + "/out_0.npy", result);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```