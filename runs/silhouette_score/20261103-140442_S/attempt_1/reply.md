```cpp
#include "npy.hpp"
#include <vector>
#include <map>
#include <cmath>
#include <iostream>
#include <limits>
#include <algorithm>
#include <cstdint>
#include <string>

static double pairwise_sum(const double* a, std::size_t n) {
    if (n < 8) {
        double res = 0.0;
        for (std::size_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        std::size_t i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        std::size_t n2 = n / 2;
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
        std::size_t n = X.shape[0], d = X.shape[1];
        if (n < 1) throw std::runtime_error("need at least 1 sample");
        if (d < 1) throw std::runtime_error("need at least 1 feature");
        if (L.ndim() == 1) {
        } else if (L.ndim() == 2 && L.shape[1] == 1) {
        } else throw std::runtime_error("labels must be 1-d");
        if (L.size() != n) throw std::runtime_error("inconsistent number of samples");
        for (std::size_t i = 0; i < X.size(); i++)
            if (!std::isfinite(X.data[i])) throw std::runtime_error("X contains NaN or inf");
        // label encode
        std::map<std::int64_t, std::size_t> enc;
        for (std::size_t i = 0; i < n; i++) enc[L.data[i]] = 0;
        std::size_t k = 0;
        for (auto& p : enc) p.second = k++;
        std::vector<std::size_t> lab(n);
        for (std::size_t i = 0; i < n; i++) lab[i] = enc[L.data[i]];
        std::size_t nl = enc.size();
        if (!(1 < nl && nl < n))
            throw std::runtime_error("Number of labels is invalid. Valid values are 2 to n_samples - 1 (inclusive)");
        std::vector<double> freq(nl, 0.0);
        std::vector<long long> freqi(nl, 0);
        for (std::size_t i = 0; i < n; i++) freqi[lab[i]]++;
        for (std::size_t c = 0; c < nl; c++) freq[c] = (double)freqi[c];
        // row norms
        std::vector<double> XX(n);
        for (std::size_t i = 0; i < n; i++) {
            double s = 0.0;
            for (std::size_t j = 0; j < d; j++) { double v = X.data[i * d + j]; s += v * v; }
            XX[i] = s;
        }
        std::vector<double> sil(n);
        std::vector<double> row(n), cd(nl);
        for (std::size_t i = 0; i < n; i++) {
            for (std::size_t j = 0; j < n; j++) {
                double dot = 0.0;
                for (std::size_t t = 0; t < d; t++) dot += X.data[i * d + t] * X.data[j * d + t];
                double v = -2.0 * dot;
                v += XX[i];
                v += XX[j];
                if (!(v > 0.0)) v = (std::isnan(v) ? v : 0.0);
                if (i == j) v = 0.0;
                row[j] = std::sqrt(v);
            }
            std::fill(cd.begin(), cd.end(), 0.0);
            for (std::size_t j = 0; j < n; j++) cd[lab[j]] += row[j];
            double intra = cd[lab[i]];
            cd[lab[i]] = std::numeric_limits<double>::infinity();
            double inter = std::numeric_limits<double>::infinity();
            for (std::size_t c = 0; c < nl; c++) {
                double v = cd[c] / freq[c];
                if (v < inter) inter = v;
            }
            double denom = (double)(freqi[lab[i]] - 1);
            intra = intra / denom;
            double s = inter - intra;
            double m = std::max(intra, inter);
            if (std::isnan(intra) || std::isnan(inter)) m = std::numeric_limits<double>::quiet_NaN();
            s = s / m;
            if (std::isnan(s)) s = 0.0;
            else if (std::isinf(s)) s = s > 0 ? std::numeric_limits<double>::max() : -std::numeric_limits<double>::max();
            sil[i] = s;
        }
        double mean = pairwise_sum(sil.data(), n) / (double)n;
        npy::save_scalar<double>(out + "/out_0.npy", mean);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```