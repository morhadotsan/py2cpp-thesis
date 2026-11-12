```cpp
#include "npy.hpp"
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <iostream>

static double pairwise_sum(const double* a, long n) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        long i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

static void fail(const std::string& m) {
    std::cerr << m << std::endl;
    std::exit(1);
}

int main(int argc, char** argv) {
    if (argc < 3) fail("usage: prog <in_dir> <out_dir>");
    std::string in_dir = argv[1], out_dir = argv[2];
    npy::Array<double> X;
    npy::Array<std::int64_t> L;
    try {
        X = npy::load<double>(in_dir + "/in_X.npy");
        L = npy::load<std::int64_t>(in_dir + "/in_labels.npy");
    } catch (const std::exception& e) {
        fail(std::string("load error: ") + e.what());
    }
    // check X
    if (X.ndim() == 0) fail("Expected 2D array, got scalar array instead");
    if (X.ndim() == 1) fail("Expected 2D array, got 1D array instead");
    if (X.ndim() >= 3) fail("Found array with dim >= 3");
    size_t n = X.shape[0], d = X.shape[1];
    for (size_t i = 0; i < X.data.size(); i++)
        if (!std::isfinite(X.data[i])) fail("Input X contains NaN or infinity.");
    if (n < 1) fail("Found array with 0 sample(s)");
    if (d < 1) fail("Found array with 0 feature(s)");
    // check labels
    if (L.ndim() >= 3) fail("Found array with dim >= 3");
    if (L.ndim() == 0) fail("y should be a 1d array");
    if (L.ndim() == 2 && L.shape[1] != 1) fail("y should be a 1d array");
    size_t nl = L.shape[0];
    if (nl != n) fail("Found input variables with inconsistent numbers of samples");
    // label encode
    std::vector<std::int64_t> uniq(L.data.begin(), L.data.end());
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    std::vector<long> lab(n);
    for (size_t i = 0; i < n; i++)
        lab[i] = std::lower_bound(uniq.begin(), uniq.end(), L.data[i]) - uniq.begin();
    size_t K = uniq.size();
    std::vector<long> freq(K, 0);
    for (size_t i = 0; i < n; i++) freq[lab[i]]++;
    if (!(1 < K && K < n)) fail("Number of labels is invalid. Valid values are 2 to n_samples - 1 (inclusive)");
    // chunking
    long long row_bytes = 8LL * (long long)n;
    long long chunk = (long long)(1073741824LL / row_bytes);
    if (chunk > (long long)n) chunk = n;
    if (chunk < 1) chunk = 1;
    if (chunk < (long long)n) fail("unsupported: chunked computation");
    // distances
    std::vector<double> XX(n);
    for (size_t i = 0; i < n; i++) {
        double s = 0.0;
        for (size_t k = 0; k < d; k++) { double v = X.data[i * d + k]; s += v * v; }
        XX[i] = s;
    }
    std::vector<double> intra(n), inter(n);
    std::vector<double> D(n), cd(K);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            double dot = 0.0;
            for (size_t k = 0; k < d; k++) dot += X.data[i * d + k] * X.data[j * d + k];
            double v = -2.0 * dot;
            v += XX[i];
            v += XX[j];
            if (!(v >= 0.0)) { if (!std::isnan(v)) v = 0.0; }
            if (i == j) v = 0.0;
            D[j] = std::sqrt(v);
        }
        std::fill(cd.begin(), cd.end(), 0.0);
        for (size_t j = 0; j < n; j++) cd[lab[j]] += D[j];
        intra[i] = cd[lab[i]];
        cd[lab[i]] = std::numeric_limits<double>::infinity();
        double mn = std::numeric_limits<double>::infinity();
        bool first = true;
        for (size_t l = 0; l < K; l++) {
            double v = cd[l] / (double)freq[l];
            if (first) { mn = v; first = false; }
            else if (std::isnan(mn) || std::isnan(v)) { mn = std::nan(""); }
            else if (v < mn) mn = v;
        }
        inter[i] = mn;
    }
    std::vector<double> sil(n);
    const double maxf = std::numeric_limits<double>::max();
    for (size_t i = 0; i < n; i++) {
        double denom = (double)(freq[lab[i]] - 1);
        double a = intra[i] / denom;
        double b = inter[i];
        double s = b - a;
        double m;
        if (std::isnan(a) || std::isnan(b)) m = std::nan("");
        else m = (a > b) ? a : b;
        s /= m;
        if (std::isnan(s)) s = 0.0;
        else if (std::isinf(s)) s = (s > 0) ? maxf : -maxf;
        sil[i] = s;
    }
    double total = pairwise_sum(sil.data(), (long)n);
    double result = total / (double)n;
    try {
        npy::save_scalar<double>(out_dir + "/out_0.npy", result);
    } catch (const std::exception& e) {
        fail(std::string("save error: ") + e.what());
    }
    return 0;
}
```