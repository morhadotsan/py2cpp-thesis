```cpp
#include "npy.hpp"
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <cfloat>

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
    // check_array X
    if (X.ndim() == 0) fail("Expected 2D array, got scalar array instead");
    if (X.ndim() == 1) fail("unsupported: 1-d X");
    if (X.ndim() >= 3) fail("Found array with dim >= 3");
    for (size_t i = 0; i < X.data.size(); i++) {
        if (std::isnan(X.data[i])) fail("Input X contains NaN.");
        if (std::isinf(X.data[i])) fail("Input X contains infinity or a value too large for dtype('float64').");
    }
    size_t n = X.shape[0], d = X.shape[1];
    if (n < 1) fail("Found array with 0 sample(s)");
    if (d < 1) fail("Found array with 0 feature(s)");
    // labels column_or_1d
    if (L.ndim() == 1) {
    } else if (L.ndim() == 2 && L.shape[1] == 1) {
    } else {
        fail("y should be a 1d array");
    }
    size_t nl = L.data.size();
    if (nl != n) fail("Found input variables with inconsistent numbers of samples");
    // LabelEncoder
    std::vector<size_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::stable_sort(perm.begin(), perm.end(), [&](size_t a, size_t b) { return L.data[a] < L.data[b]; });
    std::vector<long> lab(n);
    long cls = -1;
    for (size_t k = 0; k < n; k++) {
        if (k == 0 || L.data[perm[k]] != L.data[perm[k - 1]]) cls++;
        lab[perm[k]] = cls;
    }
    long n_labels = cls + 1;
    std::vector<double> freqs(n_labels, 0.0);
    std::vector<long> ifreqs(n_labels, 0);
    for (size_t i = 0; i < n; i++) ifreqs[lab[i]]++;
    for (long k = 0; k < n_labels; k++) freqs[k] = (double)ifreqs[k];
    if (!(1 < n_labels && n_labels < (long)n)) fail("Number of labels is invalid. Valid values are 2 to n_samples - 1 (inclusive)");
    // chunking
    double wm = 1024.0;
    double row_bytes = 8.0 * (double)n;
    long chunk = (long)std::floor(wm * 1048576.0 / row_bytes);
    if (chunk > (long)n) chunk = (long)n;
    if (chunk < 1) chunk = 1;
    if (chunk < (long)n) fail("unsupported: multiple chunks");
    // distances
    std::vector<double> XX(n);
    for (size_t i = 0; i < n; i++) {
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += X.data[i * d + j] * X.data[i * d + j];
        XX[i] = s;
    }
    std::vector<double> D(n * n);
    for (size_t i = 0; i < n; i++) {
        for (size_t k = 0; k < n; k++) {
            double s = 0.0;
            for (size_t j = 0; j < d; j++) s += X.data[i * d + j] * X.data[k * d + j];
            double v = -2.0 * s;
            v += XX[i];
            v += XX[k];
            if (!(v >= 0.0) && !std::isnan(v)) v = 0.0;
            if (v < 0.0) v = 0.0;
            D[i * n + k] = v;
        }
    }
    for (size_t i = 0; i < n; i++) D[i * n + i] = 0.0;
    for (size_t i = 0; i < n * n; i++) D[i] = std::sqrt(D[i]);
    for (size_t i = 0; i < n; i++) D[i * n + i] = 0.0;
    // reduce
    std::vector<double> intra(n), inter(n);
    std::vector<double> cd(n_labels);
    for (size_t i = 0; i < n; i++) {
        std::fill(cd.begin(), cd.end(), 0.0);
        std::vector<double> bc(n_labels, 0.0);
        for (size_t k = 0; k < n; k++) bc[lab[k]] += D[i * n + k];
        for (long c = 0; c < n_labels; c++) cd[c] += bc[c];
        intra[i] = cd[lab[i]];
        cd[lab[i]] = std::numeric_limits<double>::infinity();
        double mn = std::numeric_limits<double>::infinity();
        bool nanf = false;
        for (long c = 0; c < n_labels; c++) {
            double v = cd[c] / freqs[c];
            if (std::isnan(v)) nanf = true;
            if (v < mn) mn = v;
        }
        inter[i] = nanf ? std::nan("") : mn;
    }
    std::vector<double> sil(n);
    for (size_t i = 0; i < n; i++) {
        double denom = (double)(ifreqs[lab[i]] - 1);
        double a = intra[i] / denom;
        double b = inter[i];
        double s = b - a;
        double m;
        if (std::isnan(a) || std::isnan(b)) m = std::nan("");
        else m = std::max(a, b);
        s /= m;
        if (std::isnan(s)) s = 0.0;
        else if (std::isinf(s)) s = s > 0 ? DBL_MAX : -DBL_MAX;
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