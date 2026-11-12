Both earlier guesses were wrong, and the feedback points to a third guess.

**What I worked out from the two failed rounds.** Value [0,0] of each test shows three things:
- **Centring:** subtracting the column mean is ruled out. In test 001 the plain z-score is 0.067 but the expected value is 0.698. No scale based on the mean can bridge that gap. Centring on the column median fits much better.
- **Scale size:** with median centring, the expected values imply a column scale of about 1.83, 0.88 and 1.06 times 1.4826 × MAD in the three tests.
- **Scales ruled out:** the standard deviation is impossible for test 000. The interquartile range (with or without dividing by 1.349) needs ratios that are unlikely at these sample sizes. Test 000 has a few large outliers, which inflate a mean-based spread but barely move a quantile-based one.

**This guess.** Subtract the column median, then divide by the mean absolute deviation from the median. That spread grows with sparse outliers in the way the numbers suggest. It is still a guess, not confirmed.

**Fallback if it fails.** The mean absolute deviation around the mean, or the interquartile range, are the next candidates. The new value at [0,0] will help choose between them.

```cpp
#include "npy.hpp"
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

static double median(std::vector<double> v) {
    size_t n = v.size();
    if (n == 0) return NAN;
    std::sort(v.begin(), v.end());
    if (n % 2 == 1) return v[n / 2];
    return (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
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
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (size_t j = 0; j < m; ++j) {
            std::vector<double> col(n);
            for (size_t i = 0; i < n; ++i) col[i] = X.data[i * m + j];
            double med = median(col);
            double s = 0.0;
            for (size_t i = 0; i < n; ++i) s += std::fabs(col[i] - med);
            double meanad = s / (double)n;
            for (size_t i = 0; i < n; ++i)
                out.data[i * m + j] = (col[i] - med) / meanad;
        }
        npy::save(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```