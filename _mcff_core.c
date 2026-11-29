/*
 * MCFF core numerical kernels (C99).
 *
 * Optional C implementations of the hot-path resampling routines used when
 * mapping measured/predicted catalyst curves onto the canonical evaluation
 * grid. The Python layer falls back to an equivalent implementation when
 * the compiled extension is unavailable.
 */

#include <stddef.h>

/*
 * Piecewise-linear interpolation with end-segment extrapolation.
 *
 * x, y  : sample knots, strictly increasing x, length n (n >= 2)
 * q     : query abscissae, length m
 * out   : interpolated values, length m (caller-allocated)
 *
 * Queries inside [x[0], x[n-1]] use the enclosing segment; queries outside
 * use the first/last segment slope (linear extrapolation), matching the
 * behaviour of scipy.interpolate.interp1d(kind='linear',
 * fill_value='extrapolate').
 */
void resample_linear_extrap(const double *x, const double *y, ptrdiff_t n,
                            const double *q, double *out, ptrdiff_t m)
{
    ptrdiff_t i, lo, hi, mid;
    double t;

    if (n < 2) {
        for (i = 0; i < m; i++)
            out[i] = (n == 1) ? y[0] : 0.0;
        return;
    }

    for (i = 0; i < m; i++) {
        const double v = q[i];

        /* clamp search interval to [0, n-2] */
        if (v <= x[0]) {
            lo = 0;
        } else if (v >= x[n - 1]) {
            lo = n - 2;
        } else {
            lo = 0;
            hi = n - 1;
            while (hi - lo > 1) {
                mid = (lo + hi) / 2;
                if (x[mid] <= v)
                    lo = mid;
                else
                    hi = mid;
            }
        }

        t = (v - x[lo]) / (x[lo + 1] - x[lo]);
        out[i] = y[lo] + t * (y[lo + 1] - y[lo]);
    }
}

/*
 * Pooled sum of squared errors and total sum of squares in a single pass
 * (used by per-trial pooled R^2 evaluation).
 *
 * y_true, y_pred : length n arrays
 * mean_true      : precomputed mean of y_true
 * out_sse        : sum((y_true - y_pred)^2)
 * out_sst        : sum((y_true - mean_true)^2)
 */
void pooled_sse_sst(const double *y_true, const double *y_pred, ptrdiff_t n,
                    double mean_true, double *out_sse, double *out_sst)
{
    ptrdiff_t i;
    double d, e, sse = 0.0, sst = 0.0;

    for (i = 0; i < n; i++) {
        e = y_true[i] - y_pred[i];
        d = y_true[i] - mean_true;
        sse += e * e;
        sst += d * d;
    }

    *out_sse = sse;
    *out_sst = sst;
}
