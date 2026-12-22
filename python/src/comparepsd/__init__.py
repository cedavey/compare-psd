"""comparepsd: an analytical test for the equality of two power spectral densities.

    from comparepsd import compare_psd
    r = compare_psd(x, y, fs=250.0)
    r["p_smooth"]      # p-value, smooth statistic (recommended)
    r["p_omnibus"]     # p-value, omnibus statistic

Reference: C. E. Davey, "An analytical test for the equality of power
spectral densities" (manuscript in preparation).
"""
import numpy as np
from scipy import integrate, signal, stats
from scipy.fft import dct

__version__ = "1.0.1"
__all__ = ["compare_psd", "prewhiten", "estimate_coherence", "periodogram"]

_DD_CACHE = {}


def periodogram(x, segments=1, fs=1.0):
    """PSD estimate averaged over non-overlapping, untapered segments.

    Returns (f, S) at the interior Fourier frequencies of a segment (zero and
    Nyquist are left out).  segments=1 gives the periodogram of the series.
    """
    x = np.asarray(x, float)
    M = len(x) // segments
    seg = x[: M * segments].reshape(segments, M)
    seg = seg - seg.mean(axis=1, keepdims=True)
    P = np.abs(np.fft.rfft(seg, axis=1)) ** 2 / (M * fs)
    k = np.arange(1, (M - 1) // 2 + 1)
    return k * fs / M, P[:, k].mean(axis=0)


def prewhiten(x, y, order=4):
    """Filter x and y with one AR(order) whitening filter fitted to both.

    Why this does not alter the comparison: one filter, fitted to the average
    autocovariance of the two series, is applied to both. A common filter
    multiplies both PSDs by the same factor at every frequency, so the ratio
    of the two PSDs and the coherence between the series are unchanged. The
    hypothesis tested is exactly the same before and after filtering, and the
    input arrays are not modified.

    Why it is done: the chi-square reference distributions rely on the
    periodogram values at different frequencies being independent, which is
    exact only for white noise. For a short series with a steep or peaked
    spectrum, power leaks between neighbouring frequencies and correlates
    them, and the smooth statistic then rejects equal spectra too often
    (about 10% instead of 5% for a peaked AR(2) process of 128 samples).
    Flattening the common spectrum removes the leakage (5.1% in the same
    case). The order is not critical: orders 1 to 16 gave the same false
    positive rate and power in simulation. For long series it makes little
    difference.

    The first `order` samples are dropped (filter start-up).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x - x.mean(), y - y.mean()

    def acov(z):
        return np.array([np.dot(z[: len(z) - k], z[k:]) for k in range(order + 1)]) / len(z)

    r = (acov(x) + acov(y)) / 2
    R = np.array([[r[abs(i - j)] for j in range(order)] for i in range(order)])
    a = np.r_[1.0, -np.linalg.solve(R, r[1:])]
    return signal.lfilter(a, [1.0], x)[order:], signal.lfilter(a, [1.0], y)[order:]


def estimate_coherence(x, y, f, fs=1.0, nseg=32):
    """Magnitude-squared coherence from about nseg half-overlapping Hann
    segments, corrected for bias at zero coherence, interpolated onto f."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = min(len(x), len(y))
    nper = int(n // (nseg / 2 + 0.5))
    fc, C = signal.coherence(x[:n], y[:n], fs=fs, window="hann", nperseg=nper)
    nd = 0.95 * (2 * n / nper - 1)
    C = np.clip((C - 1.0 / nd) / (1.0 - 1.0 / nd), 0.0, 1.0)
    return np.interp(f, fc, C)


def _null_cdf_abs(v, L, coh):
    """CDF of |w| under the null, w = (Sx - Sy) / (Sx + Sy)."""
    v = np.clip(v, 0.0, 1.0)
    if coh is None:
        return 2.0 * stats.beta.cdf((1.0 + v) / 2.0, L, L) - 1.0
    g = np.broadcast_to(np.clip(coh, 0.0, 0.999), v.shape)
    if L == 1:
        return v / np.sqrt(1.0 - g + g * v**2)
    out = np.empty(v.shape)
    for i, (vi, gi) in enumerate(zip(v, g)):
        fn = lambda t: (1 - t**2) ** (L - 1) / (1 - gi * (1 - t**2)) ** (L + 0.5)
        out[i] = integrate.quad(fn, 0, vi)[0] / integrate.quad(fn, 0, 1)[0]
    return out


def _score_sensitivity(coh):
    """Mean change of a score per unit change of the log ratio of the two
    periodograms, under the null, for coherence coh (1/sqrt(pi) at zero)."""
    if "m" not in _DD_CACHE:
        t = np.linspace(-9.0, 9.0, 3601)
        P = stats.norm.cdf(t)
        grid = np.linspace(0.0, 0.999, 400)
        f = P * (1 - P) * np.sqrt(1 - grid[:, None] * (2 * P - 1) ** 2)
        vals = (f[:, 1:] + f[:, :-1]).sum(axis=1) * (t[1] - t[0]) / 2 / np.sqrt(1 - grid)
        _DD_CACHE["m"] = (grid, vals)
    grid, vals = _DD_CACHE["m"]
    return np.interp(np.clip(np.asarray(coh, float), 0.0, 0.999), grid, vals)


def _data_driven_p(D, R):
    """Upper tail probability of max_r sum_{j<=r} (Z_j^2 - 2), r = 1..R."""
    if R not in _DD_CACHE:
        g = np.random.default_rng(12345)
        z2 = np.cumsum(g.standard_normal((400000, R)) ** 2, axis=1) - 2 * np.arange(1, R + 1)
        _DD_CACHE[R] = np.sort(z2.max(axis=1))
    d = _DD_CACHE[R]
    return float(1.0 - np.searchsorted(d, D, side="left") / len(d))


def compare_psd(x, y, fs=1.0, band=None, shape=False, coherence=None,
                components=8, max_order=5, whiten=4, segments=1, kurtosis=False):
    """Test whether two evenly sampled series have the same power spectral density.

    Parameters
    ----------
    x, y : real series of the same length and sampling rate.
    fs : sampling rate.
    band : (f_lo, f_hi) to test only those frequencies, e.g. the pass band of
        a filter that was applied to the data.  Default: all frequencies.
    shape : if True, test equal shape (Sx = c * Sy for some constant c)
        instead of equality.
    coherence : None if the series are independent; "estimate" to estimate
        the coherence between them from the data; or the magnitude-squared
        coherence as a scalar or an array over the tested frequencies.
    components : number J of smooth components in the smooth statistic.
    max_order : largest order R considered by the data-driven statistic.
    whiten : order of the common prewhitening filter (0 for none). The same
        filter is applied to both series, so the ratio of their PSDs, and
        hence the hypothesis tested, is unchanged; see `prewhiten`.
    segments : number L of segments averaged in each PSD estimate.
    kurtosis : if True, correct the level component of the test of equality
        for non-Gaussian data (segments=1, whiten > 0; works with coherence).

    Returns
    -------
    dict with
      p_smooth      p-value of the smooth statistic Q_J (recommended)
      p_omnibus     p-value of the omnibus statistic Q (PSDs differ)
      p_lower       lower tail of Q: small values indicate that the series
                    are dependent (more alike than chance allows)
      p_datadriven  p-value of the data-driven statistic D_R
      Q, dof, QJ, J, D, R   the statistics and their degrees of freedom
      f, z          tested frequencies and the score at each (N(0,1) under H0;
                    positive where x has more power)
      c             cosine components of the scores (c[0] is the level)
      power_ratio   estimated ratio of power, x to y
      level_variance  variance of the level of the scores (1 unless kurtosis=True)
    """
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    L = int(segments)
    x0, y0 = x, y
    if whiten:
        x, y = prewhiten(x, y, int(whiten))
    f, Sx = periodogram(x, L, fs)
    _, Sy = periodogram(y, L, fs)
    coh = coherence
    if isinstance(coh, str):
        if coh != "estimate":
            raise ValueError('coherence must be None, "estimate" or numeric')
        coh = estimate_coherence(x0, y0, f, fs)
    keep = np.ones(f.shape, bool)
    if band is not None:
        keep = (f >= band[0]) & (f <= band[1])
    if coh is not None and np.ndim(coh) > 0:
        coh = np.asarray(coh, float)
        coh = coh[keep] if len(coh) == len(f) else coh
    f, Sx, Sy = f[keep], Sx[keep], Sy[keep]
    K = len(f)
    if K < 3:
        raise ValueError("fewer than 3 frequencies to test")
    ratio = float(np.exp(np.log(Sx / Sy).mean()))
    if shape:
        Sy = Sy * ratio
    w = (Sx - Sy) / (Sx + Sy)
    F = 0.5 * (1.0 + np.sign(w) * _null_cdf_abs(np.abs(w), L, coh))
    z = stats.norm.ppf(np.clip(F, 1e-15, 1 - 1e-15))
    v0 = 1.0
    if kurtosis and not shape:
        # Non-Gaussian innovations shift the log ratio at every frequency by a
        # common random amount of variance eta / n.  The shift moves the score
        # at frequency k by m[k]; rescale the scores along m to unit variance.
        xs, ys = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
        eta = stats.kurtosis(x) + stats.kurtosis(y)
        if coh is not None:
            r = np.mean(xs * ys)
            eta -= 2.0 * (np.mean(xs**2 * ys**2) - 1.0 - 2.0 * r**2)
        m = _score_sensitivity(0.0 if coh is None else coh) * np.ones(K)
        mm = float(m @ m)
        v0 = max(1.0 + eta * mm / len(x), 0.1)
        z = z - (1.0 - 1.0 / np.sqrt(v0)) * m * (m @ z) / mm
    J = int(min(components, K - 1))
    R = int(min(max_order, K - 1))
    if shape:
        # An error in the estimated scale moves the score at frequency k in
        # proportion to m[k] (constant unless the coherence varies with
        # frequency).  Remove that direction, then allow for the covariance
        # I - b b' that its removal leaves in the smooth components.
        mh = _score_sensitivity(0.0 if coh is None else coh) * np.ones(K)
        mh = mh / np.sqrt(mh @ mh)
        z = z - mh * (mh @ z)
        c = dct(z, type=2, norm="ortho")
        n = max(J, R)
        b = dct(mh, type=2, norm="ortho")[1:n + 1]
        sel = np.linalg.solve(np.linalg.cholesky(np.eye(n) - np.outer(b, b)), c[1:n + 1])
        dof = K - 1
    else:
        c = dct(z, type=2, norm="ortho")
        sel = c
        dof = K
    Q = float((z**2).sum())
    QJ = float((sel[:J] ** 2).sum())
    D = float((np.cumsum(sel[:R] ** 2) - 2 * np.arange(1, R + 1)).max())
    return dict(p_smooth=float(stats.chi2.sf(QJ, J)), p_omnibus=float(stats.chi2.sf(Q, dof)),
                p_lower=float(stats.chi2.cdf(Q, dof)), p_datadriven=_data_driven_p(D, R),
                Q=Q, dof=dof, QJ=QJ, J=J, D=D, R=R, K=K, f=f, z=z, c=c,
                power_ratio=ratio, level_variance=v0)
