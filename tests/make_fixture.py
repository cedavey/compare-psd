"""Write fixed test series and the Python results, for comparison with MATLAB/Octave."""
import json, os
import numpy as np
from scipy import signal
from comparepsd import compare_psd

here = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(42)
a, b = rng.standard_normal((2, 1524))
x = signal.lfilter([1.0], [1.0, -0.5], a)[500:]
y = 1.5 * signal.lfilter([1.0], [1.0, -0.65], np.sqrt(0.5) * a + np.sqrt(0.5) * b)[500:]
np.savetxt(os.path.join(here, "fixture_xy.csv"), np.c_[x, y], delimiter=",", fmt="%.17g")
CASES = {
    "default": {},
    "shape": dict(shape=True),
    "band": dict(fs=10.0, band=(0.5, 3.0)),
    "coh_est": dict(coherence="estimate"),
    "coh_shape": dict(coherence="estimate", shape=True),
    "coh_shape_band": dict(coherence="estimate", shape=True, fs=10.0, band=(0.2, 4.0), components=6),
    "coh_scalar_L4": dict(coherence=0.5, segments=4),
    "segments": dict(segments=4, whiten=0),
    "kurtosis": dict(kurtosis=True, components=4),
    "kurtosis_coh": dict(kurtosis=True, coherence="estimate"),
    "kurtosis_coh_scalar": dict(kurtosis=True, coherence=0.5, fs=10.0, band=(0.5, 3.0)),
}
out = {}
for name, kw in CASES.items():
    r = compare_psd(x, y, **kw)
    out[name] = {k: float(r[k]) for k in ("Q", "dof", "QJ", "D", "K", "p_smooth", "p_omnibus",
                                             "p_lower", "p_datadriven", "power_ratio", "level_variance")}
    out[name]["z_first"] = [float(v) for v in r["z"][:5]]
    out[name]["c_first"] = [float(v) for v in r["c"][:5]]
json.dump(out, open(os.path.join(here, "fixture_results.json"), "w"), indent=1)
print("wrote fixtures:", list(out))
