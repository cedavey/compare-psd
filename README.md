# comparePSD

An analytical test of whether two time series have the same power spectral
density (PSD). For MATLAB (and GNU Octave) and Python.

The test needs no resampling and no choice of smoothing bandwidth. At each
frequency the difference in power between the two series is divided by their
total power, which removes the unknown spectrum, and is converted to a standard
normal score. The scores are combined into chi-square statistics.

It handles series that are

- coloured (not white): the reference distribution does not depend on the spectrum;
- filtered: test only the pass band with `Band` / `band`;
- correlated with each other: `Coherence` / `coherence`;
- different in scale: test spectral shape only with `Shape` / `shape`;
- not Gaussian: the shape test is robust for series driven by a single noise sequence; for the equality test use `Kurtosis` / `kurtosis`.

## MATLAB

[![View Compare PSDs on File Exchange](https://www.mathworks.com/matlabcentral/images/matlab-file-exchange.svg)](https://www.mathworks.com/matlabcentral/fileexchange/185612-compare-psds)

Install from the [MATLAB File Exchange](https://www.mathworks.com/matlabcentral/fileexchange/185612-compare-psds) (or the Add-On Explorer in MATLAB), or download this repository and add the `matlab` folder to the path. No toolboxes are needed.

```matlab
r = comparePSD(x, y);                      % equal PSDs?
r.pSmooth                                  % broad differences (default choice)
r.pOmnibus                                 % differences of any form
r.pDataDriven                              % broad differences, number of components chosen by the test
r.pLower                                   % diagnostic: are the series dependent?

r = comparePSD(x, y, 'Fs', 250, 'Band', [1 40]);        % filtered data
r = comparePSD(x, y, 'Shape', true);                    % same shape, any scale
r = comparePSD(x, y, 'Coherence', 'estimate');          % simultaneously recorded channels
r = comparePSD(x, y, 'Kurtosis', true);                 % non-Gaussian data
```

See `help comparePSD` and `matlab/exampleComparePSD.m`.

## Python

```
pip install git+https://github.com/cedavey/compare-psd
```

```python
from comparepsd import compare_psd

r = compare_psd(x, y)                       # equal PSDs?
r["p_smooth"]                               # broad differences (default choice)
r["p_omnibus"]                              # differences of any form
r["p_datadriven"]                           # broad differences, number of components chosen by the test
r["p_lower"]                                # diagnostic: are the series dependent?

r = compare_psd(x, y, fs=250, band=(1, 40))            # filtered data
r = compare_psd(x, y, shape=True)                      # same shape, any scale
r = compare_psd(x, y, coherence="estimate")            # simultaneously recorded channels
r = compare_psd(x, y, kurtosis=True)                   # non-Gaussian data
```

## Which p-value?

| Result | Use it when |
|---|---|
| `pSmooth` / `p_smooth` | Default. Looks for broad differences between the spectra, such as a change in slope, a shifted or broadened peak, or more power across a band. Uses the first J = 8 smooth components. |
| `pDataDriven` / `p_datadriven` | You do not want to choose J: the number of components (up to 5) is selected by the test. |
| `pOmnibus` / `p_omnibus` | A difference of any form, including one confined to a few frequencies. Less powerful for smooth differences. |
| `pLower` / `p_lower` | Diagnostic. A small value means the two spectra are *more* alike than independent series can be: the series are dependent, so rerun with the coherence option. |

`powerRatio` / `power_ratio` gives the estimated ratio of power (x to y), and
`z` the score at each frequency (positive where x has more power).

## Why are the series prewhitened?

By default both series are passed through one common whitening filter before
their spectra are compared (`Whiten` / `whiten`, order 4). This does not change
what is tested. The same filter is applied to both series, so both PSDs are
multiplied by the same factor at every frequency, and their ratio and their
coherence are unchanged. Your data are not modified.

It is done because the chi-square reference distributions assume that the
periodogram values at different frequencies are independent, which is exact
only for white noise. For a short series with a steep or peaked spectrum, power
leaks between neighbouring frequencies, and the smooth statistic then rejects
equal spectra too often (about 10% instead of 5% for a peaked AR(2) process of
128 samples; 5.1% with prewhitening). The order is not critical, and for long
series it makes little difference. Set the order to 0 to compare the series as
given.

## Assumptions and limits

- Both series are stationary, evenly sampled, and of the same length and sampling rate.
- If the data were filtered, restrict the test to the pass band. Testing
  frequencies that a filter removed gives false positives.
- The equality test assumes Gaussian data unless the kurtosis option is used.
  The option also works with the coherence option. The shape test does not need it.
  The correction is derived for series that are each a filtered noise sequence;
  for a shared signal plus independent noise it removes only part of the excess.
- With many pairs of channels, correct for multiple comparisons.

## Tests

```
pip install -e . pytest
pytest python/tests
python tests/make_fixture.py                         # writes reference results
octave --no-gui tests/check_against_python.m         # or run the script in MATLAB
```

The MATLAB and Python implementations agree to better than 1e-6 (relative) on
the reference cases.

## Citing

If you use this test, please cite:

> C. E. Davey. An analytical test for the equality of power spectral
> densities. Manuscript in preparation, 2026.

See `CITATION.cff`. This will be updated when the paper is published.

## Licence

MIT.
