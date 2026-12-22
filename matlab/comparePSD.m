function r = comparePSD(x, y, varargin)
%COMPAREPSD Test whether two time series have the same power spectral density.
%
%   r = comparePSD(x, y) tests the hypothesis that the evenly sampled, real
%   series x and y (same length, same sampling rate) have equal power
%   spectral densities (PSDs).
%
%   r = comparePSD(x, y, 'Name', value, ...) sets options:
%
%     'Fs'          sampling rate (default 1)
%     'Band'        [fLo fHi]: test only these frequencies, for example the
%                   pass band of a filter applied to the data (default: all)
%     'Shape'       true to test equal shape, Sx = c*Sy for some constant c,
%                   instead of equality (default false)
%     'Coherence'   'none' if the series are independent (default),
%                   'estimate' to estimate the coherence between them from
%                   the data, or the magnitude-squared coherence as a scalar
%                   or a vector over the tested frequencies
%     'Components'  number J of smooth components (default 8)
%     'MaxOrder'    largest order R of the data-driven statistic (default 5)
%     'Whiten'      order of the common prewhitening filter; 0 for none
%                   (default 4). The same filter is applied to both series,
%                   so the ratio of their PSDs, and hence the hypothesis
%                   tested, is unchanged; see the note below
%     'Segments'    number L of segments averaged in each PSD estimate
%                   (default 1, the periodogram of the whole series)
%     'Kurtosis'    true to correct the level component of the test of
%                   equality for non-Gaussian data (Segments = 1, Whiten > 0;
%                   works with 'Coherence'; default false)
%
%   Prewhitening. By default both series are passed through one common
%   whitening filter before their periodograms are compared. This does not
%   change what is tested: a filter applied to both series multiplies both
%   PSDs by the same factor, so their ratio and their coherence are
%   unchanged. It is done because the reference distributions assume that
%   periodogram values at different frequencies are independent, which for
%   short, strongly coloured series is only true after the common spectrum
%   has been flattened. Your data are not modified. Use 'Whiten', 0 to
%   compare the series as given.
%
%   Fields of the result r:
%
%     pSmooth       p-value of the smooth statistic QJ (recommended)
%     pOmnibus      p-value of the omnibus statistic Q (PSDs differ)
%     pLower        lower tail of Q: a small value indicates that the series
%                   are dependent (more alike than chance allows)
%     pDataDriven   p-value of the data-driven statistic D
%     Q, dof, QJ, J, D, R, K   statistics and degrees of freedom
%     f, z          tested frequencies and the score at each: N(0,1) under
%                   the null, positive where x has more power
%     c             cosine components of the scores, c(1) is the level
%     powerRatio    estimated ratio of power, x to y
%     levelVariance variance of the level of the scores (1 unless 'Kurtosis' is true)
%
%   Example
%     x = filter(1, [1 -0.5], randn(1024, 1));
%     y = filter(1, [1 -0.7], randn(1024, 1));
%     r = comparePSD(x, y);
%     fprintf('p = %.3g\n', r.pSmooth);
%
%   Needs no toolboxes. Runs in MATLAB and GNU Octave.
%
%   Reference: C. E. Davey, "An analytical test for the equality of power
%   spectral densities" (manuscript in preparation).

    opt = struct('Fs', 1, 'Band', [], 'Shape', false, 'Coherence', 'none', ...
                 'Components', 8, 'MaxOrder', 5, 'Whiten', 4, 'Segments', 1, ...
                 'Kurtosis', false);
    if mod(numel(varargin), 2) ~= 0
        error('comparePSD:args', 'Options must be name-value pairs.');
    end
    names = fieldnames(opt);
    for i = 1:2:numel(varargin)
        hit = find(strcmpi(varargin{i}, names));
        if isempty(hit)
            error('comparePSD:args', 'Unknown option ''%s''.', varargin{i});
        end
        opt.(names{hit}) = varargin{i + 1};
    end

    x = double(x(:));
    y = double(y(:));
    if numel(x) ~= numel(y)
        error('comparePSD:length', 'x and y must have the same length.');
    end
    L = opt.Segments;
    x0 = x;
    y0 = y;
    if opt.Whiten > 0
        [x, y] = prewhitenPair(x, y, opt.Whiten);
    end
    [f, Sx] = segmentPSD(x, L, opt.Fs);
    [~, Sy] = segmentPSD(y, L, opt.Fs);

    coh = opt.Coherence;
    if ischar(coh)
        if strcmpi(coh, 'estimate')
            coh = estimateCoherence(x0, y0, f, opt.Fs, 32);
        elseif strcmpi(coh, 'none')
            coh = [];
        else
            error('comparePSD:args', 'Coherence must be ''none'', ''estimate'' or numeric.');
        end
    end
    keep = true(size(f));
    if ~isempty(opt.Band)
        keep = f >= opt.Band(1) & f <= opt.Band(2);
    end
    if numel(coh) > 1
        coh = coh(:);
        if numel(coh) == numel(f)
            coh = coh(keep);
        end
    end
    f = f(keep);
    Sx = Sx(keep);
    Sy = Sy(keep);
    K = numel(f);
    if K < 3
        error('comparePSD:band', 'Fewer than 3 frequencies to test.');
    end

    powerRatio = exp(mean(log(Sx ./ Sy)));
    if opt.Shape
        Sy = Sy * powerRatio;
    end
    w = (Sx - Sy) ./ (Sx + Sy);
    F = 0.5 * (1 + sign(w) .* nullCdfAbs(abs(w), L, coh));
    F = min(max(F, 1e-15), 1 - 1e-15);
    z = -sqrt(2) * erfcinv(2 * F);

    % Non-Gaussian innovations shift the log ratio at every frequency by a
    % common random amount of variance eta / n.  The shift moves the score at
    % frequency k by m(k); rescale the scores along m to unit variance.
    v0 = 1;
    if opt.Kurtosis && ~opt.Shape
        xs = (x - mean(x)) / sqrt(mean((x - mean(x)) .^ 2));
        ys = (y - mean(y)) / sqrt(mean((y - mean(y)) .^ 2));
        eta = excessKurtosis(x) + excessKurtosis(y);
        if isempty(coh)
            m = scoreSensitivity(0) * ones(K, 1);
        else
            rho = mean(xs .* ys);
            eta = eta - 2 * (mean(xs .^ 2 .* ys .^ 2) - 1 - 2 * rho ^ 2);
            m = scoreSensitivity(coh(:)) .* ones(K, 1);
        end
        mm = sum(m .^ 2);
        v0 = max(1 + eta * mm / numel(x), 0.1);
        z = z - (1 - 1 / sqrt(v0)) * m * sum(m .* z) / mm;
    end

    J = min(opt.Components, K - 1);
    R = min(opt.MaxOrder, K - 1);
    nc = max(J, R) + 1;
    k = (1:K)';
    B = zeros(nc, K);                       % rows: orthonormal cosine basis
    for j = 0:nc - 1
        B(j + 1, :) = sqrt((2 - (j == 0)) / K) * cos(pi * j * (2 * k' - 1) / (2 * K));
    end
    if opt.Shape
        % An error in the estimated scale moves the score at frequency k in
        % proportion to m(k) (constant unless the coherence varies with
        % frequency).  Remove that direction, then allow for the covariance
        % I - b*b' that its removal leaves in the smooth components.
        if isempty(coh)
            mh = ones(K, 1);
        else
            mh = scoreSensitivity(coh(:)) .* ones(K, 1);
        end
        mh = mh / sqrt(sum(mh .^ 2));
        z = z - mh * sum(mh .* z);
        c = B * z;
        b = B(2:end, :) * mh;
        sel = chol(eye(nc - 1) - b * b', 'lower') \ c(2:end);
        dof = K - 1;
    else
        c = B * z;
        sel = c;
        dof = K;
    end
    Q = sum(z .^ 2);
    QJ = sum(sel(1:J) .^ 2);
    D = max(cumsum(sel(1:R) .^ 2) - 2 * (1:R)');

    r = struct();
    r.pSmooth = chi2Upper(QJ, J);
    r.pOmnibus = chi2Upper(Q, dof);
    r.pLower = gammainc(Q / 2, dof / 2, 'lower');
    r.pDataDriven = dataDrivenP(D, R);
    r.Q = Q;
    r.dof = dof;
    r.QJ = QJ;
    r.J = J;
    r.D = D;
    r.R = R;
    r.K = K;
    r.f = f;
    r.z = z;
    r.c = c;
    r.powerRatio = powerRatio;
    r.levelVariance = v0;
end

% ------------------------------------------------------------------------
function [f, S] = segmentPSD(x, L, fs)
% PSD averaged over L non-overlapping, untapered segments, at the interior
% Fourier frequencies of a segment.
    M = floor(numel(x) / L);
    seg = reshape(x(1:M * L), M, L);
    seg = seg - repmat(mean(seg, 1), M, 1);
    P = abs(fft(seg)) .^ 2 / (M * fs);
    k = (1:floor((M - 1) / 2))';
    f = k * fs / M;
    S = mean(P(k + 1, :), 2);
end

function [xw, yw] = prewhitenPair(x, y, order)
% Filter both series with one AR(order) whitening filter fitted to both.
%
% Why this does not alter the comparison. One filter, fitted to the average
% autocovariance of the two series, is applied to both. A common filter
% multiplies both PSDs by the same factor at every frequency, so the ratio
% of the two PSDs and the coherence between the series are unchanged: the
% hypothesis tested is exactly the same before and after filtering. The
% filtered series are used only inside the test; the caller's data are not
% modified.
%
% Why it is done. The chi-square reference distributions rely on the
% periodogram values at different frequencies being independent, which is
% exact only for white noise. For a short series with a steep or peaked
% spectrum, power leaks between neighbouring frequencies and correlates
% them, and the smooth statistic then rejects equal spectra too often (about
% 10% instead of 5% for a peaked AR(2) process of 128 samples). Flattening
% the common spectrum removes the leakage (5.1% in the same case). The order
% is not critical: orders 1 to 16 gave the same false positive rate and
% power in simulation. For long series it makes little difference. Set
% 'Whiten' to 0 to switch it off.
%
% The first `order` samples are dropped (filter start-up).
    x = x - mean(x);
    y = y - mean(y);
    rr = (sampleAcov(x, order) + sampleAcov(y, order)) / 2;
    Rm = toeplitz(rr(1:order));
    a = [1; -(Rm \ rr(2:end))];
    xw = filter(a, 1, x);
    yw = filter(a, 1, y);
    xw = xw(order + 1:end);
    yw = yw(order + 1:end);
end

function g = sampleAcov(v, order)
    n = numel(v);
    g = zeros(order + 1, 1);
    for k = 0:order
        g(k + 1) = sum(v(1:n - k) .* v(k + 1:n)) / n;
    end
end

function C = estimateCoherence(x, y, f, fs, nseg)
% Magnitude-squared coherence from half-overlapping Hann segments, corrected
% for bias at zero coherence and interpolated onto f.
    n = numel(x);
    nper = floor(n / (nseg / 2 + 0.5));
    step = nper - floor(nper / 2);
    win = 0.5 - 0.5 * cos(2 * pi * (0:nper - 1)' / nper);
    nf = floor(nper / 2) + 1;
    Pxx = zeros(nf, 1);
    Pyy = zeros(nf, 1);
    Pxy = zeros(nf, 1);
    for s = 1:step:(n - nper + 1)
        xs = x(s:s + nper - 1);
        ys = y(s:s + nper - 1);
        X = fft((xs - mean(xs)) .* win);
        Y = fft((ys - mean(ys)) .* win);
        X = X(1:nf);
        Y = Y(1:nf);
        Pxx = Pxx + abs(X) .^ 2;
        Pyy = Pyy + abs(Y) .^ 2;
        Pxy = Pxy + conj(X) .* Y;
    end
    C = abs(Pxy) .^ 2 ./ (Pxx .* Pyy);
    nd = 0.95 * (2 * n / nper - 1);
    C = min(max((C - 1 / nd) / (1 - 1 / nd), 0), 1);
    fc = (0:nf - 1)' * fs / nper;
    fq = min(max(f, fc(1)), fc(end));
    C = interp1(fc, C, fq, 'linear');
end

function G = nullCdfAbs(v, L, coh)
% CDF of |w| under the null hypothesis.
    v = min(max(v, 0), 1);
    if isempty(coh)
        G = 2 * betainc((1 + v) / 2, L, L) - 1;
        return
    end
    g = min(max(coh, 0), 0.999);
    if numel(g) == 1
        g = g * ones(size(v));
    end
    if L == 1
        G = v ./ sqrt(1 - g + g .* v .^ 2);
        return
    end
    G = zeros(size(v));
    for i = 1:numel(v)
        fn = @(t) (1 - t .^ 2) .^ (L - 1) ./ (1 - g(i) * (1 - t .^ 2)) .^ (L + 0.5);
        G(i) = integral(fn, 0, v(i)) / integral(fn, 0, 1);
    end
end

function p = chi2Upper(q, dof)
    p = gammainc(q / 2, dof / 2, 'upper');
end

function m = scoreSensitivity(coh)
% Mean change of a score per unit change of the log ratio of the two
% periodograms, under the null, for coherence coh (1/sqrt(pi) at zero).
    persistent grid vals
    if isempty(grid)
        t = linspace(-9, 9, 3601);
        P = 0.5 * erfc(-t / sqrt(2));
        grid = linspace(0, 0.999, 400)';
        f = (P .* (1 - P)) .* sqrt(1 - grid * (2 * P - 1) .^ 2);
        vals = sum(f(:, 2:end) + f(:, 1:end - 1), 2) * (t(2) - t(1)) / 2 ./ sqrt(1 - grid);
    end
    m = interp1(grid, vals, min(max(coh, 0), 0.999), 'linear');
end

function k = excessKurtosis(v)
    v = v - mean(v);
    k = mean(v .^ 4) / mean(v .^ 2) ^ 2 - 3;
end

function p = dataDrivenP(D, R)
% Upper tail probability of max_r sum_{j<=r} (Z_j^2 - 2), r = 1..R, for
% independent standard normal Z_j, by simulation (cached).
    persistent cacheR cacheD
    if isempty(cacheR) || cacheR ~= R
        if exist('OCTAVE_VERSION', 'builtin')
            st = randn('state');
            randn('state', 12345);
            zz = randn(400000, R);
            randn('state', st);
        else
            st = rng;
            rng(12345);
            zz = randn(400000, R);
            rng(st);
        end
        d = cumsum(zz .^ 2, 2) - repmat(2 * (1:R), size(zz, 1), 1);
        cacheD = sort(max(d, [], 2));
        cacheR = R;
    end
    p = mean(cacheD >= D);
end
