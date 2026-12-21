% Example: compare the PSDs of two simulated series.
rand('seed', 1); randn('seed', 1); %#ok<RAND>
n = 1024;
x = filter(1, [1 -0.5], randn(n, 1));
y = filter(1, [1 -0.5], randn(n, 1));    % same spectrum as x
z = filter(1, [1 -0.7], randn(n, 1));    % different spectrum

r1 = comparePSD(x, y);
r2 = comparePSD(x, z);
fprintf('same spectrum:      p = %.3f\n', r1.pSmooth);
fprintf('different spectrum: p = %.3g\n', r2.pSmooth);

% same shape, different scale
r3 = comparePSD(x, 3 * y);
r4 = comparePSD(x, 3 * y, 'Shape', true);
fprintf('scaled copy, equality: p = %.3g;  shape only: p = %.3f\n', r3.pSmooth, r4.pSmooth);
