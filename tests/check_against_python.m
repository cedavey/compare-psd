% Compare comparePSD.m with the Python results on the same data.
% Run tests/make_fixture.py first. Usage (from the repository root):
%   octave --no-gui tests/check_against_python.m      or run in MATLAB
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'matlab'));
xy = dlmread(fullfile(here, 'fixture_xy.csv'), ',');
x = xy(:, 1); y = xy(:, 2);
ref = jsondecode(fileread(fullfile(here, 'fixture_results.json')));
cases = { ...
  'default',       {}; ...
  'shape',         {'Shape', true}; ...
  'band',          {'Fs', 10, 'Band', [0.5 3]}; ...
  'coh_est',       {'Coherence', 'estimate'}; ...
  'coh_shape',     {'Coherence', 'estimate', 'Shape', true}; ...
  'coh_scalar_L4', {'Coherence', 0.5, 'Segments', 4}; ...
  'segments',      {'Segments', 4, 'Whiten', 0}; ...
  'kurtosis',      {'Kurtosis', true, 'Components', 4}};
worst = 0;
for i = 1:size(cases, 1)
  r = comparePSD(x, y, cases{i, 2}{:});
  e = ref.(cases{i, 1});
  got = [r.Q r.dof r.QJ r.D r.K r.pSmooth r.pOmnibus r.pLower r.powerRatio r.levelVariance r.z(1:5)' r.c(1:5)'];
  want = [e.Q e.dof e.QJ e.D e.K e.p_smooth e.p_omnibus e.p_lower e.power_ratio e.level_variance e.z_first' e.c_first'];
  err = max(abs(got - want) ./ max(abs(want), 1e-12));
  dd = abs(r.pDataDriven - e.p_datadriven);
  fprintf('%-14s max relative error %.2e   data-driven p: %.4f vs %.4f\n', cases{i, 1}, err, r.pDataDriven, e.p_datadriven);
  worst = max(worst, err);
  assert(dd < 0.01, 'data-driven p-values differ');
end
assert(worst < 1e-6, 'MATLAB and Python results differ');
disp('All cases agree with Python.');
