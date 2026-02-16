function demo_high_fs_zapline_plus(mode)
% DEMO_HIGH_FS_ZAPLINE_PLUS  Demo Zapline-plus at 1 kHz sampling.
% Generates synthetic multichannel EEG with 60 Hz line noise + harmonic
% and shows pre/post noise-to-surround ratio.
%
% Usage:
%   demo_high_fs_zapline_plus            % run comparison (new vs legacy)
%   demo_high_fs_zapline_plus('new')     % run only new version
%   demo_high_fs_zapline_plus('legacy')  % run only legacy (pre-interp bins)
%
% The script uses the new freqResHz parameter to keep fine FFT resolution
% without downsampling. Legacy mode shadows nt_bias_fft with the
% pre-interpolation implementation and fixes nfft at 1024 to mimic
% previous behavior.

if nargin<1 || isempty(mode)
    mode = 'compare';
end

rng(42); %#ok<*NASGU> reproducible

% Synthetic data parameters
srate = 1000;           % Hz
nCh   = 16;
dur   = 180;             % seconds
noiseFreq = 60.3; % Hz
% Time vector
nsamples = srate * dur;
t = (0:nsamples-1)'/srate;

% Baseline broadband activity
signal = 0.5 * randn(nsamples, nCh);

% Line noise (60 Hz) with a 120 Hz harmonic and channel-varying gains
line60 = sin(2*pi*60*t);
line120 = 0.5*sin(2*pi*120*t);
linePattern = (0.5 + rand(1, nCh));
lineNoise = 5* (line60 + line120) .* linePattern;

% Combine
raw = signal + lineNoise + 0.05*randn(nsamples, nCh);

% Evaluate noise-to-surround ratio before cleaning
win = hanning(4096);
[pxxRaw, f] = pwelch(raw(:,1), win, [], [], srate);
[ratioRaw, noiseBand, surroundBand] = local_ratio(pxxRaw, f);

doNew = any(strcmpi(mode, {'new','compare'}));
doLegacy = any(strcmpi(mode, {'legacy','compare'}));

if doNew
    [cleanedNew, zapCfgNew, analyticsNew] = clean_data_with_zapline_plus(raw, srate, ...
        'noisefreqs', noiseFreq, ...
        'freqResHz', 0.25, ...
        'plotResults', 0, ...
        'chunkLength', 0, ...
        'minChunkLength', 10);

    [pxxCleanNew, ~] = pwelch(cleanedNew(:,1), win, [], [], srate);
    ratioCleanNew = local_ratio(pxxCleanNew, f, noiseBand, surroundBand);
end

if doLegacy
    legacyPath = fullfile(fileparts(mfilename('fullpath')), 'legacy_nt');
    addpath(legacyPath);
    cleanupPath = onCleanup(@() rmpath(legacyPath)); %#ok<NASGU> ensure path is cleaned

    % Force coarse resolution to mimic legacy defaults (nfft=1024)
    freqResLegacy = srate/1024;

    [cleanedLegacy, zapCfgLegacy, analyticsLegacy] = clean_data_with_zapline_plus(raw, srate, ...
        'noisefreqs', noiseFreq, ...
        'freqResHz', freqResLegacy, ...
        'plotResults', 0, ...
        'chunkLength', 0, ...
        'minChunkLength', 10);

    [pxxCleanLegacy, ~] = pwelch(cleanedLegacy(:,1), win, [], [], srate);
    ratioCleanLegacy = local_ratio(pxxCleanLegacy, f, noiseBand, surroundBand);
end

fprintf('Noise-to-surround ratio at 60 Hz (channel 1)\n');
fprintf('  Raw           : %.2f\n', ratioRaw);
if doLegacy
    fprintf('  Legacy clean  : %.2f (reduction %.2f dB)\n', ratioCleanLegacy, 10*log10(ratioRaw/ratioCleanLegacy));
end
if doNew
    fprintf('  New clean     : %.2f (reduction %.2f dB)\n', ratioCleanNew, 10*log10(ratioRaw/ratioCleanNew));
end

% Expose results in workspace
assignin('base','demo_high_fs_raw',raw);
if doNew
    assignin('base','demo_high_fs_cleaned_new',cleanedNew);
    assignin('base','demo_high_fs_cfg_new',zapCfgNew);
    assignin('base','demo_high_fs_analytics_new',analyticsNew);
end
if doLegacy
    assignin('base','demo_high_fs_cleaned_legacy',cleanedLegacy);
    assignin('base','demo_high_fs_cfg_legacy',zapCfgLegacy);
    assignin('base','demo_high_fs_analytics_legacy',analyticsLegacy);
end

end

function [ratio, noiseBand, surroundBand] = local_ratio(pxx, f, noiseBand, surroundBand)
% Compute noise/surround ratio; return bands to reuse.
if nargin<3 || isempty(noiseBand)
    noiseBand = f >= 59 & f <= 61;
    surroundBand = (f >= 55 & f < 59) | (f > 61 & f <= 65);
end
ratio = mean(pxx(noiseBand)) / mean(pxx(surroundBand));
end
