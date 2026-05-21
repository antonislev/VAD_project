function [features, frameTimes] = extractFeatures(audioFile, params)
% EXTRACTFEATURES Extract per-frame features for VAD classification.
%
%   [features, frameTimes] = extractFeatures(audioFile, params)
%
%   Inputs:
%     audioFile - path to WAV file (string) OR a numeric audio vector
%     params    - struct with fields:
%                   .sr       sample rate (default 16000)
%                   .winLen   window length in samples (default 400 = 25ms)
%                   .hopLen   hop length in samples (default 160 = 10ms)
%                   .nMFCC    number of MFCCs incl. C0 (default 13)
%                   .preEmph  pre-emphasis coefficient (default 0.97)
%
%   Outputs:
%     features    - [nFrames x nFeatures] matrix
%     frameTimes  - [nFrames x 1] center-time of each frame in seconds

    % ---- Defaults ----
    if nargin < 2, params = struct(); end
    if ~isfield(params,'sr'),      params.sr      = 16000; end
    if ~isfield(params,'winLen'),  params.winLen  = 400;   end  % 25 ms
    if ~isfield(params,'hopLen'),  params.hopLen  = 160;   end  % 10 ms
    if ~isfield(params,'nMFCC'),   params.nMFCC   = 13;    end
    if ~isfield(params,'preEmph'), params.preEmph = 0.97;  end

    % ---- Load audio ----
    if ischar(audioFile) || isstring(audioFile)
        [x, fs] = audioread(audioFile);
        if fs ~= params.sr
            x = resample(x, params.sr, fs);
        end
    else
        x = audioFile;
    end
    if size(x,2) > 1, x = mean(x,2); end          % force mono
    x = x(:);                                      % column

    % ---- Pre-emphasis ----
    x = filter([1, -params.preEmph], 1, x);

    % ---- Normalize amplitude (helps cross-file consistency) ----
    if max(abs(x)) > 0
        x = x / max(abs(x));
    end

    % ---- Framing ----
    nSamples = length(x);
    nFrames  = max(1, floor((nSamples - params.winLen) / params.hopLen) + 1);
    win      = hamming(params.winLen);

    % ---- Pre-allocate ----
    nFeat    = params.nMFCC + 4;   % MFCCs + energy + ZCR + centroid + rolloff
    features = zeros(nFrames, nFeat);
    frameTimes = zeros(nFrames, 1);

    % ---- MFCC computation using Audio Toolbox ----
    % We call mfcc() on the whole signal once for efficiency.
    %   Requires the Audio Toolbox. If unavailable, see note below.
    mfccCoeffs = mfcc(x, params.sr, ...
        'Window', win, ...
        'OverlapLength', params.winLen - params.hopLen, ...
        'NumCoeffs', params.nMFCC, ...
        'LogEnergy','ignore');
    % Trim/pad to match nFrames just in case
    if size(mfccCoeffs,1) >= nFrames
        mfccCoeffs = mfccCoeffs(1:nFrames, :);
    else
        mfccCoeffs(end+1:nFrames, :) = 0;
    end

    % ---- Per-frame loop for time-domain features ----
    for k = 1:nFrames
        idxStart = (k-1)*params.hopLen + 1;
        idxEnd   = idxStart + params.winLen - 1;
        frame    = x(idxStart:idxEnd) .* win;

        % Log energy (avoid log(0))
        energy = sum(frame.^2) + eps;
        logE   = log(energy);

        % Zero-crossing rate
        zcr = sum(abs(diff(sign(frame)))) / (2 * params.winLen);

        % Spectral features
        N = params.winLen;
        X = abs(fft(frame, N));
        X = X(1:floor(N/2)+1);
        freqs = (0:floor(N/2))' * params.sr / N;

        if sum(X) > 0
            centroid = sum(freqs .* X) / sum(X);
            cumE = cumsum(X) / sum(X);
            rolloffIdx = find(cumE >= 0.85, 1, 'first');
            if isempty(rolloffIdx), rolloffIdx = length(freqs); end
            rolloff = freqs(rolloffIdx);
        else
            centroid = 0;
            rolloff  = 0;
        end

        features(k, :) = [mfccCoeffs(k,:), logE, zcr, centroid, rolloff];
        frameTimes(k) = (idxStart + params.winLen/2 - 1) / params.sr;
    end
end