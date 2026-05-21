function [X, y, scaler, fileList] = buildAugmentedTrainingSet(speechDir, noiseDir, params)
% BUILDAUGMENTEDTRAININGSET Like buildTrainingSet, but mixes speech with
% random noise at random SNR to simulate noisy conditions.
%
%   Inputs (params struct, all optional):
%     .nSpeechFiles      (default 30)
%     .nNoiseFiles       (default 150)  -- for the pure-noise class
%     .speechSecPerFile  (default 60)
%     .noiseSecPerFile   (default Inf)
%     .augProb           (default 0.7)  -- probability a speech file is mixed with noise
%     .snrMin_dB         (default 0)
%     .snrMax_dB         (default 20)
%     .seed              (default 1)
%     .featParams        struct passed to extractFeatures

    % ---- Defaults ----
    if nargin < 3, params = struct(); end
    if ~isfield(params,'nSpeechFiles'),     params.nSpeechFiles     = 30;  end
    if ~isfield(params,'nNoiseFiles'),      params.nNoiseFiles      = 150; end
    if ~isfield(params,'speechSecPerFile'), params.speechSecPerFile = 60;  end
    if ~isfield(params,'noiseSecPerFile'),  params.noiseSecPerFile  = Inf; end
    if ~isfield(params,'augProb'),          params.augProb          = 0.7; end
    if ~isfield(params,'snrMin_dB'),        params.snrMin_dB        = 0;   end
    if ~isfield(params,'snrMax_dB'),        params.snrMax_dB        = 20;  end
    if ~isfield(params,'seed'),             params.seed             = 1;   end
    if ~isfield(params,'featParams'),       params.featParams       = struct(); end

    rng(params.seed);

    % ---- Gather file lists ----
    speechAll = dir(fullfile(speechDir, '**', '*.wav'));
    noiseAll  = dir(fullfile(noiseDir,  '**', '*.wav'));
    fprintf('Found %d speech files, %d noise files.\n', numel(speechAll), numel(noiseAll));

    % Random subset selection
    speechIdx = randperm(numel(speechAll), min(params.nSpeechFiles, numel(speechAll)));
    noiseIdx  = randperm(numel(noiseAll),  min(params.nNoiseFiles,  numel(noiseAll)));
    speechSel = speechAll(speechIdx);
    noiseSel  = noiseAll(noiseIdx);

    % ---- 1) Speech (with augmentation): label = 1 ----
    fprintf('\nExtracting features from %d speech files (with augmentation)...\n', ...
            numel(speechSel));
    Xs = cell(numel(speechSel), 1);
    augCounts = [0 0];   % [augmented, clean]

    for i = 1:numel(speechSel)
        spath = fullfile(speechSel(i).folder, speechSel(i).name);
        % Load up to speechSecPerFile seconds of speech
        s = loadAudioLimited(spath, params.speechSecPerFile);

        if rand() < params.augProb
            % Pick a random noise file from the full pool, not just noiseSel
            ni = randi(numel(noiseAll));
            npath = fullfile(noiseAll(ni).folder, noiseAll(ni).name);
            n = loadAudioLimited(npath, Inf);
            % Loop or truncate noise to match length
            n = matchLength(n, length(s));
            % Random SNR
            snr_dB = params.snrMin_dB + ...
                     rand() * (params.snrMax_dB - params.snrMin_dB);
            mixed = mixAtSNR(s, n, snr_dB);
            augCounts(1) = augCounts(1) + 1;
            audioVec = mixed;
        else
            augCounts(2) = augCounts(2) + 1;
            audioVec = s;
        end

        F = extractFeatures(audioVec, params.featParams);
        Xs{i} = F;
        if mod(i,5)==0 || i==numel(speechSel)
            fprintf('  speech [%d/%d]  %s  -> %d frames\n', ...
                    i, numel(speechSel), speechSel(i).name, size(F,1));
        end
    end
    Xs = cat(1, Xs{:});
    ys = ones(size(Xs,1), 1);

    fprintf('Speech files: %d augmented, %d clean\n', augCounts(1), augCounts(2));

    % ---- 2) Pure noise: label = 0 (unchanged from buildTrainingSet) ----
    fprintf('\nExtracting features from %d noise files (clean)...\n', numel(noiseSel));
    Xn = cell(numel(noiseSel), 1);
    for i = 1:numel(noiseSel)
        fpath = fullfile(noiseSel(i).folder, noiseSel(i).name);
        F = extractFeaturesLimited(fpath, params.featParams, params.noiseSecPerFile);
        Xn{i} = F;
        if mod(i,10)==0 || i==numel(noiseSel)
            fprintf('  noise  [%d/%d]  %s  -> %d frames\n', ...
                    i, numel(noiseSel), noiseSel(i).name, size(F,1));
        end
    end
    Xn = cat(1, Xn{:});
    yn = zeros(size(Xn,1), 1);

    % ---- Combine ----
    Xraw = [Xs; Xn];
    y    = [ys; yn];

    fprintf('\nRaw training matrix: %d frames x %d features\n', size(Xraw,1), size(Xraw,2));
    fprintf('  Speech (foreground=1): %d frames\n', sum(y==1));
    fprintf('  Noise  (background=0): %d frames\n', sum(y==0));

    % Shuffle
    permIdx = randperm(size(Xraw,1));
    Xraw = Xraw(permIdx,:);
    y    = y(permIdx);

    % Standardize
    mu    = mean(Xraw, 1);
    sigma = std(Xraw, 0, 1);
    sigma(sigma < eps) = 1;
    X     = (Xraw - mu) ./ sigma;
    scaler.mu    = mu;
    scaler.sigma = sigma;

    fileList.speech = {speechSel.name}';
    fileList.noise  = {noiseSel.name}';

    fprintf('Done. Final X: %dx%d, y: %dx1\n', size(X,1), size(X,2), length(y));
end


% =========================================================================
function x = loadAudioLimited(fpath, maxSeconds)
    info = audioinfo(fpath);
    if isfinite(maxSeconds) && info.Duration > maxSeconds
        nSamp = round(maxSeconds * info.SampleRate);
        [x, fs] = audioread(fpath, [1, nSamp]);
    else
        [x, fs] = audioread(fpath);
    end
    if fs ~= 16000, error('Unexpected sample rate %d in %s', fs, fpath); end
    if size(x,2) > 1, x = mean(x,2); end
    x = double(x(:));
end


function n = matchLength(n, targetLen)
    if length(n) == 0
        n = zeros(targetLen,1);
        return;
    end
    if length(n) >= targetLen
        startIdx = 1;
        if length(n) > targetLen
            startIdx = randi(length(n) - targetLen + 1);
        end
        n = n(startIdx : startIdx + targetLen - 1);
    else
        nRepeat = ceil(targetLen / length(n));
        n = repmat(n, nRepeat, 1);
        n = n(1:targetLen);
    end
end


function y = mixAtSNR(s, n, snr_dB)
    Ps = sum(s.^2) + eps;
    Pn = sum(n.^2) + eps;
    alpha = sqrt(Ps / (Pn * 10^(snr_dB/10)));
    y = s + alpha * n;
    % Prevent clipping
    m = max(abs(y));
    if m > 0.99
        y = y * (0.99 / m);
    end
end


function F = extractFeaturesLimited(fpath, featParams, maxSeconds)
    x = loadAudioLimited(fpath, maxSeconds);
    F = extractFeatures(x, featParams);
end