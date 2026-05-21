function [X, y, scaler, fileList] = buildTrainingSet(speechDir, noiseDir, params)
% BUILDTRAININGSET Build a balanced labeled feature matrix from train data.
%
%   Inputs:
%     speechDir - root dir of speech files (recursive search for *.wav)
%     noiseDir  - root dir of noise files  (recursive search for *.wav)
%     params    - struct with fields:
%                   .nSpeechFiles   how many speech files to use (default 20)
%                   .nNoiseFiles    how many noise files to use  (default 60)
%                   .speechSecPerFile  seconds per speech file   (default 60)
%                   .noiseSecPerFile   max seconds per noise file (default Inf)
%                   .seed           RNG seed for reproducibility (default 1)
%                   .featParams     struct passed to extractFeatures
%
%   Outputs:
%     X        - [N x nFeatures] matrix, standardized (zero mean, unit var)
%     y        - [N x 1] labels: 1=foreground (speech), 0=background (noise)
%     scaler   - struct with .mu and .sigma (apply to test features later)
%     fileList - struct array listing which files were used (for documentation)

    % ---- Defaults ----
    if nargin < 3, params = struct(); end
    if ~isfield(params,'nSpeechFiles'),     params.nSpeechFiles     = 20;  end
    if ~isfield(params,'nNoiseFiles'),      params.nNoiseFiles      = 60;  end
    if ~isfield(params,'speechSecPerFile'), params.speechSecPerFile = 60;  end
    if ~isfield(params,'noiseSecPerFile'),  params.noiseSecPerFile  = Inf; end
    if ~isfield(params,'seed'),             params.seed             = 1;   end
    if ~isfield(params,'featParams'),       params.featParams       = struct(); end

    rng(params.seed);

    % ---- Gather file lists ----
    speechAll = dir(fullfile(speechDir, '**', '*.wav'));
    noiseAll  = dir(fullfile(noiseDir,  '**', '*.wav'));
    fprintf('Found %d speech files, %d noise files.\n', numel(speechAll), numel(noiseAll));

    % ---- Random subset selection ----
    speechIdx = randperm(numel(speechAll), min(params.nSpeechFiles, numel(speechAll)));
    noiseIdx  = randperm(numel(noiseAll),  min(params.nNoiseFiles,  numel(noiseAll)));
    speechSel = speechAll(speechIdx);
    noiseSel  = noiseAll(noiseIdx);

    % ---- Process speech files (label = 1) ----
    fprintf('\nExtracting features from %d speech files...\n', numel(speechSel));
    Xs = cell(numel(speechSel), 1);
    for i = 1:numel(speechSel)
        fpath = fullfile(speechSel(i).folder, speechSel(i).name);
        F = extractFeaturesLimited(fpath, params.featParams, params.speechSecPerFile);
        Xs{i} = F;
        if mod(i,5)==0 || i==numel(speechSel)
            fprintf('  speech [%d/%d]  %s  -> %d frames\n', ...
                    i, numel(speechSel), speechSel(i).name, size(F,1));
        end
    end
    Xs = cat(1, Xs{:});
    ys = ones(size(Xs,1), 1);

    % ---- Process noise files (label = 0) ----
    fprintf('\nExtracting features from %d noise files...\n', numel(noiseSel));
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

    % ---- Shuffle ----
    permIdx = randperm(size(Xraw,1));
    Xraw = Xraw(permIdx,:);
    y    = y(permIdx);

    % ---- Standardize features ----
    mu    = mean(Xraw, 1);
    sigma = std(Xraw, 0, 1);
    sigma(sigma < eps) = 1;          % avoid div-by-zero
    X     = (Xraw - mu) ./ sigma;
    scaler.mu    = mu;
    scaler.sigma = sigma;

    % ---- Record which files were used (for the documentation) ----
    fileList.speech = {speechSel.name}';
    fileList.noise  = {noiseSel.name}';

    fprintf('Done. Final X: %dx%d, y: %dx1\n', size(X,1), size(X,2), length(y));
end


% =========================================================================
% Helper: call extractFeatures but trim the audio to maxSeconds first
% =========================================================================
function F = extractFeaturesLimited(fpath, featParams, maxSeconds)
    info = audioinfo(fpath);
    if isfinite(maxSeconds) && info.Duration > maxSeconds
        nSamp = round(maxSeconds * info.SampleRate);
        [x, fs] = audioread(fpath, [1, nSamp]);
    else
        [x, fs] = audioread(fpath);
    end
    if fs ~= 16000
        error('Unexpected sample rate %d in %s', fs, fpath);
    end
    if size(x,2) > 1, x = mean(x,2); end
    F = extractFeatures(x, featParams);
end