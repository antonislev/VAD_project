function [predKNN, predMLP, frameTimes] = applyToTest(testFile, models, scaler, featParams)
% APPLYTOTEST Apply trained k-NN and MLP to a test audio file.
%
%   [predKNN, predMLP, frameTimes] = applyToTest(testFile, models, scaler, featParams)
%
%   models     - struct (the `results` struct from Step 4)
%   scaler     - struct with .mu and .sigma (from Step 3)
%   featParams - struct (optional) for extractFeatures
%
%   Returns per-frame predictions (1=foreground, 0=background) and frame
%   center times in seconds.

    if nargin < 4, featParams = struct(); end

    % ---- Feature extraction ----
    fprintf('Extracting features from %s ...\n', testFile);
    tic;
    [Xraw, frameTimes] = extractFeatures(testFile, featParams);
    tFeat = toc;
    fprintf('  %d frames x %d features extracted in %.1fs\n', ...
            size(Xraw,1), size(Xraw,2), tFeat);
    fprintf('  Memory: %.1f MB\n', numel(Xraw)*8/1e6);

    % ---- Standardize using TRAINING mean and std ----
    X = (Xraw - scaler.mu) ./ scaler.sigma;

    % ---- k-NN prediction ----
    fprintf('\nRunning k-NN prediction...\n');
    tic;
    predKNN = predict(models.knnModel, X);
    tKNN = toc;
    fprintf('  k-NN done in %.1fs (%.1f%% predicted as foreground)\n', ...
            tKNN, 100*mean(predKNN==1));

    % ---- MLP prediction ----
    fprintf('\nRunning MLP prediction...\n');
    tic;
    predMLP = predict(models.mlpModel, X);
    tMLP = toc;
    fprintf('  MLP done in %.1fs (%.1f%% predicted as foreground)\n', ...
            tMLP, 100*mean(predMLP==1));

    fprintf('\nDuration covered: %.1f s (%.2f hours)\n', frameTimes(end), frameTimes(end)/3600);
end