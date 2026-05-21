function results = trainClassifiers(X, y, params)
% TRAINCLASSIFIERS Train and evaluate k-NN and MLP on the VAD feature set.
%
%   results = trainClassifiers(X, y, params)
%
%   Inputs:
%     X       - [N x nFeat] standardized feature matrix
%     y       - [N x 1] labels (1=foreground, 0=background)
%     params  - struct, optional fields:
%                 .valFrac     fraction held out for validation (default 0.2)
%                 .seed        RNG seed (default 1)
%                 .kValues     vector of k to try for k-NN (default [1 3 5 7 11 15 21])
%                 .mlpLayers   hidden layer sizes for MLP (default [64 32])
%                 .mlpMaxEpochs (default 100)
%
%   Outputs:
%     results - struct with fields:
%                 .knnModel       trained best-k k-NN model
%                 .knnBestK       the chosen k
%                 .knnMetrics     struct of validation metrics
%                 .mlpModel       trained MLP model
%                 .mlpMetrics     struct of validation metrics
%                 .splitIdx       indices of the train/val split (for reproducibility)

    % ---- Defaults ----
    if nargin < 3, params = struct(); end
    if ~isfield(params,'valFrac'),      params.valFrac      = 0.2; end
    if ~isfield(params,'seed'),         params.seed         = 1;   end
    if ~isfield(params,'kValues'),      params.kValues      = [1 3 5 7 11 15 21]; end
    if ~isfield(params,'mlpLayers'),    params.mlpLayers    = [64 32]; end
    if ~isfield(params,'mlpMaxEpochs'), params.mlpMaxEpochs = 100; end

    rng(params.seed);

    % ---- Stratified train/val split ----
    fprintf('=== Train/Validation split ===\n');
    cv = cvpartition(y, 'HoldOut', params.valFrac, 'Stratify', true);
    trainIdx = training(cv);
    valIdx   = test(cv);

    Xtr = X(trainIdx,:); ytr = y(trainIdx);
    Xva = X(valIdx,:);   yva = y(valIdx);

    fprintf('Train: %d frames (%.1f%% fg)\n', length(ytr), 100*mean(ytr==1));
    fprintf('Val:   %d frames (%.1f%% fg)\n', length(yva), 100*mean(yva==1));

    results.splitIdx.train = find(trainIdx);
    results.splitIdx.val   = find(valIdx);

    % =====================================================================
    % k-NN
    % =====================================================================
    fprintf('\n=== Training k-NN ===\n');
    fprintf('Trying k = %s\n', mat2str(params.kValues));

    % For speed, sweep k using a *smaller* random subset of training
    % (k-NN distance computation cost scales with training set size).
    nSubset = min(50000, length(ytr));
    subIdx  = randperm(length(ytr), nSubset);
    Xtr_sub = Xtr(subIdx,:); ytr_sub = ytr(subIdx);
    fprintf('Using %d-frame training subset for k sweep (for speed)\n', nSubset);

    kAccs = zeros(length(params.kValues),1);
    for i = 1:length(params.kValues)
        k = params.kValues(i);
        tic;
        mdl = fitcknn(Xtr_sub, ytr_sub, 'NumNeighbors', k, ...
                      'Distance','euclidean', 'Standardize', false);
        yhat = predict(mdl, Xva);
        elapsed = toc;
        kAccs(i) = mean(yhat == yva);
        fprintf('  k=%2d  val_acc=%.4f  (%.1fs)\n', k, kAccs(i), elapsed);
    end

    [~, bestI] = max(kAccs);
    bestK = params.kValues(bestI);
    fprintf('Best k = %d (val_acc = %.4f)\n', bestK, kAccs(bestI));

    % Retrain final k-NN on the FULL training set with best k
    fprintf('Retraining k-NN on full %d-frame training set with k=%d...\n', ...
            length(ytr), bestK);
    tic;
    knnModel = fitcknn(Xtr, ytr, 'NumNeighbors', bestK, ...
                       'Distance','euclidean', 'Standardize', false);
    knnTrainTime = toc;

    tic;
    yhat_knn = predict(knnModel, Xva);
    knnPredTime = toc;

    knnMetrics = computeMetrics(yva, yhat_knn);
    knnMetrics.trainTime = knnTrainTime;
    knnMetrics.predTime  = knnPredTime;
    knnMetrics.predTimePerFrame_ms = 1000 * knnPredTime / length(yva);

    fprintf('k-NN final: acc=%.4f  P_fg=%.3f  R_fg=%.3f  F1_fg=%.3f\n', ...
        knnMetrics.accuracy, knnMetrics.precisionFG, knnMetrics.recallFG, knnMetrics.f1FG);
    fprintf('  train: %.2fs   predict: %.2fs (%.3f ms/frame)\n', ...
        knnTrainTime, knnPredTime, knnMetrics.predTimePerFrame_ms);

    results.knnModel    = knnModel;
    results.knnBestK    = bestK;
    results.knnKAccs    = [params.kValues(:), kAccs];
    results.knnMetrics  = knnMetrics;

    % =====================================================================
    % MLP (two hidden layers, as required by the assignment)
    % =====================================================================
    fprintf('\n=== Training MLP ===\n');
    fprintf('Architecture: input(%d) -> %s -> output(2)\n', ...
        size(X,2), mat2str(params.mlpLayers));

    tic;
    mlpModel = fitcnet(Xtr, ytr, ...
        'LayerSizes', params.mlpLayers, ...
        'Activations', 'relu', ...
        'Standardize', false, ...
        'IterationLimit', params.mlpMaxEpochs, ...
        'ValidationData', {Xva, yva}, ...
        'ValidationFrequency', 5, ...
        'ValidationPatience', 8, ...
        'Verbose', 1, ...
        'VerboseFrequency', 5);
    mlpTrainTime = toc;

    tic;
    yhat_mlp = predict(mlpModel, Xva);
    mlpPredTime = toc;

    mlpMetrics = computeMetrics(yva, yhat_mlp);
    mlpMetrics.trainTime = mlpTrainTime;
    mlpMetrics.predTime  = mlpPredTime;
    mlpMetrics.predTimePerFrame_ms = 1000 * mlpPredTime / length(yva);

    fprintf('MLP final: acc=%.4f  P_fg=%.3f  R_fg=%.3f  F1_fg=%.3f\n', ...
        mlpMetrics.accuracy, mlpMetrics.precisionFG, mlpMetrics.recallFG, mlpMetrics.f1FG);
    fprintf('  train: %.2fs   predict: %.2fs (%.3f ms/frame)\n', ...
        mlpTrainTime, mlpPredTime, mlpMetrics.predTimePerFrame_ms);

    results.mlpModel   = mlpModel;
    results.mlpMetrics = mlpMetrics;

    % =====================================================================
    % Summary
    % =====================================================================
    fprintf('\n=== Summary on validation set ===\n');
    fprintf('%-10s %8s %12s %9s %7s %9s %9s\n', ...
        'Model','acc','P_fg/P_bg','R_fg/R_bg','F1_fg','train(s)','ms/frame');
    printRow('k-NN', knnMetrics);
    printRow('MLP',  mlpMetrics);
end


% =========================================================================
% Helper: compute classification metrics treating 1=positive (foreground)
% =========================================================================
function m = computeMetrics(yTrue, yPred)
    yTrue = double(yTrue(:));
    yPred = double(yPred(:));

    TP = sum(yPred==1 & yTrue==1);
    TN = sum(yPred==0 & yTrue==0);
    FP = sum(yPred==1 & yTrue==0);
    FN = sum(yPred==0 & yTrue==1);

    m.confMat = [TN FP; FN TP];   % rows = true, cols = predicted
    m.accuracy    = (TP+TN) / length(yTrue);
    m.precisionFG = TP / max(1, TP+FP);
    m.recallFG    = TP / max(1, TP+FN);
    m.precisionBG = TN / max(1, TN+FN);
    m.recallBG    = TN / max(1, TN+FP);
    m.f1FG = 2*m.precisionFG*m.recallFG / max(eps, m.precisionFG + m.recallFG);
    m.f1BG = 2*m.precisionBG*m.recallBG / max(eps, m.precisionBG + m.recallBG);
end


function printRow(name, m)
    fprintf('%-10s %8.4f  %5.3f/%5.3f  %5.3f/%5.3f  %5.3f  %8.2f  %8.3f\n', ...
        name, m.accuracy, m.precisionFG, m.precisionBG, ...
        m.recallFG, m.recallBG, m.f1FG, m.trainTime, m.predTimePerFrame_ms);
end