function tuned = tuneAndEvaluate(models, scaler, frameTimes, yTrue, ...
                                 testFeaturesNorm, audioName, outDir)
% TUNEANDEVALUATE Sweep decision threshold + post-processing params.
%
%   Inputs:
%     models           - struct from Step 4 (has knnModel, mlpModel)
%     scaler           - struct (unused here, kept for symmetry)
%     frameTimes       - [N x 1] frame center times (s)
%     yTrue            - [N x 1] ground-truth labels from Step 7
%     testFeaturesNorm - [N x 17] standardized test features (from Step 5)
%     audioName        - string (for CSV filename)
%     outDir           - results directory
%
%   Outputs:
%     tuned - struct with best thresholds, smoothing params, and final segments

    if ~exist(outDir,'dir'), mkdir(outDir); end

    % Threshold + smoothing sweep grids
    thresholdsMLP = 0.20:0.05:0.60;
    thresholdsKNN = [0.0 0.34 0.5 0.67 1.0];   % only 4 unique cuts with k=3
    minFGgrid     = [0.05 0.10 0.15 0.20];
    minBGgrid     = [0.05 0.10 0.20 0.30 0.50];
    medianWin     = 11;

    % =====================================================================
    % Get probabilities from both models
    % =====================================================================
    fprintf('Getting probability scores from models...\n');

    fprintf('  k-NN (this takes a few minutes)...\n');
    tic;
    [~, probKNN] = predict(models.knnModel, testFeaturesNorm);
    probKNN = probKNN(:, models.knnModel.ClassNames == 1);   % P(class=1)
    fprintf('    done in %.1fs\n', toc);

    fprintf('  MLP...\n');
    tic;
    [~, probMLP] = predict(models.mlpModel, testFeaturesNorm);
    probMLP = probMLP(:, models.mlpModel.ClassNames == 1);
    fprintf('    done in %.1fs\n', toc);

    % =====================================================================
    % Sweep for each model
    % =====================================================================
    tuned.knn = sweepModel('k-NN', probKNN, thresholdsKNN, ...
                           minFGgrid, minBGgrid, medianWin, ...
                           frameTimes, yTrue);

    tuned.mlp = sweepModel('MLP', probMLP, thresholdsMLP, ...
                           minFGgrid, minBGgrid, medianWin, ...
                           frameTimes, yTrue);

    % =====================================================================
    % Final summary table
    % =====================================================================
    fprintf('\n=== BEST CONFIGURATIONS ===\n');
    fprintf('%-6s %8s %8s %8s %8s %8s %8s %8s %8s %8s\n', ...
        'Model','thresh','minFG','minBG','acc','P_fg','R_fg','F1_fg','F1_bg','macroF1');
    printBest('k-NN', tuned.knn);
    printBest('MLP',  tuned.mlp);

    % =====================================================================
    % Re-run post-processing with best params and export CSVs
    % =====================================================================
    fprintf('\nWriting tuned CSVs...\n');
    writeTunedCSV(tuned.knn, audioName, frameTimes, fullfile(outDir,'segments_knn_tuned.csv'));
    writeTunedCSV(tuned.mlp, audioName, frameTimes, fullfile(outDir,'segments_mlp_tuned.csv'));
    fprintf('  Wrote %s\n', fullfile(outDir,'segments_knn_tuned.csv'));
    fprintf('  Wrote %s\n', fullfile(outDir,'segments_mlp_tuned.csv'));
end


% =========================================================================
function best = sweepModel(name, prob, thresholds, minFGgrid, minBGgrid, medianWin, frameTimes, yTrue)
    fprintf('\n=== Sweeping %s ===\n', name);
    fprintf('thresholds: %s\n', mat2str(thresholds));
    fprintf('minFG: %s,  minBG: %s\n', mat2str(minFGgrid), mat2str(minBGgrid));

    bestF1 = -inf;
    best = struct();
    nTrials = 0;

    for t = thresholds
        rawPred = double(prob >= t);

        for fg = minFGgrid
            for bg = minBGgrid
                pp.medianWin = medianWin;
                pp.minFGsec  = fg;
                pp.minBGsec  = bg;
                [smoothPred, segs] = postProcess(rawPred, frameTimes, pp);
                m = computeMetrics(yTrue, smoothPred);
                m.macroF1 = 0.5 * (m.f1FG + m.f1BG);   % NEW
                nTrials = nTrials + 1;

                if m.macroF1 > bestF1
                    bestF1       = m.macroF1;
                    best.thresh  = t;
                    best.minFG   = fg;
                    best.minBG   = bg;
                    best.metrics = m;
                    best.smoothPred = smoothPred;
                    best.segs    = segs;
                end
            end
        end
    end

    fprintf('Tried %d combinations. Best macroF1=%.4f at thresh=%.2f, minFG=%.2f, minBG=%.2f\n', ...
            nTrials, bestF1, best.thresh, best.minFG, best.minBG);
    fprintf('  acc=%.4f  P_fg=%.3f  R_fg=%.3f  F1_fg=%.3f  F1_bg=%.3f\n', ...
            best.metrics.accuracy, best.metrics.precisionFG, ...
            best.metrics.recallFG, best.metrics.f1FG, best.metrics.f1BG);
end


% =========================================================================
function m = computeMetrics(yTrue, yPred)
    yTrue = double(yTrue(:));
    yPred = double(yPred(:));
    TP = sum(yPred==1 & yTrue==1);
    TN = sum(yPred==0 & yTrue==0);
    FP = sum(yPred==1 & yTrue==0);
    FN = sum(yPred==0 & yTrue==1);
    m.confMat     = [TN FP; FN TP];
    m.accuracy    = (TP+TN) / length(yTrue);
    m.precisionFG = TP / max(1, TP+FP);
    m.recallFG    = TP / max(1, TP+FN);
    m.precisionBG = TN / max(1, TN+FN);
    m.recallBG    = TN / max(1, TN+FP);
    m.f1FG = 2*m.precisionFG*m.recallFG / max(eps, m.precisionFG + m.recallFG);
    m.f1BG = 2*m.precisionBG*m.recallBG / max(eps, m.precisionBG + m.recallBG);
end


function printBest(name, best)
    m = best.metrics;
    fprintf('%-6s %8.2f %8.2f %8.2f %8.4f %8.3f %8.3f %8.3f %8.3f %8.3f\n', ...
        name, best.thresh, best.minFG, best.minBG, ...
        m.accuracy, m.precisionFG, m.recallFG, m.f1FG, m.f1BG, m.macroF1);
end


function writeTunedCSV(best, audioName, ~, path)
    segs = best.segs;
    fid = fopen(path, 'w');
    fprintf(fid, 'Audiofile,start,end,class\n');
    for i = 1:size(segs,1)
        if segs(i,3) == 1, cls = 'foreground'; else, cls = 'background'; end
        fprintf(fid, '%s,%.3f,%.3f,%s\n', audioName, segs(i,1), segs(i,2), cls);
    end
    fclose(fid);
end