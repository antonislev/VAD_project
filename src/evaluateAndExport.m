function results = evaluateAndExport(jsonFile, audioName, frameTimes, ...
                                     rawKNN, smoothKNN, segsKNN, ...
                                     rawMLP, smoothMLP, segsMLP, outDir)
% EVALUATEANDEXPORT Evaluate predictions vs JSON ground truth and write CSVs.

    if ~exist(outDir,'dir'), mkdir(outDir); end

    % ---- 1) Parse JSON and build ground-truth speech intervals ----
    fprintf('Parsing %s ...\n', jsonFile);
    raw = fileread(jsonFile);
    data = jsondecode(raw);

    speechIntervals = zeros(numel(data), 2);
    for i = 1:numel(data)
        if iscell(data)
            entry = data{i};
        else
            entry = data(i);
        end
        speechIntervals(i,1) = hmsToSeconds(entry.start_time);
        speechIntervals(i,2) = hmsToSeconds(entry.end_time);
    end
    fprintf('  Loaded %d utterances from JSON\n', size(speechIntervals,1));

    % ---- 2) Take union of overlapping intervals ----
    speechUnion = unionIntervals(speechIntervals);
    fprintf('  After taking union: %d non-overlapping speech intervals\n', size(speechUnion,1));
    totalSpeech = sum(speechUnion(:,2) - speechUnion(:,1));
    fprintf('  Total speech time: %.1f s (%.1f%% of %.1f s file)\n', ...
            totalSpeech, 100*totalSpeech/frameTimes(end), frameTimes(end));

    % ---- 3) Build frame-level ground-truth labels ----
    yTrue = intervalsToFrameLabels(speechUnion, frameTimes);

    % ---- 4) Evaluate all four prediction sets ----
    fprintf('\n=== Evaluation against ground truth ===\n');
    fprintf('%-18s %8s %8s %8s %8s %8s\n', ...
        'Model','acc','P_fg','R_fg','F1_fg','F1_bg');

    mKNN_raw    = computeMetrics(yTrue, rawKNN);
    mKNN_smooth = computeMetrics(yTrue, smoothKNN);
    mMLP_raw    = computeMetrics(yTrue, rawMLP);
    mMLP_smooth = computeMetrics(yTrue, smoothMLP);

    printRow('k-NN (raw)',     mKNN_raw);
    printRow('k-NN (smoothed)',mKNN_smooth);
    printRow('MLP  (raw)',     mMLP_raw);
    printRow('MLP  (smoothed)',mMLP_smooth);

    fprintf('\nConfusion matrices [rows=true, cols=pred; row 1=BG, row 2=FG]:\n');
    disp('k-NN smoothed:'); disp(mKNN_smooth.confMat);
    disp('MLP smoothed:');  disp(mMLP_smooth.confMat);

    % ---- 5) Write CSV files ----
    csvKNN = fullfile(outDir, 'segments_knn.csv');
    csvMLP = fullfile(outDir, 'segments_mlp.csv');
    writeSegmentsCSV(csvKNN, audioName, segsKNN);
    writeSegmentsCSV(csvMLP, audioName, segsMLP);
    fprintf('\nWrote %s\nWrote %s\n', csvKNN, csvMLP);

    % ---- 6) Visualization: a 2-minute window from the middle of the file ----
    tStart = 600;                       % 10 minutes in
    tEnd   = tStart + 120;              % 2 minutes
    plotComparison(frameTimes, yTrue, smoothKNN, smoothMLP, tStart, tEnd, ...
                   fullfile(outDir, 'comparison.png'));

    % ---- 7) Return everything ----
    results.yTrue       = yTrue;
    results.speechUnion = speechUnion;
    results.mKNN_raw    = mKNN_raw;
    results.mKNN_smooth = mKNN_smooth;
    results.mMLP_raw    = mMLP_raw;
    results.mMLP_smooth = mMLP_smooth;
end


% =========================================================================
% Helpers
% =========================================================================

function s = hmsToSeconds(str)
    % "HH:MM:SS.ss" -> seconds
    parts = sscanf(str, '%d:%d:%f');
    s = parts(1)*3600 + parts(2)*60 + parts(3);
end


function u = unionIntervals(I)
    % Take the union of possibly overlapping [start end] intervals.
    if isempty(I), u = zeros(0,2); return; end
    I = sortrows(I, 1);
    u = I(1,:);
    for i = 2:size(I,1)
        if I(i,1) <= u(end,2)            % overlap or touch
            u(end,2) = max(u(end,2), I(i,2));
        else
            u(end+1,:) = I(i,:); %#ok<AGROW>
        end
    end
end


function y = intervalsToFrameLabels(intervals, frameTimes)
    % For each frame, label 1 if its center time falls inside any interval.
    y = zeros(length(frameTimes), 1);
    for i = 1:size(intervals,1)
        mask = frameTimes >= intervals(i,1) & frameTimes < intervals(i,2);
        y(mask) = 1;
    end
end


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


function printRow(name, m)
    fprintf('%-18s %8.4f %8.3f %8.3f %8.3f %8.3f\n', ...
        name, m.accuracy, m.precisionFG, m.recallFG, m.f1FG, m.f1BG);
end


function writeSegmentsCSV(path, audioName, segs)
    fid = fopen(path, 'w');
    fprintf(fid, 'Audiofile,start,end,class\n');
    for i = 1:size(segs,1)
        if segs(i,3) == 1
            cls = 'foreground';
        else
            cls = 'background';
        end
        fprintf(fid, '%s,%.3f,%.3f,%s\n', audioName, segs(i,1), segs(i,2), cls);
    end
    fclose(fid);
end


function plotComparison(t, yTrue, yKNN, yMLP, tStart, tEnd, savePath)
    mask = t >= tStart & t <= tEnd;
    figure('Name','Ground truth vs predictions','Position',[100 100 1200 500]);
    hold on;
    plot(t(mask), yTrue(mask) + 2,  'k-', 'LineWidth', 1.5);
    plot(t(mask), yKNN(mask)  + 1,  'b-', 'LineWidth', 1.2);
    plot(t(mask), yMLP(mask)  + 0,  'r-', 'LineWidth', 1.2);
    yticks([0.5 1.5 2.5]);
    yticklabels({'MLP','k-NN','Ground truth'});
    xlabel('Time (s)'); ylim([-0.3 3.3]); grid on;
    title(sprintf('VAD comparison, t=%d–%d s (1=foreground)', tStart, tEnd));
    if nargin >= 7 && ~isempty(savePath)
        saveas(gcf, savePath);
    end
end