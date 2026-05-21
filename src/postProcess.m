function [labelsSmoothed, segments] = postProcess(rawLabels, frameTimes, params)
% POSTPROCESS Smooth raw frame-level predictions and produce segment list.
%
%   [labelsSmoothed, segments] = postProcess(rawLabels, frameTimes, params)
%
%   Inputs:
%     rawLabels   - [N x 1] binary labels (1=foreground, 0=background)
%     frameTimes  - [N x 1] frame center times (seconds)
%     params      - struct, optional fields:
%                     .medianWin   median filter window in FRAMES (default 11 = 110 ms)
%                     .minFGsec    min foreground segment duration (default 0.20)
%                     .minBGsec    min background segment duration (default 0.10)
%
%   Outputs:
%     labelsSmoothed - [N x 1] smoothed binary labels
%     segments       - [M x 3] matrix: [start_sec, end_sec, classID]
%                       classID: 1 = foreground, 0 = background

    if nargin < 3, params = struct(); end
    if ~isfield(params,'medianWin'), params.medianWin = 11;   end
    if ~isfield(params,'minFGsec'),  params.minFGsec  = 0.20; end
    if ~isfield(params,'minBGsec'),  params.minBGsec  = 0.10; end

    rawLabels = double(rawLabels(:));
    frameTimes = frameTimes(:);

    % ---- 1) Median filter ----
    L = medfilt1(rawLabels, params.medianWin, 'truncate');
    L = double(L >= 0.5);

    % ---- 2) Convert to segments (run-length encoding) ----
    segs = runsToSegments(L, frameTimes);

    % ---- 3) Minimum-duration constraint (fast single-pass version) ----
    % Pass A: drop short FG segments (they become BG)
    segs = enforceMinDurationFast(segs, params.minFGsec, 1);
    % Pass B: drop short BG segments (they become FG)
    segs = enforceMinDurationFast(segs, params.minBGsec, 0);
    % Pass C: a final FG pass in case Pass B re-introduced sub-threshold FG
    segs = enforceMinDurationFast(segs, params.minFGsec, 1);

    % ---- 4) Rebuild smoothed frame labels from final segments ----
    labelsSmoothed = zeros(size(rawLabels));
    for i = 1:size(segs,1)
        mask = frameTimes >= segs(i,1) & frameTimes < segs(i,2);
        labelsSmoothed(mask) = segs(i,3);
    end

    segments = segs;
end


% =========================================================================
% Helper: convert binary frame labels to segment list (vectorized)
% =========================================================================
function segs = runsToSegments(L, t)
    N = length(L);
    if N == 0, segs = zeros(0,3); return; end

    % Indices where the label changes; start indices of each run
    startIdx = [1; find(diff(L) ~= 0) + 1];
    endIdx   = [startIdx(2:end) - 1; N];

    % Estimate hop from the time vector (constant in our case)
    if N > 1, hop = t(2) - t(1); else, hop = 0.01; end

    starts  = t(startIdx);
    ends    = zeros(length(endIdx),1);
    afterIdx = endIdx + 1;
    inside  = afterIdx <= N;
    ends(inside)  = t(afterIdx(inside));
    ends(~inside) = t(endIdx(~inside)) + hop;

    classes = L(startIdx);
    segs = [starts, ends, classes];
end


% =========================================================================
% Helper: single-pass minimum-duration enforcement
%
% Strategy:
%   1. Flip every too-short segment of `targetClass` to the OTHER class.
%   2. Coalesce consecutive same-class segments in one pass.
% This is O(N) instead of O(N^2).
% =========================================================================
function segs = enforceMinDurationFast(segs, minDur, targetClass)
    if isempty(segs), return; end

    durations = segs(:,2) - segs(:,1);
    tooShort  = (segs(:,3) == targetClass) & (durations < minDur);
    segs(tooShort, 3) = 1 - targetClass;     % flip to the other class

    segs = coalesceFast(segs);
end


% =========================================================================
% Helper: coalesce consecutive same-class segments (vectorized)
% =========================================================================
function segs = coalesceFast(segs)
    if size(segs,1) <= 1, return; end

    classes = segs(:,3);
    % Mark boundaries between different classes
    isNewRun = [true; diff(classes) ~= 0];
    runStartIdx = find(isNewRun);
    runEndIdx   = [runStartIdx(2:end) - 1; size(segs,1)];

    nRuns = length(runStartIdx);
    out = zeros(nRuns, 3);
    out(:,1) = segs(runStartIdx, 1);     % start of first segment in run
    out(:,2) = segs(runEndIdx,   2);     % end of last segment in run
    out(:,3) = segs(runStartIdx, 3);     % class

    segs = out;
end