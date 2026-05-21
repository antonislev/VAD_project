% makeFigure_groundTruth.m — Figure for Section 2: GT overlay on waveform

clear; clc;
testFile = 'C:\Users\anton\Music\VAD_project\data\test\S01_U04.CH4.wav';
outDir   = 'C:\Users\anton\Music\VAD_project\results\figures';
if ~exist(outDir,'dir'), mkdir(outDir); end

% Load just a representative 5-minute slice (e.g., minutes 30–35) for visualization
tStart = 1800;  tEnd = 2100;
info = audioinfo(testFile);
fs   = info.SampleRate;
[x, ~] = audioread(testFile, [tStart*fs+1, tEnd*fs]);
t = tStart + (0:length(x)-1)/fs;

% Load GT speech intervals
S = load(fullfile('C:\Users\anton\Music\VAD_project\results','evalResults.mat'));
intervals = S.results.speechUnion;
mask = intervals(:,2) >= tStart & intervals(:,1) <= tEnd;
intervals = intervals(mask,:);

figure('Position',[100 100 1200 350],'Color','w');
hold on;
% Shade speech regions
yMax = 1.05*max(abs(x));
for i = 1:size(intervals,1)
    a = max(intervals(i,1), tStart);
    b = min(intervals(i,2), tEnd);
    patch([a b b a], [-yMax -yMax yMax yMax], [1 0.85 0.85], ...
          'EdgeColor','none','HandleVisibility','off');
end
plot(t, x, 'k-', 'LineWidth', 0.3);
xlim([tStart tEnd]); ylim([-yMax yMax]);
xlabel('Χρόνος (s)'); ylabel('Πλάτος');
title('Κυματομορφή S01\_U04.CH4.wav (5 λεπτά) με υπερτεθειμένα διαστήματα ομιλίας από JSON');
grid on; box on;
saveas(gcf, fullfile(outDir,'fig2_groundtruth_overlay.png'));
fprintf('Saved fig2_groundtruth_overlay.png\n');