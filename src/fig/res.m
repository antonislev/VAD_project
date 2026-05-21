% makeFigure_results.m — Figures for Section 7

clear; clc;
outDir = 'C:\Users\anton\Music\VAD_project\results\figures';
if ~exist(outDir,'dir'), mkdir(outDir); end

% --- Figure 7.2: GT vs k-NN_final vs MLP_final on a 2-minute window ---
load('rawPredictions.mat','frameTimes');
load(fullfile('C:\Users\anton\Music\VAD_project\results','evalResults.mat'),'results');
S_aug  = load(fullfile('C:\Users\anton\Music\VAD_project\results','tunedResults_aug.mat'));
S_orig = load(fullfile('C:\Users\anton\Music\VAD_project\results','tunedResults.mat'));

yTrue   = results.yTrue;
yKNN    = S_aug.tuned.knn.smoothPred;   % Final k-NN (augmented)
yMLP    = S_orig.tuned.mlp.smoothPred;  % Final MLP (original)

tStart = 1800; tEnd = 1920;  % 30:00–32:00
mask = frameTimes >= tStart & frameTimes <= tEnd;

figure('Position',[100 100 1200 380],'Color','w');
hold on;
plot(frameTimes(mask), yTrue(mask) + 2,  'k-', 'LineWidth', 1.5);
plot(frameTimes(mask), yKNN(mask)  + 1,  'b-', 'LineWidth', 1.2);
plot(frameTimes(mask), yMLP(mask)  + 0,  'r-', 'LineWidth', 1.2);
yticks([0.5 1.5 2.5]);
yticklabels({'MLP (final)','k-NN (final)','Ground Truth'});
xlabel('Χρόνος (s)'); ylim([-0.3 3.3]); grid on;
xlim([tStart tEnd]);
title('Σύγκριση τελικού συστήματος με ground truth (2 λεπτά)');
saveas(gcf, fullfile(outDir,'fig7_final_comparison.png'));
fprintf('Saved fig7_final_comparison.png\n');