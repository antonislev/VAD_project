% makeFigure_postProcessing.m — Figure for Section 5

clear; clc;
load('rawPredictions.mat',    'predKNN','frameTimes');
load('smoothedPredictions.mat','smoothKNN');

outDir = 'C:\Users\anton\Music\VAD_project\results\figures';
if ~exist(outDir,'dir'), mkdir(outDir); end

% Window: 60 seconds somewhere in the middle of the file
tStart = 1800; tEnd = 1860;
mask = frameTimes >= tStart & frameTimes <= tEnd;

figure('Position',[100 100 1100 450],'Color','w');
subplot(2,1,1);
plot(frameTimes(mask), predKNN(mask), 'b-', 'LineWidth', 0.6);
ylim([-0.2 1.3]); xlim([tStart tEnd]); grid on;
title('Ωμή έξοδος ταξινομητή k-NN (raw predictions)');
xlabel('Χρόνος (s)'); ylabel('Κλάση');
yticks([0 1]); yticklabels({'BG','FG'});

subplot(2,1,2);
plot(frameTimes(mask), smoothKNN(mask), 'r-', 'LineWidth', 1.5);
ylim([-0.2 1.3]); xlim([tStart tEnd]); grid on;
title('Μετά από μετα-επεξεργασία (median filter + min-duration)');
xlabel('Χρόνος (s)'); ylabel('Κλάση');
yticks([0 1]); yticklabels({'BG','FG'});

saveas(gcf, fullfile(outDir,'fig5_postprocessing.png'));
fprintf('Saved fig5_postprocessing.png\n');