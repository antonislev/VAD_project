% runStep6.m — Post-processing

clear; clc;

load('rawPredictions.mat', 'predKNN', 'predMLP', 'frameTimes');

params.medianWin = 11;     % 110 ms
params.minFGsec  = 0.20;   % 200 ms minimum speech segment
params.minBGsec  = 0.10;   % 100 ms minimum background segment

fprintf('=== Post-processing k-NN ===\n');
[smoothKNN, segsKNN] = postProcess(predKNN, frameTimes, params);
fprintf('Raw FG fraction:    %.1f%%\n', 100*mean(predKNN==1));
fprintf('Smooth FG fraction: %.1f%%\n', 100*mean(smoothKNN==1));
fprintf('Number of segments: %d\n', size(segsKNN,1));

fprintf('\n=== Post-processing MLP ===\n');
[smoothMLP, segsMLP] = postProcess(predMLP, frameTimes, params);
fprintf('Raw FG fraction:    %.1f%%\n', 100*mean(predMLP==1));
fprintf('Smooth FG fraction: %.1f%%\n', 100*mean(smoothMLP==1));
fprintf('Number of segments: %d\n', size(segsMLP,1));

save('smoothedPredictions.mat', ...
    'smoothKNN', 'segsKNN', 'smoothMLP', 'segsMLP', 'frameTimes', '-v7.3');
fprintf('\nSaved smoothedPredictions.mat\n');

% Visualization — first 60 seconds
figure('Name','Raw vs smoothed (first 60s)','Position',[100 100 1100 500]);
mask = frameTimes <= 60;
subplot(2,1,1);
plot(frameTimes(mask), predKNN(mask), 'b-'); hold on;
plot(frameTimes(mask), smoothKNN(mask) + 0.05, 'r-', 'LineWidth', 1.5);
ylim([-0.2 1.3]); grid on;
title('k-NN  —  raw (blue) vs smoothed (red, offset)');
xlabel('Time (s)'); ylabel('Class');
subplot(2,1,2);
plot(frameTimes(mask), predMLP(mask), 'b-'); hold on;
plot(frameTimes(mask), smoothMLP(mask) + 0.05, 'r-', 'LineWidth', 1.5);
ylim([-0.2 1.3]); grid on;
title('MLP  —  raw (blue) vs smoothed (red, offset)');
xlabel('Time (s)'); ylabel('Class');