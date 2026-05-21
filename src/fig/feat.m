% makeFigure_features.m — Figure for Section 3: feature space visualization

clear; clc;
load('trainingSet.mat','X','y');

outDir = 'C:\Users\anton\Music\VAD_project\results\figures';
if ~exist(outDir,'dir'), mkdir(outDir); end

% Subsample for plotting (10000 points per class)
rng(0);
idxFG = find(y==1); idxBG = find(y==0);
idxFG = idxFG(randperm(length(idxFG), min(10000, length(idxFG))));
idxBG = idxBG(randperm(length(idxBG), min(10000, length(idxBG))));

% Pick two informative features: logE (col 14) and MFCC1 (col 2)
fA = 14; fB = 2;
labelA = 'log Energy (standardized)';
labelB = 'MFCC1 (standardized)';

figure('Position',[100 100 700 550],'Color','w');
hold on;
scatter(X(idxBG,fA), X(idxBG,fB), 4, [0.30 0.45 0.75], 'filled', ...
        'MarkerFaceAlpha', 0.25);
scatter(X(idxFG,fA), X(idxFG,fB), 4, [0.85 0.30 0.30], 'filled', ...
        'MarkerFaceAlpha', 0.25);
xlabel(labelA); ylabel(labelB);
title('Κατανομή χαρακτηριστικών logE vs MFCC1 — σύνολο εκπαίδευσης');
legend({'Υπόβαθρο (BG)','Ομιλία (FG)'},'Location','best');
grid on; box on;
saveas(gcf, fullfile(outDir,'fig3_features_scatter.png'));
fprintf('Saved fig3_features_scatter.png\n');