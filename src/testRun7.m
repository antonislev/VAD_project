% runStep7b_aug.m — Tune & evaluate on augmented models
clear; clc;
S1 = load('models_aug.mat');
S2 = load('rawPredictions_aug.mat');
S3 = load(fullfile('C:\Users\anton\Music\VAD_project\results','evalResults.mat'));
models     = S1.results;
scaler     = S1.scaler;
frameTimes = S2.frameTimes;
yTrue      = S3.results.yTrue;

testFile = 'C:\Users\anton\Music\VAD_project\data\test\S01_U04.CH4.wav';
fprintf('Re-extracting test features...\n');
tic;
[Xraw, ~] = extractFeatures(testFile, struct());
toc;
testFeaturesNorm = (Xraw - scaler.mu) ./ scaler.sigma;

audioName = 'S01_U04.CH4';
outDir    = 'C:\Users\anton\Music\VAD_project\results';

tic;
tuned = tuneAndEvaluate(models, scaler, frameTimes, yTrue, ...
                        testFeaturesNorm, audioName, outDir);
toc;

save(fullfile(outDir,'tunedResults_aug.mat'),'tuned','-v7.3');
fprintf('Saved tunedResults_aug.mat\n');