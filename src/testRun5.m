% runStep5_aug.m — Apply augmented models to test file
clear; clc;
S = load('models_aug.mat');
models = S.results;
scaler = S.scaler;

testFile = 'C:\Users\anton\Music\VAD_project\data\test\S01_U04.CH4.wav';

tic;
[predKNN, predMLP, frameTimes] = applyToTest(testFile, models, scaler, struct());
toc;

save('rawPredictions_aug.mat', 'predKNN', 'predMLP', 'frameTimes', '-v7.3');
fprintf('Saved rawPredictions_aug.mat\n');