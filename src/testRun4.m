% runStep4_aug.m — Train classifiers on augmented data
clear; clc;
load('trainingSet_aug.mat', 'X', 'y', 'scaler', 'fileList');
fprintf('Loaded augmented training set: %d frames x %d features\n', size(X,1), size(X,2));

params.valFrac      = 0.2;
params.seed         = 1;
params.kValues      = [1 3 5 7 11 15 21];
params.mlpLayers    = [64 32];
params.mlpMaxEpochs = 100;

tic;
results = trainClassifiers(X, y, params);
toc;

save('models_aug.mat', 'results', 'scaler', '-v7.3');
fprintf('Saved models_aug.mat\n');