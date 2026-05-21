% runStep3.m — Build the training set (larger, more balanced)

clear; clc;

speechDir = 'C:\Users\anton\Music\VAD_project\data\train\speech';
noiseDir  = 'C:\Users\anton\Music\VAD_project\data\train\noise';

params.nSpeechFiles     = 30;        % was 20
params.nNoiseFiles      = 150;       % was 60
params.speechSecPerFile = 60;
params.noiseSecPerFile  = Inf;
params.seed             = 1;

tic;
[X, y, scaler, fileList] = buildTrainingSet(speechDir, noiseDir, params);
toc

save('trainingSet.mat', 'X', 'y', 'scaler', 'fileList', '-v7.3');

fprintf('\nSaved trainingSet.mat\n');
fprintf('Class balance: %.1f%% foreground, %.1f%% background\n', ...
    100*mean(y==1), 100*mean(y==0));% runStep3.m — Build the training set (larger, more balanced)

clear; clc;

speechDir = 'C:\Users\anton\Music\VAD_project\data\train\speech';
noiseDir  = 'C:\Users\anton\Music\VAD_project\data\train\noise';

params.nSpeechFiles     = 30;        % was 20
params.nNoiseFiles      = 150;       % was 60
params.speechSecPerFile = 60;
params.noiseSecPerFile  = Inf;
params.seed             = 1;

tic;
[X, y, scaler, fileList] = buildTrainingSet(speechDir, noiseDir, params);
toc

save('trainingSet.mat', 'X', 'y', 'scaler', 'fileList', '-v7.3');

fprintf('\nSaved trainingSet.mat\n');
fprintf('Class balance: %.1f%% foreground, %.1f%% background\n', ...
    100*mean(y==1), 100*mean(y==0));