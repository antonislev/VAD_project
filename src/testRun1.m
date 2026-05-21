% testRun.m — quick test of extractFeatures

clear; clc;

params.sr = 16000;
testFile = 'C:\Users\anton\Music\VAD_project\data\train\speech\librivox\speech-librivox-0000.wav';

[F, t] = extractFeatures(testFile, params);

fprintf('Feature matrix: %d frames x %d features\n', size(F,1), size(F,2));
fprintf('Duration covered: %.2f s\n', t(end));
fprintf('First feature row:\n');
disp(F(1,:));