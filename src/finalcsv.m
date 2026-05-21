% finalizeCSVs.m — Write all CSV variants with clear filenames

clear; clc;

resDir = 'C:\Users\anton\Music\VAD_project\results';
audioName = 'S01_U04.CH4';

% Load both tuned result sets
% We saved both with the same filename so we need to be careful.
% Option A: rerun is annoying. Instead let's just rename what we have
% and regenerate the original one.

% Load augmented tuned results (currently on disk)
S_aug = load(fullfile(resDir,'tunedResults_aug.mat'));
tunedAug = S_aug.tuned;

% Write augmented CSVs with clear names
writeSegs(fullfile(resDir,'segments_knn_augmented.csv'), audioName, tunedAug.knn.segs);
writeSegs(fullfile(resDir,'segments_mlp_augmented.csv'), audioName, tunedAug.mlp.segs);
fprintf('Wrote augmented CSVs.\n');

% Load original tuned results
S_orig = load(fullfile(resDir,'tunedResults.mat'));
tunedOrig = S_orig.tuned;

writeSegs(fullfile(resDir,'segments_knn_original.csv'), audioName, tunedOrig.knn.segs);
writeSegs(fullfile(resDir,'segments_mlp_original.csv'), audioName, tunedOrig.mlp.segs);
fprintf('Wrote original CSVs.\n');

% Write the FINAL chosen versions (what we submit)
writeSegs(fullfile(resDir,'segments_knn_FINAL.csv'), audioName, tunedAug.knn.segs);
writeSegs(fullfile(resDir,'segments_mlp_FINAL.csv'), audioName, tunedOrig.mlp.segs);
fprintf('\nFinal submission CSVs:\n');
fprintf('  segments_knn_FINAL.csv  (from augmented k-NN, macroF1=0.596)\n');
fprintf('  segments_mlp_FINAL.csv  (from original  MLP,  macroF1=0.567)\n');


function writeSegs(path, audioName, segs)
    fid = fopen(path, 'w');
    fprintf(fid, 'Audiofile,start,end,class\n');
    for i = 1:size(segs,1)
        if segs(i,3) == 1, cls='foreground'; else, cls='background'; end
        fprintf(fid, '%s,%.3f,%.3f,%s\n', audioName, segs(i,1), segs(i,2), cls);
    end
    fclose(fid);
end