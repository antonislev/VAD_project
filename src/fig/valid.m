% makeFigure_validation.m — Figures for Section 4

clear; clc;
load('models.mat','results');

outDir = 'C:\Users\anton\Music\VAD_project\results\figures';
if ~exist(outDir,'dir'), mkdir(outDir); end

% --- Figure 4.1: k vs accuracy ---
kAccs = results.knnKAccs;
figure('Position',[100 100 600 380],'Color','w');
plot(kAccs(:,1), kAccs(:,2), 'o-', 'LineWidth', 1.8, 'MarkerSize', 8, ...
     'MarkerFaceColor',[0.30 0.45 0.75]);
xlabel('k (αριθμός γειτόνων)'); ylabel('Validation accuracy');
title('Επιλογή k για τον k-NN (50.000 καρέ)');
grid on; box on;
ylim([0.89 0.92]);
[~,bestI] = max(kAccs(:,2));
hold on;
plot(kAccs(bestI,1), kAccs(bestI,2), 'rs', 'MarkerSize', 14, 'LineWidth', 2);
text(kAccs(bestI,1)+0.5, kAccs(bestI,2), sprintf(' k* = %d', kAccs(bestI,1)));
saveas(gcf, fullfile(outDir,'fig4_knn_ksweep.png'));
fprintf('Saved fig4_knn_ksweep.png\n');

% --- Figure 4.2: Side-by-side bar chart of metrics ---
mKNN = results.knnMetrics; mMLP = results.mlpMetrics;
metrics = [mKNN.accuracy mMLP.accuracy;
           mKNN.precisionFG mMLP.precisionFG;
           mKNN.recallFG mMLP.recallFG;
           mKNN.f1FG mMLP.f1FG];
figure('Position',[100 100 720 420],'Color','w');
bar(metrics, 'grouped'); ylim([0.85 1.0]);
set(gca,'XTickLabel',{'Accuracy','Precision_{FG}','Recall_{FG}','F1_{FG}'});
ylabel('Τιμή μετρικής');
legend({'k-NN (k=3)','MLP [64,32]'},'Location','south');
title('Σύγκριση ταξινομητών — σύνολο επικύρωσης');
grid on; box on;
saveas(gcf, fullfile(outDir,'fig4_metrics_bar.png'));
fprintf('Saved fig4_metrics_bar.png\n');