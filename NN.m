%% Neural Networks Course Project

clear; clc; close all;
rng(1);  % reproducible

%% -------------------- USER SETTINGS --------------------
cfg.rotAnglesDeg   = [-6 0 6];          % small rotations to simulate font variants
cfg.noiseLevels    = [0.10 0.30 0.50];  % required noise sweep
cfg.noiseForReq1   = 0.10;              % required noisy(10%) accuracy in part (1)

cfg.maxEpochP      = 200;               % perceptron epochs
cfg.maxEpochD      = 250;               % delta epochs (for training runs)
cfg.maxEpochDPlot  = 100;               % delta error plot length

cfg.etaP_main      = 0.20;              % main perceptron learning rate
cfg.etaD_main      = 0.08;              % main delta learning rate

cfg.etaListP       = [0.05 0.10 0.20 0.40];  % learning-rate sweep (perceptron)
cfg.etaListD       = [0.02 0.05 0.08 0.12];  % learning-rate sweep (delta)

cfg.showFigures    = true;              % part (5)
cfg.showPerClass   = 3;                 % 3 samples per class (since 3 rotations)
cfg.showMaxSamples = 24;                % SHOW_sONLY 24 SAMPLES (8 classes * 3 variants)

%% -------------------- 0) DEFINE 12 CLASSES + BASE BINARY PATTERNS --------------------
classNames = {'A','B','C','D','E','F','G','H','I','J','K','L'};
C = numel(classNames);

base = cell(C,1);

base{1}  = logical([0 0 1 1 1 1 0 0;
                    0 1 1 0 0 1 1 0;
                    1 1 0 0 0 0 1 1;
                    1 1 1 1 1 1 1 1;
                    1 1 0 0 0 0 1 1;
                    1 1 0 0 0 0 1 1;
                    1 1 0 0 0 0 1 1;
                    0 0 0 0 0 0 0 0]);

base{2}  = logical([1 1 1 1 1 0 0 0;
                    1 1 0 0 0 1 1 0;
                    1 1 0 0 0 1 1 0;
                    1 1 1 1 1 0 0 0;
                    1 1 0 0 0 1 1 0;
                    1 1 0 0 0 1 1 0;
                    1 1 1 1 1 0 0 0;
                    0 0 0 0 0 0 0 0]);

base{3}  = logical([0 1 1 1 1 1 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    0 1 1 1 1 1 0 0;
                    0 0 0 0 0 0 0 0]);

base{4}  = logical([1 1 1 1 1 0 0 0;
                    1 1 0 0 0 1 1 0;
                    1 1 0 0 0 0 1 1;
                    1 1 0 0 0 0 1 1;
                    1 1 0 0 0 0 1 1;
                    1 1 0 0 0 0 1 1;
                    1 1 1 1 1 0 0 0;
                    0 0 0 0 0 0 0 0]);

base{5}  = logical([1 1 1 1 1 1 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 1 1 1 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 1 1 1 1 0 0;
                    0 0 0 0 0 0 0 0]);

base{6}  = logical([1 1 1 1 1 1 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 1 1 1 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    0 0 0 0 0 0 0 0]);

base{7}  = logical([0 1 1 1 1 1 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 1 1 1 0;
                    1 1 0 0 0 0 1 1;
                    1 1 0 0 0 0 1 1;
                    0 1 1 1 1 1 0 0;
                    0 0 0 0 0 0 0 0]);

base{8}  = logical([1 1 0 0 0 0 1 1;
                    1 1 0 0 0 0 1 1;
                    1 1 0 0 0 0 1 1;
                    1 1 1 1 1 1 1 1;
                    1 1 0 0 0 0 1 1;
                    1 1 0 0 0 0 1 1;
                    1 1 0 0 0 0 1 1;
                    0 0 0 0 0 0 0 0]);

base{9}  = logical([0 1 1 1 1 1 0 0;
                    0 0 1 1 0 0 0 0;
                    0 0 1 1 0 0 0 0;
                    0 0 1 1 0 0 0 0;
                    0 0 1 1 0 0 0 0;
                    0 0 1 1 0 0 0 0;
                    0 1 1 1 1 1 0 0;
                    0 0 0 0 0 0 0 0]);

base{10} = logical([0 0 1 1 1 1 1 0;
                    0 0 0 0 1 1 0 0;
                    0 0 0 0 1 1 0 0;
                    0 0 0 0 1 1 0 0;
                    1 1 0 0 1 1 0 0;
                    1 1 0 0 1 1 0 0;
                    0 1 1 1 1 0 0 0;
                    0 0 0 0 0 0 0 0]);

base{11} = logical([1 1 0 0 0 1 1 0;
                    1 1 0 0 1 1 0 0;
                    1 1 0 1 1 0 0 0;
                    1 1 1 1 0 0 0 0;
                    1 1 0 1 1 0 0 0;
                    1 1 0 0 1 1 0 0;
                    1 1 0 0 0 1 1 0;
                    0 0 0 0 0 0 0 0]);

base{12} = logical([1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 0 0 0 0 0 0;
                    1 1 1 1 1 1 0 0;
                    0 0 0 0 0 0 0 0]);

assert_all_same_size(base);

%% -------------------- 1) BUILD CLEAN DATASET --------------------
[imgs_clean, X_clean, T_clean, y_clean] = build_dataset_from_patterns(base, cfg.rotAnglesDeg);

fprintf('Dataset built: %d classes, %d samples, %d features per sample.\n', ...
    C, numel(y_clean), size(X_clean,1));

%% -------------------- (1) REQUIRED PRINT: CLEAN + NOISY(10%) TRAINING ACCURACY --------------------
% Train on CLEAN
P_clean = train_perceptron_hard(X_clean, T_clean, cfg.etaP_main, cfg.maxEpochP);
D_clean = train_delta_sigmoid(X_clean, T_clean, cfg.etaD_main, cfg.maxEpochD);

accP_clean = 100 * mean(predict_from_net(P_clean.W, P_clean.b, X_clean) == y_clean);
accD_clean = 100 * mean(predict_from_sigmoid(D_clean.W, D_clean.b, X_clean) == y_clean);

% Train on NOISY(10%)
[imgs_10, X_10, T_10, y_10] = make_noisy_copy(imgs_clean, y_clean, cfg.noiseForReq1);

P_10 = train_perceptron_hard(X_10, T_10, cfg.etaP_main, cfg.maxEpochP);
D_10 = train_delta_sigmoid(X_10, T_10, cfg.etaD_main, cfg.maxEpochD);

accP_10 = 100 * mean(predict_from_net(P_10.W, P_10.b, X_10) == y_10);
accD_10 = 100 * mean(predict_from_sigmoid(D_10.W, D_10.b, X_10) == y_10);

fprintf('\n');
fprintf('Perceptron Training Accuracy (clean): %.2f%%\n', accP_clean);
fprintf('Delta Rule Training Accuracy (clean): %.2f%%\n', accD_clean);
fprintf('Perceptron Training Accuracy (noisy, 10%%): %.2f%%\n', accP_10);
fprintf('Delta Rule Training Accuracy (noisy, 10%%): %.2f%%\n', accD_10);

%% -------------------- (2) NOISE SWEEP: 10%, 30%, 50% --------------------
accP_noise = zeros(size(cfg.noiseLevels));
accD_noise = zeros(size(cfg.noiseLevels));

fprintf('\nNoise sweep (training on noisy sets)\n');
for k = 1:numel(cfg.noiseLevels)
    nl = cfg.noiseLevels(k);

    [~, Xn, Tn, yn] = make_noisy_copy(imgs_clean, y_clean, nl);

    Pn = train_perceptron_hard(Xn, Tn, cfg.etaP_main, cfg.maxEpochP);
    Dn = train_delta_sigmoid(Xn, Tn, cfg.etaD_main, cfg.maxEpochD);

    accP_noise(k) = 100 * mean(predict_from_net(Pn.W, Pn.b, Xn) == yn);
    accD_noise(k) = 100 * mean(predict_from_sigmoid(Dn.W, Dn.b, Xn) == yn);

    fprintf('Noise = %2.0f%% | Perceptron Acc = %6.2f%% | Delta Acc = %6.2f%%\n', ...
        100*nl, accP_noise(k), accD_noise(k));
end

fprintf('\nAnalysis (Noise):\n');
fprintf('- Increasing flip-noise corrupts the pixel structure, reducing class separability.\n');
fprintf('- The method with a slower accuracy drop across noise levels is more noise-robust.\n');

%% -------------------- (3) LEARNING RATE SWEEP --------------------
fprintf('\nLearning-rate sweep (Perceptron, CLEAN training)\n');
for i = 1:numel(cfg.etaListP)
    eta = cfg.etaListP(i);
    tmp = train_perceptron_hard(X_clean, T_clean, eta, cfg.maxEpochP);
    acc = 100 * mean(predict_from_net(tmp.W, tmp.b, X_clean) == y_clean);
    fprintf('eta = %.3f -> epochs = %d , acc(clean) = %.2f%%\n', eta, tmp.epochs, acc);
end

fprintf('\nLearning-rate sweep (Delta Rule, CLEAN training)\n');
for i = 1:numel(cfg.etaListD)
    eta = cfg.etaListD(i);
    tmp = train_delta_sigmoid(X_clean, T_clean, eta, cfg.maxEpochD);
    acc = 100 * mean(predict_from_sigmoid(tmp.W, tmp.b, X_clean) == y_clean);
    fprintf('eta = %.3f -> epochs = %d , acc(clean) = %.2f%%\n', eta, tmp.epochs, acc);
end

fprintf('\nAnalysis (Learning rate):\n');
fprintf('- Small eta: stable but slower convergence.\n');
fprintf('- Large eta: faster updates but may oscillate or converge poorly (especially for Delta rule).\n');

%% -------------------- (4) DELTA RULE TOTAL ERROR PER EPOCH (STEP-LIKE, UP TO 100) --------------------
% We record exactly cfg.maxEpochDPlot epochs so the plot goes to 100.

[~, totalErrHist] = train_delta_sigmoid_with_error_trace(X_clean, T_clean, y_clean, cfg.etaD_main, cfg.maxEpochDPlot);

figure('Color','w','Name','Delta Rule Total Error (Misclassification Count)');
plot(1:cfg.maxEpochDPlot, totalErrHist, 'r-x', 'LineWidth', 1.2);
grid on;
xlabel('Number of Iteration (Epoch)');
ylabel('Total error');
title('Delta Rule: Total Error per Epoch (Misclassification Count)');

%% -------------------- (5) OPTIONAL: SHOW OUTPUT LETTERS FOR CLEAN + NOISY 10/30/50 --------------------
if cfg.showFigures

    idxShow = pick_indices_per_class(y_clean, cfg.showPerClass);
    idxShow = idxShow(1:min(cfg.showMaxSamples, numel(idxShow)));
    showN = numel(idxShow);

    yP_clean_all = predict_from_net(P_clean.W, P_clean.b, X_clean);
    yD_clean_all = predict_from_sigmoid(D_clean.W, D_clean.b, X_clean);

    show_samples(imgs_clean(idxShow), y_clean(idxShow), yP_clean_all(idxShow), yD_clean_all(idxShow), ...
        classNames, showN, 'CLEAN');

    for k = 1:numel(cfg.noiseLevels)
        nl = cfg.noiseLevels(k);
        [imgsN, XN, ~, yN] = make_noisy_copy(imgs_clean, y_clean, nl);

        yP = predict_from_net(P_clean.W, P_clean.b, XN);
        yD = predict_from_sigmoid(D_clean.W, D_clean.b, XN);

        tag = sprintf('NOISY (%.0f%%)', 100*nl);
        show_samples(imgsN(idxShow), yN(idxShow), yP(idxShow), yD(idxShow), ...
            classNames, showN, tag);
    end
end

%% ============================ LOCAL FUNCTIONS ============================

function assert_all_same_size(patterns)
sz = size(patterns{1});
for i = 2:numel(patterns)
    if ~isequal(size(patterns{i}), sz)
        error('All base patterns must have the same size.');
    end
end
end

function [imgs, X, T, y] = build_dataset_from_patterns(basePatterns, rotAnglesDeg)
C = numel(basePatterns);
imgs = {};
y = [];

for c = 1:C
    img0 = logical(basePatterns{c});
    for a = rotAnglesDeg(:).'
        img = rotate_binary(img0, a);
        imgs{end+1} = img; %#ok<AGROW>
        y(end+1) = c; %#ok<AGROW>
    end
end

M = numel(imgs);
N = numel(imgs{1});
X = zeros(N, M);
for i = 1:M
    X(:,i) = double(imgs{i}(:));
end

T = zeros(C, M);
for i = 1:M
    T(y(i), i) = 1;
end

y = y(:).';
end

function [imgsN, XN, TN, yN] = make_noisy_copy(imgs, y, noiseFrac)
M = numel(imgs);
imgsN = cell(1, M);
for i = 1:M
    imgsN{i} = flip_noise(imgs{i}, noiseFrac);
end

N = numel(imgsN{1});
XN = zeros(N, M);
for i = 1:M
    XN(:,i) = double(imgsN{i}(:));
end

C = max(y);
TN = zeros(C, M);
for i = 1:M
    TN(y(i), i) = 1;
end

yN = y(:).';
end

function imgN = flip_noise(img, frac)
imgN = logical(img);
K = round(frac * numel(imgN));
if K <= 0
    return;
end
idx = randperm(numel(imgN), K);
imgN(idx) = ~imgN(idx);
end

function imgR = rotate_binary(img, angleDeg)
img = double(img);

if exist('imrotate','file') == 2
    imgR = imrotate(img, angleDeg, 'nearest', 'crop');
else
    imgR = rotate_nn(img, angleDeg);
end

imgR = imgR > 0.5;
end

function out = rotate_nn(img, angleDeg)
[H, W] = size(img);
theta = deg2rad(angleDeg);
cx = (W + 1) / 2;
cy = (H + 1) / 2;

ct = cos(theta);
st = sin(theta);

out = zeros(H, W);
for r = 1:H
    for c = 1:W
        x = c - cx;
        y = r - cy;

        % Inverse mapping for nearest-neighbor rotation
        xr =  ct*x + st*y;
        yr = -st*x + ct*y;

        cs = round(xr + cx);
        rs = round(yr + cy);

        if rs >= 1 && rs <= H && cs >= 1 && cs <= W
            out(r, c) = img(rs, cs);
        end
    end
end
end

function model = train_perceptron_hard(X, T, eta, maxEpochs)

[N, M] = size(X);
C = size(T, 1);

W = zeros(C, N);
b = zeros(C, 1);

for epoch = 1:maxEpochs
    changed = false;

    for i = 1:M
        x = X(:, i);
        t = T(:, i);

        net = W*x + b;
        a = double(net >= 0);     % hardlim
        e = t - a;

        if any(e ~= 0)
            W = W + eta * (e * x');
            b = b + eta * e;
            changed = true;
        end
    end

    if ~changed
        break;
    end
end

model.W = W;
model.b = b;
model.epochs = epoch;
end

function model = train_delta_sigmoid(X, T, eta, maxEpochs)

[N, M] = size(X);
C = size(T, 1);

W = zeros(C, N);
b = zeros(C, 1);

for epoch = 1:maxEpochs
    for i = 1:M
        x = X(:, i);
        t = T(:, i);

        net = W*x + b;
        a = sigmoid(net);

        e = t - a;
        delta = e .* a .* (1 - a);

        W = W + eta * (delta * x');
        b = b + eta * delta;
    end
end

model.W = W;
model.b = b;
model.epochs = maxEpochs;
end

function [model, totalErrHist] = train_delta_sigmoid_with_error_trace(X, T, y, eta, maxEpochs)


[N, M] = size(X);
C = size(T, 1);

W = zeros(C, N);
b = zeros(C, 1);

totalErrHist = zeros(maxEpochs, 1);

for epoch = 1:maxEpochs
    for i = 1:M
        x = X(:, i);
        t = T(:, i);

        net = W*x + b;
        a = sigmoid(net);

        e = t - a;
        delta = e .* a .* (1 - a);

        W = W + eta * (delta * x');
        b = b + eta * delta;
    end

    y_pred = predict_from_sigmoid(W, b, X);
    totalErrHist(epoch) = sum(y_pred ~= y(:).');
end

model.W = W;
model.b = b;
model.epochs = maxEpochs;
end

function a = sigmoid(net)
net = max(min(net, 40), -40); % numerical stability
a = 1 ./ (1 + exp(-net));
end

function y_pred = predict_from_net(W, b, X)
scores = W*X + b;
[~, y_pred] = max(scores, [], 1);
y_pred = y_pred(:).';
end

function y_pred = predict_from_sigmoid(W, b, X)
net = W*X + b;
a = sigmoid(net);
[~, y_pred] = max(a, [], 1);
y_pred = y_pred(:).';
end

function idx = pick_indices_per_class(y, perClass)
% Picks the first "perClass" samples for each class (stable and simple).
classes = unique(y, 'stable');
idx = [];
for c = classes(:).'
    I = find(y == c);
    take = min(perClass, numel(I));
    idx = [idx, I(1:take)]; %#ok<AGROW>
end
end

function show_samples(imgs, y_true, yP, yD, classNames, showN, tagStr)
figure('Color','w','Name',['Output letters - ' tagStr]);
cols = 6;
rows = ceil(showN / cols);

for i = 1:showN
    subplot(rows, cols, i);
    
    imagesc(imgs{i});
    colormap(flipud(gray));  
    axis image off;
    
    t  = classNames{y_true(i)};
    p  = classNames{yP(i)};
    d  = classNames{yD(i)};

    title(sprintf('True: %s\nP: %s , D: %s', t, p, d), 'FontSize', 9);
end

sgtitle(['Output letters - ' tagStr], 'FontWeight', 'bold');
end
