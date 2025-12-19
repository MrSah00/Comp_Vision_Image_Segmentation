%% Watershed segmentation
close all; clear; clc;
I = imread("L06 sunflower.png");
% Convert the image to grayscale
I_g = im2gray(I);

% Finding the gradient of the image
I_grad = imgradient(I_g);
figure; title('Gradient of Image');
imshow(I_grad,[]); % using [] to limit gradients within range

% Mark the foreground object 
SE = strel("disk", 15);
% Removing imperfections with imopen and imclose
Io = imopen(I_g, SE);
Ioc = imclose(Io, SE);
figure; imshow(Ioc); title('Morphology by usual open and close');
% The results do not look that good

% Using opening by reconstruction 
% Using erode and reconstuct first
Ie = imerode(I_g,SE);
Iobr = imreconstruct(Ie,I_g);
% Using dilate and reconstruct on the image
Iobrd = imdilate(Iobr, SE);
Iobrcbr = imreconstruct(imcomplement(Iobrd), imcomplement(Iobr));
Iobrcbr = imcomplement(Iobrcbr);
figure; imshow(Iobrcbr); title('Opening-Closing by Reconstruction');
% Finding the regional maxima of the reconstruction
fgm = imregionalmax(Iobrcbr);
I2 = labeloverlay(I_g, fgm);
figure; imshow(I2); 
title('Overlay on Regional Maxima of Opening-Closing by Reconstruction');
se2 = strel(ones(1,1));
fgm2 = imclose(fgm, se2);
fgm3 = imclose(fgm2, se2);
fgm4 = bwareaopen(fgm3, 10); % removing all blobs fewer than 10 pixels
I3 = labeloverlay(I_g, fgm4);
figure; imshow(I3); title('Modified Regional Maxima');
% Finding background markers
bw = imbinarize(Iobrcbr);
D = bwdist(bw);
DL = watershed(D);
bgm = DL == 0;
figure; imshow(bgm); title('Watershed Ridge Lines');
gmag2 = imimposemin(I_grad, bgm|fgm4);
% Apply the imposed minimum to the gradient image
L_gmag = watershed(gmag2);
I_over_gmag = labeloverlay(I_g, L_gmag);
figure; imshow(I_over_gmag);
title('Watershed Segmentation on Gradient Image');

labels = imdilate(L_gmag ==0, ones(3,3)) + 2*bgm + 3*fgm4;
I4 = labeloverlay(I_g, labels);
figure; imshow(I4);
title('Markers and Object Boundaries Superimposed on Original Image');
Lrgb = label2rgb(L_gmag, 'jet', 'w', 'shuffle');
% Overlay the watershed segmentation result on the original image
figure;
imshow(I);
hold on;
h = imshow(label2rgb(L_gmag, 'jet', 'w', 'shuffle'));
set(h, 'AlphaData', 0.3);
title('Watershed Segmentation Boundaries Overlay');
