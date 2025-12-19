%% Edge based segmentation
I = imread('L05 PSU_GV_NAME.png');
I_work = im2gray(I);
I_work = imadjust(I_work);
 
[~,threshold] = edge(I_work,'sobel');
fudgeFactor = 0.5;
I_edges = edge(I_work,'sobel',threshold * fudgeFactor);
figure; imshow(I_edges);
 
SE = strel('square',3);
I_edges = imdilate(I_edges,SE);
figure; imshow(I_edges);
%I_edges = imfill(I_bw,'holes');
I_edges = imclearborder(I_edges,4);
figure; imshow(I_edges);
 
[labeledImage, numRegions] = bwlabel(~I_edges,8);
coloredRegions = label2rgb (labeledImage);
figure; imshow(coloredRegions);
% further process each region to get properties
for k = 1 : numRegions
    thisRegion = ismember(labeledImage, k);
    props = regionprops(thisRegion, 'all');
    fprintf('Region: %d; Area: %d; Eccentricity: %d; Circularity: %d\n ',k, props.Area,props.Eccentricity,props.Circularity);
end
 
coloredLabels = label2rgb (labeledImage, 'spring', 'c', 'shuffle');
figure; imshow(coloredLabels);
 
figure;
subplot(2,2,1); imshow(I) 
title('Original Image');
subplot(2,2,2); imshow(I_edges)
title('Binary Gradient Mask')
subplot(2,2,3); imshow(labeloverlay(I, I_edges))
title('Mask Over Original Image')
subplot(2,2,4);imshow(coloredRegions)
title('Colored Regions') 

%% Threshold based segmentation
I = imread('L06 sunflower.png');
I_work = im2gray(I);
 
T = adaptthresh(I_work, 0.4);
I_bin  = imbinarize(I_work,T);
 
SE = strel('square',2);
I_bin = imopen(I_bin,SE);
I_bin = imclose(I_bin,SE);

[labeledImage, numRegions] = bwlabel(~I_bin,8);
coloredLabels = label2rgb (labeledImage, 'spring', 'c', 'shuffle');
imshow(coloredLabels);
 
subplot(3,1,1); imshow(I) 
title('Original Image');
subplot(3,1,2); imshow(I_bin)
title('Thresholded Regions')
subplot(3,1,3); imshow(coloredLabels)
title('Colored Regions')

%% Cluster based segmentation
I = imread('L06 sunflower.png');
I_work = I;
limits = stretchlim(I_work);
I_work = imadjust(I_work, limits);
[L1,Centers1] = imsegkmeans(I_work,3);
I_reg1 = labeloverlay(I_work,L1);
[L2,Centers2] = imsegkmeans(I_work,4);
I_reg2 = labeloverlay(I_work,L2);
 
subplot(3,1,1); imshow(I) 
title('Original Image');
subplot(3,1,2); imshow(I_reg1)
title('Thresholded Three Regions')
subplot(3,1,3); imshow(I_reg2)
title('Colored Four Regions')

%% Roundness check (find round objects)
%imshow(I_bw)
threshold = 0.5; % set the roundness threshold
I = imread('L06 sunflower.png');
I_gr = im2gray(I);
I_adj = imadjust(I_gr); % Adjust the contrast
% Binarize the image
I_bw = imbinarize(I_adj);
I_bw = bwmorph(I_bw,'open'); % comment this for first part of experiment
I_bw = bwmorph(I_bw,'close'); % comment this for first part of experiment
figure; imshow(I_bw);
[B,L] = bwboundaries(I_bw,'holes');
stats = regionprops(L,'Area','Centroid');
figure; imshow(label2rgb(L,@jet,[.5 .5 .5]));
figure; imshow(I)
hold on
for k = 1:length(B)
  boundary = B{k};
  delta_sq = diff(boundary).^2;    
  perimeter = sum(sqrt(sum(delta_sq,2)));
  % obtain the area calculation corresponding to label 'k'
  area = stats(k).Area;
  % compute the roundness metric
  roundness = 4*pi*area/perimeter^2;
  % display the results
  roundness_string = sprintf('%2.2f',roundness);
  % mark objects above the threshold with a black circle
  if roundness > threshold && area > 30
    centroid = stats(k).Centroid;
    plot(centroid(1),centroid(2),'ko');
    text(boundary(1,2)-35,boundary(1,1)+13,roundness_string,'Color','y',...
           'FontSize',12,'FontWeight','bold')
    plot(boundary(:,2),boundary(:,1),'w','LineWidth',2)
  end
end

%% Circular Hough Transforms
I = imread('L06 sunflower.png');
I_gr = im2gray(I);
% Adjust the contrast
I_adj = imadjust(I_gr);
% Binarize the image
I_bw = imbinarize(I_adj);
%imshow(I_bw)
% Find circle centers and radii
[centers1, radii1] = imfindcircles(I_bw, [12 43], 'ObjectPolarity', 'dark', 'Sensitivity', 0.85);
[centers2, radii2] = imfindcircles(I_bw, [4 9], 'ObjectPolarity', 'dark', 'Sensitivity', 0.9);
imshow(I)
h1 = viscircles(centers1, radii1, 'Color','b');
h2 = viscircles(centers2, radii2, 'Color','r'); 

%% Face Detection
faceDetector = vision.CascadeObjectDetector;
% faceDetector.MergeThreshold = 10;
% shapeInserter = vision.ShapeInserter('BorderColor','Custom','CustomBorderColor',[255 0 0]);
I = imread('L08 people.jpg');
%imshow(I)
bbox = step(faceDetector, I);
% Draw boxes around detected faces and display results
I_faces = insertShape(I, 'rectangle', bbox, 'LineWidth', 2, 'ShapeColor', 'red');
% I_faces = step(shapeInserter, I, int32(bbox));
figure, imshow(I_faces), title('Detected faces');
 
bboxPoints = bbox2points(bbox(1, :));
 
figure, imshow(I_faces), hold on
for i = 1:length(bbox)
    points = detectMinEigenFeatures(rgb2gray(I), 'ROI', bbox(i,:));
    % Display the detected points.
    plot(points);
end