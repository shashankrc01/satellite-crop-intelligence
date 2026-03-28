## Satellite Crop Intelligence System

I build a system that takes satellite images of farmland
and does four things: classifies crop types, visualizes how the model understands
the images internally, detects field boundaries pixel by pixel, and forecasts
vegetation health over time. For each module I built a classical baseline first,
measured where it fails, then replaced it with deep learning and explained the gap

There are certain modules i divided here,

## module 1: Classification
Here we identify what's in the image (e.g., corn, forest, road). I used two models here, one is classical ml model(SVM) and other is deep learning model(ResNet18), SVM with hand-crafted features (HOG + NDVI) i.e., 73.4% accuracy and ResNet18 (fine-tuned) is 97.9% accuracy.

So in conclusion SVM failed because it sees texture but not spatial structure. ResNet learned that permanent crop has orchard dot patterns vs. annual crop has row patterns

## module 2: Representation
We prove if the model understands crops or it just got lucky. I'm using t-SNE projection of the model's internal embedding space.
Before fine-tuning, all crops were a messy blob. After, they formed 10 clean, separated islands. This proves the entire model reorganized its understanding around crop semantics, not just the final classification layer.

## module 3: Segmentation
We label every pixel (e.g., this pixel is part of a field, this is a road). I used two models here, one is classical ml algo(Watershed algorithm) and other is deep learning model(U-Net), Watershed algorithm. 0.12 mIoU (mean Intersection over Union, a strict pixel-wise accuracy metric) and U-Net (from scratch). 0.45 mIoU.

Watershed finds edges but doesn't know what they mean. U-Net uses a bottleneck to learn semantic context (what a road is) and skip connections to preserve precise pixel locations.

## module 4: Forecasting
We predict future vegetation health (NDVI) over time. The data is simulated 3-year weekly time series and Classical model such as ARIMA (linear) & Prophet (seasonal decomposition). Deep model is LSTM (recurrent neural network).
Results are, ARIMA failed (0.349 RMSE, worse than baseline), Prophet did well (0.073), LSTM won (0.057).

ARIMA is linear and failed because crop cycles have a sudden, nonlinear harvest drop. LSTM's memory learned the full cycle: after weeks of rising, a drop is coming.
