from datasets import load_dataset
ds = load_dataset("blanchon/EuroSAT_RGB")
# Check: 10 classes, 27000 images, 64x64, RGB
print(ds)
print(ds['train'].features)
print(ds['train'][0])