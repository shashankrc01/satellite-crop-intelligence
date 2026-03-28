from datasets import load_dataset
#ds = load_dataset("blanchon/EuroSAT_MSI")
# Band 4 = Red, Band 8 = NIR (Sentinel-2 naming)
# NDVI = (Band8 - Band4) / (Band8 + Band4)
#sample = ds['train'][0]['image']  # shape: (64, 64, 13)

ds = load_dataset("EVER-Z/open_earth_map", split="train[:10%]")
# Check: image + mask pairs, mask has class labels 0-7