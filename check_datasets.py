from datasets import load_dataset
ds = load_dataset("EVER-Z/open_earth_map", split="train[:10%]")
print(ds)
print(ds[0].keys())
print(ds[0])