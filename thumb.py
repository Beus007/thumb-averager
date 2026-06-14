import pandas as pd
import requests
from PIL import Image
import numpy as np
from io import BytesIO
from tqdm import tqdm
import os
import re

# Configurations
CSV_PATH = 'thumbnails.csv'
OUTPUT_DIR = 'output_images'
# Expected CSV columns
CHANNEL_COL = 'Channel'
CODE_COL = 'Code'
WEIGHT_COLS = ['views_time_sub', 'views', 'views_sub', 'views_time']

# Read the CSV
df = pd.read_csv(CSV_PATH)
required_cols = [CHANNEL_COL, CODE_COL] + WEIGHT_COLS
if not set(required_cols).issubset(df.columns):
     raise ValueError(f"CSV must contain columns: {', '.join(required_cols)}")

# Utility to sanitize strings for filenames
def sanitize_name(name):
    return re.sub(r'[^A-Za-z0-9]+', '_', str(name)).strip('_')

# Fetch a thumbnail, trying maxres, then HQ, then MQ
def fetch_image_response(code):
    base = f"https://i.ytimg.com/vi/{code}"
    for res in ('maxresdefault.jpg', 'hqdefault.jpg', 'mqdefault.jpg'):
        url = f"{base}/{res}"
        resp = requests.get(url, stream=True)
        if resp.status_code == 404:
            continue
        resp.raise_for_status()
        return resp
    return None

# Create necessary directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'channels'), exist_ok=True)

# Determine image dimensions from first available thumbnail
def determine_dimensions(first_code):
    first_resp = fetch_image_response(first_code)
    if first_resp is None:
        raise FileNotFoundError(f"Couldn't fetch any thumbnail for code {first_code}")
    img = Image.open(BytesIO(first_resp.content)).convert('RGB')
    return img.size  # returns (width, height)

width, height = determine_dimensions(pd.read_csv(CSV_PATH).iloc[0][CODE_COL])

# Preload all thumbnails into memory
print("Preloading thumbnails into memory...")
unique_codes = df[CODE_COL].unique()
image_cache = {}
for code in tqdm(unique_codes, desc="Preloading codes", unit='code'):
    resp = fetch_image_response(code)
    if resp is None:
        image_cache[code] = None
        continue
    img = Image.open(BytesIO(resp.content)).convert('RGB')
    if img.size != (width, height):
        img = img.resize((width, height), Image.LANCZOS)
    image_cache[code] = np.asarray(img, dtype=np.float64)

# Helper to save array as PNG
def save_array(arr, path):
     img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
     img.save(path)

# 1) Per-channel folders
channel_avg_arrays = []
for channel in df[CHANNEL_COL].unique():
    sanitized = sanitize_name(channel)
    ch_dir = os.path.join(OUTPUT_DIR, 'channels', sanitized)
    os.makedirs(ch_dir, exist_ok=True)

    # Unweighted average for channel
    print(f"Processing channel '{channel}': unweighted average...")
    codes = df[df[CHANNEL_COL] == channel][CODE_COL].values
    accum = np.zeros((height, width, 3), dtype=np.float64)
    count = 0
    for code in codes:
        arr = image_cache.get(code)
        if arr is None: continue
        accum += arr
        count += 1
    if count > 0:
        avg_arr = accum / count
        save_array(avg_arr, os.path.join(ch_dir, 'average.png'))
        channel_avg_arrays.append(avg_arr)

    # Weighted averages per metric
    for wcol in WEIGHT_COLS:
        total_w = df[df[CHANNEL_COL] == channel][wcol].sum()
        if total_w <= 0:
            print(f"Skipping {channel} weight {wcol}: sum <=0")
            continue
        print(f"Processing channel '{channel}': weighted {wcol}...")
        accum_w = np.zeros((height, width, 3), dtype=np.float64)
        for _, row in df[df[CHANNEL_COL] == channel].iterrows():
            arr = image_cache.get(row[CODE_COL])
            if arr is None: continue
            accum_w += arr * row[wcol]
        save_array(accum_w / total_w, os.path.join(ch_dir, f'weighted_{wcol}.png'))

# 2) Global folder
all_dir = os.path.join(OUTPUT_DIR, 'all')
os.makedirs(all_dir, exist_ok=True)

# Unweighted global average
total_codes = len(unique_codes)
acc_all = np.zeros((height, width, 3), dtype=np.float64)
valid = 0
for code in unique_codes:
    arr = image_cache.get(code)
    if arr is None: continue
    acc_all += arr
    valid += 1
if valid > 0:
    save_array(acc_all / valid, os.path.join(all_dir, 'average.png'))

# Weighted global averages
for wcol in WEIGHT_COLS:
    total_w = df[wcol].sum()
    if total_w <= 0:
        print(f"Skipping global weight {wcol}: sum <=0")
        continue
    print(f"Processing global weighted {wcol}...")
    acc_w = np.zeros((height, width, 3), dtype=np.float64)
    for _, row in df.iterrows():
        arr = image_cache.get(row[CODE_COL])
        if arr is None: continue
        acc_w += arr * row[wcol]
    save_array(acc_w / total_w, os.path.join(all_dir, f'weighted_{wcol}.png'))

# 3) Average of channel average images
print("Processing average of channel averages...")
if channel_avg_arrays:
    acc_ch = np.zeros((height, width, 3), dtype=np.float64)
    for arr in channel_avg_arrays:
        acc_ch += arr
    save_array(acc_ch / len(channel_avg_arrays), os.path.join(all_dir, 'channels_average.png'))

print("All tasks complete.")
