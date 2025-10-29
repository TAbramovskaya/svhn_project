"""
-- SVHN Dataset Utilities --

This module contains helper functions to work with the SVHN (Street View House Numbers) dataset.

Dataset Description:
- The SVHN dataset contains images of house numbers collected from Google Street View.
- Each image can contain one or more digits (like '19', '2', etc.).
- The original data comes in `.mat` format, which stores metadata in MATLAB HDF5 format,
  along with `.png` images named as `1.png`, `2.png`, ..., corresponding to entries.

Structure of `digitStruct.mat`:
- The file contains a dataset called 'digitStruct', which has two fields:
    - 'name' : reference to the image filename (e.g., '1.png')
    - 'bbox' : bounding box(es) for digit(s) in the image
- Each 'bbox' contains:
    - 'height' : height of the digit's bounding box
    - 'width'  : width of the bounding box
    - 'left'   : left coordinate of the box
    - 'top'    : top coordinate
    - 'label'  : digit class (1 to 9; note: 10 is used for digit 0)

Goal:
- Extract cropped digits from full images using the bounding box info
- Flatten cropped digit images into 1D arrays for ML tasks
- Provide basic visualization and summary functions

Note:
- The .mat file (which is referred as the variable `f` here) uses HDF5 object references that must be
    dereferenced using `h5py`.
- Image cropping and pixel manipulation is done using the `Pillow` library.
"""
from collections import defaultdict

from PIL import Image
import os
import numpy as np


def extract_features_and_labels(f, img_dir, max_samples, size=(16, 32), sampling_strategy='zero_nine_match',
                                print_summary=True):
    # The goal is to undersample overrepresented digits so that all digits appear roughly equally.
    # Sampling strategies are:
    #   'all': select all images in the dataset;
    #   'zero_nine_match': adjust the sampling so that the frequencies of all digits are leveled to match
    #    the frequencies of the 0s and 9s;
    #   'rarest3_match': adjust the sampling so that the frequencies of all digits are leveled to match
    #    the frequencies of the three least frequent digits.
    # Size should be a pair (width, height) -- as PIL.Image.resize method required. Note that in NumPy the
    # expected order is (height, width) = (rows, cols).

    total = f['digitStruct']['bbox'].shape[0]
    digit_counts, label_freq = analyze_dataset(f, max_samples, print_summary)

    if sampling_strategy == 'all':
        avg_digit_counts = max(label_freq.values())
    elif sampling_strategy == 'zero_nine_match':
        avg_digit_counts = (label_freq[9] + label_freq[0]) // 2
    elif sampling_strategy == 'rarest3_match':
        label_freq = {lb: fr for lb, fr in sorted(label_freq.items(), key=lambda item: item[1])}
        avg_digit_counts = (sum(label_freq[-3:])) // 3
    else:
        raise ValueError(f"Unknown sampling strategy: {sampling_strategy}")

    # Calculate acceptance rates for each digit to balance class distribution.
    acceptance_rate = {digit: 0 if label_freq[digit] == 0 else min(avg_digit_counts / label_freq[digit], 1)
                       for digit in range(10)}

    images = []
    labels = []
    aspect_ratios = defaultdict(int)
    bbox_heights_mod10 = defaultdict(int)
    digits_inspected = 0
    final_label_freq = {digit: 0 for digit in range(10)}
    for i in range(min(total, max_samples)):
        bbox = get_bbox(f, i)
        img = Image.open(os.path.join(img_dir, get_image_name(f, i)))

        for label, left, top, width, height in zip(bbox['label'], bbox['left'],
                                                   bbox['top'], bbox['width'],
                                                   bbox['height']):
            digits_inspected += 1
            if np.random.choice([0, 1], p=[1 - acceptance_rate[label], acceptance_rate[label]]):
                labels.append(label)
                final_label_freq[label] += 1
                aspect_ratios[height // width] += 1
                bbox_heights_mod10[height // 10] += 1
                rectangle = (left, top, left + width, top + height)
                cropped = img.crop(rectangle).resize(size)
                images.append(np.array(cropped))

    if print_summary:
        print(f"-- After controlled undersampling to balance digit distribution with {sampling_strategy} "
              f"sampling strategy --")
        print(f"Final number of digits: {len(labels)}")

        print(f"\nNumber of discarded digits: {digits_inspected - len(labels)}")

        print("\nFinal label frequency (0–9):")
        for i in range(10):
            print(f"  {i}: {final_label_freq[i]}")

        print("\nThe basic geometry of the images:")

        print("\n  Basic height/width aspect ratio (rounded) of the bounding boxes:")
        for i in sorted(aspect_ratios):
            print(f"  {i}: {aspect_ratios[i]}")

        print("\n  Basic heights of the bounding boxes in pixels (modulo 10):")
        for i in sorted(bbox_heights_mod10):
            print(f"  {i}: {bbox_heights_mod10[i]}")

        print(f"\nFinal image shape (width, height) in pixels: {size}")

        print("")

    return np.array(images), np.array(labels), (aspect_ratios, bbox_heights_mod10, size)


def get_image_name(f, index):
    name_ref = f['digitStruct']['name'][index][0]
    return ''.join([chr(c[0]) for c in f[name_ref][()]])


def get_bbox(f, index):
    bbox_ref = f['digitStruct']['bbox'][index][0]
    bbox = f[bbox_ref]

    def extract(attr):
        data = bbox[attr]
        if data.shape[0] == 1:
            value = int(data[0][0])
            # In SVHN, digit "0" is labeled as "10"
            if attr != 'label':
                return [value]
            else:
                return [value % 10]
        values = iter(int(f[data[i][0]][0][0]) for i in range(data.shape[0]))
        if attr != 'label':
            return [value for value in values]
        else:
            return [value % 10 for value in values]

    return {
        'label': extract('label'),
        'left': extract('left'),
        'top': extract('top'),
        'width': extract('width'),
        'height': extract('height'),
    }


def analyze_dataset(f, max_samples=100, print_summary=True):
    digit_counts = defaultdict(int)
    label_freq = {digit: 0 for digit in range(10)}

    total = f['digitStruct']['bbox'].shape[0]
    for i in range(min(max_samples, total)):
        bbox = get_bbox(f, i)
        labels = [label for label in bbox['label']]
        digit_counts[len(labels)] += 1
        for label in labels:
            label_freq[label] += 1

    if print_summary:
        print("-- The SVHN (Street View House Numbers) Dataset --")
        print(f"Images analyzed: {min(max_samples, total)}")

        print(f"\nDigits in total: {sum(k*digit_counts[k] for k in digit_counts)}")

        print("\nDigit count per image:")
        for k in sorted(digit_counts):
            print(f"  {k} digit(s): {digit_counts[k]}")

        print("\nLabel frequency (0–9):")
        for i in range(10):
            print(f"  {i}: {label_freq[i]}")
        print("")

    return digit_counts, label_freq
