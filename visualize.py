import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import os
import svhn_data_utils as svhn


def draw_image_with_boxes(f, img_dir, index):
    filename = svhn.get_image_name(f, index)
    bbox_data = svhn.get_bbox(f, index)

    img_path = os.path.join(img_dir, filename)
    image = Image.open(img_path)

    fig, ax = plt.subplots(1)
    ax.imshow(image)

    for left, top, width, height, label in zip(bbox_data['left'], bbox_data['top'], bbox_data['width'],
                                               bbox_data['height'], bbox_data['label']):
        # Draw rectangle
        rect = patches.Rectangle((left, top), width, height, linewidth=2, edgecolor='r', facecolor='none')
        ax.add_patch(rect)
        # Add label
        ax.text(left, top - 5, str(int(label)), color='yellow', fontsize=14, weight='bold')

    plt.axis('off')
    plt.show(block=False)
    plt.pause(10)
    plt.close()


def svhn_samples(f, max_samples=100, print_summary=False):
    digit_counts, label_freq = svhn.analyze_dataset(f, max_samples, print_summary)
    labels = list(range(10))
    frequencies = [label_freq[label] for label in labels]
    lengths = sorted(digit_counts.keys())
    counts = [digit_counts[length] for length in lengths]

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].bar(labels, frequencies, color='skyblue')
    ax[0].set_xlabel('Digit')
    ax[0].set_ylabel('Frequency')
    ax[0].set_title('Digit frequency in the SVHN')
    ax[0].set_xticks(labels)

    ax[1].bar(lengths, counts, color='skyblue')
    ax[1].set_xlabel('Length')
    ax[1].set_ylabel('Frequency')
    ax[1].set_title('House number length frequency in the SVHN')
    ax[1].set_xticks(lengths)

    plt.tight_layout()
    plt.show()


def processed_data(images, labels, geometry, print_summary=True):
    total = len(images)
    aspect_ratios, bbox_heights_mod10, size = geometry

    label_freq = {digit: 0 for digit in range(10)}
    for label in labels:
        label_freq[label] += 1

    if print_summary:
        print("-- One-dimensional labeled images --")
        print(f"Total number of digits: {total}")

        print("\nLabel frequency (0–9):")
        for i in range(10):
            print(f"  {i}: {label_freq[i]}")

        print("\nThe basic geometry of the images:")

        print("\n  Basic height/width aspect ratio (rounded) of the bounding boxes:")
        for i in sorted(aspect_ratios):
            print(f"  {i}: {aspect_ratios[i]}")

        print("\n  Basic heights of the bounding boxes in pixels (modulo 10):")
        for i in sorted(bbox_heights_mod10):
            print(f"  {i}: {bbox_heights_mod10[i]}")

        print(f"\nFinal image shape (width, height) in pixels: {size}")

        print("")

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].bar(list(label_freq.keys()), list(label_freq.values()))
    ax[0].set_xlabel('Digit')
    ax[0].set_ylabel('Frequency')
    ax[0].set_title('Digit Frequency in the Processed Data')
    ax[0].set_xticks(labels)

    ax[1].bar(list(aspect_ratios.keys()), list(aspect_ratios.values()))
    ax[1].set_xlabel('Aspect Ratio')
    ax[1].set_ylabel('Frequency')
    ax[1].set_title('Basic height/width aspect ratio (rounded)')
    ax[1].set_xticks(labels)

    ax[2].bar(list(bbox_heights_mod10.keys()), list(bbox_heights_mod10.values()))
    ax[2].set_xlabel('Height')
    ax[2].set_ylabel('Frequency')
    ax[2].set_title('Basic heights of the bounding boxes in pixels (mod 10)')
    ax[2].set_xticks(labels)

    plt.tight_layout()
    plt.show()
