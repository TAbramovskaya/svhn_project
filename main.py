import sys

import matplotlib.pyplot as plt
import visualize as vis
import numpy as np
import os
import h5py
import svhn_data_utils as svhn

DATA_DIR = '/Users/Work/PycharmProjects/svhn_project/data'
MAT_FILE_PATH = os.path.join(DATA_DIR, 'train_digitStruct.mat')
IMG_DIR = os.path.join(DATA_DIR, 'train/train')

if __name__ == '__main__':
    with h5py.File(MAT_FILE_PATH, 'r') as f:
        images, labels, geometry = svhn.extract_features_and_labels(f, IMG_DIR, 100, print_summary=False)
        num_of_digits = len(labels)
        ar, bbh, (w, h) = geometry

        # fig, ax = plt.subplots(2, 5, figsize=(15, 6))
        # ax = ax.flatten()
        # index = np.random.randint(num_of_digits, size=10)
        # for i in range(10):
        #     img = images[index[i]].reshape((h, w, 3))
        #     ax[i].imshow(img)
        #     ax[i].axis('off')
        #     ax[i].set_title(f'Label {labels[index[i]]}')
        # plt.tight_layout()
        # plt.show()
        # vis.processed_data(images, labels, geometry, print_summary=False)

        print(images.shape)