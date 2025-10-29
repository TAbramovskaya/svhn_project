import matplotlib.pyplot as plt
from PIL import Image
import os
import numpy as np

data_dir = '/data'

img_name = '1.png'
img_path = os.path.join(data_dir, 'train/train', img_name)

# Загрузка изображения
img = Image.open(img_path)

# Отображение через matplotlib
plt.imshow(img)
plt.axis('off')
plt.show()


# Crop a box with a digit from the picture and resize it so that all digits have the same size
left = 246
top = 77
right = 327
bottom = 296

cropped = img.crop((left, top, right, bottom)).resize((28, 28))

# Make a square picture a one dimensional array
one_dim = np.array(cropped).flatten()

