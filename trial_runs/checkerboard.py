from PIL import Image
import numpy as np

# 1. Создаём
# Создаем массив с пикселями (2x2) — RGB
data = np.array([
    [[0, 0, 0], [255, 255, 255]],      # Верхняя строка: чёрный, белый
    [[255, 255, 255], [0, 0, 0]]       # Нижняя строка: белый, чёрный
], dtype=np.uint8)

# Создаем изображение из массива
img = Image.fromarray(data, 'RGB')

# Сохраняем как PNG
img.save('checkerboard.png')


# 2. Обратно
# Открываем изображение и приводим к RGB
img = Image.open('checkerboard.png').convert('RGB')

# Преобразуем в numpy-массив
arr = np.array(img)
print(arr)

# Преобразуем в одномерный массив
flat = arr.flatten()

print(flat)

# 3. Изменение размера
img = Image.open('checkerboard.png').convert('RGB')
img32 = img.resize((32, 32)) # Метод resize не меняет картинку на месте, а возвращает изменённое изображение
img32.save('checkerboard32.png')
print(np.array(img32).flatten())
