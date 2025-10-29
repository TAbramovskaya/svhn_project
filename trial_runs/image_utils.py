def get_cropped_digit(img, rectangle, size=(32, 32)):
    img.crop(rectangle).resize(size)