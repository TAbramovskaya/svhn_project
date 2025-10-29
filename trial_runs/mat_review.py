import h5py
import os


data_dir = os.path.abspath(os.path.join(os.getcwd(), 'data'))
train_path = os.path.join(data_dir, 'train_digitStruct.mat')
test_path = os.path.join(data_dir, 'test_digitStruct.mat')
print(data_dir)

with h5py.File(train_path, 'r') as f:
    print(f"The whole mat-file, opened with h5py, type is {type(f)}, it has keys: {f.keys()}\n")

    print(f"f['digitStruct'] is a h5py.Group, {type(f['digitStruct'])}. \n"
          f"Groups work like dictionaries, and datasets work like NumPy arrays, so we may use keys() to this group.")
    digit_struct = f['digitStruct']
    print(f"There are arrays with bounding boxes descriptions and file names: {f['digitStruct'].keys()}")
    bbox = digit_struct['bbox']
    print(f"bbox = digit_struct['bbox'] is a container with bounding boxes, {type(digit_struct['bbox'])}.\n"
          f"The shape of the bbox is bbox.shape = {bbox.shape}, 33402 rows and 1 column. So bbox[i] -- is a row, an array\n")

    print(f"bbox[0] is a numpy.ndarray with a single reference, {type(digit_struct['bbox'][0])}, shape {digit_struct['bbox'][0].shape}.\n"
          f"So the bbox[0][0] has type {type(bbox[0][0])}.")
    first_bbox_ref = bbox[0][0]
    first_bbox_struct = f[first_bbox_ref] # f[f['digitStruct']['bbox'][0][0]]
    print(f"First bbox is referred with f[bbox[0][0]] (f[f['digitStruct']['bbox'][0][0]] ) and is a h5py.Group, {type(first_bbox_struct)},\n"
          f"it should have keys: first_bbox_struct.keys() = {first_bbox_struct.keys()}\n")

    print(f"Values first_bbox_struct.values() look weird ...\n"
          f"first_bbox_struct.values() = ValuesViewHDF5(<HDF5 group '#refs#/VQi' (5 members)>)\n")

    print(f"On each image could be more than one digit, so we have the values for each digit.\n"
          f"That's why we see the shape of first_bbox_struct['height'].shape equals {first_bbox_struct['height'].shape}, because there are two digits.\n"
          f"We can check first_bbox_struct['height'].shape[0] = {first_bbox_struct['height'].shape[0]}.\n"
          f"The type of the first_bbox_struct['height'] is {type(first_bbox_struct['height'])}\n")

    print(f"Inside the Dataset, there are references: type(first_bbox_struct['height'][0][0]) = {type(first_bbox_struct['height'][0][0])}.\n"
          f"We may get the actual values: first, remember, that the f[first_bbox_struct['height'][0][0]] \n"
          f"is a h5py.Dataset, so it is a array-like.\n")

    print(f"Now f[first_bbox_struct['left'][0][0]][()] = {f[first_bbox_struct['left'][0][0]][()]}.\n"
          f"See the difference between the left points for two pictures:\n"
          f"Now f[first_bbox_struct['left'][1][0]][()] = {f[first_bbox_struct['left'][1][0]][()]}")
    print(f"But the heights are the same: \n"
          f"f[first_bbox_struct['height'][0][0]][()] = {f[first_bbox_struct['height'][0][0]][()]}\n"
          f"f[first_bbox_struct['height'][1][0]][()] = {f[first_bbox_struct['height'][1][0]][()]}\n")

    print(f"What we've got is the height of the first digit on the first picture (numpy.ndarray).\n"
          f"The shape of first_bbox_struct['label'] is {first_bbox_struct['label'].shape}, same, because there "
          f"are two digits.\n"
          f"And the label of this digit is f[first_bbox_struct['label'][0][0]][()] = {f[first_bbox_struct['label'][0][0]][()]},\n"
          f"the second label is f[first_bbox_struct['label'][1][0]][()] = {f[first_bbox_struct['label'][1][0]][()]}\n")
    print(f"Now let's go to the 1.png in the train set and see 19 jn the picture -- that's it, first digit = 1, "
          f"second = 9.\n")

    name = digit_struct['name']
    print(f"name = digit_struct['name'] is also a Dataset, {type(digit_struct['name'])}")
    print(f"So there are no keys, there are arrays. Dataset has a shape name.shape()={name.shape}\n"
          f"Each name - is a file name, '1.png', '2.png' etc. \n"
          f"Name '1.png' has 5 characters, '56.png' has 6 characters, so there will be the difference between the shapes "
          f"of the arrays for these names.\n"
          f"The name[0][0] is the reference for the name of the first picture, type(name[0][0]) = {type(name[0][0])},\n"
          f"f[name[0][0]].shape = {f[name[0][0]].shape} -- because there are 5 chars in '1.png',\n"
          f"f[name[56][0]].shape = {f[name[56][0]].shape} -- because there are 6 chars in '57.png'.\n")

    print(f"Now let's look inside: f[name[0][0]][()]: \n {f[name[0][0]][()]},\n"
          f"it's the set of bites for all characters.\n"
          f"chr({f[name[0][0]][0][0]}) = '{chr(f[name[0][0]][0][0])}', chr({f[name[0][0]][1][0]}) = '{chr(f[name[0][0]][1][0])}', "
          f"chr({f[name[0][0]][2][0]}) = '{chr(f[name[0][0]][2][0])}', chr({f[name[0][0]][3][0]}) = '{chr(f[name[0][0]][3][0])}', "
          f"chr({f[name[0][0]][4][0]}) = '{chr(f[name[0][0]][4][0])}'\n")

    print(f"Remember, that f[name[0][0]] is a Dataset, but f[name[0][0]][()] is a numpy.ndarray, so we can use the latter in loops.\n"
          f"''.join(chr(c[0]) for c in f[name[0][0]][()]) -> '{''.join(chr(c[0]) for c in f[name[0][0]][()])}',\n"
          f"here c is a row in f[name[0][0]][()], and it is a one dimensional array, so to get the number we use [0].\n")

    print(f"Same, for the '123.png':\n"
          f"f[name[122][0]][()] = \n"
          f"{f[name[122][0]][()]},\n"
          f"and also we can see that the row for the 123nd picture has number 122.")
    print("___________\n")

with h5py.File(test_path, 'r') as f:
    print(f"Here is a test mat-file, it has keys: {f.keys()}\n")

    print(f"f['digitStruct'] is a h5py.Group, {type(f['digitStruct'])}. \n"
          f"Groups -- dictionaries, and datasets -- NumPy arrays.")
    print(f"There are images with bboxes and names: {f['digitStruct'].keys()}")
    bbox = f['digitStruct']['bbox']
    print(f"bbox = f['digitStruct']['bbox'] is a container with bounding boxes, {type(f['digitStruct']['bbox'])}.\n"
          f"The shape of the bbox is bbox.shape = {bbox.shape}, 13068 rows and 1 column. So bbox[i] -- is a row, an array\n")

    print(f"bbox[0] is a numpy.ndarray with a single reference, {type(f['digitStruct']['bbox'][0])}, shape {f['digitStruct']['bbox'][0].shape}.\n"
          f"So the bbox[0][0] has type {type(bbox[0][0])}.")
    first_bbox_ref = bbox[0][0]
    first_bbox_struct = f[first_bbox_ref] # f[f['digitStruct']['bbox'][0][0]]
    print(f"First bbox is referred with  f[bbox[0][0]] and is a h5py.Group, {type(first_bbox_struct)},\n"
          f"it should have keys: first_bbox_struct.keys() = {first_bbox_struct.keys()}\n")

    print(f"On each image could be more than one digit, so we have the values for each digit.\n"
          f"That's why we see the shape of first_bbox_struct['height'].shape equals "
          f"{first_bbox_struct['height'].shape}, because there is one digit.\n"
          f"We can check first_bbox_struct['height'].shape[0] = {first_bbox_struct['height'].shape[0]}.\n"
          f"The type of the first_bbox_struct['height'] is {type(first_bbox_struct['height'])}\n")

    print(f"Inside the Dataset, there is a number, not a reference, because there is a single digit: "
          f"type(first_bbox_struct['height'][0][0]) = {type(first_bbox_struct['height'][0][0])}.\n")

    print(f"Now first_bbox_struct['left'][0][0] = {first_bbox_struct['left'][0][0]}.\n")
    print(f"The height: \n"
          f"first_bbox_struct['height'][0][0] = {first_bbox_struct['height'][0][0]}\n")

    print(f"What we've got is the height of the first digit on the first picture (numpy.ndarray).\n"
          f"The shape of first_bbox_struct['label'] is {first_bbox_struct['label'].shape}, same, because there "
          f"are two digits.\n"
          f"And the label of this digit is first_bbox_struct['label'][0][0] = {first_bbox_struct['label'][0][0]}\n")

    print(f"Now let's go to the 1.png in the test set and see 5 jn the picture.")

    name = f['digitStruct']['name']
    print(f"name = f['digitStruct']['name'] is also a Dataset, {type(f['digitStruct']['name'])}")
    print(f"So there are no keys, there are arrays. Dataset has a shape name.shape()={name.shape}\n"
          f"Each name - is a file name, '1.png', '2.png' etc. \n"
          f"Name '1.png' has 5 characters, '56.png' has 6 characters, so there will be the difference between the shapes "
          f"of the arrays for these names.\n"
          f"The name[0][0] is the reference for the name of the first picture, type(name[0][0]) = {type(name[0][0])},\n"
          f"f[name[0][0]].shape = {f[name[0][0]].shape} -- because there are 5 chars in '1.png',\n"
          f"f[name[56][0]].shape = {f[name[56][0]].shape} -- because there are 6 chars in '57.png'.\n")

    print(f"Now let's look inside: f[name[0][0]][()]: \n {f[name[0][0]][()]},\n"
          f"it's the set of bites for all characters.\n"
          f"chr({f[name[0][0]][0][0]}) = '{chr(f[name[0][0]][0][0])}', chr({f[name[0][0]][1][0]}) = '{chr(f[name[0][0]][1][0])}', "
          f"chr({f[name[0][0]][2][0]}) = '{chr(f[name[0][0]][2][0])}', chr({f[name[0][0]][3][0]}) = '{chr(f[name[0][0]][3][0])}', "
          f"chr({f[name[0][0]][4][0]}) = '{chr(f[name[0][0]][4][0])}'\n")

    print(f"Remember, that f[name[0][0]] is a Dataset, but f[name[0][0]][()] is a numpy.ndarray, so we can use the "
          f"latter in loops.\n"
          f"''.join(chr(c[0]) for c in f[name[0][0]][()]) -> '{''.join(chr(c[0]) for c in f[name[0][0]][()])}',\n"
          f"here c is a row in f[name[0][0]][()], and it is a one dimensional array, so to get the number we use [0].\n")

    print(f"Same, for the '123.png':\n"
          f"f[name[122][0]][()] = \n"
          f"{f[name[122][0]][()]},\n"
          f"and also we can see that the row for the 123nd picture has number 122.")
