import gzip
import numpy as np
import matplotlib.pyplot as plt

def load_idx(path):

    with gzip.open(path, "rb") as f:
        output = f.read()          # the whole decompressed IDX file as bytes
    return output

def get_image_raw(n,pix_ct,data):
    pix_start = 16 + n * pix_ct
    image_raw_list = np.array(list(data[pix_start:pix_start+pix_ct])) 
    image_raw_scaled = image_raw_list / 255
    return image_raw_scaled.reshape(-1,1)

def get_image_label(n,labels):
    label_start = 8 + n
    image_label = labels[label_start]
    return image_label

def show_image(image_raw,rows,cols):
    for i in range(rows):
        print(image_raw[i*cols:i*cols+cols])

def show_image_window(image_raw,rows,cols,image_label):
    grid = np.array(image_raw).reshape(rows,cols)
    plt.imshow(grid, cmap="gray")
    plt.title(image_label)
    plt.show()

if __name__ == "__main__":

    path = "data/mnist/train-images-idx3-ubyte.gz"
    path_l = "data/mnist/train-labels-idx1-ubyte.gz"

    data = load_idx(path)
    labels = load_idx(path_l)

    magic = int.from_bytes(data[0:4], "big")
    count = int.from_bytes(data[4:8], "big")
    rows  = int.from_bytes(data[8:12], "big")
    cols  = int.from_bytes(data[12:16], "big")
    print(magic, count, rows, cols)   # expect 2051 60000 28 28

    pix_ct = rows * cols

    magic_l = int.from_bytes(labels[0:4], "big")
    count_l = int.from_bytes(labels[4:8], "big")
    print(magic_l, count_l)   # expect 2049 60000

    for n in range(20):

        image_raw = get_image_raw(n,pix_ct,data)
        image_label = get_image_label(n,labels)
        # show_image(image_raw,rows,cols)

        print(f"Label is: {image_label}")

        show_image_window(image_raw,rows,cols,image_label)

        # sadfsadfasdf