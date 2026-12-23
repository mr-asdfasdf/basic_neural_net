


import numpy as np
import matplotlib.pyplot as plt
from view_image import load_idx, get_image_raw, get_image_label, show_image_window, show_image


path = "data/mnist/train-images-idx3-ubyte.gz"
path_l = "data/mnist/train-labels-idx1-ubyte.gz"

data = load_idx(path)
labels = load_idx(path_l)


magic_l = int.from_bytes(labels[0:4], "big")
count_l = int.from_bytes(labels[4:8], "big")
print(magic_l, count_l)   # expect 2049 60000


magic = int.from_bytes(data[0:4], "big")
count = int.from_bytes(data[4:8], "big")
rows  = int.from_bytes(data[8:12], "big")
cols  = int.from_bytes(data[12:16], "big")
print(magic, count, rows, cols)   # expect 2051 60000 28 28

pix_ct = rows * cols

neuron_ct = np.array([pix_ct, 16, 16, 10]) # NUMBER OF ACTIVE NEURONS AT EACH LEVEL

num_layers = len(neuron_ct) - 1

# One Hot Vector
one_hot_vec = [None] * 10
for i in range(10):
    one_hot_vec[i] = np.zeros(10)
    one_hot_vec[i][i] = 1



np.random.seed(199)

def create_weights(j,k):
    return np.random.randn(j,k)

def create_biases(j):
    return np.random.randn(j)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def calc_activations(w,a,b):
    z_next = w @ a + b
    a_next = sigmoid(z_next)
    return z_next, a_next

def show_a(a):
    plt.imshow(a.reshape(len(a),1), cmap="gray")
    plt.show()

def show_w(w):
    plt.imshow(w, cmap="gray")
    plt.show()



start = 0
stop = 60000
count = stop - start
y = [None] * count
e = [None] * count
c = [None] * count


# Filling parameter arrays with random numbers
w = [None] * len(neuron_ct)
b = [None] * len(neuron_ct)

for i in range(1, len(neuron_ct)): 
    w[i] = create_weights(neuron_ct[i], neuron_ct[i-1])
    b[i] = create_biases(neuron_ct[i])


for n in range(start, stop):

    img_num = n                                     # Image number to be tested
    img_raw = get_image_raw(img_num,pix_ct,data)    # Pulling pixel data for that image
    img_label = get_image_label(img_num, labels)    # Pulling label for that image    

    # Initiating the activator and parameter arrays
    a = [None] * len(neuron_ct)
    z = [None] * len(neuron_ct)
    a[0] = np.array(img_raw) # Setting first activator array with image pixels

    # FORWARD PROPEGATION
    for i in range(1, len(neuron_ct)):
        z[i], a[i] = calc_activations(w[i],a[i-1],b[i])


    # COST
    y[n] = one_hot_vec[img_label]   # target for this image
    e[n] = (a[-1] - y[n]) ** 2      # Elemental error for this image
    c[n] = np.mean(e[n])            # Average cost for these parametes for this one image across all its actiavotrs

avg_c = np.mean(np.array(c[start:stop]))        # Average cost for these parameters across many images

print(avg_c)
