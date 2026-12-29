


import numpy as np
import matplotlib.pyplot as plt
from view_image import load_idx, get_image_raw, get_image_label, show_image_window, show_image
import copy
import pickle


# --------------------------------
# IMPORT TRAINING DATA
# --------------------------------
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

# Set up target vectors for images
# One Hot Vector
one_hot_vec = [None] * 10
for i in range(10):
    one_hot_vec[i] = np.zeros((10,1))
    one_hot_vec[i][i] = 1


# ------------------------------------
# Setting Up layer archetecture
# ------------------------------------

neuron_ct = np.array([pix_ct, 16, 16, 10])  # NUMBER OF ACTIVE NEURONS AT EACH LEVEL
num_levels = len(neuron_ct)                 # Number of levesl
num_layers = len(neuron_ct) - 1             # Number of layers




# ------------------------------------
# FUNCTIONS
# ------------------------------------
np.random.seed(199)

def create_weights(j,k):
    return np.random.randn(j,k) / (k ** 0.5)

def create_biases(j):
    return np.zeros([j,1])

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_deriv(z):
    sig = sigmoid(z)
    return sig * (1-sig)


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

def get_partial_derivs(L, n, a, y, z, w, Pc_Pa):
    if L == num_layers:
        Pc_Pa = np.array(2 * (a[L] - y[n])) / len(a[L])
    else:
        Pc_Pa = Pc_Pa
    Pa_Pz = sigmoid_deriv(z[L])
    Pz_Pw = a[L-1].T
    Pz_Pb = np.ones((len(a[L]),1))
    Pz_Pa = w[L]

    Pc_Pw = Pc_Pa * Pa_Pz * Pz_Pw
    Pc_Pb = Pc_Pa * Pa_Pz * Pz_Pb
    Pc_Pa_new = ((Pc_Pa * Pa_Pz).T @ Pz_Pa).T

    return {
        "Pc_Pa": Pc_Pa,
        "Pa_Pz": Pa_Pz,
        "Pz_Pw": Pz_Pw,
        "Pz_Pb": Pz_Pb,
        "Pz_Pa": Pz_Pa,
        "Pc_Pw": Pc_Pw,
        "Pc_Pb": Pc_Pb,
        "Pc_Pa_new": Pc_Pa_new
    }

if __name__ == "__main__":
    # -------------------------------
    # Creating initial parameter arrays
    # -------------------------------

    # Filling parameter arrays with random numbers
    w = [None] * num_levels
    b = [None] * num_levels

    for i in range(1, len(neuron_ct)): 
        w[i] = create_weights(neuron_ct[i], neuron_ct[i-1])
        b[i] = create_biases(neuron_ct[i])

    # ----------------------------
    # Main Loop
    # ---------------------------- 


    for s in range(10000):
        batch_size = 100 # Number of images to average their gradiants together per step
        start = np.random.randint(0, count - batch_size)
        stop = start + batch_size

        print(f"Img Batch start at: {start}")

        y_img = [None] * batch_size
        e_img = [None] * batch_size
        c_img = [None] * batch_size
        sum_Pc_Pw = [None] * num_levels
        sum_Pc_Pb = [None] * num_levels
        avg_Pc_Pw = [None] * num_levels
        avg_Pc_Pb = [None] * num_levels

        for L in range (num_layers, 0 , -1):
            sum_Pc_Pw[L] = np.zeros(w[L].shape)
            sum_Pc_Pb[L] = np.zeros(b[L].shape)
            avg_Pc_Pw[L] = np.zeros(w[L].shape)
            avg_Pc_Pb[L] = np.zeros(b[L].shape)

        for n in range(start, stop):

            # print(f"N = {n}")
            img_num = n                                     # Image number to be tested
            img_raw = get_image_raw(img_num,pix_ct,data)    # Pulling pixel data for that image
            img_label = get_image_label(img_num, labels)    # Pulling label for that image    

            # Initiating the activator and parameter arrays
            a = [None] * num_levels
            z = [None] * num_levels
            Pc_Pa = [None] * num_levels
            Pa_Pz = [None] * num_levels
            Pz_Pw = [None] * num_levels
            Pz_Pb = [None] * num_levels
            Pz_Pa = [None] * num_levels
            Pc_Pw = [None] * num_levels
            Pc_Pb = [None] * num_levels
            a[0] = np.array(img_raw) # Setting first activator array with image pixels

            # ------------------------------
            # FORWARD PROPEGATION
            for i in range(1, len(neuron_ct)):
                z[i], a[i] = calc_activations(w[i],a[i-1],b[i])

            # COST
            y_img[n-start] = one_hot_vec[img_label]             # Populating target for this image
            e_img[n-start] = (a[-1] - y_img[n-start]) ** 2      # Elemental error for this image
            c_img[n-start] = np.mean(e_img[n-start])            # Average cost for these parametes for this one image across all its actiavotrs
            
            # print(f"c is {c_img[n]}")



            # ----------------------------
            # BACKWARD PROPEGATION
            for L in range (num_layers, 0 , -1):
                result = get_partial_derivs(L, n-start, a, y_img, z, w, Pc_Pa[L])
                # print(f"L is {L}")
                Pc_Pa[L] = result["Pc_Pa"]
                Pa_Pz[L] = result["Pa_Pz"]
                Pz_Pw[L] = result["Pz_Pw"]
                Pz_Pb[L] = result["Pz_Pb"]
                Pz_Pa[L] = result["Pz_Pa"]
                Pc_Pw[L] = result["Pc_Pw"]
                Pc_Pb[L] = result["Pc_Pb"]
                Pc_Pa[L-1] = result["Pc_Pa_new"]


                # # test
                # a_test = copy.deepcopy(a)
                # z_test = copy.deepcopy(z)
                # w_test = copy.deepcopy(w)
                # y_img_test = [None] * batch_size
                # e_img_test = [None] * batch_size
                # c_img_test = [None] * batch_size

                # if L > 1:
                #     test_point_1 = 8
                #     test_point_2 = 8
                # else:
                #     test_point_1 = 8
                #     test_point_2 = 406

                # w_delta = 0.000001
                # w_test[L][test_point_1,test_point_2] = w[L][test_point_1,test_point_2] + w_delta

                # for i in range(1, len(neuron_ct)):
                #         z_test[i], a_test[i] = calc_activations(w_test[i],a_test[i-1],b[i])
                

                # y_img_test[n] = one_hot_vec[img_label]              # target for this image
                # e_img_test[n] = (a_test[-1] - y_img_test[n]) ** 2       # Elemental error for this image
                # c_img_test[n] = np.mean(e_img_test[n])                  # Average cost for these parametes for this one image across all its actiavotrs

            
                
                # c_delta = c_img_test[n] - c_img[n]
                # c_slope = c_delta / w_delta

                # print(c_slope)
                # print(Pc_Pw[L][test_point_1,test_point_2])

            for L in range (num_layers, 0 , -1):
                sum_Pc_Pw[L] = sum_Pc_Pw[L] + Pc_Pw[L]
                sum_Pc_Pb[L] = sum_Pc_Pb[L] + Pc_Pb[L]
            # print(sum_Pc_Pb)


        avg_c_img = np.mean(c_img[0:batch_size])        # Average cost for these parameters across many images


        for L in range (num_layers, 0 , -1):
            avg_Pc_Pw[L] = sum_Pc_Pw[L] / batch_size
            avg_Pc_Pb[L] = sum_Pc_Pb[L] / batch_size

        print(f"s is {s}, avg_c is {avg_c_img}")
        # print(avg_Pc_Pw) 

        # weight update
        rate = 5
        for L in range (num_layers, 0 , -1):
            w[L] = w[L] - avg_Pc_Pw[L] * rate
            b[L] = b[L] - avg_Pc_Pb[L] * rate



    with open("param1.pkl", "wb") as f:
        pickle.dump((w,b), f)