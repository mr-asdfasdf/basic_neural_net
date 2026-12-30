
# -------------------------------------------------
# -------------------------------------------------
# Script to train the parameters using a neural net
# -------------------------------------------------
# -------------------------------------------------


import numpy as np
import matplotlib.pyplot as plt
import copy
import pickle
import gzip
from neural_visualizer import create_visualizer, update_weights, update_cost, update_last_image
# import os
# os.environ["OPENBLAS_NUM_THREADS"] = "1"

# ------------------------------------
# FUNCTIONS
# ------------------------------------
np.random.seed(199)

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

def show_image_window(image_raw,rows,cols,image_label):
    grid = np.array(image_raw).reshape(rows,cols)
    plt.imshow(grid, cmap="gray")
    plt.title(image_label)
    plt.show()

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


# --------------------------------
# IMPORT TRAINING DATA
# --------------------------------
path = "data/mnist/train-images-idx3-ubyte.gz"
path_l = "data/mnist/train-labels-idx1-ubyte.gz"

data = load_idx(path)                                       # Image pixel data, 0 to 255
labels = load_idx(path_l)                                   # Image label data

magic_l = int.from_bytes(labels[0:4], "big")                # Explains how information is format in IDX, says 1-D
count_l = int.from_bytes(labels[4:8], "big")                # Says how many information pieces are contained in IDX
print(magic_l, count_l)                                     # expect 2049 60000


magic = int.from_bytes(data[0:4], "big")                    # Explains how information is format in IDX, says 3-D
count = int.from_bytes(data[4:8], "big")                    # Says how many information pieces are contained in IDX
rows  = int.from_bytes(data[8:12], "big")                   # Says size of second dimension
cols  = int.from_bytes(data[12:16], "big")                  # Says size of third dimenion
print(magic, count, rows, cols)                             # expect 2051 60000 28 28

pix_ct = rows * cols                                        # Number of pixels in an image


# Sets up a target vector which is used to convert a images label to a 10x1 vector
label_to_target_vec = [None] * 10
for i in range(10):
    label_to_target_vec[i] = np.zeros((10,1))
    label_to_target_vec[i][i] = 1


# -------------------------------
# MAIN SCRIPT
# -------------------------------

# Setting Up Nerual Networks Layer Archetecture
neuron_ct = np.array([pix_ct, 24, 24, 10])  # NUMBER OF ACTIVE NEURONS AT EACH LEVEL
num_levels = len(neuron_ct)                 # Number of levesl
num_layers = len(neuron_ct) - 1             # Number of layers

# Main Parameters
num_steps  = 10000              # Number of steps of training
batch_size = 100                # Number of images to average their gradients together per step
learning_rate = 5               # Learning rate, how much to update the parameters based of their gradients
export_file_name = "param2.pkl"     # Name of file the final parameters will be saved as, in a pickle file, [.pkl]

if __name__ == "__main__":
    # -------------------------------
    # Creating initial parameter arrays
    # -------------------------------
    # Initiallizing parameter arrays
    w = [None] * num_levels
    b = [None] * num_levels

    # Filling parameter arrays with random numbers
    for i in range(1, len(neuron_ct)): 
        w[i] = create_weights(neuron_ct[i], neuron_ct[i-1])
        b[i] = create_biases(neuron_ct[i])


    # ----------------------------
    # Main Loop
    # ---------------------------- 
    # Loop for each training step using gradient descent
    #       1) Forward propegation based on current parameters, do it for entire batch of images 
    #       2) Backward propegation to calculate the gradients of W and B, using partial derivaties, do it for entire batch of images 
    #       4) Average the gradients together for the entire batch of images
    #       3) Use the average gradients of bath to modify the parameters based of the learning rate

    # ----------------------------
    # Live Plotting and Live Neural Visulaizer, as training happens
    # ---------------------------- 
    smoothing_window = 100
    cost_history = []
    smooth_cost_history = []
    plt.ion()
    fig, fig_cost = plt.subplots()
    curve, = fig_cost.plot([], [])
    smooth_curve, = fig_cost.plot([], [])
    fig_cost.set_xlabel("step")
    fig_cost.set_ylabel("avg cost")
    fig_cost.set_ylim(0, 0.15)
    fig_cost.set_xlim(0, num_steps)

    # Initializing Neural Visulaizer
    vis = create_visualizer(neuron_ct, rows, cols, num_steps)

    # ----------------------------
    # TRAINING LOOP, runs once for each training step, runs {num_steps} times
    # ---------------------------- 
    for s in range(num_steps):    
        # Take the batch of images from a random location in the training data set, so we use different batch of images every step                         
        start = np.random.randint(0, count - batch_size)   
        stop = start + batch_size
        print(f"Img Batch start at: {start}")

        # Initialize outputs, one entry for each image in the batch
        y_img = [None] * batch_size
        e_img = [None] * batch_size
        c_img = [None] * batch_size

        # Initialize the running sums of the gradients for the enitre batch 
        sum_Pc_Pw = [None] * num_levels
        sum_Pc_Pb = [None] * num_levels
        for L in range (num_layers, 0 , -1):
            sum_Pc_Pw[L] = np.zeros(w[L].shape)
            sum_Pc_Pb[L] = np.zeros(b[L].shape)

        # Initialize the average of the gradients for the enitre batch 
        avg_Pc_Pw = [None] * num_levels
        avg_Pc_Pb = [None] * num_levels
        for L in range (num_layers, 0 , -1):
            avg_Pc_Pw[L] = np.zeros(w[L].shape)
            avg_Pc_Pb[L] = np.zeros(b[L].shape)

        # ----------------------------
        # PROPEGATION LOOP, runs once for each image in the batch, runs {batch_size} times, per training step
        # ---------------------------- 
        for n in range(start, stop):

            # 
            img_num = n                                     # Image number to be tested
            img_raw = get_image_raw(img_num,pix_ct,data)    # Pulling pixel data for that image
            img_label = get_image_label(img_num, labels)    # Pulling label for that image    
            # print(f"N = {n}")

            # Initiating the activator and parameter arrays, for the single image currently being tested.
            a = [None] * num_levels
            z = [None] * num_levels
            Pc_Pa = [None] * num_levels
            Pa_Pz = [None] * num_levels
            Pz_Pw = [None] * num_levels
            Pz_Pb = [None] * num_levels
            Pz_Pa = [None] * num_levels
            Pc_Pw = [None] * num_levels
            Pc_Pb = [None] * num_levels

            # Setting first activator array with the image pixels data
            a[0] = np.array(img_raw)        

            # ------------------------------
            # FORWARD PROPEGATION
            # ------------------------------
            # FFor each layer of this image's propegation, calculate the next layers activations based on the current parameters
            for i in range(1, len(neuron_ct)):
                z[i], a[i] = calc_activations(w[i],a[i-1],b[i])

            # Calculate the cost for this one image, based on the current parameters
            y_img[n-start] = label_to_target_vec[img_label]             # Populating target for this image
            e_img[n-start] = (a[-1] - y_img[n-start]) ** 2      # Elemental error for this image
            c_img[n-start] = np.mean(e_img[n-start])            # Average cost for these parametes for this one image across all its actiavotrs
            
            # print(f"c is {c_img[n]}")

            # ----------------------------
            # BACKWARD PROPEGATION
            # ---------------------------
            # For each layer of this images propegation, calculate the partial derivates, based on current parameters 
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

            # Keep a running sum of the partial deriviaties (gradients) for each layer for this batch of images  
            for L in range (num_layers, 0 , -1):
                sum_Pc_Pw[L] = sum_Pc_Pw[L] + Pc_Pw[L]
                sum_Pc_Pb[L] = sum_Pc_Pb[L] + Pc_Pb[L]
            # print(sum_Pc_Pb)


        # ----------------------------
        # GRADIENT DESCENT FOR THIS TRAINING STEP
        # ---------------------------
        # Once done summing up the partial derivates (gradients) for each layer for all the images in this batch, 
        # find the average gradients for this training step. 
        for L in range (num_layers, 0 , -1):
            avg_Pc_Pw[L] = sum_Pc_Pw[L] / batch_size
            avg_Pc_Pb[L] = sum_Pc_Pb[L] / batch_size
        
        # Also calculate the average cost for these parameters across this batch of images for this training step
        avg_c_img = np.mean(c_img[0:batch_size])        
        print(f"s is {s}, avg_c is {avg_c_img}") 
        # print(avg_Pc_Pw) 

        # Plot live cost function results
        cost_history.append(avg_c_img)
        smooth_cost_history.append(np.mean(cost_history[-smoothing_window:]))
        if s % 20 == 0:
            curve.set_data(range(len(cost_history)), cost_history)
            smooth_curve.set_data(range(len(smooth_cost_history)), smooth_cost_history)
            fig_cost.relim()
            # fig_cost.autoscale_view(scaley=False)
            fig_cost.set_title(f"Training Step = {s}   Cost = {smooth_cost_history[-1]:.4f}")
            update_cost(vis, s, cost_history, smooth_cost_history)
            update_last_image(vis, a, y_img[-1], e_img[-1], c_img[-1], batch_size)
            update_weights(vis, w)
            plt.pause(0.001)


        # Update parameters based off the average gradients and learning rate for this training step
        for L in range (num_layers, 0 , -1):
            w[L] = w[L] - avg_Pc_Pw[L] * learning_rate
            b[L] = b[L] - avg_Pc_Pb[L] * learning_rate



    # ----------------------------
    # Exporting the trained parameters
    # ---------------------------
    # Once all training steps are complete export and save the final parameters 
    with open(export_file_name, "wb") as f:
        pickle.dump((w,b), f)

    plt.ioff()
    plt.show()