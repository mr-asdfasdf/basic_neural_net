
# -------------------------------------
# -------------------------------------
# # Script to test the trained parameters
# -------------------------------------
# -------------------------------------

import numpy as np
import matplotlib.pyplot as plt
from neural_train import load_idx, calc_activations, get_image_raw, get_image_label, show_image_window    # Import functions
from neural_train import pix_ct, num_levels, neuron_ct, label_to_target_vec, rows, cols   # Import variables
import pickle
from neural_visualizer import create_visualizer, update_weights, browse_results
# -------------------------------------
# Open the parameters to be tested
# -------------------------------------
import_file_name = "param1.pkl"
with open(import_file_name, "rb") as f:
    w, b = pickle.load(f)
neuron_ct = [w[1].shape[1]] + [len(layer) for layer in w[1:]]
num_levels = len(neuron_ct)

# -------------------------------------
# Import new testing data set 
# -------------------------------------
path = "data/mnist/t10k-images-idx3-ubyte.gz"
path_l = "data/mnist/t10k-labels-idx1-ubyte.gz"

data = load_idx(path)                                       # Image pixel data, 0 to 255
labels = load_idx(path_l)                                   # Image label data

# -------------------------------------
# Choose what to test
# -------------------------------------
batch_size = 100                # Num of images to test on
start = 100                     # Where in the data to take the test images from
stop = start + batch_size


# -------------------------------------
# Initialize result arrays
# -------------------------------------
a_img = [None] * batch_size                 # Resultant final activation for each image
y_img = [None] * batch_size                 # Correct final activation for each image
e_img = [None] * batch_size                 # Resultant Error for each image
c_img = [None] * batch_size                 # Resultant Cost for each image

confidence          = [None] * batch_size   # Confidene in the final guess for each image
guess               = [None] * batch_size   # Final guess for each image
answer              = [None] * batch_size   # Correct answer for each image
score               = [None] * batch_size   # Score fore each image, [1 == correct, 0 == incorrect]
confidence_answer   = [None] * batch_size   # Confidence in the actual correct answer, when correct this equals {confidence}

# -------------------------------------
# Initialize Neural Visulaizer
# -------------------------------------
all_a = [None] * batch_size

# -------------------------------------
# Main Loop,runs forward propegation for each image, and records its score
# -------------------------------------
for n in range(start, stop): 

    # Resetting the index to 0 since {start} is some random number
    ii = n - start                                  # Should be {0} in first pass
    # print(f"N = {n}")

    # Retrieivng pixel data and correct label for the image being tested
    img_num = n                                     # Image number to be tested
    img_raw = get_image_raw(img_num,pix_ct,data)    # Pulling pixel data for that image
    img_label = get_image_label(img_num, labels)    # Pulling label for that image    
    
    # Initiating the activator arrays
    a = [None] * num_levels
    z = [None] * num_levels
    
    # Setting first activator array with the image pixels data
    a[0] = np.array(img_raw)        

    # ------------------------------
    # FORWARD PROPEGATION
    # ------------------------------
    # For each layer of this image's propegation, calculate the next layers activations based on the current parameters
    for i in range(1, len(neuron_ct)):
        z[i], a[i] = calc_activations(w[i],a[i-1],b[i])

    # Record the resultant arrays
    a_img[ii] = a[-1]                                       # Resultant final activation for each image                  
    y_img[ii] = label_to_target_vec[img_label]                      # Correct final activation for each image

    # Record the results
    confidence[ii] = np.max(a_img[ii])                      # Confidene in the final guess for each image
    guess[ii] = np.argmax(a_img[ii])                        # Final guess for each image
    answer[ii] = np.argmax(y_img[ii])                       # Correct answer for each image
    score[ii] = 1 if guess[ii] == answer[ii] else 0         # Score fore each image, [1 == correct, 0 == incorrect]
    confidence_answer[ii] = a_img[ii][answer[ii],0]         # Confidence in the actual correct answer, when correct this equals {confidence}


    # -------------------------------------
    # Update Neural Visulaizer
    # -------------------------------------
    all_a[ii] = a
    # plt.pause(3 if score[ii] == 0 else 2)
    # wait(vis, 0.001, stop=(score[ii] == 0))

    # -------------------------------------
    # Show Wrong Answers
    # -------------------------------------
    # If the guess was wrong, show the image  and its confidence's to the user
    if score [ii] == 0:
        print(f"n is {n}")          # Show Image Number
        print(a_img[ii])            # Show final activation array for the images
        print(img_label)            # Show correct answer

        # Show image to user
        # show_image_window(img_raw,rows,cols,f"confidence = {confidence[ii]:.2f}, guess = {guess[ii]}, confidence_ans = {confidence_answer[ii]:.2f}, answer = {answer[ii]}" )



# ------------------------------
# Final Socring, tally up score and show some details
# ------------------------------
avg_confidence = np.mean(confidence)                # Average confidence of all the guesses in the test batch for this parmeters set
avg_score = np.mean(score)                          # Average Score over this test batch for this parameter set
print(f"avg confidence is {avg_confidence}")
print(f"avg score is {avg_score}")

# -------------------------------------
# Show Neural Visulaizer
# -------------------------------------
vis = create_visualizer(neuron_ct, rows, cols)
update_weights(vis, w, b)
browse_results(vis, all_a, answer, start)