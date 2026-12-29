

import numpy as np
import matplotlib.pyplot as plt
from view_image import load_idx, get_image_raw, get_image_label, show_image_window, show_image
from cost import calc_activations, pix_ct, data, labels, num_levels, neuron_ct, one_hot_vec, rows, cols
import copy
import pickle

with open("param1.pkl", "rb") as f:
    w, b = pickle.load(f)

batch_size = 100
start = 100
stop = start + batch_size

a_img = [None] * batch_size
y_img = [None] * batch_size
e_img = [None] * batch_size
c_img = [None] * batch_size
confidence = [None] * batch_size
guess = [None] * batch_size
answer = [None] * batch_size
score = [None] * batch_size
confidence_answer = [None] * batch_size

for n in range(start, stop):

    ii = n - start

    # print(f"N = {n}")
    img_num = n                                     # Image number to be tested
    img_raw = get_image_raw(img_num,pix_ct,data)    # Pulling pixel data for that image
    img_label = get_image_label(img_num, labels)    # Pulling label for that image    
    
    # Initiating the activator and parameter arrays
    a = [None] * num_levels
    z = [None] * num_levels
    a[0] = np.array(img_raw) # Setting first activator array with image pixels

    # ------------------------------
    # FORWARD PROPEGATION
    for i in range(1, len(neuron_ct)):
        z[i], a[i] = calc_activations(w[i],a[i-1],b[i])

    # COST
    a_img[ii] = a[-1]
    y_img[ii] = one_hot_vec[img_label]             # Populating target for this image
    e_img[ii] = (a[-1] - y_img[ii]) ** 2      # Elemental error for this image
    c_img[ii] = np.mean(e_img[ii])            # Average cost for these parametes for this one image across all its actiavotrs

    confidence[ii] = np.max(a_img[ii])
    guess[ii] = np.argmax(a_img[ii])
    answer[ii] = np.argmax(y_img[ii])
    score[ii] = 1 if guess[ii] == answer[ii] else 0
    confidence_answer[ii] = a_img[ii][answer[ii],0]

    # print(f"guess confidence is {confidence[ii]}")
    
    if score [ii] == 1:
        print(f"n is {n}")
        print(a_img[ii])
        print(img_label)
        show_image_window(img_raw,rows,cols,f"confidence = {confidence[ii]:.2f}, guess = {guess[ii]}, confidence_ans = {confidence_answer[ii]:.2f}, answer = {answer[ii]}" )

avg_confidence = np.mean(confidence)
avg_score = np.mean(score)
print(f"avg confidence is {avg_confidence}")
print(f"avg score is {avg_score}")
