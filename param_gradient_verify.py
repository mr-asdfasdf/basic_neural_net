  

# NOT ACTIVELY USED

# Add this back into param_train.py to verify the gradient is correct
# This code makes a small change to 1 parameter (test_pont)  and runs forward propegation
# Then calculates the differenc in the cost and divides it by the size of the changes to calculate the slope (gradient) manually
# Then it compares it to the gradient calculated via the partial derviative methods.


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
                
                # y_img_test[n] = one_hot_vec[img_label]                    # target for this image
                # e_img_test[n] = (a_test[-1] - y_img_test[n]) ** 2         # Elemental error for this image
                # c_img_test[n] = np.mean(e_img_test[n])                    # Average cost for these parametes for this one image across all its actiavotrs
                # c_delta = c_img_test[n] - c_img[n]
                # c_slope = c_delta / w_delta

                # print(c_slope)
                # print(Pc_Pw[L][test_point_1,test_point_2])

            for L in range (num_layers, 0 , -1):
                sum_Pc_Pw[L] = sum_Pc_Pw[L] + Pc_Pw[L]
                sum_Pc_Pb[L] = sum_Pc_Pb[L] + Pc_Pb[L]
            # print(sum_Pc_Pb)
