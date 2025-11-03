# -*- coding: utf-8 -*-
"""
@author: MD.Nazmuddoha Ansary
"""
from __future__ import print_function
#from termcolor import colored


from models import sim_net
import numpy as np 
import matplotlib.pyplot as plt
import os
from tensorflow.keras.preprocessing.image import img_to_array, load_img, save_img
import pywt
import cv2
import tensorflow as tf

def plot_buster_data(img,Xs) :
    plt.figure('BusterNet')
    
    plt.subplot(121)
    plt.imshow(img)
    plt.title(' Forged image ')
    
    plt.subplot(122)
    plt.title('Similiarity Prediction')
    plt.imshow(Xs)
    #plt.imsave('save.jpg',Xs)

    plt.show()
    plt.clf()
    plt.close()

def rgb2gray(rgb):

    r, g, b = rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b

    return gray

def test_prediction(test_path, result_path):
    # models
    sim=sim_net()
    # load weights
    sim.load_weights(os.path.join(os.getcwd(),'model_weights','sim_net.h5'))

    img_list = os.listdir(test_path)

    for i in range(len(img_list)):
        img=load_img(test_path + '\\' + img_list[i],color_mode="rgb",target_size=(256,256))
        arr=rgb2gray((img_to_array(img).astype('float32'))/255)
        # print('IMG:{}'.format(arr.shape))

        c = pywt.swt2(arr, 'db2', level=2)
    
        c0 = c[1][0]
        c1 = np.sqrt((c[0][1][0]*c[0][1][0]+c[0][1][1]*c[0][1][1]+c[0][1][2]*c[0][1][2])/3)
        c2 = np.sqrt((c[1][1][0]*c[1][1][0]+c[1][1][1]*c[1][1][1]+c[1][1][2]*c[1][1][2])/3)

        tensor_s = np.expand_dims(np.stack((c0,c1,c2),axis=-1),axis=0)
        # print('SIM_IN:{}'.format(tensor_s.shape))

        sim_p=sim.predict(tensor_s)[0] # plot
        # print('SIM_out:{}'.format(sim_p.shape))
    
        # plot_buster_data(img,np.squeeze(sim_p))
        name = img_list[i].split(".")[0]
        save_img(result_path + '\\' + name + '_result.png', sim_p)




if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Image Predictions')
    parser.add_argument("--test_path", help="/path/to/imagefile/ext")
    parser.add_argument("--result_path", help="/path/to/imagefile/ext")
    args = parser.parse_args()
    test_path=args.test_path
    result_path=args.result_path
    test_prediction(test_path, result_path)
