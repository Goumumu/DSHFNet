import argparse
from skimage import io
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description='PyTorch Implementation of DeepCluster')
parser.add_argument('--data', metavar='DIR', default='availailable datasets/Ottawa/1', help='path to image')

global args
args = parser.parse_args()

img_name = args.data.split("\\")[-1]
print(img_name)
im1_path = args.data + 'im1.bmp'
im1 = io.imread(im1_path)[:, :, 0].astype(np.float32)
plt.imsave( img_name + '__outputs.jpeg',im1 , cmap='gray')