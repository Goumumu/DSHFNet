import argparse
import os
import pickle
import time

# import faiss
import numpy as np
from sklearn.metrics.cluster import normalized_mutual_info_score
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torchvision.transforms as transforms

import matplotlib.pyplot as plt

from utils import *
from model.DSHFNet import SSLCNetPseudo

from sklearn.preprocessing import MinMaxScaler
parser = argparse.ArgumentParser(description='PyTorch Implementation of DeepCluster')
# parser.add_argument('data', metavar='DIR', default='.\\data\\Yellow_River', help='path to image')
parser.add_argument('--data', metavar='DIR', default='availailable datasets/Ottawa/1', help='path to image')
# parser.add_argument('--data', metavar='DIR', default='2/test/', help='path to image')
parser.add_argument('--arch', '-a', type=str, metavar='ARCH',
                    choices=['lenet', 'alexnet',  'DDNet', 'DSHNet', 'OSMNet'], default='DSHFNet',
                    help='CNN architecture (default: lenet)')
parser.add_argument('--sobel', action='store_true', help='Sobel filtering')
parser.add_argument('--clustering', type=str, choices=['Kmeans', 'PIC'],
                    default='Kmeans', help='clustering algorithm (default: Kmeans)')

parser.add_argument('--nmb_cluster', '--k', type=int, default=15,
                    help='number of cluster for k-means (default: 2)')

""" Training dataset"""

# 处理数据集
class TrainDS(torch.utils.data.Dataset):
    def __init__(self, x_train, y_train):
        self.len = x_train.shape[0]
        self.x_data = torch.FloatTensor(x_train)
        self.y_data = torch.LongTensor(y_train)

    def __getitem__(self, index):
        # 根据索引返回数据和对应的标签



        # x=torch.FloatTensor(data_rotate(self.x_data[index].cpu().numpy()))
        # y=torch.FloatTensor(gasuss_noise(self.y_data[index]))
        # x=torch.FloatTensor(datarotate(self.x_data[index]))
        # return x,self.y_data[index]
        return self.x_data[index], self.y_data[index]

    def __len__(self):

        # 返回文件数据的数目
        return self.len


def main():
    global args
    args = parser.parse_args()
    img_name = args.data.split("\\")[-1]
    im1_path = args.data + 'im1.bmp'
    im2_path = args.data + 'im2.bmp'
    imgt_path = args.data + 'gt.bmp'

    # important parameter
    patch_size = 7

    if 'Yellow_River' in im1_path:
        # read image, and then tranform to float32
        im1 = io.imread(im1_path)[:, :].astype(np.float32)
        im2 = io.imread(im2_path)[:, :].astype(np.float32)
        print("im1.shape is {}".format(im1.shape))  # (289, 257)
        im_gt = io.imread(imgt_path)[:, :].astype(np.float32)
        print("im_gt.sh ape is {}".format(im_gt.shape))  # (289, 257)
    else:
        # read image and convert to grayscale if it's RGB
        im1 = io.imread(im1_path)
        im2 = io.imread(im2_path)

        # Convert RGB to grayscale if necessary
        if len(im1.shape) == 3:  # If image is RGB
            im1 = np.mean(im1, axis=2)   # Convert to grayscale
        if len(im2.shape) == 3:   # If image is RGB
            im2 = np.mean(im2, axis=2)  # Convert to grayscale

        # Convert to float32
        im1 = im1.astype(np.float32)
        im2 = im2.astype(np.float32)
        print("im1.shape is {}".format(im1.shape))


    im_di = dicomp(im1, im2)
    print("im_di.shape is {}".format(im_di.shape))  # (289, 257)
    ylen, xlen = im_di.shape
    pix_vec = im_di.reshape([ylen * xlen, 1])

    # hiearchical FCM clustering
    # in the preclassification map,
    # pixels with high probability to be unchanged are labeled as 1
    # pixels with high probability to be changed are labeled as 2
    # pixels with uncertainty are labeled as 1.5
    preclassify_lab = hcluster(pix_vec, im_di)
    print("preclassify_lab.shape is {}".format(preclassify_lab.shape))
    print('... ... hiearchical clustering finished !!!')

    mdata = np.zeros([im1.shape[0], im1.shape[1], 3], dtype=np.float32)
    mdata[:, :, 0] = im1
    mdata[:, :, 1] = im2
    mdata[:, :, 2] = im_di
    mlabel = preclassify_lab

    x_train, y_train = createTrainingCubes(mdata, mlabel, patch_size)
    x_train = x_train.transpose(0, 3, 1, 2)
    print('... x train shape: ', x_train.shape)  # (10000, 3, 7, 7)
    print('... y train shape: ', y_train.shape)  # (74273, 3, 7, 7)

    x_test = createTestingCubes(mdata, patch_size)
    x_test = x_test.transpose(0, 3, 1, 2)
    print('... x test shape: ', x_test.shape)

    # 创建 trainloader 和 testloader
    trainset = TrainDS(x_train, y_train)
    # train_loader = torch.utils.data.DataLoader(dataset=trainset, batch_size=128, shuffle=True, num_workers=2)
    train_loader = torch.utils.data.DataLoader(dataset=trainset, batch_size=128, shuffle=True, num_workers=0)

    # 使用GPU训练，可以在菜单 "代码执行工具" -> "更改运行时类型" 里进行设置
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    istrain = True
    # 网络放到GPU上
    net = SSLCNetPseudo().to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    net.train()

    if os.path.exists(img_name + '_' + args.arch + '_model.pth'):
        ## 读取模型
        model_load = net
        state_dict = torch.load(img_name + '_' + args.arch + '_model.pth')
        model_load.load_state_dict(state_dict['model'])
    else:
        # 开始训练
        total_loss = 0
        for epoch in range(300):
            for i, (inputs, labels) in enumerate(train_loader):
                print()
                inputs = inputs.to(device)
                labels = labels.to(device)
                # 优化器梯度归零
                optimizer.zero_grad()
                # 正向传播
                outputs = net(inputs)
                # 计算损失
                loss = criterion(outputs, labels)
                # 计算差异图
                # A = outputs - inputs  # 示例差异图计算
                A=  im_di
                A_norm = compute_difference_map(A)

                # 计算消融系数
                delta = 1 / (1 + torch.exp(-A_norm))

                # 计算自适应权重
                losses = [loss.item()]  # 假设有多个损失
                W_i = adaptive_weight_loss(torch.tensor(losses), delta)

                # 更新损失
                W_i = W_i.to(device)
                loss = loss.to(device)
                L_prime = W_i * loss
                # 反向传播
                L_prime = L_prime.mean()

                L_prime.backward()
                optimizer.step()
                total_loss += loss.item()
            print('[Epoch: %d]  [loss avg: %.4f]  [current loss: %.4f]' % (
            epoch + 1, total_loss / (epoch + 1), loss.item()))
        print('Finished Training')
        model = net
        torch.save({'model': model.state_dict()}, img_name + '_' + args.arch + '_model.pth')

    # 逐像素预测类别
    istrain = False
    net.eval().cuda()
    outputs = np.zeros((ylen, xlen))
    glo_fin = torch.Tensor([]).cuda()
    dct_fin = torch.Tensor([]).cuda()
    for i in range(ylen):
        for j in range(xlen):
            if preclassify_lab[i, j] != 1.5:
                outputs[i, j] = preclassify_lab[i, j]
            else:
                img_patch = x_test[i * xlen + j, :, :, :]
                img_patch = img_patch.reshape(1, img_patch.shape[0], img_patch.shape[1], img_patch.shape[2])
                img_patch = torch.FloatTensor(img_patch).to(device)
                prediction = net(img_patch)

                prediction = np.argmax(prediction.detach().cpu().numpy(), axis=1)
                outputs[i, j] = prediction + 1
        if (i + 1) % 50 == 0:
            print('... ... row', i + 1, ' handling ... ...')

    outputs = outputs - 1

    # plt.imshow(outputs, 'gray')
    # plt.imsave(".\\save\\" + img_name +'_outputs.jpeg', outputs)
    plt.imsave(img_name + '_' + args.arch + '_outputs.jpeg', outputs, cmap='gray')

    res = outputs * 255
    res = postprocess(res)
    # evaluate(im_gt, res)
    # plt.imshow(res, 'gray')
    plt.imsave(img_name + '_' + args.arch + '_res.jpeg', res, cmap='gray')


def compute_difference_map(A):
    # 计算归一化差异图
    scaler = MinMaxScaler()
    A_norm = torch.tensor(scaler.fit_transform(A))

    # min_A = torch.tensor.min(A)
    # max_A = torch.tensor.max(A)
    # A_norm = (A - min_A) / (max_A - min_A + 1e-10)  # 防止除以零
    return A_norm

def adaptive_weight_loss(losses, delta):
    """
    计算自适应权重
    :param losses: 各个损失值的列表
    :param delta: 消融系数
    :return: 更新后的损失值
    """
    exp_weights = torch.exp(-delta * losses)
    W_i = exp_weights / torch.sum(exp_weights)  # 归一化权重
    return W_i


if __name__ == '__main__':
    main()

'''
yellow_river
Change detection results ==>
 ... ... FP:   1291
 ... ... FN:   2333
 ... ... OE:   3624
 ... ... PCC:  95.12
 ... ... KC:  95.42
'''

'''
ottawa
85451
16049
 Change detection results ==>
 ... ... FP:   762
 ... ... FN:   885
 ... ... OE:   1647
 ... ... PCC:  98.38
 ... ... KC:  98.52
'''

'''
52926
12610
 Change detection results ==>
 ... ... FP:   265
 ... ... FN:   654
 ... ... OE:   919
 ... ... PCC:  98.60
 ... ... KC:  98.93
'''
