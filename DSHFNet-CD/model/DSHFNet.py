"""
SSLCNet (Short-term Shortcut and Long-term Concatenation)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from cachetools import FIFOCache
# from aa1 import MultFcaLayer
from model.SEFCA import MultFcaLayer
from sklearn.decomposition import PCA
class L2NormDense(nn.Module):
    def __init__(self):
        super(L2NormDense,self).__init__()
        self.eps = 1e-10

    def forward(self, x):
        norm = torch.sqrt(torch.sum(x * x, dim = 1) + self.eps)
        x = x / norm.unsqueeze(1).expand_as(x)
        return x


class BasicBlock(nn.Module):

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        # residual function
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels * BasicBlock.expansion, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels * BasicBlock.expansion)
        )

        # shortcut
        self.shortcut = nn.Sequential()

        # the shortcut output dimension is not the same with residual function
        # use 1*1 convolution to match the dimension
        if stride != 1 or in_channels != BasicBlock.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * BasicBlock.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * BasicBlock.expansion)
            )

        #

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.residual_function(x) + self.shortcut(x))


class SSLCNet(nn.Module):

    def __init__(self, block, num_block):
        super().__init__()

        self.in_channels = 32

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True))

        self.conv2_x = self._make_layer(block, 32, num_block[0], 1)
        self.conv3_x = self._make_layer(block, 64, num_block[1], 1)
        self.conv4_x = self._make_layer(block, 128, num_block[2], 1)

        self.conv2 = nn.Sequential(
            nn.Dropout(0.1),
            nn.Conv2d(160, 9, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(9))

        self.conv_cat = nn.Sequential(
            nn.Conv2d(96, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True))

    def _make_layer(self, block, out_channels, num_blocks, stride):
        """
        Args:
            block: block type, basic block or bottle neck block
            out_channels: output depth channel number of this layer
            num_blocks: how many blocks per layer
            stride: the stride of the first block of this layer
        """

        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion

        return nn.Sequential(*layers)

    def input_norm(self, x):
        batch_size = x.size(0)
        channels = x.size(1)
        height = x.size(2)
        width = x.size(3)
        
        flat = x.reshape(batch_size, channels*height*width)
        mp = torch.mean(flat, dim=1)
        sp = torch.std(flat, dim=1) + 1e-7
        
        normalized = (x - mp.view(batch_size, 1, 1, 1).expand_as(x)) / sp.view(batch_size, 1, 1, 1).expand_as(x)
        return normalized

    def forward(self, x):
        output1 = self.conv1(self.input_norm(x))
        output2 = self.conv2_x(output1)
        output = self.conv3_x(output2)
        output = self.conv_cat(torch.cat([output, output1], 1))
        output = self.conv4_x(output)
        output = self.conv2(torch.cat([output, output2], 1))

        return output


class SSLCNetPseudo(nn.Module):
    """SSLCNetPseudo model definition
    """
    def __init__(self):
        super(SSLCNetPseudo, self).__init__()
        self.ResNet_Opt = SSLCNet(BasicBlock, [1, 1, 1, 1])
        
        # # 定义 FPN 层
        # self.fpn_layers = nn.ModuleList([
        #     nn.Conv2d(9, 256, kernel_size=1),
        #     nn.Conv2d(256, 128, kernel_size=1),
        #     nn.Conv2d(128, 64, kernel_size=1),
        #     nn.Conv2d(64, 32, kernel_size=1),
        #     nn.Conv2d(32, 16, kernel_size=1)
        # ])

        # 定义自下而上的 FPN 层
        self.down_fpn_layers = nn.ModuleList([
            nn.Conv2d(9, 256, kernel_size=1),
            nn.Conv2d(256, 128, kernel_size=1),
            nn.Conv2d(128, 64, kernel_size=1),
            nn.Conv2d(64, 32, kernel_size=1),
            nn.Conv2d(32, 16, kernel_size=1)
        ])

        # 定义自上而下的 FPN 层
        self.up_fpn_layers = nn.ModuleList([
            nn.ConvTranspose2d(16, 32, kernel_size=2, stride=2),
            nn.ConvTranspose2d(32, 64, kernel_size=2, stride=2),
            nn.ConvTranspose2d(64, 128, kernel_size=2, stride=2),
            nn.ConvTranspose2d(128, 256, kernel_size=2, stride=2),
            nn.ConvTranspose2d(256, 512, kernel_size=2, stride=2)
        ])

        # 定义全局平均池化层
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)

        # 定义 U-Net 编码器层
        self.encoder1 = nn.Conv2d(512, 256, kernel_size=3, padding=1)
        self.encoder2 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.encoder3 = nn.Conv2d(128, 64, kernel_size=3, padding=1)

        # 定义 U-Net 解码器层
        self.decoder1 = nn.ConvTranspose2d(64, 128, kernel_size=2, stride=2)
        self.decoder2 = nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2)
        self.decoder3 = nn.ConvTranspose2d(256, 512, kernel_size=2, stride=2)

        # # 定义 MLP 模块
        # self.mlp = nn.Sequential(
        #     nn.Linear(512, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, 2)  # 假设有两个类别
        # )

        # 定义 MLP 模块
        self.mlp = nn.Sequential(
            nn.Linear(512 * 14 * 14, 256),  # 假设解码器输出尺寸为 (128, 8, 8)，可以根据实际情况调整
            nn.ReLU(),
            nn.Linear(256, 2)  # 假设有两个类别
        )

    def input_norm(self, x):
        batch_size = x.size(0)
        channels = x.size(1)
        height = x.size(2)
        width = x.size(3)
        
        flat = x.reshape(batch_size, channels * height * width)
        mp = torch.mean(flat, dim=1)
        sp = torch.std(flat, dim=1) + 1e-7
        
        normalized = (x - mp.view(batch_size, 1, 1, 1).expand_as(x)) / sp.view(batch_size, 1, 1, 1).expand_as(x)
        return normalized

    def softmax(self, z):
        """
        高效实现Softmax函数，避免数值溢出。
        输入:
            z: 输入向量或矩阵，形状为 (N, C)，其中 N 是样本数，C 是类别数。
        输出:
            概率分布，形状与输入相同。
        """
        # 按行减去最大值，提高数值稳定性
        z_max = torch.max(z, dim=1, keepdim=True)[0]
        z_stable = z - z_max
        
        # 计算指数
        exp_z = torch.exp(z_stable)
        
        # 计算Softmax
        softmax_output = exp_z / torch.sum(exp_z, dim=1, keepdim=True)
        
        return softmax_output

    def forward(self, input_opt):
        input_opt = self.input_norm(input_opt)
        features_opt = self.ResNet_Opt(input_opt)



        # print(123456)
        # # 提取局部特征
        # local_features = []
        # for i, layer in enumerate(self.fpn_layers):
        #     features_opt = layer(features_opt)
        #     local_features.append(features_opt)
        # print(234567)
        # # 将局部特征进行拼接
        # local_features = torch.cat(local_features, dim=1)
        #
        # # 提取全局特征
        # global_features = self.global_avg_pool(features_opt).view(input_opt.size(0), -1)
        # print(345678)
        # # 特征融合
        # combined_features = local_features + global_features.unsqueeze(-1).unsqueeze(-1)
        # print(456789)

        # 提取局部特征
        down_features = []
        for layer in self.down_fpn_layers:
            features_opt = layer(features_opt)
            down_features.append(features_opt)

        # 自上而下的特征融合
        for i in range(len(self.up_fpn_layers)):
            features_opt = self.up_fpn_layers[i](down_features[-(i + 1)])  # 从下到上
            if i < len(down_features) - 1:
                # features_opt = features_opt + down_features[-(i + 2)]  # 融合相应层

                target_shape= down_features[-(i + 2)].shape[2:]
                up_feature=F.interpolate(features_opt, size = target_shape, mode='bilinear', align_corners=False)
                features_opt = up_feature + down_features[-(i + 2)] # 融合相应层
            else:
                features_opt =features_opt


        # 创建 MultFcaLayer 模块
        mult_fca_layer = MultFcaLayer(channel=512, reduction=16, width=14, height=14).cuda()
        print(features_opt.size())
        # 通过  mult_fca_layer 处理 features_opt
        features_opt = mult_fca_layer(features_opt)

        # 提取全局特征
        global_features = self.global_avg_pool(features_opt).view(input_opt.size(0), -1)

        # 特征融合
        combined_features = features_opt + global_features.unsqueeze(-1).unsqueeze(-1)

        # U型 编码器
        enc1 = F.relu(self.encoder1(combined_features))
        enc2 = F.relu(self.encoder2(enc1))
        enc3 = F.relu(self.encoder3(enc2))

        # U型 解码器
        dec1 = self.decoder1(enc3)
        dec1 = F.interpolate(dec1, size=enc2.shape[2:], mode='bilinear', align_corners=False)
        dec1 = torch.cat((dec1, enc2), dim=1)  # 跳跃连接
        dec1 = F.relu(dec1)

        dec2 = self.decoder2(dec1)
        dec2 = F.interpolate(dec2, size=enc1.shape[2:], mode='bilinear', align_corners=False)
        dec2 = torch.cat((dec2, enc1), dim=1)  # 跳跃连接
        dec2 = F.relu(dec2)

      
        print(dec2.size())
        mult_fca_layer = MultFcaLayer(channel=512, reduction=16, width=14, height=14).cuda()
        # 通过  mult_fca_layer 处理 dec2
        dec2= mult_fca_layer(dec2)

        # # 将输出展平并通过 MLP
        # output_flat = dec2.view(dec2.size(0), -1)
        # mlp_output = self.mlp(output_flat)

        # 确保展平后的输入形状与线性层匹配
        batch_size = dec2.size(0)
        feature_dim = dec2.size(1) * dec2.size(2) * dec2.size(3)
        # 将输出展平并通过 MLP
        output_flat = dec2.view(batch_size, -1)
        mlp_output = self.mlp(output_flat)


        # 应用自定义 Softmax
        final_output = self.softmax(mlp_output)

        return final_output


class OSMNet(nn.Module):
    def __init__(self):
        super(OSMNet, self).__init__()
        # 保持现有代码...
        
        # 修改前向传播，添加跳跃连接
        def forward(self, x):
            # 编码器部分
            x1 = self.encoder1(x)
            x2 = self.encoder2(x1)
            x3 = self.encoder3(x2)
            
            # 解码器部分，添加跳跃连接
            d3 = self.decoder3(x3)
            d3 = torch.cat([d3, x2], dim=1)  # 添加跳跃连接
            
            d2 = self.decoder2(d3)
            d2 = torch.cat([d2, x1], dim=1)  # 添加跳跃连接
            
            out = self.decoder1(d2)
            
            return out

