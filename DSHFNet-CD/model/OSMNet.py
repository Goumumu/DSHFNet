"""
SSLCNet (Short-term Shortcut and Long-term Concatenation)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from model.aa1 import MultFcaLayer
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

        # 定义 1x1 卷积层
        self.conv1x1_1 = nn.Conv2d(512, 256, kernel_size=1)
        self.conv1x1_2 = nn.Conv2d(256, 128, kernel_size=1)

        # 定义 ReLU 激活
        self.relu = nn.ReLU(inplace=True)

        # 定义 U-Net 编码器层
        self.encoder1 = nn.Conv2d(4, 256, kernel_size=3, padding=1)
        self.encoder2 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.encoder3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)

        # 定义 U-Net 解码器层
        self.decoder1 = nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2)
        self.decoder2 = nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2)
        self.decoder3 = nn.ConvTranspose2d(256, 512, kernel_size=2, stride=2)

        # 定义 1x1 卷积层用于调整通道数
        self.upconv1 = nn.Conv2d(640, 256, kernel_size=1)  # 512 (dec3) + 128 (enc2) = 640
        self.upconv2 = nn.Conv2d(512, 128, kernel_size=1)  # 256 (dec2) + 128 (enc1) = 384

        # 定义线性层用于调整 pooled_output 的通道数
        self.fc = nn.Linear(512, 128)

        # 定义 MLP 模块
        self.mlp = nn.Sequential(
            nn.Linear(9, 1024),  # 第一层，保持输入维度
            nn.ReLU(),
            nn.Linear(1024, 512),  # 第二层，减少神经元数量
            nn.ReLU(),
            nn.Linear(512, 256),  # 第三层，进一步减少神经元数量
            nn.ReLU(),
            nn.Linear(256, 128),  # 第四层，继续减少神经元数量
            nn.ReLU(),
            nn.Linear(128, 2)  # 输出层，假设有两个类别
        )

        # 定义 MLP 模块
        self.mlp1 = nn.Sequential(
            nn.Linear(100352, 1024),  # 第一层，保持输入维度
            nn.ReLU(),
            nn.Linear(1024, 512),  # 第二层，减少神经元数量
            nn.ReLU(),
            nn.Linear(512, 256),  # 第三层，进一步减少神经元数量
            nn.ReLU(),
            nn.Linear(256, 128),  # 第四层，继续减少神经元数量
            nn.ReLU(),
            nn.Linear(128, 2)  # 输出层，假设有两个类别
        )

        self.cov9 = nn.Linear(128, 2)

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

    def sigmoid(self, z):
        """
        Sigmoid 函数实现。
        输入:
            z: 输入向量或矩阵，形状为 (N, C)，其中 N 是样本数，C 是类别数。
        输出:
            Sigmoid 激活后的输出，形状与输入相同。
        """
        return 1 / (1 + torch.exp(-z))

    def forward(self, input_opt):
        print(f"Input batch size: {input_opt.size(0)}")  # 添加调试信息
        input_opt = self.input_norm(input_opt)
        print(input_opt.shape)

        # 通过 SSLCNet 提取全局特征
        global_features = self.ResNet_Opt(input_opt)

        # 通过全局平均池化
        pooled_global_features = self.global_avg_pool(global_features).view(input_opt.size(0), -1)

        # 通过 MLP
        mlp_global_output = self.mlp(pooled_global_features)

        # 直接使用 input_opt 提取局部特征
        features_opt = self.ResNet_Opt(input_opt)  # 修改为直接使用 input_opt

        # 自上而下的特征融合
        down_features = []
        for layer in self.down_fpn_layers:
            features_opt = layer(features_opt)
            down_features.append(features_opt)

        for i in range(len(self.up_fpn_layers)):
            features_opt = self.up_fpn_layers[i](down_features[-(i + 1)])  # 从下到上
            if i < len(down_features) - 1:
                target_shape = down_features[-(i + 2)].shape[2:]
                up_feature = F.interpolate(features_opt, size=target_shape, mode='bilinear', align_corners=False)
                features_opt = up_feature + down_features[-(i + 2)]  # 融合相应层

        # 通过 MultFcaLayer 处理 features_opt
        # features_opt = MultFcaLayer(features_opt)

        # 将自上而下融合后的特征通过 MLP
        output_flat = features_opt.view(features_opt.size(0), -1)
        mlp_fusion_output = self.mlp1(output_flat)

        print( mlp_fusion_output.shape)
        # 将全局特征经过 MLP 的特征与自上而下融合后的特征进行融合
        final_features = torch.cat((mlp_fusion_output, mlp_global_output), dim=1)
        final_features = final_features.view(-1, 4, 1, 1)
        # final_features = mlp_fusion_output.view(-1, 256, 1, 1) + mlp_global_output.view(-1, 256, 1, 1)  # 按通道相加
        print(final_features.shape)
        # U-Net 编码器
        enc1 = F.relu(self.encoder1(final_features))
        enc2 = F.relu(self.encoder2(enc1))
        enc3 = F.relu(self.encoder3(enc2))

        # # U-Net 解码器
        # dec1 = self.decoder1(enc3)
        # dec1 = F.interpolate(dec1, size=enc2.shape[2:], mode='bilinear', align_corners=False)
        # dec1 = enc1 + enc2 + enc3  # 每一层解码器与编码器的三层逐元素相加
        #
        # dec2 = self.decoder2(dec1)
        # dec2 = F.interpolate(dec2, size=enc1.shape[2:], mode='bilinear', align_corners=False)
        # dec2 = enc1 + enc2 + enc3  # 每一层解码器与编码器的三层逐元素相加

        # U-Net 解码器
        dec3 = self.decoder3(enc3)
        print("dec3 shape:", dec3.shape)  # 打印 dec3 的形状
        print("enc2 shape:", enc2.shape)  # 打印 enc2 的形状
        # 调整 dec3 的形状以匹配 enc2 的形状
        dec3 = F.interpolate(dec3, size=enc2.shape[2:], mode='bilinear', align_corners=False)
        print("adjusted dec3 shape:", dec3.shape)  # 打印调整后的 dec3 的形状

        dec3 = torch.cat([dec3, enc2], dim=1)  # 添加跳跃连接
        dec3 = self.upconv1(dec3)  # 调整通道数


        dec2 = self.decoder2(dec3)
        print("dec2 shape:", dec2.shape)  # 打印 dec3 的形状
        print("enc1 shape:", enc1.shape)  # 打印 enc2 的形状
        dec2 = F.interpolate(dec2, size=enc1.shape[2:], mode='bilinear', align_corners=False)
        print("adjusted dec3 shape:", dec2.shape)  # 打印调整后的 dec2 的形状

        dec2 = torch.cat([dec2, enc1], dim=1)  # 添加跳跃连接
        dec2 = self.upconv2(dec2)  # 调整通道数
        dec1 = self.decoder1(dec2)


        # 通过 MLP
        output_flat = dec1.view(dec1.size(0), -1)
        # mlp_output = self.mlp(output_flat)

        # 通过全局平均池化
        pooled_output = self.global_avg_pool(output_flat.view(-1, 512, 1, 1))

        # 通过 1x1 卷积和 ReLU 激活
        conv_output = F.relu(self.conv1x1_1(pooled_output))
        conv_output = self.conv1x1_2(conv_output)

        # 将输出展平
        output_flat = conv_output.view(conv_output.size(0), -1)

        # 调整 pooled_output 的形状以匹配 output_flat
        pooled_output = self.fc(pooled_output.view(pooled_output.size(0), -1))
        print("adjusted pooled_output shape:", pooled_output.shape)  # 打印调整后的 pooled_output 的形状

        # 将第二次卷积的结果与全局平均池化前的结果按通道相乘
        final_output = output_flat * pooled_output.view(pooled_output.size(0), -1)  # 按通道相乘
        print(final_output.shape)

        # final_output = final_output.view(128,1)
        final_output = self.cov9(final_output)
        final_output = self.sigmoid(final_output)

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

