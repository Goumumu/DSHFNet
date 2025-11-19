from torch import nn
import torch, math
import torch.nn.functional as F


def get_1d_dct(i, freq, L):
    # 定义函数 `get_1d_dct`，计算一维离散余弦变换（DCT）的值
    # 参数 i: 当前索引（位置）
    # 参数 freq: 当前频率
    # 参数 L: 信号的长度

    # 计算一维 DCT 的值，使用余弦函数公式
    result = math.cos(math.pi * freq * (i + 0.5) / L) / math.sqrt(L)

    if freq == 0:
        # 如果频率为 0，直接返回计算结果（低频分量无需额外调整）
        return result
    else:
        # 如果频率不为 0，结果需要乘以 sqrt(2) 进行归一化
        return result * math.sqrt(2)



def get_dct_weights(width, height, channel, fidx_u=[0,0,6,0], fidx_v=[0,1,0,5]):
    # 定义函数 `get_dct_weights`，计算 DCT（离散余弦变换）权重
    # 参数 width：输入图像的宽度
    # 参数 height：输入图像的高度
    # 参数 channel：输入图像的通道数（未使用，但保留作为参数）
    # 参数 fidx_u：水平频率索引的列表
    # 参数 fidx_v：垂直频率索引的列表

    scale_ratio = width // 10   # 计算比例因子，将宽度缩放到 1/10
    fidx_u = [u * scale_ratio for u in fidx_u]  # 将水平频率索引按比例因子缩放
    fidx_v = [v * scale_ratio for v in fidx_v]  # 将垂直频率索引按比例因子缩放


    print(type(fidx_u), type(width), type(height))

    dct_weights = torch.zeros(1, len(fidx_u), width, height )
    # 创建一个用于存储 DCT 权重的张量，形状为 (1, 频率索引数量, 宽度, 高度)

    for i, (u_x, v_y) in enumerate(zip(fidx_u, fidx_v)):
        # 遍历每对水平和垂直频率索引
        for t_x in range(width):
            # 遍历图像的每个宽度位置
            for t_y in range(height):
                # 遍历图像的每个高度位置
                dct_weights[:, i, t_x, t_y] = get_1d_dct(t_x, u_x, width) * get_1d_dct(t_y, v_y, height)
                # 计算 DCT 权重，分别对宽度和高度方向调用 `get_1d_dct` 函数，并相乘

    sum_weights0 = torch.sum(torch.sum(dct_weights, dim=2), dim=2)
    # 对权重张量沿宽度（dim=2）和高度（dim=2）求和，得到每个频率索引的总权重

    ids0 = torch.abs(sum_weights0) < 1e-4
    # 找到总权重接近 0 的索引（绝对值小于 1e-4）
    ids1 = torch.abs(sum_weights0) > 1e-4
    # 找到总权重不接近 0 的索引（绝对值大于 1e-4）

    sum_weights0[ids0] = torch.mean(sum_weights0[ids1])
    # 将接近 0 的权重值替换为非零权重的平均值，以避免除以 0 的问题

    sum_weights = sum_weights0.view(1, len(fidx_u), 1, 1).expand_as(dct_weights)
    # 调整总权重的形状，使其与 dct_weights 的形状相同，以便进行广播操作

    dct_weights = dct_weights / sum_weights
    # 对每个权重进行归一化处理，除以对应的总权重

    return dct_weights
    # 返回计算得到的 DCT 权重张量.

class MultFcaLayer(nn.Module):
    def __init__(self, channel, reduction=16, width=208, height=208):
        # 定义 MultFcaLayer 类，继承自 nn.Module
        # 参数 channel: 输入通道数
        # 参数 reduction: 通道缩减比例，默认为 16
        # 参数 width: 输入特征图的宽度，默认为 208
        # 参数 height: 输入特征图的高度，默认为 208
        super(MultFcaLayer, self).__init__()  # 调用父类 nn.Module 的初始化方法

        self.width = width  # 保存特征图的宽度
        self.height = height  # 保存特征图的高度

        # 计算并注册 DCT 权重为缓冲区变量（不可训练，直接参与计算）
        self.register_buffer('pre_computed_dct_weights', get_dct_weights(self.width, self.height, channel))
        self.register_buffer('pre_computed_dct_weights_WC', get_dct_weights(self.width, channel, self.height))
        self.register_buffer('pre_computed_dct_weights_HC', get_dct_weights(self.height, channel, self.width))
        print("张量的维度大小为:", self.pre_computed_dct_weights.size())
        print("张量的维度大小为:", self.pre_computed_dct_weights_WC.size())
        print("张量的维度大小为:", self.pre_computed_dct_weights_HC.size())
        # 定义全连接层，用于对通道信息进行压缩处理
        self.fc = nn.Sequential(
            nn.Linear(channel * self.pre_computed_dct_weights.size()[1], channel // reduction, bias=False),
            # 第一个全连接层，输入维度为通道数与 DCT 权重维度的乘积，输出为通道数 / reduction
            nn.ReLU(inplace=True),  # 激活函数为 ReLU
            nn.Linear(channel // reduction, channel, bias=False),
            # 第二个全连接层，将通道数恢复到原始维度
            nn.Sigmoid()  # 激活函数为 Sigmoid，用于归一化输出到 [0, 1]
        )
        self.fc1 = nn.Sequential(
            nn.Linear(self.height * self.pre_computed_dct_weights_WC.size()[1], self.height // reduction, bias=False),
            # 第一个全连接层，输入维度为通道数与 DCT 权重维度的乘积，输出为通道数 / reduction
            nn.ReLU(inplace=True),  # 激活函数为 ReLU
            nn.Linear(self.height // reduction, self.height, bias=False),
            # 第二个全连接层，将通道数恢复到原始维度
            nn.Sigmoid()  # 激活函数为 Sigmoid，用于归一化输出到 [0, 1]
        )
        self.fc2 = nn.Sequential(
            nn.Linear(self.width * self.pre_computed_dct_weights_HC.size()[1], self.width // reduction, bias=False),
            # 第一个全连接层，输入维度为通道数与 DCT 权重维度的乘积，输出为通道数 / reduction
            nn.ReLU(inplace=True),  # 激活函数为 ReLU
            nn.Linear(self.width // reduction, self.width, bias=False),
            # 第二个全连接层，将通道数恢复到原始维度
            nn.Sigmoid()  # 激活函数为 Sigmoid，用于归一化输出到 [0, 1]
        )

    def forward(self, x):
        # 定义前向传播逻辑
        # 参数 x: 输入特征图，形状为 (batch_size, channel, height, width)
        b, c, _, _ = x.size()  # 获取输入的 batch_size 和通道数

        # 对输入特征图进行自适应平均池化，将其调整为指定的宽度和高度
        y = F.adaptive_avg_pool2d(x, (self.height, self.width))
        x1 = x.permute(0, 2, 1, 3)
        y1 = F.adaptive_avg_pool2d(x1, (self.height, c))
        x2 = x.permute(0, 3, 2, 1)
        y2 = F.adaptive_avg_pool2d(x2, (self.width, c))

        # 获取 DCT 权重的频率数量
        n = self.pre_computed_dct_weights.size()[1]

        # 初始化一个张量 ys，用于存储加权后的通道信息
        ys = torch.zeros(b, c * n).to('cuda:0')  # 形状为 (batch_size, channel * n)
        ysh = torch.zeros(b, self.height * n).to('cuda:0')
        ysw = torch.zeros(b, self.width * n).to('cuda:0')
        # 遍历每个频率索引，计算加权后的特征
        for i in range(n):
            # 对特征图进行加权求和，使用 pre_computed_dct_weights 中的第 i 组权重
            ys[:, i * c:(i + 1) * c] = torch.sum(
                y * self.pre_computed_dct_weights[:, i:i + 1, :, :], dim=(2, 3))
            ysh[:, i * self.height:(i + 1) * self.height] = torch.sum(
                y1 * self.pre_computed_dct_weights_WC[:, i:i + 1, :, :], dim=(2, 3))
            ysw[:, i * self.width:(i + 1) * self.width] = torch.sum(
                y2 * self.pre_computed_dct_weights_HC[:, i:i + 1, :, :], dim=(2, 3))
        print("张量的维度大小为:", ysh.size())
        print("张量的维度大小为:", ys.size())
        print("张量的维度大小为:", ysw.size())
        # 将 ys 输入全连接层进行处理
        y = self.fc(ys.cuda()).view(b, c, 1, 1)  # 调整输出形状为 (batch_size, channel, 1, 1)
        yh = self.fc1(ysh.cuda()).view(b, 1, self.height, 1)
        yw = self.fc2(ysw.cuda()).view(b, 1, 1, self.width)
        # 将输入特征图与通道加权结果相乘，返回最终结果
        return (x * y.expand_as(x)+x * yh.expand_as(x)+x * yw.expand_as(x))/3

# 测试代码
if __name__ == "__main__":
    # 定义输入特征图的参数
    batch_size = 2
    channels = 64
    height = 208
    width = 208

    # 创建输入特征图
    input_tensor = torch.randn(batch_size, channels, height, width).cuda()

    # 创建 MultFcaLayer 模块
    mult_fca_layer = MultFcaLayer(channel=channels, reduction=16, width=width, height=height).cuda()

    # 前向传播
    output = mult_fca_layer(input_tensor)

    # 打印输出形状
    print("输入形状:", input_tensor.shape)
    print("输出形状:", output.shape)

# def main():
#     batch_size = 128
#     channels = 9
#     height = 208
#     width = 208
#
#     # 创建 MultFcaLayer 实例
#     mult_fca_layer = MultFcaLayer(channel=channels)
#
#     # 创建随机输入张量
#     input_tensor = torch.randn(batch_size, channels, height, width)
#
#     # 通过 MultFcaLayer 处理输入
#     output_tensor = mult_fca_layer(input_tensor)
#
#     # 打印输出形状
#     print(f"Input shape: {input_tensor.shape}")
#     print(f"Output shape: {output_tensor.shape}")
#
# if __name__ == "__main__":
#     main()