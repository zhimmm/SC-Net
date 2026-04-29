import torch
import torch.nn as nn
from einops import rearrange
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim
import numpy as np
from sklearn.cluster import SpectralClustering
from torch.autograd import Function
import math




class SortChannels(Function):
    """ 可导的通道排序（通过STE处理反向传播） """

    @staticmethod
    def forward(ctx, x, sorted_indices):
        ctx.save_for_backward(sorted_indices)
        return x[:, sorted_indices, :, :, :]

    @staticmethod
    def backward(ctx, grad_output):
        sorted_indices, = ctx.saved_tensors
        # 计算逆排列以恢复原始顺序
        inv_indices = torch.argsort(sorted_indices)
        return grad_output[:, inv_indices, :, :, :], None

class MSFFM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.num_groups = 4
        self.group_size = channels // self.num_groups
        assert channels % self.num_groups == 0, "channels must be divisible by the number of groups"
        self.alpha = nn.Parameter(torch.tensor(0.5, device='cuda:0'))  # 可学习权重
        self.static_indices = torch.randperm(channels)  # 固定随机排序
        # 定义四个不同卷积核的分支
        self.conv_branches = nn.ModuleDict({
            '3': self._make_conv(3),
            '5': self._make_conv(5),
            '7': self._make_conv(7),
            '9': self._make_conv(9)
        })
        self.static_indices = self.static_indices.to('cuda:0')

    def _make_conv(self, kernel_size):
        padding = (kernel_size - 1) // 2
        return nn.Sequential(
            nn.Conv3d(self.group_size, self.group_size,
                      kernel_size=(1, 1, kernel_size),
                      padding=(0, 0, padding),
                      groups=self.group_size),  # 注意这里的分组
            nn.BatchNorm3d(self.group_size),
            nn.ReLU6()
        )

    def _compute_similarity(self, x):
        """ 计算通道相似度并返回排序索引 """
        # 全局平均池化获取通道特征 (batch, c)
        x_pooled = x.mean(dim=[2, 3, 4])

        # 计算余弦相似度矩阵 (batch, c, c)
        x_norm = F.normalize(x_pooled, p=2, dim=1)
        sim_matrix = torch.bmm(x_norm.unsqueeze(2), x_norm.unsqueeze(1))  # (batch, c, c)

        # 平均相似度得分 (c,)
        sim_scores = sim_matrix.mean(dim=0).mean(dim=1)

        # 按相似度降序排列
        sorted_indices = torch.argsort(sim_scores, descending=True)
        return sorted_indices

    def forward(self, x):
        batch, c, d, h, w = x.shape

        # 计算相似度排序索引
      # sorted_indices = self._compute_similarity(x)  # (c,)

        dynamic_indices = self._compute_similarity(x)
        dynamic_indices = dynamic_indices.to('cuda:0')
        # 混合动态与静态排序
        mixed_indices = self.alpha * dynamic_indices + (1 - self.alpha) * self.static_indices
        x_sorted = SortChannels.apply(x, mixed_indices.argsort())

        # 通过STE进行可导的通道重排序
      #  x_sorted = SortChannels.apply(x, sorted_indices)

        # 将通道分为四组
        groups = torch.chunk(x_sorted, self.num_groups, dim=1)

        # 对每组应用不同卷积核
        outputs = []
        for i, (group, kernel) in enumerate(zip(groups, ['3', '5', '7', '9'])):
            # 确保卷积层的输入通道数与权重配置一致
            outputs.append(self.conv_branches[kernel](group))
        return torch.cat(outputs, dim=1)






class CompressedMultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1, compression_ratio=4):
        super(CompressedMultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        # 压缩比例
        self.compression_ratio = compression_ratio
        self.compressed_dim = embed_dim // compression_ratio

        # 压缩和解压缩层
        self.compress = nn.Linear(embed_dim, self.compressed_dim)
        self.decompress = nn.Linear(self.compressed_dim, embed_dim)

        # 多头注意力的线性变换
        self.query = nn.Linear(self.compressed_dim, self.compressed_dim)
        self.key = nn.Linear(self.compressed_dim, self.compressed_dim)
        self.value = nn.Linear(self.compressed_dim, self.compressed_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):
        batch_size = query.size(0)
        seq_len_q = query.size(1)
        seq_len_k = key.size(1)

        # 压缩特征
        query_compressed = self.compress(query)
        key_compressed = self.compress(key)
        value_compressed = self.compress(value)

        # 将压缩后的特征映射到多头
        query_compressed = self.query(query_compressed).view(batch_size, -1, self.num_heads, self.head_dim // self.compression_ratio).transpose(1, 2)
        key_compressed = self.key(key_compressed).view(batch_size, -1, self.num_heads, self.head_dim // self.compression_ratio).transpose(1, 2)
        value_compressed = self.value(value_compressed).view(batch_size, -1, self.num_heads, self.head_dim // self.compression_ratio).transpose(1, 2)

        # 计算注意力分数
        scores = torch.matmul(query_compressed, key_compressed.transpose(-1, -2)) / math.sqrt(self.head_dim // self.compression_ratio)
        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # 应用注意力权重
        context_compressed = torch.matmul(attention_weights, value_compressed)
        context_compressed = context_compressed.transpose(1, 2).contiguous().view(batch_size, seq_len_q, self.compressed_dim)

        # 解压缩特征
        context = self.decompress(context_compressed)

        return context


class SSAAMM(nn.Module):
    def __init__(self, channels, num_heads=8, dropout=0.1, compression_ratio=4):
        super(SSAAMM, self).__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.embed_dim = channels

        # 定义多头注意力机制
       # self.multi_head_attn = MultiHeadAttention(embed_dim=self.embed_dim, num_heads=num_heads, dropout=dropout)
        self.multi_head_attn = CompressedMultiHeadAttention(embed_dim=self.embed_dim, num_heads=num_heads,
                                                            dropout=dropout, compression_ratio=compression_ratio)

        # 定义其他层
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.gn = nn.GroupNorm(1, channels)
        self.conv1x1 = nn.Conv2d(channels, channels, kernel_size=1)
        self.conv3x3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(channels)
        self.residual = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        residual = self.residual(x)

        # 将输入特征展平为序列
        batch_size, channels, height, width = x.shape
        x_flatten = x.view(batch_size, channels, -1).permute(0, 2, 1)  # [batch_size, height*width, channels]

        # 多头注意力机制
       # attention_out = self.multi_head_attn(query=x_flatten, key=x_flatten, value=x_flatten)
       # attention_out = attention_out.permute(0, 2, 1).view(batch_size, channels, height, width)
        attention_out = self.multi_head_attn(query=x_flatten, key=x_flatten, value=x_flatten)
        attention_out = attention_out.permute(0, 2, 1).view(batch_size, channels, height, width)

        # 特征增强
        x_reduced = self.conv1x1(x)
        x_reduced = F.relu(self.gn(x_reduced))

        x_enhanced = self.conv3x3(x_reduced)
        x_enhanced = self.bn(x_enhanced)

        # 将注意力输出与增强特征结合
        x_combined = attention_out + x_enhanced

        # 残差连接
        out = x_combined + residual

        return out


class CMLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, kernel_size=1)
        self.depthwise = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, padding=1, groups=hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, kernel_size=1)
        self.drop = nn.Dropout(drop)

        # 添加下采样层（若需要）
        self.downsample = nn.Conv2d(in_features, out_features, 1) if in_features != out_features else None

    def forward(self, x):
        residual = x

        # 处理残差连接的通道数不匹配
        if self.downsample:
            residual = self.downsample(residual)

        x = self.fc1(x)
        x = self.depthwise(x)  # 深度卷积
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        #  x = self.act2(x)  # 应用第二个激活函数
        x = self.drop(x)

        x += residual  # 添加残差连接
        return x

class EASSFEM(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(EASSFEM, self).__init__()
        self.pw_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.BN = nn.BatchNorm2d(out_channels)
        self.ssaaem = SSAAMM(out_channels)  # 使用优化后的 SSAAMM
        self.cmlp = CMLP(in_features=out_channels)  # 使用优化后的 CMLP

        # 添加下采样层（若需要）
        self.downsample = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x):
        # 第一个残差连接（处理通道数不匹配）
        residual1 = self.downsample(x) if self.downsample else x
        out = self.pw_conv(x)
        out += residual1  # 残差相加

        # 第二个残差块
        residual2 = out
        out = self.BN(out)
        out = self.ssaaem(out)
        out += residual2

        # 第三个残差块
        residual3 = out
        out = self.BN(out)
        out = self.cmlp(out)  # 使用优化后的 CMLP
        out += residual3

        return out


class MaxFusion(nn.Module):
    def __init__(self):
        super(MaxFusion, self).__init__()

    def forward(self, branch1_out, branch2_out):
        """
        branch1_out: 输出特征图 (batch_size, num_classes, height, width)
        branch2_out: 输出特征图 (batch_size, num_classes, height, width)
        """
        # 获取每个分支中每个像素的最高概率及其类别
        branch1_probs, branch1_preds = torch.max(branch1_out, dim=1)  # (batch_size, height, width)
        branch2_probs, branch2_preds = torch.max(branch2_out, dim=1)  # (batch_size, height, width)

        # 比较两个分支的最高概率
        max_probs = torch.max(branch1_probs, branch2_probs)  # (batch_size, height, width)

        # 选择概率最高的分支的特征
        mask = (branch1_probs > branch2_probs).unsqueeze(1).float()  # (batch_size, 1, height, width)
        fused_out = branch1_out * mask + branch2_out * (1 - mask)

        return fused_out, max_probs



class ESSF(nn.Module):
    def __init__(self, channels=1, num_classes=16, drop=0.1, num_heads=8, compression_ratio=4):
        super(ESSF, self).__init__()
        # 3D卷积
        self.stem_3D = nn.Sequential(
            nn.Conv3d(channels, out_channels=32, kernel_size=(3, 3, 3)),
            nn.BatchNorm3d(32),
            nn.ReLU(),
        )

        # 分支1
        self.msffm = MSFFM(channels=32)
        self.drop1 = nn.Dropout(0.3)
        self.drop2 = nn.Dropout(0.5)
        self.stem_2D_branch1 = nn.Sequential(
            nn.Conv2d(in_channels=32 * 28, out_channels=64, kernel_size=(3, 3)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )

        # 分支2
        self.stem_2D_branch2 = nn.Sequential(
            nn.Conv2d(in_channels=32 * 28, out_channels=64, kernel_size=(3, 3)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.eassfem = EASSFEM(in_channels=64, out_channels=64)

        # 融合模块
        self.fusion = MaxFusion()

        # 全局平均池化和分类
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        # 3D卷积处理
        x_3d = self.stem_3D(x)
        # 分支1
        branch1_out = self.msffm(x_3d)
        branch1_out = self.drop1(branch1_out)
        branch1_out = self.drop2(branch1_out)
        branch1_out = rearrange(branch1_out, 'b c h w y -> b (c h) w y')
        branch1_out = self.stem_2D_branch1(branch1_out)
        # 分支2
        branch2_out = rearrange(x_3d, 'b c h w y -> b (c h) w y')
        branch2_out = self.stem_2D_branch2(branch2_out)
        branch2_out = self.eassfem(branch2_out)

        # 融合两个分支的特征
       # fused_out = self.fusion(branch1_out, branch2_out)
        fused_out, max_probs = self.fusion(branch1_out, branch2_out)
        # 全局平均池化和分类
        out = self.pool(fused_out)
        out = out.view(out.size(0), -1)
        out = self.drop(out)
        out = self.fc(out)

        return out








if __name__ == '__main__':
    model = ESSF(channels=1, num_classes=9)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    input = torch.randn(64, 1, 30, 13, 13).to(device)
    y = model(input)
    print(y.size())
