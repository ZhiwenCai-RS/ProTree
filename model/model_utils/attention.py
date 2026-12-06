import torch.nn as nn
import torch
import torch.nn.functional as F

# from typing import Tuple

class DAM(nn.Module):
    def __init__(self,in_channels=256):
        super().__init__()

        self.conv1 = nn.Sequential(nn.Conv2d(in_channels,in_channels,kernel_size=3,stride=1,padding=1,padding_mode='reflect'),
                                   nn.BatchNorm2d(in_channels),
                                   nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(in_channels,in_channels,kernel_size=3,stride=1,padding=1,padding_mode='reflect'),
                                   nn.BatchNorm2d(in_channels),
                                   nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(nn.Conv2d(in_channels,in_channels,kernel_size=3,stride=1,padding=1,padding_mode='reflect'),
                                   nn.BatchNorm2d(in_channels),
                                   nn.ReLU(inplace=True))
    
    def forward(self,x2,x3,x4):

        # x2 = F.interpolate(x2, size=target_size, mode='bilinear', align_corners=True)
        x3_1 = F.interpolate(x3, size=x2.shape[-2:], mode='bilinear', align_corners=True)
        x4_1 = F.interpolate(x4, size=x2.shape[-2:], mode='bilinear', align_corners=True)
        x4_2 = F.interpolate(x4, size=x3.shape[-2:], mode='bilinear', align_corners=True)

        x2 = self.conv1(x2*x3_1*x4_1)
        x3 = self.conv2(x3*x4_2) 

        x3 = torch.cat([x3,x4_2],1)
        x3 = F.interpolate(x3, size=x2.shape[-2:], mode='bilinear', align_corners=True)

        x = torch.cat([x2,x3],1)
        return x

class BoundaryGuidedFusion(nn.Module):
    def __init__(self, in_channels=256,out_channels=64):
        super().__init__()
        self.pool = nn.MaxPool2d(2)

        self.dam = DAM()
        self.fuse = nn.Sequential(
            nn.Conv2d(in_channels * 3, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.upsample = nn.Upsample(scale_factor=2,mode='bilinear',align_corners=True)

    def forward(self, feats, edge_attn):
        """
        feats: list of 3 tensors, each [B, 256, H, W]
        edge_attn: [B, 1, H, W]
        """
        guided_feats = []
        edge_attn = self.pool(edge_attn)
        for f in feats:
            guided_feats.append(f * (1 + edge_attn))
        # out = feats*(1+edge_attn)
        # out = torch.cat(guided_feats,dim=1)
        out = self.dam(*guided_feats)
        out = self.fuse(out)
        return self.upsample(out)

class SobelEdgeAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        # Sobel核
        sobel_x = torch.tensor(
            [[-1, 0, 1],
             [-2, 0, 2],
             [-1, 0, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)

        sobel_y = torch.tensor(
            [[-1, -2, -1],
             [ 0,  0,  0],
             [ 1,  2,  1]], dtype=torch.float32
        ).view(1, 1, 3, 3)

        # 注册为buffer，不参与训练
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)   

        # 将边缘响应映射成attention
        self.attn_conv = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        x: [B, C, H, W]
        """
        B, C, H, W = x.shape

        # 对每个通道分别做sobel
        sobel_x = self.sobel_x.repeat(C, 1, 1, 1)   # [C,1,3,3]
        sobel_y = self.sobel_y.repeat(C, 1, 1, 1)

        gx = F.conv2d(x, sobel_x, padding=1, groups=C)   # [B,C,H,W]
        gy = F.conv2d(x, sobel_y, padding=1, groups=C)

        edge = torch.sqrt(gx * gx + gy * gy + 1e-6)      # [B,C,H,W]
        edge = torch.log1p(edge)
        edge = edge / (edge.mean(dim=(2, 3), keepdim=True) + 1e-6)
        attn = self.attn_conv(edge)                      # [B,1,H,W]
        attn = self.sigmoid(attn)                        # [B,1,H,W]
   
        out = x * (1 + attn)

        return out, attn, edge


class EdgeAwareUnit(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        # Sobel 核
        sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32).view(1,1,3,3)
        sobel_y = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

        # 并行卷积分支
        self.conv_7x1 = nn.Sequential(nn.Conv2d(in_channels, 64, kernel_size=(7,1), padding=(3,0), padding_mode='reflect',bias=False),
                                      nn.BatchNorm2d(64),
                                      nn.ReLU(inplace=True))
        self.conv_1x7 = nn.Sequential(nn.Conv2d(in_channels, 64, kernel_size=(1,7), padding=(0,3), padding_mode='reflect',bias=False),
                                      nn.BatchNorm2d(64),
                                      nn.ReLU(inplace=True))
        self.conv_1  = nn.Sequential(nn.Conv2d(64+in_channels, 64, kernel_size=1, bias=False),                                      
                                     nn.BatchNorm2d(64),
                                    nn.ReLU(inplace=True))
        self.conv_2  = nn.Sequential(nn.Conv2d(64+in_channels, 64, kernel_size=1, bias=False),                                      
                                     nn.BatchNorm2d(64),
                                    nn.ReLU(inplace=True))
        
    def forward(self, x):
        """
        x: [B, C, H, W]
        """
        B, C, H, W = x.shape

        # 1. Sobel 提取边缘
        sobel_x = self.sobel_x.repeat(C,1,1,1)
        sobel_y = self.sobel_y.repeat(C,1,1,1)
        gx = F.conv2d(x, sobel_x, padding=1, groups=C)
        gy = F.conv2d(x, sobel_y, padding=1, groups=C)
        edge = torch.sqrt(gx**2 + gy**2 + 1e-6)       # [B,C,H,W]
        edge = torch.log1p(edge)
        edge = edge / (edge.mean(dim=(2,3), keepdim=True)+1e-6)

        # 2. 并行卷积分支
        f1 = self.conv_7x1(x)
        f2 = self.conv_1x7(x)
        f1 = self.conv_1(torch.cat([f1,edge],1))
        f2 = self.conv_2(torch.cat([f2,edge],1))

        out = f1+f2
        return out

class JointAttention(nn.Module):
    def __init__(self,input_channels):
        super().__init__()
        output_channels = input_channels
        self.channel_attn = ChannelAttention(input_channels*2,16)
        self.spatial_attn = SpatialAttention()
        self.fuse_conv = nn.Sequential(nn.Conv2d(input_channels*2,
                                                 output_channels,
                                                 kernel_size=1,
                                                 stride=1,
                                                 padding=0,
                                                 bias=True),
                                       nn.BatchNorm2d(output_channels),
                                       nn.ReLU(inplace=True)) 

    def forward(self,X_c,X_f):
        x = torch.cat([X_c,X_f],dim=1)
        channel_attn = self.channel_attn(x)
        out = x*channel_attn
        spatial_attn = self.spatial_attn(x)
        out = out+x*spatial_attn
        out = self.fuse_conv(out)
        return out,[channel_attn,spatial_attn]


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(2,1,kernel_size=1,
                                          stride=1,padding=0,bias=True),
                                nn.BatchNorm2d(1),
                                nn.Sigmoid())
    def forward(self,x):
        avg_ = torch.mean(x,dim=1,keepdim=True)
        max_,_ = torch.max(x,dim=1,keepdim=True)
        x = torch.cat([avg_,max_],dim=1)
        spatial_attn = self.conv(x)
        return spatial_attn

class ChannelAttention(nn.Module):
    def __init__(self,input_channels,reduction):
        super().__init__()
        output_channels = input_channels
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.channel_attn_block=nn.Sequential( 
                                        nn.Conv2d(input_channels,input_channels//reduction,
                                            kernel_size=(1,1),stride=1,padding=0,bias=True),
                                        # nn.BatchNorm2d(input_channels//reduction),
                                        nn.ReLU(inplace=True),
                                        nn.Conv2d(input_channels//reduction,output_channels,
                                               kernel_size=(1,1),stride=1,padding=0,bias=True),
                                        # nn.BatchNorm2d(input_channels),
                                        )
        
    def forward(self,x):
        max_pool_re = self.max_pool(x)
        avg_pool_re = self.avg_pool(x)           
        max_channel_attn = self.channel_attn_block(max_pool_re)
        avg_channel_attn = self.channel_attn_block(avg_pool_re)
        channel_attn = torch.sigmoid(max_channel_attn+avg_channel_attn)
        
        return channel_attn

class JointAttention(nn.Module):
    def __init__(self,coarse_channels, fine_channels, out_channels):
        super().__init__()
        # output_channels = input_channels
        self.channel_attn = ChannelAttention(coarse_channels+fine_channels,16)
        self.spatial_attn = SpatialAttention()
        self.fuse_conv = nn.Sequential(nn.Conv2d(coarse_channels+fine_channels,
                                                 out_channels,
                                                 kernel_size=1,
                                                 stride=1,
                                                 padding=0,
                                                 bias=True),
                                       nn.BatchNorm2d(out_channels),
                                       nn.ReLU(inplace=True)) 

    def forward(self,X_c,X_f):
        x = torch.cat([X_c,X_f],dim=1)
        channel_attn = self.channel_attn(x)
        out = x*channel_attn
        spatial_attn = self.spatial_attn(x)
        out = out+x*spatial_attn
        out = self.fuse_conv(out)
        return out,[channel_attn,spatial_attn]

class MultiScaleFusion(nn.Module):
    def __init__(self, coarse_channels, fine_channels, out_channels):
        super().__init__()

        self.W_g = nn.Sequential(
            nn.Conv2d(coarse_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(fine_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(out_channels, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

        self.conv = nn.Sequential(
            nn.Conv2d(coarse_channels + fine_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, X_c, X_f):
        """
        X_c: coarse semantic feature   [B, Cc, H, W]
        X_f: fine shallow feature      [B, Cf, H, W]
        """
        g1 = self.W_g(X_c)
        x1 = self.W_x(X_f)

        psi = self.relu(g1 + x1)
        psi = self.psi(psi)   # [B,1,H,W]

        # 更稳：残差式增强
        X_f_att = X_f * (1 + psi)

        out = self.conv(torch.cat([X_c, X_f_att], dim=1))
        return out, psi
    
class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(2,1,kernel_size=1,
                                          stride=1,padding=0,bias=True),
                                nn.BatchNorm2d(1),
                                nn.Sigmoid())
    def forward(self,x):
        avg_ = torch.mean(x,dim=1,keepdim=True)
        max_,_ = torch.max(x,dim=1,keepdim=True)
        x = torch.cat([avg_,max_],dim=1)
        spatial_attn = self.conv(x)
        return spatial_attn

class ChannelAttention(nn.Module):
    def __init__(self,input_channels,reduction):
        super().__init__()
        output_channels = input_channels
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.channel_attn_block=nn.Sequential( 
                                        nn.Conv2d(input_channels,input_channels//reduction,
                                            kernel_size=(1,1),stride=1,padding=0,bias=True),
                                        # nn.BatchNorm2d(input_channels//reduction),
                                        nn.ReLU(inplace=True),
                                        nn.Conv2d(input_channels//reduction,output_channels,
                                               kernel_size=(1,1),stride=1,padding=0,bias=True),
                                        # nn.BatchNorm2d(input_channels),
                                        )
        
    def forward(self,x):
        max_pool_re = self.max_pool(x)
        avg_pool_re = self.avg_pool(x)           
        max_channel_attn = self.channel_attn_block(max_pool_re)
        avg_channel_attn = self.channel_attn_block(avg_pool_re)
        channel_attn = torch.sigmoid(max_channel_attn+avg_channel_attn)
        
        return channel_attn
