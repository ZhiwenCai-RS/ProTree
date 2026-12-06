import torch
import torch.nn as nn 
from torch.nn import functional as F    
from model.model_utils.modules import ResBlock
from model.model_utils.attention import SobelEdgeAttention,BoundaryGuidedFusion,JointAttention
from model.model_utils.modules import ContextAwareModule,AxisAwareBlock

class Decoder(nn.Module):
    """
    encoder_features:
        x1: [B, C1, H,   W  ]  
        x2: [B, C2, H/2, W/2]
        x3: [B, C3, H/4, W/4]
        x4: [B, C4, H/8, W/8]

    """
    def __init__(self, encoder_channels=(64, 256, 512, 1024), out_channels=256):
        super().__init__()

        c1, c2, c3, c4 = encoder_channels

        # 边缘特征增强模块
        self.sea = SobelEdgeAttention(c1)  # x1_enh, edge_attn, edge_map
        self.aam2 = AxisAwareBlock(c2)  # 轴向注意力
        self.aam3 = AxisAwareBlock(c3)
        # self.aam4 = AxisAwareBlock(c4)
        self.cam4 = ContextAwareModule(c4, c4)

        # 通道统一到 out_channels
        self.proj1 = nn.Sequential(
            nn.Conv2d(c1, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.proj2 = nn.Sequential(
            nn.Conv2d(c2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.proj3 = nn.Sequential(
            nn.Conv2d(c3, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.proj4 = nn.Sequential(
            nn.Conv2d(c4, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )


        # 多尺度特征各自 refine 一下，再做融合
        self.boundary_guided_fusion = BoundaryGuidedFusion(in_channels=256,out_channels=256)

        # self.ms_fusion_e = JointAttention(coarse_channels=64, fine_channels=64, out_channels=64)
        self.ms_fusion = JointAttention(coarse_channels=256, fine_channels=64, out_channels=64)

        self.upsample = nn.Upsample(scale_factor=2,mode='bilinear',align_corners=True)
        self.out_conv = ResBlock(64,64)

    def forward(self, encoder_features):
        x1, x2, x3, x4 = encoder_features
        target_size = x2.shape[-2:]   

        # x_edge = F.max_pool2d(x_edge,kernel_size=(2,2))
        # 增强浅层纹理+边界信息
        x1_enh, edge_attn, edge_map = self.sea(x1)  


        # 增加感知野
        x2 = self.aam2(x2)
        x3 = self.aam3(x3)
        x4 = self.cam4(x4)

        # 统一通道数
        x1_proj = self.proj1(x1_enh)
        x2 = self.proj2(x2)
        x3 = self.proj3(x3)
        x4 = self.proj4(x4)

        # x2 = F.interpolate(x2, size=target_size, mode='bilinear', align_corners=True)
        x3 = F.interpolate(x3, size=target_size, mode='bilinear', align_corners=True)
        x4 = F.interpolate(x4, size=target_size, mode='bilinear', align_corners=True)

        # x = self.dam(x2,x3,x4)

        # 增强浅层纹理强区域的语义特征
        x_coarse = self.boundary_guided_fusion([x2,x3,x4],edge_attn)


        out, gate = self.ms_fusion(x_coarse, x1_proj)
        out = self.upsample(out)

        out = self.out_conv(out)

        return out, [edge_attn, edge_map, gate,x2,x3,x4,x_coarse,x1_proj]



