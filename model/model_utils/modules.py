import torch 
import torch.nn as nn 
import torch.nn.functional as F



class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.conv_3 = nn.Conv2d(in_channels, out_channels, 
                                    kernel_size=(3, 3), stride=(2, 2), 
                                    padding=(1, 1),padding_mode='reflect',  bias=False)    
        self.conv_5 = nn.Conv2d(in_channels, out_channels, 
                                   kernel_size=(5, 5), stride=(2, 2), 
                                   padding=(2, 2), padding_mode='reflect', bias=False)
        self.conv_7 = nn.Conv2d(in_channels, out_channels, 
                                   kernel_size=(7, 7), stride=(2, 2), 
                                   padding=(3, 3), padding_mode='reflect', bias=False)

    def forward(self, x):
        conv_3_out = self.conv_3(x)
        conv_5_out = self.conv_5(x)
        conv_7_out = self.conv_7(x)
        x = conv_3_out+conv_5_out+conv_7_out
        return x


class ResBlock(nn.Module):
    # refinemen residual moduel
    def __init__(self,input_channels,output_channels):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(input_channels,output_channels,kernel_size=1,
                                            padding = 0),
                                  nn.BatchNorm2d(output_channels))
        self.res_conv = nn.Sequential(nn.Conv2d(output_channels,output_channels//2,kernel_size=3,
                                                 stride=1,padding=1,bias=True),
                                       nn.BatchNorm2d(output_channels//2),
                                       nn.ReLU(inplace=True),
                                       nn.Conv2d(output_channels//2,output_channels,kernel_size=3,
                                                 stride=1, padding=1,bias=True),
                                       nn.BatchNorm2d(output_channels),
                                       )
        
    def forward(self,x):
        x = self.conv(x)
        # print(x.shape)
        res_x = self.res_conv(x)
        x = torch.relu(x+res_x)        
        return x   

class AxisAwareBlock(nn.Module):
    """
    AAB: Axis Aware Block
    输入:  [B, C, H, W]
    输出:  [B, C, H, W]
    """
    def __init__(self, channels, reduction=4):
        super().__init__()
        inter_channels = max(channels // reduction, 8)

        # qkv projection
        self.v_proj = nn.Conv2d(channels, inter_channels * 3, kernel_size=1, bias=False)
        self.h_proj = nn.Conv2d(channels, inter_channels * 3, kernel_size=1, bias=False)

        # project back to original channels
        self.v_out_proj = nn.Sequential(
            nn.Conv2d(inter_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.h_out_proj = nn.Sequential(
            nn.Conv2d(inter_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )

        # fuse
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        self.inter_channels = inter_channels
    def forward(self, x):
        """
        x: [B, C, H, W]
        """
        B, C, H, W = x.shape
        C = self.inter_channels
        shortcut = x

        # Vertical branch: attention over W dimension
        v_qkv = self.v_proj(x).reshape(B, 3, C, H, W)
        v_q, v_k, v_v = v_qkv.unbind(dim=1)   # each: [B, C, H, W]

        # reshape to [B, C*H, W]
        v_q = v_q.reshape(B, C * H, W)
        v_k = v_k.reshape(B, C * H, W)
        v_v = v_v.reshape(B, C * H, W)

        # [B, W, W]
        v_attn = torch.matmul(v_q.transpose(-2, -1), v_k) * ((C * H) ** -0.5)
        v_attn = torch.softmax(v_attn, dim=-1)

        # [B, W, C*H]
        v_out = torch.matmul(v_attn, v_v.transpose(-2, -1))
        # -> [B, C*H, W] -> [B, C, H, W]
        v_out = v_out.transpose(-2, -1).reshape(B, C, H, W)
        v_out = self.v_out_proj(v_out)   # [B, C_in, H, W]

        # Horizontal branch: attention over H dimension
        h_qkv = self.h_proj(x).reshape(B, 3, C, H, W)
        h_q, h_k, h_v = h_qkv.unbind(dim=1)   # each: [B, C, H, W]

        # permute so that attention is along H
        # [B, C, W, H] -> [B, C*W, H]
        h_q = h_q.permute(0, 1, 3, 2).reshape(B, C * W, H)
        h_k = h_k.permute(0, 1, 3, 2).reshape(B, C * W, H)
        h_v = h_v.permute(0, 1, 3, 2).reshape(B, C * W, H)

        # [B, H, H]
        h_attn = torch.matmul(h_q.transpose(-2, -1), h_k) * ((C * W) ** -0.5)
        h_attn = torch.softmax(h_attn, dim=-1)

        # [B, H, C*W]
        h_out = torch.matmul(h_attn, h_v.transpose(-2, -1))
        # -> [B, C*W, H] -> [B, C, W, H] -> [B, C, H, W]
        h_out = h_out.transpose(-2, -1).reshape(B, C, W, H).permute(0, 1, 3, 2)
        h_out = self.h_out_proj(h_out)   # [B, C_in, H, W]
        out = shortcut + v_out + h_out
        out = out + self.fuse(out)

        return out


class ContextAwareblock(nn.Module):
    def __init__(self,in_channels,out_channels,kernel_size,dilation,padding,pool_direct):
        super(ContextAwareblock,self).__init__()
        self.pool_direct = pool_direct # 0,1,2 represent no pooling,  horizontal,vertical
        self.kernel_size = kernel_size
        if self.pool_direct>0:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels,out_channels,kernel_size=1,padding=0),
                nn.ReLU(inplace=True) 
                )
        else: 
            self.conv1 = nn.Sequential(
                        nn.Conv2d(in_channels,out_channels,kernel_size=kernel_size,
                                dilation=dilation[0],padding=padding[0]
                                ) ,
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True) 
                        )
            self.conv2 = nn.Sequential(
                        nn.Conv2d(in_channels,out_channels,kernel_size=kernel_size,
                                dilation=dilation[1],padding=padding[1]
                                ) ,
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True) 
                        )
            self.conv3 = nn.Sequential(
                        nn.Conv2d(in_channels,out_channels,kernel_size=kernel_size,
                                dilation=dilation[2],padding=padding[2]
                                ) ,
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True) 
                        )
    def forward(self,x):
        if self.pool_direct>0:
            avg_ = torch.mean(x,dim=self.pool_direct+1,keepdim=True)
            x = self.conv(avg_)
        else:
            x = self.conv1(x) + self.conv2(x) + self.conv3(x)
        return x
    
class ContextAwareModule(nn.Module):
    def  __init__(self,in_channels,out_channels):
        super(ContextAwareModule,self).__init__()
        dilation = [1,2,4]
        self.cab1 = nn.Sequential(nn.Conv2d(in_channels,out_channels,kernel_size=1,padding=0),
                                nn.BatchNorm2d(out_channels),
                                nn.ReLU(inplace=True))
        self.cab2 = ContextAwareblock(in_channels,out_channels//4,(1,3),dilation,[(0,1),(0,2),(0,4)],0)
        self.cab3 = ContextAwareblock(in_channels,out_channels//4,(3,1),dilation,[(1,0),(2,0),(4,0)],0)
        self.cab4 = ContextAwareblock(in_channels,out_channels//4,1,dilation,[0,0,0],1)
        self.cab5 = ContextAwareblock(in_channels,out_channels//4,1,dilation,[0,0,0],2)
        
        self.conv = nn.Sequential(nn.Conv2d(out_channels, out_channels, 1),
                                  nn.BatchNorm2d(out_channels),
                                  nn.ReLU(inplace=True))
    
    def forward(self,x):
        x1 = self.cab1(x)
        x2 = self.cab2(x)
        x3 = self.cab3(x)
        x4 = self.cab4(x)
        x4 = F.interpolate(x4,(x.shape[-2],x.shape[-1]),mode='bilinear')
        x5 = self.cab5(x)
        x5 = F.interpolate(x5,(x.shape[-2],x.shape[-1]),mode='bilinear')
        out = self.conv(x1+torch.cat([x2,x3,x4,x5],dim=1))
        return out