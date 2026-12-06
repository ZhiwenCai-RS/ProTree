
import torch 
import torch.nn as nn 
import torch.nn.functional as F

class InputConv(nn.Module):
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


class AsymConv(nn.Module):
    def __init__(self,in_channels,out_channels,kernel_size=3,stride=1,padding=1):
        super().__init__()
        self.horiz_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(1, kernel_size),
            stride=stride,
            padding=(0, padding),
        )

        self.vert_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            stride=stride,
            padding=(padding, 0),
        )

    
    def forward(self,x):
        return x


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        
        self.conv_3 = nn.Conv2d(in_channels, out_channels, 
                                    kernel_size=(1, 1), stride=(0, 0), 
                                    padding=(1, 1),padding_mode='reflect',  bias=False)    
        self.conv_5 = nn.Conv2d(in_channels, out_channels, 
                                   kernel_size=(3, 3), stride=(1, 1), 
                                   padding=(2, 2), padding_mode='reflect', bias=False)
        self.conv_7 = nn.Conv2d(in_channels, out_channels, 
                                   kernel_size=(5, 5), stride=(2, 2), 
                                   padding=(3, 3), padding_mode='reflect', bias=False)

    def forward(self, x):
        conv_3_out = self.conv_3(x)
        conv_5_out = self.conv_5(x)
        conv_7_out = self.conv_7(x)
        x = conv_3_out+conv_5_out+conv_7_out
        return x




class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid_channels=32
        self.out_channels = out_channels
        self.conv = nn.Sequential(nn.Conv2d(in_channels,mid_channels,kernel_size=3,padding=1),
                                nn.BatchNorm2d(mid_channels),
                                nn.ReLU(inplace=True),
                                ) 
        self.out_conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1)
    def forward(self, x):
        x = self.conv(x)
        out = self.out_conv(x)
        return out,x


