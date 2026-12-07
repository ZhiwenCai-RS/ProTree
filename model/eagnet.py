import torch
import torch.nn as nn
import torch.nn.functional as F
from model.resnest import ResNeStEncoder as ResNeSt
from model.decoder import Decoder

class TreeSeg(nn.Module):
    def __init__(self,in_channels,encoder_channels,num_classes,pretrained=True):
        super(TreeSeg,self).__init__()    

        self.image_encoder = ResNeSt(in_channels,depth=len(encoder_channels))
        if pretrained: # 避免网络原因，提前下载resnest权重至本地
            state_dict = torch.load(r'./model_data/resnest50.pth')
            self.image_encoder.load_state_dict(state_dict)

        self.decoder = Decoder(encoder_channels=encoder_channels)
        self.classifier = nn.Sequential(nn.Conv2d(64,32,kernel_size=3,padding=1),
                                        nn.BatchNorm2d(32),
                                        nn.ReLU(inplace=True),
                                        nn.Conv2d(32,num_classes,kernel_size=1, bias=False)
                                        )
    def forward(self,x):

        encoder_features = self.image_encoder(x) 
        feat,attns = self.decoder(encoder_features)
    
        cam_feat = self.classifier[:3](feat)  # [B, 32, H, W]
        pred1 = self.classifier[3](cam_feat)         # [B, 2, H, W]

        prediction = {
                      'pred1':pred1,
                      'attns':attns,
                      'encoder':encoder_features,
                      'feat':feat,
                      }

        return prediction


