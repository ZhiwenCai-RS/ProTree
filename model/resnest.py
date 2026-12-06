import torch.nn as nn
import torch
import timm
# from model.model_utils.modules import ContextAwareModule
# from model.model_utils.layers import InputConv

class ResNeStEncoder(nn.Module):
    def __init__(
        self,
        in_channels=3,
        backbone_name='resnest50d_4s2x40d',
        depth=4,
        pretrained=False,
    ):
        super().__init__()

        assert depth in [4, 5], "depth must be 4 or 5"

        self.in_channels = in_channels
        self.depth = depth
        self.backbone_name = backbone_name

        backbone = self.get_backbone(
            in_channels=in_channels,
            backbone_name=backbone_name,
            pretrained=pretrained
        )

        self.out_channels = [64, 256, 512, 1024, 2048]

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.act1 = backbone.act1
        self.maxpool = backbone.maxpool


        self.layer1 = backbone.layer1   # 1/4
        self.layer2 = backbone.layer2   # 1/8
        self.layer3 = backbone.layer3   # 1/16
        if depth==5:
            self.layer4 = backbone.layer4   # 1/32


    def get_backbone(self, in_channels, backbone_name, pretrained=False):

        backbone = timm.create_model(
                backbone_name,
                in_chans=in_channels,
                pretrained=False,
                features_only=False,
                # force_reload=False,  
                # cache_dir=r'C:\Users\Administrator\.cache\huggingface\hub'
            )
        return backbone


    def forward(self, x):
        features = []

        # stem
        level1 = self.act1(self.bn1(self.conv1(x))) # -> 1/2  [B, 64, H/2, W/2] 
        features.append(level1)

        # stage1
        level2 = self.layer1(self.maxpool(level1))  # -> 1/4  [B, 256, H/4, W/4]
        features.append(level2)

        # stage2
        level3 = self.layer2(level2)  # -> 1/8  [B, 512, H/8, W/8]
        features.append(level3)

        # stage3
        level4 = self.layer3(level3)  # -> 1/16  [B, 1024, H/16, W/16]
        features.append(level4)

        # stage4
        if self.depth == 5:
            level5 = self.layer4(level4)   # -> 1/32  [B, 2048, H/32, W/32]
            features.append(level5)

        return features[:self.depth]

if __name__ == "__main__":
    x = torch.randn(1, 3, 512, 512)  # B, C, H, W
    model = ResNeStEncoder(in_channels=3)
    model.eval()
    y = model(x)
    print("Input shape :", x.shape)
    print("Output shape:", y[0].shape)