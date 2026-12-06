
import os
import glob
import albumentations as A
import rasterio as rio
import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision.transforms import Normalize
# from rasterio.enums import Resampling
from skimage import color
from skimage.filters.rank import entropy
from skimage.morphology import disk
import json
# import geopandas as gpd
from rasterio.windows import Window




class MyDataset(Dataset):
    def __init__(self, root_dir, data_aug=True, label_subdir='ref', esa_binary=False):
        self.img_path = glob.glob(os.path.join(root_dir,'img/*.tif'))
        self.lbl_path = glob.glob(os.path.join(root_dir,label_subdir+'/*.tif'))

        self.esa_binary = esa_binary

        self.img_path.sort()
        self.lbl_path.sort()

        self.img_path = np.array(self.img_path)

        self.lbl_path = np.array(self.lbl_path)

        with open(os.path.join(root_dir,'metadata.json'),'r') as f:
            metadata = json.load(f)


        mean = metadata['mean']
        std = metadata['std']

        self.data_aug = data_aug

        self.weak_transform = A.Compose([    
                        A.HorizontalFlip(p=0.3),
                        A.VerticalFlip(p=0.3),
                        A.RandomRotate90(p=0.3),
                       ], is_check_shapes=False)
        
        self.strong_transform = A.Compose([
                A.RandomBrightnessContrast(p=0.5),
                A.HueSaturationValue(p=0.5),
                A.RandomGamma(p=0.3),
                A.GaussNoise(std_range=(0.1, 0.2), p=0.2),
                ], is_check_shapes=False)
        self.normalize = Normalize(mean=mean,std=std)

    def __len__(self):
        return self.img_path.size

    def __getitem__(self, index):


        with rio.open(self.img_path[index]) as img, rio.open(self.lbl_path[index]) as lbl:
            

            img = img.read(out_shape=(512,512))
            img[(img>255)|(img<=0)] = 0
            img[np.isnan(img)] = 0

            lbl = lbl.read(out_shape=(512,512))

            if self.esa_binary:
                lbl = np.isin(lbl, (10, 95)).astype(np.uint8)
            lbl = lbl.squeeze()

        
        if self.data_aug:
            augmented = self.weak_transform(image=img.transpose(1,2,0), mask=lbl)
            img_weak = augmented['image'].transpose(2,0,1)
            # seg = augmented['masks'][0]
            lbl = augmented['mask']

            augmented = self.strong_transform(image=img_weak.transpose(1,2,0))
            img_strong = augmented['image'].transpose(2,0,1)
            # img_strong = img_weak
        else:
            img_weak = img 
            img_strong = img

        img_weak = self.normalize(torch.from_numpy(img_weak).float())
        img_strong = self.normalize(torch.from_numpy(img_strong).float())
        lbl = torch.from_numpy(np.uint8(lbl)).squeeze()

        return img_weak,img_strong,lbl