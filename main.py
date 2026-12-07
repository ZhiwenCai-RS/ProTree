import os
import torch
from utils import ori_train
from utils.BalancedDataParallel import BalancedDataParallel
from model import eganet

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

IN_CHANNELS = 3
NUM_CLASSES = 2 # 0->background ; 1->tree 

QUEUE_SIZE = 3000
NUM_PROTOS = 15
TOPK = 5

BATCH_SIZE = 12
MAX_EPOCH = 10
NUM_WORKERS = 0

if __name__ == '__main__':
    warnings.filterwarnings("ignore")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = eganet.TreeSeg(in_channels=IN_CHANNELS,
                            num_classes=NUM_CLASSES,
                            # backbone='resnet50',
                            encoder_channels=[64,256,512,1024],)
  
    train_folder = r'D:\farmland_tree\data\train'
    model_name = 'protree'
    model.to(device)
    train_kwargs = dict({'net':model,
                        'devices':device,
                        'batchsize':batch_size,
                        'lr':lr,
                        'num_classes':NUM_CLASSES,
                        'max_epoch':MAX_EPOCH,                 
                        'train_folder':train_folder,
                        'num_workers':NUM_WORKERS,
                        'data_aug': True,
                        'warmup_steps':920,
                        'model_name':model_name,
                        'resume': False,
                        'num_protos':NUM_PROTOS,
                        'top_k':TOPK,
                        'queue_size':QUEUE_SIZE,
                        'label_subdir':'ref', # using refined labels, 'esa': using esa labels
                        'esa_binary':False
                        })
      ori_train.train_model(**train_kwargs)
    
    

