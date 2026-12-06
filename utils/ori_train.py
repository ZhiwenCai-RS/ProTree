import copy
import logging

import numpy as np
import torch
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm
from collections import OrderedDict
from utils import adaptivejointloss
from dataset import mydataset
from dataset import collate 
from torch.optim.lr_scheduler import MultiStepLR
from torch.cuda.amp import autocast as autocast
from timm.utils import ModelEmaV2
import datetime
import math
from copy import deepcopy
# % validate the module accuracy
def evaluate(val_data,net,loss,devices,epoch):

    val_loss = []
    net.eval()
    with torch.no_grad():
        for element in val_data:  
            target = element[-1]
            target = target.to(devices,dtype=torch.float)
            # [v.to(devices) for k,v in target]
            edge = element[-2]
            edge = edge.to(devices,dtype=torch.float)
            X = [x.to(devices,dtype=torch.float) for x in element[:-2]]
            with autocast():
                pred = net(*X)

                l = loss(pred,target,edge)

            val_loss.append(loss.value)
    val_loss = np.array(val_loss).mean(0)

    return  val_loss

# % define get_logger
def get_logger(filename, mode, verbosity=1, name=None):
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter(
        "%(message)s"
    )
    
    logger = logging.getLogger(name)
    
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    logger.setLevel(level_dict[verbosity])

    fh = logging.FileHandler(filename, mode)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger

# %Train model
def train_model(net,
                devices,
                batchsize,
                lr,
                num_classes,
                max_epoch,
                train_folder,
                num_workers,
                data_aug,
                warmup_steps,
                model_name,
                resume,
                num_protos,
                top_k,
                queue_size,
                label_subdir='ref',
                esa_binary=False):
    """
        model training
    Args:
        net ([torch model]): the deep neural network
        devices ([torch.device]): 
        batchsize ([int]): batch size for training
        lr ([float]): learning rate for training
        num_classes ([int]): the number of classes
        max_epoch ([int]): the maximum number of epochs
        train_folder ([str]): the folder containing training data
        num_workers ([int]): the number of workers
        data_aug ([bool]): data augmentation
        warmup_steps([int]): warmup steps
        model_name ([str]): the file name of the networks
        resume([bool]): if resuming the training process
        num_protos([int]): the number of contextual prototypes
        top_k([int]): the number of most similar prototypes
        queue_size([int]): the maximum size of instance prototype queues
    """
 
    loss = adaptivejointloss.AdaptiveJointLoss(reduction='mean',
                                               num_clss=num_classes,
                                               num_prototypes=num_protos,
                                               warmup_steps=warmup_steps,
                                               top_k=top_k,
                                               queue_size=queue_size
                                               )
    
    ema_model = ModelEmaV2(net, decay=0.99, device='cuda')
    start_epoch = 1        
    curr_step = 1
    trainer = torch.optim.AdamW([{'params':net.parameters(),'initial_lr':lr}],lr=lr,weight_decay=1e-6) 
    train_dataset = mydataset.MyDataset(train_folder,data_aug=data_aug,label_subdir=label_subdir, esa_binary=esa_binary)
    total_steps = math.floor(train_dataset.__len__() / batchsize) * max_epoch
    log_path = './logging/'+model_name+'.log'

    if resume:
        check_point_path = r'./result/model/'+model_name+'_epoch01.pth'
        check_point = torch.load(check_point_path)
        net.load_state_dict(check_point['model_state_dict'])
        trainer.load_state_dict(check_point['optimizer_state_dict'])
        loss.load_state_dict(check_point['loss_state_dict'],strict=False)
        ema_model.load_state_dict(check_point['ema_model_state_dict'])
        start_epoch = check_point['epoch']+1
        curr_step = check_point['curr_step']+1
        logger = get_logger(log_path,"a")
        loss_information = np.load(r'./result/loss/'+model_name+'_epoch01.npy', allow_pickle=True)
        loss_information = loss_information[()]
        
        mcc_max = loss_information['train_loss'][-1][0]

    else:
        logger = get_logger(log_path,"w")
        logger.info('\r start training!')
        logger.info('\r config params')
        logger.info('\r model name: {}'.format(model_name))
        logger.info('\r batch size: {}'.format(batchsize))
        logger.info('\r initial learning rate: {}'.format(lr))
        logger.info('\r warmup steps: {}'.format(warmup_steps))
        logger.info('\r num classes: {}'.format(num_classes))
        logger.info('\r num prototypes: {}'.format(num_protos))
        logger.info('\r top k: {}'.format(top_k))
        logger.info('\r queue size: {}'.format(queue_size))
        logger.info('\r date time: {}'.format(datetime.datetime.now()))

        loss_information = dict({'train_loss':[],'val_loss':[],'epoch':[]})
        mcc_max = 1

    train_kwargs = dict({'dataset':train_dataset,
                            'batch_size':batchsize,
                            'shuffle':True,
                            'num_workers':num_workers,
                            })
    train_data = DataLoader(**train_kwargs)
    label_teacher = None
    label_prototypes = None
    label_teacher_source_step = None
 
    
    for epoch in range(start_epoch,max_epoch+1):

        net.train() 
                                        
        j=0
        loss1,loss2,tree_ratio,rela_acc= 0.,0.,0.,0.
        tmp_loss = []
        with tqdm(iterable=train_data,desc=f'Epoch {epoch}/{max_epoch}', unit='batch')as pbar:

            for element in train_data:  
                # if j%2 == 0:
                trainer.zero_grad()  
                type_Y = torch.float 

                target = [x.to(devices,dtype=torch.float) for x in element[-1:]]

                X_w = [x.to(devices,dtype=torch.float) for x in element[:1]]
                X_s = [x.to(devices,dtype=torch.float) for x in element[1:-1]]

                # Label snapshots stay fixed while the online EMA and bank keep updating.
                if curr_step > warmup_steps and (label_teacher is None or j == 0):
                    if label_teacher is None:
                        label_teacher = deepcopy(ema_model.module)
                        # label_teacher = deepcopy(net)
                        label_teacher.requires_grad_(False)
                    else:
                        label_teacher.load_state_dict(ema_model.module.state_dict())
                        # label_teacher.load_state_dict(net.state_dict())
                    label_teacher.eval()
                    label_prototypes = loss.prototypes_bank.protos.detach().clone()
                    label_teacher_source_step = curr_step
                    logger.info(
                        "\n>>> Freeze label teacher and prototypes: epoch %d, step %d",
                        epoch, curr_step,
                    )
                with autocast(dtype=torch.bfloat16):
                    pred = net(*X_s)

                    with torch.no_grad():  
                        ema_pred = ema_model(*X_w)
                        label_pred = (label_teacher(*X_w)
                                      if curr_step > warmup_steps else None)
                    # else:
                    # ema_pred = pred
                    l = loss(pred,ema_pred,total_steps,curr_step,target,logger,
                             label_pred=label_pred,
                             label_prototypes=label_prototypes)
                
                l.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                trainer.step() 
                # scheduler.step()
                ema_model.update(net)
                tmp_loss.append(loss.value)

                loss1 += tmp_loss[j-1][0]
                loss2 += tmp_loss[j-1][1]
                tree_ratio += tmp_loss[j-1][2]
                rela_acc += tmp_loss[j-1][3]
   
    
                j += 1    
                curr_step += 1
                pbar.set_postfix( 
                    loss1 = loss1/j,
                    loss2 = loss2/j,
                    tree_ratio = tree_ratio/j,
                    rela_acc = rela_acc/j,
                    )
                pbar.update()

        tmp_loss = np.array(tmp_loss).mean(0)
        info1 = ' mode\t loss1\t loss2\t tree_ratio\t rela_acc\t' 
        info2 = ' train\t %.3f\t %.3f\t %.3f\t %.3f\t'%(
                    tmp_loss[0],tmp_loss[1],tmp_loss[2],tmp_loss[3]) 

        logger.info('\r Epoch {}/{}:'.format(epoch,max_epoch))       
        logger.info(info1)     
        logger.info(info2)
        # logger.info(info3)   
        
        loss_information['train_loss'].append(tmp_loss)
        loss_information['epoch'].append([epoch])


        check_point = dict({'model_state_dict':net.state_dict(),
                            'ema_model_state_dict':ema_model.state_dict(),
                            'optimizer_state_dict':trainer.state_dict(),
                            # 'lr_state_dict': scheduler.state_dict(),
                            'loss_state_dict':loss.state_dict(),
                            'curr_step':curr_step,
                            'epoch':epoch}) 
        if label_teacher is not None:
            check_point.update({
                'label_teacher_state_dict': label_teacher.state_dict(),
                'label_prototypes': label_prototypes,
                'label_teacher_source_step': label_teacher_source_step,
            })
        optimal_model_path = './result/model/'+model_name+'_epoch%02d.pth'%epoch
        optimal_loss_path = './result/loss/'+model_name+'_epoch%02d.npy'%epoch
        torch.save(check_point,optimal_model_path)
        np.save(optimal_loss_path,np.array(loss_information))


    state_dict = dict({'model_state_dict':net.state_dict(),
                       'loss_state_dict':loss.state_dict(),
                        'epoch':epoch}) 
    model_path = './result/'+model_name+'.pth'
    loss_path = './result/'+model_name+'.npy'
    torch.save(state_dict,model_path)
    np.save(loss_path,np.array(loss_information))
    logger.info('\r finish training')
    logger.info('\r date time: {}'.format(datetime.datetime.now()))
    logger=[]
