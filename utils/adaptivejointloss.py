import torch
import torch.nn as nn
from torch.nn import functional as F
from utils.diceloss import TanimotoLoss
from utils.prototype_bank import PrototypeMemoryBank

from torch.optim.lr_scheduler import LambdaLR

import math

def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5):
    
    def lr_lambda(current_step):
        # 1. Warmup 闃舵
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        
        # 2. Cosine Decay 闃舵
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))

    return LambdaLR(optimizer, lr_lambda)


class HybridLoss(nn.Module):
    def __init__(self,reduction,ignore_index=2,label_smoothing=0):
        super().__init__()
        self.clss_loss = nn.CrossEntropyLoss(reduction=reduction,
                                            #  weight=torch.tensor([1., 4.]).cuda(),
                                             label_smoothing=label_smoothing,
                                             ignore_index=ignore_index)
        self.tanimoto_loss = TanimotoLoss(reduction=reduction,
                                          ignore_index=ignore_index,
                                          label_smoothing=label_smoothing)
    
    def forward(self,pred,refs):

        loss1 = self.clss_loss(pred,refs)
        loss2 = self.tanimoto_loss(pred,refs)

        return loss2+loss1
    

class AdaptiveJointLoss(nn.Module):  
    def __init__(self, 
                 reduction='mean', 
                 feat_dim=64, 
                 num_clss=2, 
                 num_prototypes=10,
                 top_k=5,
                 queue_size=1000,
                 warmup_steps=1000):
        super(AdaptiveJointLoss, self).__init__()
        
        self.feat_dim = feat_dim
        self.num_clss = num_clss
        self.num_prototypes = num_prototypes
        self.binary_threshold = 0.5

        self.prototypes_bank = PrototypeMemoryBank(num_clss=num_clss, 
                                                   num_protos=num_prototypes,
                                                   top_k=top_k,
                                                   queue_size=queue_size,
                                                   feat_dim=feat_dim)
        
        self.clss_loss =  HybridLoss(reduction=reduction,ignore_index=2)
        self.consistency_loss = nn.KLDivLoss(reduction=reduction)

        self.warmup_steps = warmup_steps# 
        self.value = [0, 0, 0, 0]

    def forward(self, predict, ema_pred, max_step, curr_step, target, logger,
                label_pred=None, label_prototypes=None):
        # del max_step
        # feat = predict['feat']
        feat = ema_pred['feat']
        pred1 = predict['pred1']

        ema_prob1 = F.softmax(ema_pred['pred1'], 1)
        init_lab = target[0].long()
        # curr_lab = init_lab

        precision, recall, tree_ratio, f1 = self.compute_metrics(pred1, init_lab)
        cons_loss = self.consistency_loss(F.log_softmax(pred1,1),ema_prob1)
        # cons_loss=torch.tensor(0)
        if curr_step <= self.warmup_steps:
            clss_loss = self.clss_loss(pred1, init_lab)
            self.prototypes_bank.feature_collect(feat, ema_prob1, init_lab)

            if curr_step == self.warmup_steps:
                self.prototypes_bank.initialize(logger)
            
        else:

            if label_pred is not None and label_prototypes is None:
                raise ValueError("The label teacher requires a fixed prototype snapshot.")
            label_output = ema_pred if label_pred is None else label_pred
            label_prob = F.softmax(label_output['pred1'], 1)
            sim_logits = self.prototypes_bank.feature_alignment(
                label_output['feat'], label_prob, init_lab,
                prototypes=label_prototypes,
            )

            re_lab = self.get_pseudo_label(label_prob, init_lab, sim_logits)
            # curr_lab = re_lab
            # curr_lab = init_lab
            self.prototypes_bank.feature_collect(feat, ema_prob1, init_lab)
            if curr_step%920 == 0:
                self.prototypes_bank.initialize(logger)

            clss_loss = self.clss_loss(pred1,re_lab)

        total_loss = clss_loss + 0.1*cons_loss
        self.value = [
            clss_loss.item(),
            cons_loss.item(),
            tree_ratio,
            f1
        ]
        return total_loss


    @torch.no_grad()
    def get_pseudo_label(self, probs, init_lab, logits):

        B, C, H, W = probs.shape
        K = self.num_prototypes


        tree_probs = probs[:, 1]
        ema_pred = (tree_probs>0.5).long()

        entropy = -(probs*torch.log(probs)).sum(1)/ torch.log(torch.tensor(2))

        uncertainty = entropy>0.3

        
        tree_proto = logits[:,1]
        back_proto = logits[:,0]

        tree_sim = tree_proto.mean(1)>0.5
        back_sim = back_proto.mean(1)>0.5

        pseudo_label = init_lab.clone()

        # pseudo labelling for high-confident regions
        pseudo_label[(~uncertainty)] = ema_pred[~uncertainty]

        # pseudo labelling for uncertainty regions
        pseudo_label[(uncertainty)&(back_sim)&(~tree_sim)] = 0 
        pseudo_label[(uncertainty)&(tree_sim)&(~back_sim)] = 1 
        

        return pseudo_label.long()
       
    def get_proto_similarity(self,feats,protos):
        
        B, D, H, W = feats.shape
        C = self.num_clss

        feats = feats.permute(0, 2, 3, 1).reshape(-1, D).contiguous()
        feats = F.normalize(feats, dim=1)                      # [N, D]

        sim_logits = torch.matmul(feats,protos.reshape(-1,D).T)
        return sim_logits
    
    def compute_metrics(self, pred, target):
        """
        pred:   [B, 2, H, W] logits
        target: [B, H, W]
                0 = background
                1 = tree
                2 = uncertainty / ignore
        """
        with torch.no_grad():

            # [B, 2, H, W] -> [B, H, W]
            pred_label = torch.argmax(pred.detach(), dim=1)

            # 
            valid_mask = (target != 2)

            pred_valid = pred_label[valid_mask]
            target_valid = target[valid_mask]

            # 
            if target_valid.numel() == 0:
                return 0.0, 0.0, 0.0

            tp = ((pred_valid == 1) & (target_valid == 1)).sum().float()
            fp = ((pred_valid == 1) & (target_valid == 0)).sum().float()
            fn = ((pred_valid == 0) & (target_valid == 1)).sum().float()

            eps = 1e-7

            precision = tp / (tp + fp + eps)
            recall = tp / (tp + fn + eps)
            f1 = 2 * precision * recall / (precision + recall + eps)

            tree_ratio = (pred_label==1).sum().float()/(pred_label.numel())
            return (
                precision.item(),
                recall.item(),
                tree_ratio.item(),
                f1.item()
            )
    
