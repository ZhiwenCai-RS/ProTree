import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def make_one_hot(input, num_classes):
    """Convert class index tensor to one hot encoding tensor.
    Args:
         input: A tensor of shape [N, 1, *]
         num_classes: An int of number of class
    Returns:
        A tensor of shape [N, num_classes, *]
    """
    shape = np.array(input.shape)
    shape[1] = num_classes
    shape = tuple(shape)
    result = torch.zeros(shape)
    result = result.scatter_(1, input.cpu(), 1)

    return result


class BinaryDiceLoss(nn.Module):
    """Dice loss of binary class
    Args:
        smooth: A float number to smooth loss, and avoid NaN error, default: 1
        p: Denominator value: \sum{x^p} + \sum{y^p}, default: 2
        predict: A tensor of shape [N, *]
        target: A tensor of shape same with predict
        reduction: Reduction method to apply, return mean over batch if 'mean',
            return sum if 'sum', return a tensor of shape [N,] if 'none'
    Returns:
        Loss tensor according to arg reduction
    Raise:
        Exception if unexpected reduction
    """
    def __init__(self, smooth=1, p=2, reduction='mean'):
        super(BinaryDiceLoss, self).__init__()
        self.smooth = smooth
        self.p = p
        self.reduction = reduction

    def forward(self, predict, target):
        assert predict.shape[0] == target.shape[0], "predict & target batch size don't match"
        predict = predict.contiguous().view(predict.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)

        num = torch.sum(torch.mul(predict, target), dim=1) + self.smooth
        den = torch.sum(predict.pow(self.p) + target.pow(self.p), dim=1) + self.smooth

        # num_1 = torch.sum(torch.mul(1-predict, 1-target), dim=1) + self.smooth
        # den_1 = torch.sum((1-predict).pow(self.p) + (1-target).pow(self.p), dim=1) + self.smooth

        loss = 1 - 2*num / den
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise Exception('Unexpected reduction {}'.format(self.reduction))



class DiceLoss(nn.Module):
    """Dice loss, need one hot encode input
    Args:
        weight: An array of shape [num_classes,]
        ignore_index: class index to ignore
        predict: A tensor of shape [N, C, *]
        target: A tensor of same shape with predict
        other args pass to BinaryDiceLoss
    Return:
        same as BinaryDiceLoss
    """
    def __init__(self, weight=None, ignore_index=None, **kwargs):
        super(DiceLoss, self).__init__()
        self.kwargs = kwargs
        self.weight = weight
        self.ignore_index = ignore_index

    def forward(self, predict, target):
        temp_target=torch.zeros(predict.shape).to(target.device)
        for i in range(predict.shape[1]):
            temp_target[:,i,:,:]=target==i
        # #temp_target[:,1,:,:]=target==1
        target=temp_target
        # target = F.one_hot(target,predict.shape[1])
        assert predict.shape == target.shape, 'predict & target shape do not match'
        dice = BinaryDiceLoss(**self.kwargs)
        total_loss = 0
        predict = F.softmax(predict, dim=1)

        for i in range(target.shape[1]):
            if i != self.ignore_index:
                dice_loss = dice(predict[:, i], target[:, i])
                if self.weight is not None:
                    assert self.weight.shape[0] == target.shape[1], \
                        'Expect weight shape [{}], get[{}]'.format(target.shape[1], self.weight.shape[0])
                    dice_loss *= self.weights[i]
                total_loss += dice_loss

        return total_loss/target.shape[1]


class FocalTverskyLoss(nn.Module):
    def __init__(self, reduction='mean',alpha=0.7, beta=0.3, gamma=0.75, smooth=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.reduction=reduction
        self.smooth = smooth
    def forward(self, logits, targets, mask=None):
       
        assert logits.shape[0] == targets.shape[0], "predict & target batch size don't match"
        logits = logits.contiguous().view(logits.shape[0], -1)
        targets = targets.contiguous().view(targets.shape[0], -1)
        probs = torch.sigmoid(logits)
        if mask is not None:
            mask = mask.contiguous().view(targets.shape[0], -1)
            probs = probs * mask
            targets = targets * mask
        TP = torch.sum(probs * targets,dim=1)
        FP = torch.sum(probs * (1 - targets),dim=1)
        FN = torch.sum((1 - probs) * targets,dim=1)
        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        loss = (1 - tversky) ** self.gamma
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise Exception('Unexpected reduction {}'.format(self.reduction))
        # return loss


class TanimotoLoss(nn.Module):
    """Dice loss, need one hot encode input
    Args:
        weight: An array of shape [num_classes,]
        ignore_index: class index to ignore
        predict: A tensor of shape [N, C, *]
        target: A tensor of same shape with predict
        other args pass to BinaryDiceLoss
    Return:
        same as BinaryDiceLoss
    """
    def __init__(self, weight=None, ignore_index=None, label_smoothing=None,**kwargs):
        super(TanimotoLoss, self).__init__()
        self.kwargs = kwargs
        self.weight = weight
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def forward(self, predict, target):
        B, C, H, W = predict.shape

        # 1. 构造有效区域 mask
        if self.ignore_index is not None:
            valid_mask = (target != self.ignore_index).float()
        else:
            valid_mask = torch.ones_like(target).float()

        # 2. 构造 one-hot target
        temp_target = torch.zeros_like(predict)
        for i in range(C):
            temp_target[:, i, :, :] = (target == i).float()
        target = temp_target

        if self.label_smoothing is not None:
            target = (1 - self.label_smoothing) * target + self.label_smoothing / C

        assert predict.shape == target.shape, 'predict & target shape do not match'

        dice = BinaryTanimotoLoss(**self.kwargs)
        total_loss = 0.0
        valid_class_count = 0

        predict = F.softmax(predict, dim=1)

        for i in range(C):
            if i != self.ignore_index:   # 这个一般对类别索引有效，不是对像素ignore
                dice_loss = dice(predict[:, i], target[:, i], valid_mask)
                if self.weight is not None:
                    assert self.weight.shape[0] == C, \
                        'Expect weight shape [{}], get[{}]'.format(C, self.weight.shape[0])
                    dice_loss *= self.weight[i]

                total_loss += dice_loss
                valid_class_count += 1

        return total_loss / max(valid_class_count, 1)



class BinaryTanimotoLoss(nn.Module):
    """Tanimoto loss of binary class
    Args:
        smooth: A float number to smooth loss, and avoid NaN error, default: 1
        p: Denominator value: \sum{x^p} + \sum{y^p}, default: 2
        predict: A tensor of shape [N, *]
        target: A tensor of shape same with predict
        reduction: Reduction method to apply, return mean over batch if 'mean',
            return sum if 'sum', return a tensor of shape [N,] if 'none'
    Returns:
        Loss tensor according to arg reduction
    Raise:
        Exception if unexpected reduction
    """
    def __init__(self, smooth=1e-4, p=2, reduction=None):
        super(BinaryTanimotoLoss, self).__init__()
        self.smooth = smooth
        self.p = p
        self.reduction = reduction

    def forward(self, predict, target,mask=None):
        # predict = torch.sigmoid(predict)
        assert predict.shape[0] == target.shape[0], "predict & target batch size don't match"
        predict = predict.contiguous().view(predict.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)

        if mask is not None:
            mask = mask.contiguous().view(mask.shape[0],-1).float()
            num = torch.sum(predict*mask*target*mask,dim=1) + self.smooth
            den = torch.sum((predict*mask).pow(self.p) + (target*mask).pow(self.p), dim=1) + self.smooth

            num_1 = torch.sum((1-predict)*mask*(1-target)*mask, dim=1) + self.smooth
            den_1 = torch.sum(((1-predict)*mask).pow(self.p) + ((1-target)*mask).pow(self.p), dim=1) + self.smooth

            loss = 1 - 0.5*num_1/(den_1-num_1+ self.smooth) - 0.5*num / (den-num+ self.smooth)
        else:
            num = torch.sum(predict*target, dim=1) + self.smooth
            den = torch.sum(predict.pow(self.p) + target.pow(self.p), dim=1) + self.smooth

            num_1 = torch.sum(torch.mul(1-predict, 1-target), dim=1) + self.smooth
            den_1 = torch.sum((1-predict).pow(self.p) + (1-target).pow(self.p), dim=1) + self.smooth

            loss = 1 - 0.5*num_1/(den_1-num_1+ self.smooth) - 0.5*num / (den-num+ self.smooth)


        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise Exception('Unexpected reduction {}'.format(self.reduction))
