import torch.nn as nn
from torch.nn import functional as F
import torch
import numpy as np
import cv2 as cv
from timm.layers import trunc_normal_
from einops import repeat
import cv2 as cv
import numpy as np
import torch
import torch.nn as nn
from timm.layers import trunc_normal_
from torch.nn import functional as F


@torch.no_grad()
def sinkhorn_assignment(logits, sinkhorn_iterations=3, epsilon=0.05):
    """Balanced Sinkhorn assignment for an [N, P] similarity matrix."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be [N, P], got {tuple(logits.shape)}")
    if logits.shape[0] == 0 or logits.shape[1] == 0:
        return logits.new_zeros(logits.shape), logits.new_zeros(
            (logits.shape[0],), dtype=torch.long
        )
    q = torch.exp(logits.float() / epsilon).t()
    num_prototypes, num_samples = q.shape
    q /= q.sum().clamp_min(1e-12)
    for _ in range(sinkhorn_iterations):
        q /= q.sum(dim=1, keepdim=True).clamp_min(1e-12)
        q /= num_prototypes
        q /= q.sum(dim=0, keepdim=True).clamp_min(1e-12)
        q /= num_samples
    q = (q * num_samples).t().to(logits.dtype)
    return q, q.argmax(dim=1)


class PrototypeMemoryBank(nn.Module):
    """Two stable semantic branches plus a non-classifying unknown branch."""

    BACKGROUND_ID = 0
    TREE_ID = 1

    def __init__(
        self,
        num_clss=2,
        num_protos=10,
        top_k = 5,
        queue_size=1000,
        feat_dim=64,
        device="cuda",
        stable_momentum=0.99,
        temperature=0.1,
    ):
        super().__init__()
        if num_clss != 2:
            raise ValueError("Unknown prototype routing requires binary segmentation.")
        self.num_classes = num_clss
        self.num_prototypes = num_protos
        self.top_k = top_k
        self.num_tree_prototypes = num_protos
        self.num_background_prototypes = num_protos
        self.queue_size = queue_size
        self.feat_dim = feat_dim
        self.momentum = stable_momentum
        self.temperature = temperature
        self.device = device
        # Keep the historical key for prediction/checkpoint compatibility.
        self.register_buffer("protos", torch.zeros(num_clss, num_protos, feat_dim, device=device))

        trunc_normal_(self.protos, std=0.01)
        self.protos.copy_(F.normalize(self.protos, dim=-1))
        self._init_reservoirs(device)

    @property
    def background_prototypes(self):
        return self.protos[self.BACKGROUND_ID]

    @property
    def tree_prototypes(self):
        return self.protos[self.TREE_ID]

    def _init_reservoirs(self, device):
        sizes = {
            self.BACKGROUND_ID: self.queue_size,
            self.TREE_ID: self.queue_size,
        }
        self.queues = {key: torch.zeros(size, self.feat_dim, device=device) for key, size in sizes.items()}
        self.queue_capacities = sizes
        self.total_seen = {key: 0 for key in sizes}
        self.current_ptr = {key: 0 for key in sizes}

    @staticmethod
    def _as_bhwd(features):
        if features.ndim != 4:
            raise ValueError(f"features must be [B,D,H,W], got {features.shape}")
        return features.permute(0, 2, 3, 1).detach()

    @torch.no_grad()
    def feature_collect(self, feats, probs, init_lab):
        """Collect EMA stable features and student uncertain features."""
        # del probs
        feats = self._as_bhwd(feats)
        labels = init_lab.long() 
        # limit = max_sample_per_img * labels.shape[0]
        sources = (
            (self.BACKGROUND_ID, labels == self.BACKGROUND_ID),
            (self.TREE_ID, labels == self.TREE_ID),
        )
        for cls_id, mask in sources:
            clss_prob = probs[:, cls_id]
            # 先筛选 teacher confidence > 0.5
            valid_mask = clss_prob>0.5 
            if not valid_mask.any():
                continue
            tau = torch.quantile(clss_prob[clss_prob>0.5],0.2)

            mask = (clss_prob > tau)&(init_lab == cls_id)

            weights = clss_prob * mask.float()
            weighted_feats = feats*weights.unsqueeze(-1)
            weight_sum = weights.sum(dim=(1,2))
            valid = weight_sum>0 
            if not valid.any():
                continue 

            features = weighted_feats.sum(dim=(1,2))/(weight_sum.unsqueeze(-1)+1e-6)
            # features = source[indices[:, 0], indices[:, 1], indices[:, 2]]
            self._reservoir_add(cls_id, features[valid].float())

    @torch.no_grad()
    def _reservoir_add(self, cls_id, features):
        if features.numel() == 0:
            return
        capacity = self.queue_capacities[cls_id]
        pointer = self.current_ptr[cls_id]
        # count = min(features.shape[0], capacity - pointer)
        count = features.shape[0]
        if pointer+count <= capacity:
            # count = min(features.shape[0], capacity - pointer)
            self.queues[cls_id][pointer:pointer + count] = features
            self.current_ptr[cls_id] += count
            self.total_seen[cls_id] += count
            # features = features[count:]
        else:
            overflow = pointer + count - capacity
            remain = pointer - overflow
            self.queues[cls_id][:remain] = self.queues[cls_id][overflow:pointer].clone() 
            self.queues[cls_id][remain:] = features
            self.current_ptr[cls_id] = capacity 
            self.total_seen[cls_id] += count


    @torch.no_grad()
    def initialize(self, logger):
        """Spherical KMeans initialization from all three reservoirs."""
        logger.info("\n>>> Start K-Means for stable and unknown prototypes...")
        branches = (
            (self.BACKGROUND_ID, "background", self.num_background_prototypes),
            (self.TREE_ID, "tree", self.num_tree_prototypes),
        )
        for cls_id, name, count in branches:
            valid = F.normalize(self.queues[cls_id][:self.current_ptr[cls_id]],dim=-1)
            logger.info(f"{name}: {valid.shape[0]} samples (total seen: {self.total_seen[cls_id]})")
            if valid.shape[0] < count:
                logger.info(f"Warning: insufficient {name} features; keeping random init.")
                continue
            data = valid.cpu().numpy().astype(np.float32)
            criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 50, 1e-6)
            _, _, centers = cv.kmeans(data, count, None, criteria, 10, cv.KMEANS_PP_CENTERS)
            centers = F.normalize(torch.from_numpy(centers).to(self.protos.device), dim=-1)

            self.protos[cls_id].copy_(centers)
        self._init_reservoirs(self.device)
        # self.queues = {}

    @torch.no_grad()
    def feature_alignment(self,feats,probs,curr_lab,prototypes=None):
        """
        feature alignment
        """
        B, D, H, W = feats.shape
        C = self.num_classes
        K = self.num_prototypes
        device = feats.device
        prototypes = self.protos if prototypes is None else prototypes
        if prototypes.shape != self.protos.shape:
            raise ValueError("Prototype snapshot shape must match the online bank.")


        feats = self._as_bhwd(feats)
        _, clss = torch.max(probs, dim=1)
        pixels_logits = torch.zeros([B,C,self.top_k,H,W],device=device).float()

        for cls_id in range(C):

            clss_prob = probs[:, cls_id]
            # selecting teacher confidence > 0.5
            valid_mask = clss_prob>0.5 
            if not valid_mask.any():
                continue
            tau = torch.quantile(clss_prob[clss_prob>0.5],0.2)

            mask = (clss_prob > tau)&(curr_lab == cls_id)

            weights = clss_prob * mask.float()
            weighted_feats = feats*weights.unsqueeze(-1)
            weight_sum = weights.sum(dim=(1,2))
            valid = weight_sum>0 
            if not valid.any():
                continue 

            features = weighted_feats.sum(dim=(1,2))/(weight_sum.unsqueeze(-1)+1e-6)
            features = F.normalize(features[valid],dim=-1)
            ub = features.mean(0)
            ug = prototypes[cls_id].mean(0)
            aligned_feats = F.normalize(features + ug-ub,dim=-1)

            sim_logits = torch.matmul(aligned_feats,prototypes[cls_id].T) # B,K

            _, top_idx = torch.topk(sim_logits,k=self.top_k,dim=1,largest=True)

            selected_protos = prototypes[cls_id][top_idx]
            logits = torch.einsum('bhwd,bkd->bkhw',F.normalize(feats[valid],dim=-1),selected_protos) # N,topk            
            # logits = torch.matmul(F.normalize(feats.reshape(-1,D),-1),selected_protos.T) 
            pixels_logits[valid,cls_id] = logits.float()

        return pixels_logits

        
