import torch
import torch.nn as nn
import torch.nn.functional as F

class MiniCLIP(nn.Module):
    def __init__(self, img_dim=512, txt_dim=300, embed_dim=256):
        super().__init__()
        self.img_encoder = nn.Sequential(
            nn.Linear(img_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.txt_encoder = nn.Sequential(
            nn.Linear(txt_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.log_temp = nn.Parameter(torch.tensor(0.07))

    def forward(self, img_feat, txt_feat):
        img_emb = F.normalize(self.img_encoder(img_feat), dim=-1)
        txt_emb = F.normalize(self.txt_encoder(txt_feat), dim=-1)
        logits = img_emb @ txt_emb.T / self.log_temp.exp()
        return logits

def contrastive_loss(logits):
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.T, labels)
    return (loss_i + loss_t) / 2
