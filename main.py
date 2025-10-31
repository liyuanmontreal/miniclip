import torch
import torch.optim as optim
from model import MiniCLIP, contrastive_loss
from data_utils import get_dataloader

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

model = MiniCLIP().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loader = get_dataloader(batch_size=128)

for epoch in range(1, 11):
    model.train()
    running = 0.0
    for img_feat, txt_feat in loader:
        img_feat, txt_feat = img_feat.to(device), txt_feat.to(device)
        logits = model(img_feat, txt_feat)
        loss = contrastive_loss(logits)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running += loss.item()
    print(f"Epoch {epoch:02d} | Loss: {running/len(loader):.4f}")

# quick eval glimpse
model.eval()
with torch.no_grad():
    img_feat, txt_feat = next(iter(loader))
    logits = model(img_feat.to(device), txt_feat.to(device))
    probs = torch.softmax(logits, dim=-1)
    print('Similarity matrix:', logits.shape)
    print('Top-5 of first sample:', probs[0].topk(5).indices.cpu().numpy())
