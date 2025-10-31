# MiniCLIP

A minimal CLIP-style dual-encoder trained with a symmetric contrastive loss.

MiniCLIP is a lightweight contrastive learning model that aligns images and text in a shared semantic space using a dual-encoder architecture. This repo provides a minimal working example to demystify the core idea behind CLIP — visual–linguistic alignment for symbolic understanding.

Features:
 Minimal architecture — CLIP in ~10 core lines
 Dual encoders (image/text) + InfoNCE loss
 Extendable with real vision/text embeddings
 Perfect starter project for multimodal AI & symbolic reasoning

## Run
```bash
pip install -r requirements.txt
python main.py
```
