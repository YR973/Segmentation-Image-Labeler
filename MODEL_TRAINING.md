# Training a Compatible UNet Model for Pseudo Labeling

This guide explains how to train and export a PyTorch UNet model that is compatible with the Dental Image Labeler's pseudo labeling feature.

## Model Requirements

Your model must:
1. Accept 1-channel grayscale images (512x512) as input
2. Output 20 channels (one per class) with logits
3. Be compatible with the UNet architecture in `main.py`

## Advanced: Custom Model Architectures

If you're using a different architecture, you can modify the `SMP` class in `main.py` or create a custom loader:

## Troubleshooting

**Error: "RuntimeError: Error(s) in loading state_dict"**
- Check that your model architecture matches the UNet in main.py
- Verify the number of input/output channels

**Error: "CUDA out of memory"**
- The model will automatically fall back to CPU
- Reduce batch size during training
- Use smaller model architecture

**Low confidence predictions**
- Train for more epochs
- Check if your data distribution matches the target domain
- Try data augmentation to improve generalization

**Model loads but predictions are poor**
- Verify that input normalization matches training (0-255 → 0.0-1.0)
- Check that the mask classes match (0-19)
- Ensure image size is 512x512

