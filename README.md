# Segmentation-Image-Labeler

A PySide6-based application for labeling dental images with semantic segmentation masks.

## Features

- **Manual Labeling Tools**:
  - Polygon tool for precise annotations
  - Brush tool for freehand drawing
  - Pan and zoom for detailed work
  - Edge snapping for accurate boundary detection
  - Undo/Redo support

- **Pseudo Labeling** (NEW):
  - Load PyTorch UNet models for automated mask generation
  - Adjustable confidence threshold (0.0-1.0) to filter predictions
  - Auto-generate pseudo masks when navigating to new images
  - Manual generation with overwrite protection
  - Compatible with standard UNet architectures

- **20 Dental Classes**:
  - Background, Tooth, Canal, Caries, Periapical Lesion, Gutta-Percha
  - Lamina Dura Change, Crown, Filling, Secondary Caries, Impacted
  - Fracture, Mental Foramen, Sinus, Inferior Alveolar Nerve, Recession
  - Fiber Post, Metal Post, Open Margin, Broken File

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Labeling

1. Run the application:
   ```bash
   python main.py
   ```

2. Open an image or folder of images
3. Select a class from the dropdown
4. Use polygon (P) or brush (B) tools to annotate
5. Save masks (Ctrl+S) or navigate with Next/Previous

### Pseudo Labeling

1. **Load a Model**:
   - Click "Load UNet Model"
   - Select your PyTorch model file (.pt or .pth)
   - Supported formats: standard state_dict, or dicts with 'model_state_dict' or 'state_dict' keys

2. **Set Confidence Threshold**:
   - Use the confidence slider (0.00-1.00)
   - Only pixels with confidence above this threshold will be labeled
   - Lower values = more predictions, higher values = only high-confidence predictions

3. **Generate Pseudo Masks**:
   
   **Manual Generation**:
   - Click "Generate Pseudo Mask" button
   - If a mask exists, you'll be asked to confirm overwrite
   
   **Auto-Generation**:
   - Enable "Auto-generate on Next/Prev" checkbox
   - Pseudo masks will be generated automatically when navigating to images without masks
   - Existing masks are never overwritten in auto mode

4. **Refine Masks**:
   - Pseudo masks can be edited using polygon or brush tools
   - Use edge snapping for better accuracy
   - Undo/Redo works with pseudo masks

## Model Requirements

The pseudo labeler expects PyTorch models with:
- Input: 1-channel grayscale image (512x512)
- Output: 20-channel logits for semantic segmentation
- Compatible with standard UNet architecture

Example model loading:
```python
# Your model should be saved as:
torch.save(model.state_dict(), 'model.pth')
# or
torch.save({'model_state_dict': model.state_dict()}, 'model.pth')
```

## Output Structure

```
project/
├── images_512/           # Original grayscale images (512x512)
├── masks_512_cleaned/    # Mask files (grayscale, class IDs 0-19)
├── labeled_data/         # JSON metadata with polygon annotations
└── layers_512/           # Per-class binary masks
```

## Keyboard Shortcuts

- **P**: Polygon tool
- **B**: Brush tool
- **Space**: Pan tool
- **Arrow Left/Right**: Navigate images
- **0-9**: Select class by ID
- **Ctrl+Z**: Undo
- **Ctrl+Y**: Redo

## Tips for Pseudo Labeling

1. **Start with high confidence**: Begin with 0.7-0.8 threshold to get clean initial masks
2. **Gradually lower**: Reduce threshold if you need more coverage
3. **Use auto-generation for batch processing**: Enable auto-generate to quickly create initial masks for many images
4. **Manual refinement**: Always review and refine pseudo masks manually for best results
5. **Edge snapping**: Enable edge snapping to align pseudo mask boundaries with actual anatomical edges

