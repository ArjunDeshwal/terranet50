# TerraSeg Rugged Terrain Segmentation

This project implements a semantic segmentation pipeline for rugged terrain, using an ensemble of deep learning models.

## File Structure

- `main.py`: Entry point for starting training or inference.
- `config.py`: Configuration settings, hyperparameters, and path definitions.
- `utils.py`: General helper functions (seeding, RLE encoding, post-processing).
- `dataset.py`: PyTorch Dataset class and data augmentation pipelines.
- `model.py`: Model architecture building and loss functions.
- `train.py`: Training loops, validation, and threshold optimization.
- `inference.py`: Ensemble logic and Test-Time Augmentation (TTA).

## Usage

### Configuration
All settings are located in `config.py`. You can adjust hyperparameters, choose model variants, and set paths there.

### Running the pipeline
You can control the execution mode using the `TERRASEG_MODE` environment variable:

- **Train and Infer (Default)**:
  ```bash
  export TERRASEG_MODE=train_and_infer
  python main.py
  ```

- **Training only**:
  ```bash
  export TERRASEG_MODE=train
  python main.py
  ```

- **Inference only**:
  ```bash
  export TERRASEG_MODE=infer
  python main.py
  ```

## Models
The default configuration uses an ensemble of:
1. Segformer (mit_b5)
2. DeepLabV3+ (mit_b5)
3. Unet++ (resnext101_32x8d)
