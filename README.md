# DCGAN for Face Generation using FER2013

A Deep Convolutional Generative Adversarial Network (DCGAN) implementation for generating facial images using the FER2013 dataset.

## Description

This project is an educational exercise for a Deep Learning course that implements the DCGAN architecture for facial image generation. The goal of this project was to learn and gain experience working with GANs, and the generated results may not have perfect quality.

## Project Features

- **Architecture**: Deep Convolutional GAN (DCGAN)
- **Dataset**: FER2013 (Facial Expression Recognition)
- **Training Images**: 35,887
- **Image Size**: 48×48 (Grayscale)
- **Framework**: PyTorch

## Model Architecture

### Generator
The Generator architecture uses ConvTranspose2d layers for upsampling:
```
z (100, 1, 1) → (512, 3, 3) → (256, 6, 6) → (128, 12, 12) → (64, 24, 24) → (1, 48, 48)
```
- **Parameters**: 3,216,256
- **Input**: Latent vector with dimension 100
- **Output**: 48×48 grayscale image

### Discriminator
The Discriminator architecture uses Conv2d layers for downsampling:
```
(1, 48, 48) → (64, 24, 24) → (128, 12, 12) → (256, 6, 6) → (512, 3, 3) → (1, 1, 1)
```
- **Parameters**: 2,759,936
- **Input**: 48×48 image
- **Output**: Probability of real/fake classification

## Techniques Used

- ✅ Batch Normalization
- ✅ LeakyReLU activation
- ✅ Dropout regularization (25%)
- ✅ Label smoothing (0.1)
- ✅ Learning rate scheduling
- ✅ Data augmentation (horizontal flip)
- ✅ Weight initialization (Normal distribution)
- ✅ Generator training 2× per batch

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| Latent Dimension | 100 |
| Batch Size | 64 |
| Learning Rate | 0.0002 |
| Beta1 (Adam) | 0.5 |
| Beta2 (Adam) | 0.999 |
| Epochs | 100 |
| Label Smoothing | 0.1 |

## Requirements

```bash
torch
torchvision
numpy
matplotlib
tqdm
```

To install:
```bash
pip install torch torchvision numpy matplotlib tqdm
```

## Usage

### 1. Dataset Preparation
Download the FER2013 dataset and place it in the appropriate path:
```
/kaggle/input/fer2013/
```

### 2. Run the Notebook
Open the `dcgan-fer2013.ipynb` file and execute the cells in order.

### 3. View Results
- Generated images are saved every 5 epochs
- Loss and training history plots are saved
- The trained model is saved in `dcgan_fer2013_checkpoint.pth`

## File Structure

```
.
├── dcgan-fer2013.ipynb          # Main project notebook
├── README.md                     # This file
├── generated_epoch_*.png         # Generated images during training
├── training_history.png          # Training history plot
├── final_generated_faces.png    # Final generated images
└── dcgan_fer2013_checkpoint.pth # Saved model checkpoint
```

## Results

After 100 epochs of training:
- **Generator Loss**: 2.0054
- **Discriminator Loss**: 0.7571

### Important Notes
- This project is an educational exercise and the results may not have perfect quality
- The FER2013 dataset contains 48×48 images which is relatively low resolution
- Better results can be achieved using larger datasets with higher resolution
- Tuning hyperparameters and increasing the number of epochs can improve quality

## Potential Improvements

- Use Progressive GAN for better quality
- Apply Spectral Normalization
- Use WGAN-GP instead of BCE loss
- Increase image resolution
- Use larger datasets like CelebA

## References

- [DCGAN Paper](https://arxiv.org/abs/1511.06434) - Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks
- [FER2013 Dataset](https://www.kaggle.com/datasets/msambare/fer2013)
- [PyTorch DCGAN Tutorial](https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html)

## License

This project is for educational purposes only.

---

**Note**: This project was completed as a Deep Learning course exercise and may not produce perfectly accurate results, but it provides a good learning experience for understanding GANs.
