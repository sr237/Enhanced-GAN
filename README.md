# Domain Multi Attention GAN for Ultrasound Image Enhancement

Baseline paired image-to-image enhancement project. The notebook implementation has been organized as the small `ultrasound_gan` Python package; the baseline architecture, preprocessing, augmentations, losses, and training loop are retained.

## Model at a glance

The implemented baseline has two networks. The generator translates a low quality (LQ) image into an enhanced image. During training, the conditional PatchGAN sees the LQ image together with either the real high quality (HQ) target or the generated image, and judges local image patches.

```mermaid
flowchart LR
    LQ["LQ ultrasound<br/>1 x 256 x 256"] --> G["Generator: U-Net++<br/>ResNeXt-50 encoder<br/>bilinear decoder"]
    G --> OUT["Enhanced image<br/>1 x 256 x 256"]

    LQ --> CAT["Concatenate image pair<br/>2 channels"]
    HQ["HQ target<br/>(training only)"] --> CAT
    OUT -. "generated pair during training" .-> CAT
    CAT --> D["Conditional PatchGAN<br/>4 convolution stages"]
    D --> MAP["Patch realism scores"]
```

The dashed path is used for the generated pair during training; the HQ target path is used for the real pair. At inference, only the generator is needed. The generator outputs grayscale values in [0, 1].

![Example ultrasound enhancement results](results/Qualitative_Results.png)

*Example results: low quality input, generated enhancement, and high quality target.*

## Baseline

- U-Net++ generator with a ResNeXt-50 encoder and bilinear decoder.
- Conditional PatchGAN discriminator.
- Relativistic paired GAN loss with real-sample R1 gradient penalty.
- L1, feature matching, MS-SSIM, and LPIPS generator losses with learnable uncertainty weights.
- Paired grayscale images resized to 256 x 256 and normalized to [0, 1].

The notebook split uses a fixed seed (42) for a 90/10 train/validation split. Training augmentations are applied to the paired images as in the notebook.

## Setup

Install PyTorch for your machine, then install the project dependencies used by the notebooks:

```bash
pip install torchvision segmentation-models-pytorch pytorch-msssim torchmetrics tqdm lpips
```

The USenhance dataset is not included. Arrange it as:

```text
train_dataset/
|-- low_quality/
`-- high_quality/
```

Matching filenames are expected in both folders.

## Train

From the repository root, run:

```bash
python -m ultrasound_gan.train
```

The baseline training settings and dataset paths are retained from the notebook. The best checkpoint is saved as `best_model_rerun.pth` in the working directory.

## Inference

Use a checkpoint produced by training and a single low quality image:

```bash
python -m ultrasound_gan.inference best_model_rerun.pth low.png enhanced.png
```

The output is a grayscale PNG at the model's 256 x 256 output size.

## Repository layout

```text
ultrasound_gan/
|-- data.py       # paired dataset and image transforms
|-- losses.py     # baseline loss functions
|-- models.py     # U-Net++ generator and PatchGAN discriminator
|-- train.py      # baseline training procedure
`-- inference.py  # checkpoint loading and reconstruction
notebooks/       # original exploratory notebooks
results/         # qualitative result image
```

## Results and limitations

See [results/Qualitative_Results.png](results/Qualitative_Results.png) for example validation outputs. Reported baseline metrics are SSIM 0.3476, PSNR 17.92 dB, and LPIPS 0.3478. The baseline has local PatchGAN supervision and direct skip connections; global discrimination, attention skips, and frequency-domain losses remain future work.
