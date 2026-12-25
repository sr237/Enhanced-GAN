import os, random, torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

input_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
])

target_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
])

class PairedDataset(Dataset):
    """
    Loads paired LQ / HQ images from two folders.
    Assumes filenames are identical in both folders.
 
    data/
      low_quality/    1.png  2.png  ...
      high_quality/   1.png  2.png  ...
    """
    def __init__(self, lq_dir, hq_dir,
                 input_transform=None,
                 target_transform=None,
                augment=False):
 
        self.lq_dir           = lq_dir
        self.hq_dir           = hq_dir
        self.input_transform  = input_transform
        self.target_transform = target_transform
        self.augment          = augment
 
        # Sort so index i always gives the same pair
        self.filenames = sorted(os.listdir(lq_dir))
 
    def __len__(self):
        return len(self.filenames)
 
    def __getitem__(self, idx):
        fname = self.filenames[idx]
 
        lq_img = Image.open(os.path.join(self.lq_dir, fname)).convert("L")
        hq_img = Image.open(os.path.join(self.hq_dir, fname)).convert("L")
 
        if self.input_transform:
            lq_img = self.input_transform(lq_img)
 
        if self.target_transform:
            hq_img = self.target_transform(hq_img)

        if self.augment:
            if random.random() > 0.5:
                lq_img = TF.hflip(lq_img)
                hq_img = TF.hflip(hq_img)
            
            if random.random() > 0.5:
                lq_img = TF.vflip(lq_img)
                hq_img = TF.vflip(hq_img)

            # Random rotation
            if random.random() > 0.5:
                angle = random.uniform(-10, 10)
                lq_img = TF.rotate(lq_img, angle)
                hq_img = TF.rotate(hq_img, angle)
            
            # Random crop and resize
            if random.random() > 0.5:
                i, j, h, w = transforms.RandomCrop.get_params(lq_img, output_size=(220, 220))
                lq_img = TF.resize(TF.crop(lq_img, i, j, h, w), (256, 256))
                hq_img = TF.resize(TF.crop(hq_img, i, j, h, w), (256, 256))

            if random.random() > 0.5:
                noise = torch.randn_like(lq_img) * 0.02
                lq_img = (lq_img + noise).clamp(0, 1)
            if random.random() > 0.5:
                factor = random.uniform(0.8, 1.2)
                lq_img = TF.adjust_brightness(lq_img, factor)
     
        return lq_img, hq_img
