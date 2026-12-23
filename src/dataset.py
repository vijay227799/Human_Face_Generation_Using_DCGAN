import os
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS = {".jpg", ".jpeg", ".png"}


class FlatImageDataset(Dataset):
    """Loads every image in one folder. No class subfolders needed."""

    def __init__(self, root, image_size=64, max_images=None, seed=42):
        if not os.path.isdir(root):
            raise FileNotFoundError(f"Dataset folder not found: {root}")
        files = sorted(f for f in os.listdir(root)
                       if os.path.splitext(f)[1].lower() in IMG_EXTS)
        if max_images and max_images < len(files):
            files = random.Random(seed).sample(files, max_images)  # reproducible subset
        self.root = root
        self.files = files
        self.transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),  # scale to [-1, 1]
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.root, self.files[idx])).convert("RGB")
        return self.transform(img)