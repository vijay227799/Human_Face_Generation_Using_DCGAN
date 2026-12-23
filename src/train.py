import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from src.dataset import FlatImageDataset
from src.models import Generator, Discriminator, weights_init


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)
    os.makedirs(cfg["sample_dir"], exist_ok=True)

    dataset = FlatImageDataset(cfg["data_dir"], cfg["image_size"],
                               cfg["max_images"], cfg["seed"])
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True,
                        num_workers=cfg["num_workers"], drop_last=True)
    print(f"Training on {len(dataset)} images, {len(loader)} steps per epoch")

    G = Generator(cfg["nz"], cfg["ngf"]).to(device)
    D = Discriminator(cfg["ndf"]).to(device)
    G.apply(weights_init)
    D.apply(weights_init)

    criterion = nn.BCEWithLogitsLoss()
    opt_G = torch.optim.Adam(G.parameters(), lr=cfg["lr"], betas=(cfg["beta1"], 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=cfg["lr"], betas=(cfg["beta1"], 0.999))

    fixed_noise = torch.randn(64, cfg["nz"], device=device)  # same faces every epoch

    for epoch in range(1, cfg["epochs"] + 1):
        G.train()
        D.train()
        loop = tqdm(loader, desc=f"Epoch {epoch}/{cfg['epochs']}")
        for real in loop:
            real = real.to(device)
            b = real.size(0)
            real_label = torch.ones(b, device=device)
            fake_label = torch.zeros(b, device=device)

            # 1) Update Discriminator: real images -> 1, fake images -> 0
            opt_D.zero_grad()
            loss_D_real = criterion(D(real), real_label)
            noise = torch.randn(b, cfg["nz"], device=device)
            fake = G(noise)
            loss_D_fake = criterion(D(fake.detach()), fake_label)
            loss_D = loss_D_real + loss_D_fake
            loss_D.backward()
            opt_D.step()

            # 2) Update Generator: make D label fakes as real
            opt_G.zero_grad()
            loss_G = criterion(D(fake), real_label)
            loss_G.backward()
            opt_G.step()

            loop.set_postfix(loss_D=f"{loss_D.item():.3f}", loss_G=f"{loss_G.item():.3f}")

        # Save a sample grid and checkpoints after every epoch
        G.eval()
        with torch.no_grad():
            samples = G(fixed_noise)
        save_image(samples, os.path.join(cfg["sample_dir"], f"epoch_{epoch:03d}.png"),
                   normalize=True, value_range=(-1, 1), nrow=8)

        torch.save({"epoch": epoch, "G": G.state_dict(), "D": D.state_dict(),
                    "opt_G": opt_G.state_dict(), "opt_D": opt_D.state_dict(), "cfg": cfg},
                   os.path.join(cfg["checkpoint_dir"], f"checkpoint_epoch_{epoch:03d}.pt"))

    # Generator-only file for the app (small and simple to load)
    torch.save(G.state_dict(), os.path.join(cfg["checkpoint_dir"], "generator_latest.pt"))
    print("Training finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)