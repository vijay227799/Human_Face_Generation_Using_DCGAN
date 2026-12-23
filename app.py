import os

import numpy as np
import streamlit as st
import torch

from src.models import Generator

CHECKPOINT_PATH = "checkpoints/generator_latest.pt"
NZ = 100   # must match nz in configs/config.yaml
NGF = 64   # must match ngf in configs/config.yaml

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_generator(path):
    """Load the trained generator once and reuse it across button clicks."""
    if not os.path.exists(path):
        return None
    G = Generator(nz=NZ, ngf=NGF).to(device)
    G.load_state_dict(torch.load(path, map_location=device))
    G.eval()
    return G


def to_uint8_image(img):
    """Convert a generator output tensor (C, H, W) in [-1, 1] to a uint8 HWC array."""
    img = (img.clamp(-1, 1) + 1) / 2                 # [-1, 1] -> [0, 1]
    img = (img * 255).round().to(torch.uint8)
    return img.permute(1, 2, 0).cpu().numpy()        # CHW -> HWC


st.set_page_config(page_title="DCGAN Face Generator")
st.title("Human Face Generation with DCGAN")

generator = load_generator(CHECKPOINT_PATH)

if generator is None:
    st.error(
        f"No trained model found at `{CHECKPOINT_PATH}`.\n\n"
        "Train the model first from the project root:\n"
        "`python -m src.train --config configs/config.yaml`"
    )
    st.stop()

if st.button("Generate a Face"):
    with torch.inference_mode():
        noise = torch.randn(1, NZ, device=device)
        fake = generator(noise)[0]
    st.image(to_uint8_image(fake), caption="Generated face (64x64, DCGAN)", width=256)