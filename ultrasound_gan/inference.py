"""Load a baseline checkpoint and enhance an ultrasound image."""
import argparse
import torch
from PIL import Image
from .data import input_transform
from .models import build_generator

@torch.no_grad()
def reconstruct(model, image_path, device):
    model.eval()
    model.to(device)
    img = Image.open(image_path).convert("L")
    x = input_transform(img).unsqueeze(0).to(device)
    return model(x).squeeze(0).cpu()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("image")
    parser.add_argument("output")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_generator().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["gen_model"])
    result = reconstruct(model, args.image, device).squeeze().numpy()
    Image.fromarray((result * 255).clip(0, 255).astype("uint8")).save(args.output)

if __name__ == "__main__":
    main()
