"""Repair one user-supplied sketch with a caption and optionally render it."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from repair import PromptRepair, encode_text, pass_model, ROOT


def llava_prediction(pixels, prompt, weights, device):
    from llava_features import DEFAULT_WEIGHTS, FrozenLlavaEncoder
    from train_llava_repair import SketchDecoder, decode

    recipe = weights["recipe"]
    pretrained = Path(recipe["weights"])
    encoder = FrozenLlavaEncoder(pretrained if pretrained.is_dir() else DEFAULT_WEIGHTS, device,
                                 vision_size=recipe["vision_size"])
    decoder = SketchDecoder(recipe["hidden_size"]).to(device, memory_format=torch.channels_last).eval()
    decoder.load_state_dict(weights["decoder"])
    image = torch.from_numpy(pixels)[None, None].to(device)
    condition = encoder.encode(image, [prompt])
    return decode(decoder, image.float().contiguous(memory_format=torch.channels_last) / 255, condition, device)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sketch", type=Path)
    p.add_argument("prompt")
    p.add_argument("--output", type=Path, required=True, help="Output folder")
    p.add_argument("--ink", choices=["dark", "light"], default="dark", help="Dark pen on white paper or light pen on black")
    p.add_argument("--domain", choices=["sketch", "canny"], default="sketch")
    p.add_argument("--model", choices=["vit", "llava"], default="vit",
                   help="Choose the ViT repairer or the LLaVA sketch decoder")
    p.add_argument("--checkpoint", type=Path, help="Override the selected model's default best.pt")
    p.add_argument("--generate", action="store_true", help="Also generate a 512-pixel image on the GPU")
    p.add_argument("--seed", type=int, default=342)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.generate and device.type != "cuda":
        p.error("Image generation requires CUDA")
    if args.model == "llava":
        model_dir = ROOT / "runs/llava_repair_80_10_10"
    else:
        model_dir = ROOT / ("runs/sketch_followup/repair" if args.domain == "sketch" else "runs/repair")
    weights = torch.load(args.checkpoint or model_dir/"best.pt", map_location=device, weights_only=True)
    # Older ViT checkpoints used 512-pixel sketches. The matched run records 256.
    size = weights.get("recipe", {}).get("size", 512)
    with Image.open(args.sketch) as im:
        # Composite transparent paper before converting to a white-ink condition.
        rgba = ImageOps.exif_transpose(im).convert("RGBA")
        paper = Image.new("RGBA", rgba.size, "white" if args.ink == "dark" else "black")
        paper.alpha_composite(rgba)
        gray = paper.convert("L")
        ink = ImageOps.invert(gray) if args.ink == "dark" else gray
        ink = ImageOps.pad(ink, (size, size), method=Image.Resampling.LANCZOS, color=0)
    pixels = np.asarray(ink) >= 128
    if args.model == "llava":
        scores = llava_prediction(pixels.astype(np.uint8) * 255, args.prompt, weights, device)
    else:
        net = PromptRepair().to(device).eval()
        net.load_state_dict(weights["model"])
        feat, mask = encode_text([args.prompt], ROOT/"runs/weights/sd15", device)
        scores = pass_model(net, torch.from_numpy(pixels)[None,None].float().to(device),
                            feat.to(device), mask.to(device), device)
    binary = (scores[0,0].sigmoid() >= weights["threshold"]).cpu().numpy().astype(np.uint8)
    repaired = Image.fromarray(255*binary)
    args.output.mkdir(exist_ok=True, parents=True)
    repaired.save(args.output/"repaired.png")
    if args.generate:
        from generate import pipeline
        pipe = pipeline("scribble" if args.domain == "sketch" else "canny")
        condition = repaired.resize((512, 512), Image.Resampling.NEAREST).convert("RGB")
        result = pipe(prompt=args.prompt, image=condition, height=512, width=512,
                      generator=torch.Generator(device="cpu").manual_seed(args.seed),
                      num_inference_steps=15, guidance_scale=7.5, controlnet_conditioning_scale=1.0)
        result.images[0].save(args.output/"generated.png")


if __name__ == "__main__":
    main()
