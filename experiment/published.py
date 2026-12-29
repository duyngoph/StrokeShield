"""Run Simo-Serra et al.'s 2016 MSE or 2018 adversarial rough-sketch cleanup network.

Install torchfile==0.1.0 in the PyTorch environment. Obtain the 2016 or 2018
checkpoint from the URLs below under the authors' academic-use terms and pass
its local path with --weights. The digest identifies the trained model.
The input and output files in this experiment represent ink as white on black.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
import torchfile


MODEL_SHA256 = 'd9dd98015c0e76acced74144f5f9054b6a17b0d285c27a37c57a69f1c92ae36b'
AUTHOR_MD5 = '12317df9a0a2a7220629f5f361b45b82'
MODEL_URL = 'https://esslab.jp/~ess/data/sketch_mse.t7'
GAN_SHA256 = '8201adeb8f18b29158276ef540141343722279ae833169f121104c7030532709'
MODELS = {
    MODEL_SHA256: dict(method='Learning to Simplify (SIGGRAPH 2016), official MSE weights',
                       paper='https://esslab.jp/~ess/en/research/sketch/',
                       weights_url=MODEL_URL, authors_md5=AUTHOR_MD5),
    GAN_SHA256: dict(method='Mastering Sketching (ACM TOG 2018), official adversarial weights',
                     paper='https://esslab.jp/~ess/research/sketch_master/',
                     weights_url='https://esslab.jp/~ess/data/sketch_gan.t7',
                     authors_md5='3a5b4088f2490ca4b8140a374e80c878'),
}


def load_model(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    identifier = digest.hexdigest()
    if identifier not in MODELS:
        raise ValueError(f'Unexpected sketch simplification checkpoint at {path}')

    saved = torchfile.load(str(path))
    modules = []
    for layer in saved[b'model'].modules:
        name = layer.torch_typename()
        if name in (b'nn.SpatialConvolution', b'nn.SpatialFullConvolution'):
            # Torch7 and PyTorch use matching convolution kernel orientations.
            args = dict(in_channels=layer.nInputPlane, out_channels=layer.nOutputPlane,
                        kernel_size=(layer.kH, layer.kW), stride=(layer.dH, layer.dW),
                        padding=(layer.padH, layer.padW))
            if name == b'nn.SpatialConvolution':
                mod = nn.Conv2d(**args)
            else:
                mod = nn.ConvTranspose2d(**args, output_padding=(layer.adjH, layer.adjW))
            mod.load_state_dict({'weight': torch.from_numpy(layer.weight),
                                 'bias': torch.from_numpy(layer.bias)})
        elif name == b'nn.ReLU':
            mod = nn.ReLU(inplace=True)
        elif name == b'nn.Sigmoid':
            mod = nn.Sigmoid()
        else:
            raise ValueError(f'Unsupported Torch7 layer: {name!r}')
        modules.append(mod)
    model = nn.Sequential(*modules).eval()
    model.checkpoint_sha256 = identifier
    return model, saved[b'mean'], saved[b'std']


@torch.inference_mode()
def simplify(model, path, mean, std, device):
    with Image.open(path) as im:
        ink = np.array(im.convert('L'), dtype=np.float32) / 255.0
    height, width = ink.shape
    paper = torch.from_numpy((1.0 - ink - mean) / std)[None, None].to(device)
    padded = F.pad(paper, (0, (-width) % 8, 0, (-height) % 8), mode='replicate')
    predicted = model(padded)[0, 0, :height, :width].cpu()
    if not torch.isfinite(predicted).all():
        raise ValueError(f'Nonfinite output on {path}')
    return Image.fromarray(((1.0 - predicted).clamp(0, 1) * 255).round().byte().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=Path('runs/cases.jsonl'))
    parser.add_argument('--dataset', type=Path, default=Path('data/sketch_repair_v1'))
    parser.add_argument('--output', type=Path, default=Path('runs/published'))
    parser.add_argument('--weights', type=Path, default=Path('runs/published/weights/sketch_mse.t7'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, mean, std = load_model(args.weights)
    model.to(args.device)
    paths = args.output / 'predictions'
    paths.mkdir(parents=True, exist_ok=True)
    cases = [json.loads(row) for row in args.cases.read_text().splitlines()]
    for case in cases:
        img = simplify(model, args.dataset / case['source'], mean, std, args.device)
        destination = paths / (case['case_id'] + '.png')
        temporary = destination.with_suffix('.part')
        img.save(temporary, format='PNG')
        temporary.replace(destination)
    (args.output / 'provenance.json').write_text(json.dumps(dict(
        **MODELS[model.checkpoint_sha256],
        implementation_reference='https://github.com/bobbens/sketch_simplification',
        sha256=model.checkpoint_sha256,
        parameters=sum(p.numel() for p in model.parameters()), torch=torch.__version__,
        mean=mean, std=std, device=args.device, cases=len(cases),
        input='float32 grayscale dark ink on white paper at native resolution',
        output='inverted sigmoid probabilities, 8-bit grayscale white ink on black',
    ), indent=2) + '\n')
    print(f'Wrote {len(cases)} published cleanup predictions to {paths}', flush=True)


if __name__ == '__main__':
    main()
