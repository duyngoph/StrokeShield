"""NumPy datasets accepted by torch.utils.data.DataLoader (torch not needed here)."""
import json
from pathlib import Path
import numpy as np
from PIL import Image


def read_image(path, rgb=False):
    with Image.open(path) as im:
        return np.array(im.convert('RGB' if rgb else 'L'), dtype=np.float32) / 255.0


class RepairDataset:
    """CHW input/target in [0,1]. Auxiliary masks are labels, never default inputs."""
    def __init__(self, root, split='train', include_auxiliary_labels=False,
                 corruption=None):
        self.root = Path(root)
        self.rows = [json.loads(line) for line in
                     (self.root / f'{split}.jsonl').read_text().splitlines()]
        if corruption is not None:
            self.rows = [r for r in self.rows if r['corruption'] == corruption]
        self.include_auxiliary_labels = include_auxiliary_labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        item = dict(input=read_image(self.root / row['source'])[None],
                    target=read_image(self.root / row['clean'])[None],
                    prompt=row['prompt'], id=row['id'])
        if self.include_auxiliary_labels:
            item['changed_label'] = read_image(self.root / row['changed_mask'])[None]
        return item


class ControlNetDataset:
    """Original ControlNet convention: HWC RGB hint [0,1], jpg [-1,1], txt.

    condition='clean' gives the clean baseline; 'source' gives corrupted input.
    To use repaired conditions, create a manifest whose source paths point to
    model predictions. Human sketches have no paired photos and are excluded.
    """
    def __init__(self, root, split='train', condition='source'):
        if condition not in ('source', 'clean'):
            raise ValueError('condition must be source or clean')
        self.root = Path(root)
        self.condition = condition
        self.rows = [r for r in (json.loads(line) for line in
                     (self.root / f'{split}.jsonl').read_text().splitlines())
                     if r.get('target')]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return dict(hint=read_image(self.root / row[self.condition], rgb=True),
                    jpg=read_image(self.root / row['target'], rgb=True) * 2 - 1,
                    txt=row['prompt'])
