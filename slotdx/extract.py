"""Cache frozen DINOv2-S tokens (CLS + patch tokens) for every image.

python -m slotdx.extract --dataset ham --root ~/Datasets/lvr/ham --out features
Writes features/<ds>/<split>_v<view>.npy (float16, [N, 1+P, 384]) and meta.csv.
Train images also get flipped views (v1..v3) used as feature-level augmentation.
"""
import argparse
import os
import numpy as np
import torch
import timm
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from .data import DATASETS, FUNDUS, index_dataset, load_image

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
VIEWS = [lambda x: x, lambda x: x.flip(-1), lambda x: x.flip(-2), lambda x: x.flip(-1).flip(-2)]


class Images(Dataset):
    def __init__(self, paths, size, fundus):
        self.paths, self.size, self.fundus = list(paths), size, fundus

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = load_image(self.paths[i], self.size, self.fundus)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255
        return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


def build_backbone(img_size, device):
    m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=img_size, num_classes=0)
    return m.eval().to(device)


def forward_tokens(net, x, mid_block=None):
    """Final-normed tokens [B, 1+P, 384], or the residual stream after `mid_block` blocks."""
    if mid_block is None:
        return net.forward_features(x)
    x = net.norm_pre(net.patch_drop(net._pos_embed(net.patch_embed(x))))
    for b in net.blocks[:mid_block]:
        x = b(x)
    return x


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="features")
    ap.add_argument("--train_views", type=int, default=4)
    ap.add_argument("--eval_views", type=int, default=1, help="flip views cached for val/test (TTA)")
    ap.add_argument("--mid_block", type=int, default=None,
                    help="cache tokens after this many blocks (no final norm) for the unfrozen control")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--zoom", action="store_true",
                    help="cache patch tokens of the four quadrants of the image at 2x resolution (no CLS)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(args.out, args.dataset)
    os.makedirs(out, exist_ok=True)
    meta = index_dataset(args.dataset, os.path.expanduser(args.root))
    meta_path = os.path.join(out, "meta.csv")
    if not os.path.exists(meta_path):
        meta.to_csv(meta_path, index=False)
    print(meta.groupby("split").size().to_dict(), "| classes:", meta.groupby("label").size().to_dict())

    net = build_backbone(cfg["img_size"], device)
    size = cfg["img_size"] * (2 if args.zoom else 1)
    for split in args.splits:
        sub = meta[meta.split == split]
        if not len(sub):
            continue
        dl = DataLoader(Images(sub.path, size, args.dataset in FUNDUS),
                        batch_size=args.batch, num_workers=args.workers)
        n_views = args.train_views if split == "train" else args.eval_views
        arrs = None
        i = 0
        for x in tqdm(dl, desc=f"{args.dataset}/{split}"):
            x = x.to(device)
            for v in range(n_views):
                with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                    xv = VIEWS[v](x)
                    if args.zoom:  # 2x image -> four s x s quadrants -> concatenated patch tokens
                        s_ = cfg["img_size"]
                        quads = [xv[..., i:i + s_, j:j + s_] for i in (0, s_) for j in (0, s_)]
                        tok = torch.cat([forward_tokens(net, q, args.mid_block)[:, 1:] for q in quads], 1)
                    else:
                        tok = forward_tokens(net, xv, args.mid_block)
                if arrs is None:
                    arrs = [np.lib.format.open_memmap(os.path.join(out, f"{split}_v{k}.npy"), mode="w+",
                                                      dtype=np.float16, shape=(len(sub),) + tuple(tok.shape[1:]))
                            for k in range(n_views)]
                arrs[v][i:i + len(x)] = tok.float().cpu().numpy().astype(np.float16)
            i += len(x)
        for a in arrs:
            a.flush()


if __name__ == "__main__":
    main()
