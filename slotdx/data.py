"""Dataset indexing, splits, and image preprocessing for HAM10000 and APTOS-2019."""
import os
import glob
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

HAM_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
APTOS_CLASSES = ["0", "1", "2", "3", "4"]

DATASETS = {
    "ham": dict(classes=HAM_CLASSES, img_size=224, primary="macro_auc"),
    "aptos": dict(classes=APTOS_CLASSES, img_size=336, primary="qwk"),
    # external test-only sets for models trained on APTOS-2019 (same 5-grade ICDR scale, same preprocessing)
    "messidor": dict(classes=APTOS_CLASSES, img_size=336, primary="qwk"),
    "idrid": dict(classes=APTOS_CLASSES, img_size=336, primary="qwk"),
    # third, non-medical dataset: fine-grained birds (200 classes); top-1 accuracy is primary
    "cub": dict(classes=[str(i) for i in range(200)], img_size=224, primary="acc"),
}
FUNDUS = ("aptos", "messidor", "idrid")


def index_ham(root, seed=0):
    """Lesion-level stratified group split 70/10/20 (no lesion appears in two splits)."""
    meta = pd.read_csv(glob.glob(os.path.join(root, "**", "HAM10000_metadata.csv"), recursive=True)[0])
    paths = {os.path.splitext(os.path.basename(p))[0]: p
             for p in glob.glob(os.path.join(root, "**", "*.jpg"), recursive=True)}
    meta["path"] = meta["image_id"].map(paths)
    meta = meta.dropna(subset=["path"]).reset_index(drop=True)
    meta["label"] = meta["dx"].map({c: i for i, c in enumerate(HAM_CLASSES)})
    y, g = meta["label"].values, meta["lesion_id"].values
    # 5 folds -> one fold (20%) is test; then 1/8 of the rest (10% overall) is val.
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trval, test = next(sgkf.split(np.zeros(len(y)), y, g))
    sgkf2 = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
    tr, va = next(sgkf2.split(np.zeros(len(trval)), y[trval], g[trval]))
    split = np.empty(len(meta), dtype=object)
    split[trval[tr]], split[trval[va]], split[test] = "train", "val", "test"
    meta["split"] = split
    return meta[["image_id", "lesion_id", "path", "label", "split"]]


def index_aptos(root, seed=0):
    """Uses the 2,930/366/366 split of the labelled APTOS-2019 training set
    (Kaggle mirror mariaherrerot/aptos2019). Falls back to a stratified split
    of the official train.csv if the mirror is absent."""
    rows = []
    csvs = {"train": "train_1.csv", "val": "valid.csv", "test": "test.csv"}
    found = {k: glob.glob(os.path.join(root, "**", v), recursive=True) for k, v in csvs.items()}
    pngs = {os.path.splitext(os.path.basename(p))[0]: p
            for p in glob.glob(os.path.join(root, "**", "*.png"), recursive=True)}
    if all(found.values()):
        for split, f in found.items():
            df = pd.read_csv(f[0])
            df["split"] = split
            rows.append(df)
        meta = pd.concat(rows, ignore_index=True)
    else:
        meta = pd.read_csv(glob.glob(os.path.join(root, "**", "train.csv"), recursive=True)[0])
        idx = np.arange(len(meta))
        trval, te = train_test_split(idx, test_size=0.1, stratify=meta["diagnosis"], random_state=seed)
        tr, va = train_test_split(trval, test_size=1 / 9, stratify=meta["diagnosis"].values[trval], random_state=seed)
        meta["split"] = "train"
        meta.loc[va, "split"], meta.loc[te, "split"] = "val", "test"
    meta["path"] = meta["id_code"].map(pngs)
    meta = meta.dropna(subset=["path"]).reset_index(drop=True)
    meta["label"] = meta["diagnosis"].astype(int)
    meta = meta.rename(columns={"id_code": "image_id"})
    return meta[["image_id", "path", "label", "split"]]


def index_messidor(root, seed=0):
    """Messidor-2 images (Kaggle mariaherrerot/messidor2preprocess) with the adjudicated grades of Krause et al.
    (google-brain/messidor2-dr-grades); ungradable images are dropped. All images are test."""
    g = pd.read_csv(glob.glob(os.path.join(root, "**", "messidor2-dr-grades", "messidor_data.csv"), recursive=True)[0])
    g = g[(g.adjudicated_gradable == 1) & g.adjudicated_dr_grade.notna()]
    stem = lambda f: os.path.splitext(os.path.basename(f))[0].lower()  # grades say .jpg, files are .JPG
    paths = {stem(p): p for p in glob.glob(os.path.join(root, "**", "preprocess", "*"), recursive=True)}
    meta = pd.DataFrame(dict(image_id=g.image_id, path=g.image_id.map(stem).map(paths), label=g.adjudicated_dr_grade.astype(int)))
    meta = meta.dropna(subset=["path"]).reset_index(drop=True)
    meta["split"] = "test"
    return meta


def index_idrid(root, seed=0):
    """IDRiD disease-grading images (Kaggle mariaherrerot/idrid-dataset), train and test parts together. All test."""
    g = pd.read_csv(glob.glob(os.path.join(root, "**", "idrid_labels.csv"), recursive=True)[0]).iloc[:, :2]
    g.columns = ["image_id", "label"]
    paths = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(root, "**", "Imagenes", "*.jpg"), recursive=True)}
    meta = pd.DataFrame(dict(image_id=g.image_id, path=g.image_id.map(paths), label=g.label.astype(int)))
    meta = meta.dropna(subset=["path"]).reset_index(drop=True)
    meta["split"] = "test"
    return meta


def index_cub(root, seed=0):
    """CUB-200-2011: official train/test split; 10% of train (stratified) held out for validation."""
    d = glob.glob(os.path.join(root, "**", "images.txt"), recursive=True)[0]
    d = os.path.dirname(d)
    rd = lambda f, cols: pd.read_csv(os.path.join(d, f), sep=" ", names=cols)
    meta = rd("images.txt", ["i", "rel"]).merge(rd("image_class_labels.txt", ["i", "c"]), on="i").merge(rd("train_test_split.txt", ["i", "is_train"]), on="i")
    meta["path"] = meta.rel.map(lambda r: os.path.join(d, "images", r))
    meta["label"] = meta.c - 1
    meta["image_id"] = meta.i
    tr_idx = np.where(meta.is_train == 1)[0]
    tr, va = train_test_split(tr_idx, test_size=0.1, stratify=meta.label.values[tr_idx], random_state=seed)
    meta["split"] = "test"
    meta.loc[tr, "split"], meta.loc[va, "split"] = "train", "val"
    return meta[["image_id", "path", "label", "split"]]


def index_dataset(name, root, seed=0):
    return {"ham": index_ham, "aptos": index_aptos, "messidor": index_messidor, "idrid": index_idrid,
            "cub": index_cub}[name](root, seed)


def crop_fundus(img, thresh=10):
    """Crop the dark border around a fundus photograph."""
    a = np.asarray(img.convert("L"))
    mask = a > thresh
    if mask.sum() < 100:
        return img
    ys, xs = np.where(mask)
    return img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def load_image(path, size, fundus=False):
    img = Image.open(path).convert("RGB")
    if fundus:
        img = crop_fundus(img)
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - size) // 2, (h - size) // 2
    return img.crop((l, t, l + size, t + size))
