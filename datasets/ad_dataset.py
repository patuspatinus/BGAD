import os, torch, random
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

# các đuôi ảnh/mask phổ biến
_IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

def _list_images(d):
    return sorted([os.path.join(d, f) for f in os.listdir(d)
                   if f.lower().endswith(_IMG_EXTS)])

def _find_mask(msk_root: str, stem: str):
    """Tìm mask theo mọi phần mở rộng; raise nếu không có."""
    for ext in _IMG_EXTS:
        p = os.path.join(msk_root, stem + ext)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Mask not found for {stem} under {msk_root}")

# Pillow >=10 tương thích
try:
    Resample = Image.Resampling
except Exception:
    class _R: LANCZOS = Image.ANTIALIAS; NEAREST = Image.NEAREST
    Resample = _R


# ================================================================
# 0) Dataset chỉ-normal (dùng cho epoch 0)
# ================================================================
class BrainADNormalOnlyDataset(Dataset):
    """Chỉ lấy train/good/img để train meta-epoch 0 (ổn định phân bố normal)."""
    def __init__(self, c, is_train=True):
        assert is_train, "NormalOnly chỉ dùng cho train."
        self.root = c.data_path
        self.cropsize = c.crop_size
        self.tx = T.Compose([
            T.Resize(c.img_size, Resample.LANCZOS),
            T.CenterCrop(c.crop_size),
            T.ToTensor(),
            T.Normalize(c.norm_mean, c.norm_std)
        ])
        self.x = self._build()

    def _build(self):
        n_dir = os.path.join(self.root, "train", "good", "img")
        if not os.path.isdir(n_dir):
            raise RuntimeError(f"Not found: {n_dir}")
        n_imgs = _list_images(n_dir)
        if not n_imgs:
            raise RuntimeError(f"No images under {n_dir}")
        return n_imgs

    def __len__(self): return len(self.x)

    def __getitem__(self, i):
        p = self.x[i]
        img = Image.open(p).convert("RGB")
        img = self.tx(img)
        # trả về y=0, mask zeros 1-kênh, name, type
        mask = torch.zeros([1, self.cropsize[0], self.cropsize[1]])
        name = os.path.splitext(os.path.basename(p))[0]
        return img, 0, mask, name, "good"


# ================================================================
# 1) Dataset full-shot (train: good + Ungood; test: valid)
# ================================================================
class BrainADDataset(Dataset):
    """
    - Train: dùng train/good + train/Ungood (đầy đủ)
    - Test : dùng valid/good + valid/Ungood (đầy đủ)
    """
    def __init__(self, c, is_train=True):
        self.root = c.data_path
        self.is_train = is_train
        self.cropsize = c.crop_size
        self.norm = T.Normalize(c.norm_mean, c.norm_std)

        self.tx = T.Compose([
            T.Resize(c.img_size, Resample.LANCZOS),
            T.CenterCrop(c.crop_size),
            T.ToTensor(),
            self.norm
        ])
        self.tmask = T.Compose([
            T.Resize(c.img_size, Resample.NEAREST),
            T.CenterCrop(c.crop_size),
            T.ToTensor()
        ])
        self.x, self.y, self.m, self.typ = self._build()

    def _build(self):
        x, y, m, t = [], [], [], []
        split = "train" if self.is_train else "valid"

        # normal
        n_dir = os.path.join(self.root, split, "good", "img")
        if os.path.isdir(n_dir):
            n_imgs = _list_images(n_dir)
            x += n_imgs
            y += [0] * len(n_imgs)
            m += [None] * len(n_imgs)
            t += ["good"] * len(n_imgs)

        # anomaly
        a_dir = os.path.join(self.root, split, "Ungood", "img")
        a_msk = os.path.join(self.root, split, "Ungood", "anomaly_mask")
        if os.path.isdir(a_dir):
            a_imgs = _list_images(a_dir)
            x += a_imgs
            y += [1] * len(a_imgs)
            t += ["anomaly"] * len(a_imgs)
            # khớp mask theo stem + mọi phần mở rộng
            m += [_find_mask(a_msk, os.path.splitext(os.path.basename(p))[0]) for p in a_imgs]

        if not x:
            raise RuntimeError(f"No images found under {self.root}/{split}")

        return x, y, m, t

    def __len__(self): return len(self.x)

    def __getitem__(self, i):
        p, y = self.x[i], self.y[i]
        img = Image.open(p).convert("RGB")
        img = self.tx(img)

        if y == 0 or self.m[i] is None:
            mask = torch.zeros([1, self.cropsize[0], self.cropsize[1]])
        else:
            # ép 1 kênh + nhị phân để batch không vỡ shape
            mk = Image.open(self.m[i]).convert('L')
            mask = self.tmask(mk)
            mask = (mask > 0).float()

        name = os.path.splitext(os.path.basename(p))[0]
        return img, y, mask, name, self.typ[i]


# ================================================================
# 2) Dataset few-shot (anomaly từ train/Ungood; test = valid/*)
# ================================================================
class BrainADFewShotDataset(BrainADDataset):
    """
    Few-shot (mặc định): num_anomalies ảnh lỗi từ train/Ungood.
    Nếu --full_shot: lấy toàn bộ ảnh lỗi train/Ungood.
    """
    def __init__(self, c, is_train=True):
        self.num_anomalies = getattr(c, "num_anomalies", None)
        self.num_normals   = getattr(c, "num_normals", None)
        self.seed = getattr(c, "random_seed", 42)
        self.full_shot = getattr(c, "full_shot", False)
        random.seed(self.seed)
        super().__init__(c, is_train=is_train)

    def _build(self):
        x, y, m, t = [], [], [], []
        # normal
        n_dir = os.path.join(self.root, "train" if self.is_train else "valid", "good", "img")
        if os.path.isdir(n_dir):
            n_imgs = _list_images(n_dir)
            if self.num_normals and len(n_imgs) > self.num_normals:
                n_imgs = random.sample(n_imgs, self.num_normals)
            x += n_imgs; y += [0]*len(n_imgs); m += [None]*len(n_imgs); t += ["good"]*len(n_imgs)

        if self.is_train:
            # anomaly cho training (từ train/Ungood)
            a_dir = os.path.join(self.root, "train", "Ungood", "img")
            a_msk = os.path.join(self.root, "train", "Ungood", "anomaly_mask")
            if os.path.isdir(a_dir):
                a_imgs = _list_images(a_dir)
                if not self.full_shot and self.num_anomalies and len(a_imgs) > self.num_anomalies:
                    a_imgs = random.sample(a_imgs, self.num_anomalies)
                x += a_imgs; y += [1]*len(a_imgs); t += ["anomaly"]*len(a_imgs)
                m += [_find_mask(a_msk, os.path.splitext(os.path.basename(p))[0]) for p in a_imgs]
        else:
            # test: toàn bộ valid
            a_dir = os.path.join(self.root, "valid", "Ungood", "img")
            a_msk = os.path.join(self.root, "valid", "Ungood", "anomaly_mask")
            if os.path.isdir(a_dir):
                a_imgs = _list_images(a_dir)
                x += a_imgs; y += [1]*len(a_imgs); t += ["anomaly"]*len(a_imgs)
                m += [_find_mask(a_msk, os.path.splitext(os.path.basename(p))[0]) for p in a_imgs]

        if not x:
            split = "train" if self.is_train else "valid"
            raise RuntimeError(f"No images found under {self.root}/{split}")
        return x, y, m, t
