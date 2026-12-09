import os
from PIL import Image
import torch
import torch.utils.data as data
import numpy as np
from safetensors.torch import load_file

from utils import transforms as tr


def get_loaders(opt) -> list[torch.utils.data.DataLoader]:
    train_dataset = CDDloader(opt, "train", aug=True)
    test_dataset = CDDloader(opt, "test", aug=False)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=make_generator(),
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=opt.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=make_generator(),
    )
    return train_loader, test_loader


def get_eval_loaders(opt):
    dataset_name = "test"
    print("using dataset: {} set".format(dataset_name))
    eval_dataset = CDDloader(opt, dataset_name, aug=False)
    eval_loader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=opt.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=make_generator(),
    )
    return eval_loader


def get_infer_loaders(opt):
    infer_datast = CDDloadImageOnly(opt, "test", aug=False)
    infer_loader = torch.utils.data.DataLoader(
        infer_datast,
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=opt.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=make_generator(),
    )
    return infer_loader


def seed_worker(worker_id):

    seed = torch.initial_seed() % (2**32)
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)


def make_generator():

    generator = torch.Generator()
    generator.manual_seed(42)
    return generator


def compute_image_statistics(dataset_dir, max_samples=None):
    """Compute channel mean/std over train A/B images.

    dataset_dir may be a single dataset root or a list of roots, in which case
    pixels from all roots are pooled exactly (single root == original behavior).
    """

    roots = [dataset_dir] if isinstance(dataset_dir, str) else list(dataset_dir)
    image_paths = []
    for root in roots:
        for phase in ("train",):
            for view in ("A", "B"):
                image_paths.extend(
                    os.path.join(root, phase, view, name)
                    for name in sorted(os.listdir(os.path.join(root, phase, view)))
                    if is_img(name)
                )
    if max_samples is not None:
        image_paths = image_paths[:max_samples]
    if not image_paths:
        raise ValueError("No training images found for normalization statistics")
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sum_sq = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    for path in image_paths:
        image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        pixels = image.reshape(-1, 3)
        channel_sum += pixels.sum(axis=0)
        channel_sum_sq += np.square(pixels).sum(axis=0)
        pixel_count += pixels.shape[0]
    mean = channel_sum / pixel_count
    variance = np.maximum(channel_sum_sq / pixel_count - np.square(mean), 1e-6)
    std = np.sqrt(variance)
    return mean.astype(np.float32), std.astype(np.float32)


def load_normalization_statistics(checkpoint_paths, fallback_dir):

    if isinstance(checkpoint_paths, str):
        checkpoint_paths = [checkpoint_paths]
    if not checkpoint_paths:
        raise ValueError(
            "At least one checkpoint path is required to determine normalization statistics"
        )
    checkpoint_path = checkpoint_paths[0]
    if os.path.isfile(checkpoint_path):
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
        except TypeError:  # torch < 1.13 has no weights_only kwarg
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(checkpoint, dict):
            mean = checkpoint.get("image_mean")
            std = checkpoint.get("image_std")
            if mean is not None and std is not None:
                mean = np.asarray(mean, dtype=np.float32)
                std = np.asarray(std, dtype=np.float32)
                if mean.shape == (3,) and std.shape == (3,):
                    print(
                        "Using normalization statistics stored in checkpoint: {}".format(
                            checkpoint_path
                        )
                    )
                    return mean, std
    print(
        "Checkpoint does not contain normalization statistics; "
        "computing them from source training set: {}".format(fallback_dir)
    )
    return compute_image_statistics(fallback_dir)


class CDDloader(data.Dataset):
    def __init__(self, opt, dataset_dir, phase, aug=False, prior_dir=None):
        self.data_dir = str(opt.data_root) + str(dataset_dir)
        self.dual_label = opt.dual_label
        self.phase = str(phase)
        self.aug = aug
        self.image_mean = getattr(opt, "image_mean", None)
        self.image_std = getattr(opt, "image_std", None)
        self.color_jitter = getattr(opt, "color_jitter", False)
        self.input_size = getattr(opt, "input_size", 256)
        # SAM-prior mode: each sample ships a precomputed SAM image-embedding pair
        # ({stem}.safetensors). Priors are computed on the original image grid, so
        # spatial augmentation must stay off to keep image and prior aligned.
        self.prior_dir = prior_dir
        self.transform = tr.build_transforms(
            mean=self.image_mean,
            std=self.image_std,
            color_jitter=self.color_jitter,
            input_size=self.input_size,
            spatial_aug=self.prior_dir is None,
        )[0 if self.aug else 1]
        self.names = validate_dataset_files(self.data_dir, self.phase, self.dual_label)
        if self.prior_dir is not None:
            missing = [
                n
                for n in self.names
                if not os.path.isfile(
                    os.path.join(
                        self.prior_dir, os.path.splitext(str(n))[0] + ".safetensors"
                    )
                )
            ]
            if missing:
                raise FileNotFoundError(
                    f"missing {len(missing)} SAM priors in {self.prior_dir}, "
                    f"e.g. {missing[:3]} — run analysis/precompute_sam_priors.py first"
                )

    def _load_prior_pair(self, name):
        path = os.path.join(
            self.prior_dir, os.path.splitext(str(name))[0] + ".safetensors"
        )
        d = load_file(path)
        return d["t1"].squeeze(0).float(), d["t2"].squeeze(0).float()

    def __getitem__(self, index):
        name = str(self.names[index])
        img1 = Image.open(os.path.join(self.data_dir, self.phase, "A", name)).convert(
            "RGB"
        )
        img2 = Image.open(os.path.join(self.data_dir, self.phase, "B", name)).convert(
            "RGB"
        )
        label_name = resolve_label_name(
            name, os.path.join(self.data_dir, self.phase, "label")
        )
        label = Image.open(
            os.path.join(self.data_dir, self.phase, "label", label_name)
        ).convert("L")
        if self.dual_label:
            label2 = Image.open(
                os.path.join(self.data_dir, self.phase, "label2", label_name)
            ).convert("L")
        else:
            label2 = label
        if (
            img1.size != img2.size
            or img1.size != label.size
            or label.size != label2.size
        ):
            raise ValueError("A, B and label sizes must match for {}".format(name))
        img1, img2, label, label2 = self.transform([img1, img2, label, label2])
        if self.prior_dir is not None:
            t1_prior, t2_prior = self._load_prior_pair(name)
            return img1, img2, label, label2, t1_prior, t2_prior, name
        return img1, img2, label, label2, name

    def __len__(self):
        return len(self.names)


def is_img(name):
    return os.path.splitext(name)[1].lower() in {
        ".jpg",
        ".png",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
    }


def resolve_label_name(image_name, label_dir):

    stem, extension = os.path.splitext(image_name)
    if os.path.isfile(os.path.join(label_dir, image_name)):
        return image_name
    # Labels may be saved as PNG even when images are JPG/TIF.
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        if ext == extension.lower():
            continue
        label_name = stem + ext
        if os.path.isfile(os.path.join(label_dir, label_name)):
            return label_name
    return image_name


def validate_dataset_files(data_dir, phase, dual_label=False, require_labels=True):

    t1_dir = os.path.join(data_dir, phase, "A")
    t2_dir = os.path.join(data_dir, phase, "B")
    label_dir = os.path.join(data_dir, phase, "label")
    required_dirs = [t1_dir, t2_dir]
    if require_labels:
        required_dirs.append(label_dir)
    if require_labels and dual_label:
        required_dirs.append(os.path.join(data_dir, phase, "label2"))
    for directory in required_dirs:
        if not os.path.isdir(directory):
            raise FileNotFoundError("Missing dataset directory: {}".format(directory))
    names = sorted(name for name in os.listdir(t1_dir) if is_img(name))
    missing = []
    for name in names:
        label_name = resolve_label_name(name, label_dir)
        paths = [os.path.join(t2_dir, name)]
        if require_labels:
            paths.append(os.path.join(label_dir, label_name))
            if dual_label:
                paths.append(os.path.join(data_dir, phase, "label2", label_name))
        missing.extend(path for path in paths if not os.path.isfile(path))
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(
            "Dataset files are not fully paired:\n{}".format(preview)
        )
    return names


class CDDloadImageOnly(data.Dataset):
    def __init__(self, opt, phase, aug=False):
        self.data_dir = str(opt.data_root) + str(opt.dataset_dir)
        self.phase = str(phase)
        self.aug = aug
        self.image_mean = getattr(opt, "image_mean", None)
        self.image_std = getattr(opt, "image_std", None)
        self.input_size = getattr(opt, "input_size", 256)
        self.names = validate_dataset_files(
            self.data_dir, self.phase, dual_label=False, require_labels=False
        )
        self.inference_transforms = tr.build_transforms(
            mean=self.image_mean,
            std=self.image_std,
            color_jitter=False,
            input_size=self.input_size,
        )[2]

    def __getitem__(self, index):
        name = str(self.names[index])
        img1 = Image.open(os.path.join(self.data_dir, self.phase, "A", name)).convert(
            "RGB"
        )
        img2 = Image.open(os.path.join(self.data_dir, self.phase, "B", name)).convert(
            "RGB"
        )
        img1, img2 = self.inference_transforms([img1, img2])
        return img1, img2, name

    def __len__(self):
        return len(self.names)
