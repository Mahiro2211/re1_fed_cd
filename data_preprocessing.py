import os

from PIL import Image

from utils.dataloaders import CDDloader, is_img, resolve_label_name, compute_image_statistics
import torch
import argparse
import random
import numpy as np

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _ensure_norm_stats(opt: argparse.Namespace):
    """Populate opt.image_mean/std before CDDloader construction (Ours recipe).

    Stats are pooled exactly over all source datasets, so single-source runs match
    compute_image_statistics on that dataset alone. Skipped when stats were already
    set (e.g. restored from a checkpoint) or when opt.no_norm_stats is truthy.
    """
    if getattr(opt, "image_mean", None) is not None:
        return
    if getattr(opt, "no_norm_stats", False):
        opt.image_mean = opt.image_std = None
        print("Normalization disabled (no_norm_stats); inputs stay in [0,1].")
        return
    source_dirs = [str(opt.data_root) + str(d) for d in opt.source_ds]
    opt.image_mean, opt.image_std = compute_image_statistics(source_dirs)
    mean = np.asarray(opt.image_mean).round(4).tolist()
    std = np.asarray(opt.image_std).round(4).tolist()
    print(f"Pooled norm stats over {len(source_dirs)} source dataset(s): mean={mean} std={std}")


def get_loaders(
    opt: argparse.Namespace,
) -> tuple[list[list[torch.utils.data.DataLoader]], list[int]]:
    _ensure_norm_stats(opt)
    source_ds_list = [CDDloader(opt, dataset, phase="train", aug=True) for dataset in opt.source_ds]
    # target domain is only used for evaluation: use the test split, no augmentation
    target_ds_list = [CDDloader(opt, opt.target_ds, phase="test", aug=False)]

    client_lens = [len(ds) for ds in source_ds_list]
    source_ds_loader_list = [torch.utils.data.DataLoader(ds, batch_size=opt.batch_size, shuffle=True) for ds in source_ds_list]
    target_ds_loader_list = [torch.utils.data.DataLoader(ds, batch_size=opt.batch_size, shuffle=False) for ds in target_ds_list]

    return [source_ds_loader_list, target_ds_loader_list], client_lens

def subset_manifest_path(data_root, dataset_name, phase, manifest_dir=None):
    """Manifests live in a central <data_root>/manifests/ dir, one per dataset+phase."""
    manifest_dir = manifest_dir or os.path.join(str(data_root), "manifests")
    return os.path.join(manifest_dir, f"sampled_{dataset_name}_{phase}.txt")


def _stratified_half_indices(ratios, fraction, num_bins, rng):
    """Bin samples by change-ratio quantiles, sample `fraction` of each bin.

    Returns (sorted indices, bin edges) — quantile edges are de-duplicated so
    degenerate distributions (e.g. all-zero ratios) collapse to fewer bins.
    """
    edges = np.unique(np.quantile(ratios, np.linspace(0, 1, num_bins + 1)))
    if len(edges) == 1:  # all ratios identical: single bin, sample from everyone
        all_idx = np.arange(len(ratios))
        n_keep = max(1, int(round(len(all_idx) * fraction)))
        return sorted(rng.choice(all_idx, size=n_keep, replace=False).tolist()), edges
    indices = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        if k == 0:
            bin_idx = np.where((ratios >= lo) & (ratios <= hi))[0]
        else:
            bin_idx = np.where((ratios > lo) & (ratios <= hi))[0]
        if len(bin_idx) == 0:  # skewed data can leave quantile bins empty
            continue
        n_keep = max(1, int(round(len(bin_idx) * fraction)))
        indices.extend(rng.choice(bin_idx, size=n_keep, replace=False).tolist())
    return sorted(indices), edges


def generate_subset_manifest(
    data_root,
    dataset_name,
    phase="train",
    fraction=0.5,
    num_bins=4,
    seed=0,
    dual_label=False,
    manifest_dir=None,
):
    """Offline tool: scan raw labels, stratified-sample by change ratio, write manifest.

    Writes sampled_{dataset_name}_{phase}.txt into <data_root>/manifests/ with
    generation params recorded in comment lines, so get_subset_loaders only
    needs to read the file at training start (no label re-scanning, reproducible).
    """
    data_dir = os.path.join(str(data_root), str(dataset_name))
    a_dir = os.path.join(data_dir, phase, "A")
    label_dir = os.path.join(data_dir, phase, "label")
    label2_dir = os.path.join(data_dir, phase, "label2")
    names = sorted(name for name in os.listdir(a_dir) if is_img(name))

    ratios = np.zeros(len(names), dtype=np.float64)
    for i, name in enumerate(names):
        label_name = resolve_label_name(name, label_dir)
        arr = np.array(Image.open(os.path.join(label_dir, label_name)).convert("L"))
        changed = arr > 127  # same threshold as Normalize(label_threshold=128)
        if dual_label:
            arr2 = np.array(Image.open(os.path.join(label2_dir, label_name)).convert("L"))
            changed = changed | (arr2 > 127)
        ratios[i] = changed.sum() / changed.size

    if ratios.max() == 0:
        print("warning: no change pixels found (threshold 127), check label value range")

    rng = np.random.RandomState(seed)
    indices, edges = _stratified_half_indices(ratios, fraction, num_bins, rng)
    selected = [names[i] for i in indices]

    manifest_path = subset_manifest_path(data_root, dataset_name, phase, manifest_dir)
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w") as f:
        f.write(f"# data_dir: {data_dir}\n")
        f.write(f"# phase: {phase}\n")
        f.write(f"# fraction: {fraction} num_bins: {num_bins} seed: {seed} dual_label: {dual_label}\n")
        f.write("# bin_edges: " + ",".join(f"{edge:.6f}" for edge in edges) + "\n")
        f.write(f"# total: {len(names)} selected: {len(selected)}\n")
        f.write("\n".join(selected) + "\n")

    print(f"manifest saved to {manifest_path}")
    print(f"total: {len(names)}, selected: {len(selected)} ({len(selected) / max(1, len(names)):.1%})")
    print(f"change ratio mean all: {ratios.mean():.4f}, selected: {ratios[indices].mean():.4f}")
    return manifest_path


def _read_manifest_names(manifest_path):
    names = []
    with open(manifest_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                names.append(line)
    return names


def _manifest_indices(ds, manifest_path):
    """Map manifest sample names to indices in ds, validating missing entries."""
    selected = _read_manifest_names(manifest_path)
    name_to_idx = {name: i for i, name in enumerate(ds.names)}
    missing = [name for name in selected if name not in name_to_idx]
    if missing:
        raise FileNotFoundError(
            "Manifest entries not found in dataset {}:\n{}".format(
                manifest_path, "\n".join(missing[:10])
            )
        )
    return sorted({name_to_idx[name] for name in selected})


def get_subset_loaders(opt: argparse.Namespace):
    """Train loaders over the stratified subset selected by the offline manifest.

    Falls back to the full dataset (same as get_loaders) when the manifest is
    missing, with a warning. Test datasets are untouched.
    """
    manifest_dir = getattr(opt, "subset_manifest_dir", None)
    source_subset_loader_list = []
    subset_lens = []
    for dataset in opt.source_ds:
        manifest_path = subset_manifest_path(opt.data_root, dataset, "train", manifest_dir)
        ds = CDDloader(opt, dataset, phase="train", aug=True)
        if not os.path.isfile(manifest_path):
            print(
                f"warning: subset manifest not found: {manifest_path}, "
                f"falling back to full dataset ({len(ds)} samples)"
            )
            subset = ds
        else:
            indices = _manifest_indices(ds, manifest_path)
            subset = torch.utils.data.Subset(ds, indices)
            print(f"subset loader: {manifest_path} ({len(subset)}/{len(ds)})")
        source_subset_loader_list.append(
            torch.utils.data.DataLoader(subset, batch_size=opt.batch_size, shuffle=True)
        )
        subset_lens.append(len(subset))

    return source_subset_loader_list, subset_lens

def get_centralized_loaders(
    opt: argparse.Namespace
) :
    _ensure_norm_stats(opt)
    source_ds_list = [CDDloader(opt, dataset, phase="train", aug=True) for dataset in opt.source_ds]
    for index, i in enumerate(source_ds_list):
        print(f"{index} th source dataset: lens: {len(i)}")
    target_ds_list = [CDDloader(opt, opt.target_ds, phase="test", aug=False)]

    centralized_source_ds = torch.utils.data.ConcatDataset(source_ds_list)

    source_ds_loader = torch.utils.data.DataLoader(centralized_source_ds, batch_size=opt.batch_size, shuffle=True)
    target_ds_loader = torch.utils.data.DataLoader(target_ds_list[0], batch_size=opt.batch_size, shuffle=False)

    print(f"ConcatDataset lens: {len(centralized_source_ds)}")
    return [source_ds_loader, target_ds_loader]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate stratified subset manifests for datasets")
    parser.add_argument("--data_root", required=True, help="dataset root, same as training --data_root")
    parser.add_argument("--source_ds", nargs="+", required=True, help="dataset dir names under data_root")
    parser.add_argument("--phase", default="train")
    parser.add_argument("--fraction", type=float, default=0.5)
    parser.add_argument("--num_bins", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dual_label", action="store_true", help="union of label and label2 as change mask")
    args = parser.parse_args()
    for dataset in args.source_ds:
        generate_subset_manifest(
            args.data_root,
            dataset,
            phase=args.phase,
            fraction=args.fraction,
            num_bins=args.num_bins,
            seed=args.seed,
            dual_label=args.dual_label,
        )

