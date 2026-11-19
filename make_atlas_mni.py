"""
Build the Kaffenberger atlas in MNI space from the original atlas and a
published affine transform (no registration, no MNI template needed).

Two subcommands:

  estimate  (maintainers, run once)
      Recovers the affine transform between the original atlas and the
      MNI-space atlas used for training, by least-squares fitting of the
      centroids of all labelled regions. Then checks that applying it
      reproduces the MNI-space atlas.

      python make_atlas_mni.py estimate \
          --atlas MRI-atlasV3.nii.gz --atlas-mni MRI-atlasV3-MNI.nii.gz \
          --out kaffenberger_to_mni.json

  apply  (users)
      python make_atlas_mni.py apply \
          --atlas MRI-atlasV3.nii.gz --transform kaffenberger_to_mni.json \
          --out MRI-atlasV3-MNI.nii.gz [--compare existing_atlas.nii.gz]

The transform file stores a 4x4 matrix mapping MNI world coordinates (mm, RAS)
to the world coordinates of the original atlas, plus the shape and affine of
the MNI-space grid. It contains no atlas data.
"""
import argparse
import json

import nibabel as nib
import numpy as np
from nilearn.image import resample_img


def label_centroids(img):
    data = np.asanyarray(img.dataobj).astype(np.int32)
    labels = [int(l) for l in np.unique(data) if l != 0]
    cents = {}
    for l in labels:
        vox = np.argwhere(data == l)
        if len(vox):
            c = vox.mean(axis=0)
            cents[l] = (img.affine @ np.append(c, 1.0))[:3]
    return cents


def apply_transform(atlas_img, transform):
    M = np.array(transform["mni_to_atlas_world"])
    data = np.asanyarray(atlas_img.dataobj).astype(np.int32)
    moved = nib.Nifti1Image(data, np.linalg.inv(M) @ atlas_img.affine)
    out = resample_img(moved, target_affine=np.array(transform["target_affine"]),
                       target_shape=tuple(transform["target_shape"]),
                       interpolation="nearest")
    return nib.Nifti1Image(np.asanyarray(out.dataobj).astype(np.int16),
                           np.array(transform["target_affine"]))


def compare(a_img, b_img):
    a = np.asanyarray(a_img.dataobj).astype(np.int32)
    b = np.asanyarray(b_img.dataobj).astype(np.int32)
    if a.shape != b.shape:
        print(f"Different shapes {a.shape} vs {b.shape}: cannot compare")
        return
    brain = (a > 0) | (b > 0)
    agree = (a == b)[brain].mean()
    dice = []
    for l in np.union1d(np.unique(a), np.unique(b)):
        if l == 0:
            continue
        x, y = a == l, b == l
        dice.append(2 * (x & y).sum() / (x.sum() + y.sum()))
    dice = np.array(dice)
    print(f"Voxel agreement within the brain: {100 * agree:.2f}%")
    print(f"Dice per label: median {np.median(dice):.4f}, min {dice.min():.4f}")


def estimate_transform(orig, mni):
    c_orig, c_mni = label_centroids(orig), label_centroids(mni)
    common = sorted(set(c_orig) & set(c_mni))
    print(f"{len(common)} labels in common "
          f"({len(c_orig)} in original, {len(c_mni)} in MNI atlas)")

    X = np.array([np.append(c_mni[l], 1.0) for l in common])   # n x 4
    Y = np.array([c_orig[l] for l in common])                  # n x 3
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)                  # 4 x 3
    M = np.vstack([B.T, [0, 0, 0, 1]])
    resid = np.linalg.norm(X @ B - Y, axis=1)
    print(f"Centroid residuals (mm): median {np.median(resid):.2f}, max {resid.max():.2f}")

    transform = {
        "description": "4x4 matrix mapping MNI152 2009a sym world coordinates (mm, RAS) "
                       "to Kaffenberger MRI-atlasV3 world coordinates",
        "mni_to_atlas_world": M.tolist(),
        "target_shape": list(mni.shape[:3]),
        "target_affine": mni.affine.tolist(),
    }
    return transform


def cmd_estimate(args):
    orig = nib.load(args.atlas)
    mni = nib.load(args.atlas_mni)
    transform = estimate_transform(orig, mni)
    with open(args.out, "w") as f:
        json.dump(transform, f, indent=2)
    print("Transform saved to", args.out)

    print("Check: applying the transform to the original atlas")
    compare(apply_transform(orig, transform), mni)


def cmd_apply(args):
    with open(args.transform) as f:
        transform = json.load(f)
    out = apply_transform(nib.load(args.atlas), transform)
    nib.save(out, args.out)
    print("Wrote", args.out)
    if args.compare:
        compare(out, nib.load(args.compare))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate")
    e.add_argument("--atlas", required=True)
    e.add_argument("--atlas-mni", required=True)
    e.add_argument("--out", default="kaffenberger_to_mni.json")
    a = sub.add_parser("apply")
    a.add_argument("--atlas", required=True)
    a.add_argument("--transform", default="kaffenberger_to_mni.json")
    a.add_argument("--out", default="MRI-atlasV3-MNI.nii.gz")
    a.add_argument("--compare")
    args = p.parse_args()
    cmd_estimate(args) if args.cmd == "estimate" else cmd_apply(args)


if __name__ == "__main__":
    main()
