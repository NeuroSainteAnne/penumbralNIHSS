"""
Time the penumbralNIHSS inference on randomly generated lesions.

For each repetition, a synthetic core mask is generated on the reference grid
(1 to 4 spheres of random radius, centred on random voxels of the atlas, i.e.
inside the brain), saved as a NIfTI file, then processed by the full
per-patient pipeline: loading the mask, placing it on the reference grid,
extracting the 116 regional features and running the 70 models.

Setup (loading models, reference grid and MNI atlas) is timed separately, as
it is done once per session. Lesion generation and saving are not timed.

Usage:
    python benchmark_infer.py --reps 100
    python benchmark_infer.py --mask examples/fake_ROI_large_left.nii.gz --reps 100
"""
import argparse
import os
import platform
import shutil
import tempfile
import time

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine
from nilearn.maskers import NiftiLabelsMasker

from penumbral_nihss_infer import (get_atlas_mni, load_bundle, load_mask_on_grid,
                                   predict_simulated)


def summary(name, t, unit="s", fmt=".3f"):
    t = np.asarray(t)
    print(f"{name:<26} mean {t.mean():{fmt}} {unit}  SD {t.std(ddof=1):{fmt}}  "
          f"median {np.median(t):{fmt}}  IQR {np.percentile(t, 25):{fmt}}-"
          f"{np.percentile(t, 75):{fmt}}  range {t.min():{fmt}}-{t.max():{fmt}}")


class RandomLesions:
    def __init__(self, reference, atlas, rng, max_spheres=4, r_min=5, r_max=25):
        self.ref = reference
        self.rng = rng
        self.max_spheres, self.r_min, self.r_max = max_spheres, r_min, r_max
        ijk = np.indices(reference.shape[:3]).reshape(3, -1).T
        self.xyz = apply_affine(reference.affine, ijk)
        # brain voxels = voxels of the reference grid falling inside an atlas label
        atlas_data = np.asanyarray(atlas.dataobj)
        a_ijk = np.rint(apply_affine(np.linalg.inv(atlas.affine), self.xyz)).astype(int)
        inside = np.all((a_ijk >= 0) & (a_ijk < np.array(atlas_data.shape[:3])), axis=1)
        labels = np.zeros(len(self.xyz))
        labels[inside] = atlas_data[tuple(a_ijk[inside].T)]
        self.brain = labels > 0
        self.brain_xyz = self.xyz[self.brain]

    def __call__(self):
        m = np.zeros(len(self.xyz), bool)
        for _ in range(self.rng.integers(1, self.max_spheres + 1)):
            c = self.brain_xyz[self.rng.integers(len(self.brain_xyz))]
            r = self.rng.uniform(self.r_min, self.r_max)
            m |= np.linalg.norm(self.xyz - c, axis=1) <= r
        m &= self.brain
        return nib.Nifti1Image(m.reshape(self.ref.shape[:3]).astype(np.uint8), self.ref.affine)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mask", help="Use this mask for every repetition instead of random lesions")
    p.add_argument("--release-dir", default="release")
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    t0 = time.perf_counter()
    bundle = load_bundle(os.path.join(args.release_dir, "simulated_nihss_models.joblib"))
    reference = nib.load(os.path.join(args.release_dir, "reference_grid.nii.gz"))
    atlas = get_atlas_mni(args.release_dir, None)
    masker = NiftiLabelsMasker(atlas, strategy="sum", smoothing_fwhm=1,
                               standardize=False).fit()
    setup = time.perf_counter() - t0

    vox_ml = float(np.prod(reference.header.get_zooms()[:3])) / 1000.0
    generator = None if args.mask else RandomLesions(reference, atlas,
                                                     np.random.default_rng(args.seed))
    tmpdir = tempfile.mkdtemp(prefix="penumbralnihss_bench_")

    def run_once(i):
        if generator is None:
            path = args.mask
        else:
            path = os.path.join(tmpdir, f"lesion_{i:03d}.nii.gz")
            nib.save(generator(), path)  # not timed
        times = {}
        t = time.perf_counter()
        img, _ = load_mask_on_grid(path, reference)
        times["load + grid"] = time.perf_counter() - t
        t = time.perf_counter()
        feats = np.asarray(masker.transform([img]))
        times["feature extraction"] = time.perf_counter() - t
        t = time.perf_counter()
        sim = predict_simulated(bundle, feats)
        times["prediction (70 models)"] = time.perf_counter() - t
        times["total per patient"] = sum(times.values())
        volume = float(np.asanyarray(img.dataobj).sum()) * vox_ml
        return times, volume, float(sim["total"][0])

    for i in range(args.warmup):
        run_once(-1 - i)
    out = [run_once(i) for i in range(args.reps)]
    records = [o[0] for o in out]
    volumes = [o[1] for o in out]
    sims = [o[2] for o in out]

    print(f"CPU: {platform.processor() or platform.machine()} | "
          f"{os.cpu_count()} logical cores | Python {platform.python_version()}")
    src = args.mask if args.mask else f"random lesions (seed {args.seed})"
    print(f"Masks: {src} | {args.reps} repetitions after {args.warmup} warm-up runs\n")
    print(f"{'setup (once per session)':<26} {setup:.3f} s")
    for key in records[0]:
        summary(key, [r[key] for r in records])
    print()
    summary("lesion volume", volumes, unit="mL", fmt=".1f")
    summary("simulatedNIHSS", sims, unit="", fmt=".1f")
    if np.std(volumes) > 0:
        rho = np.corrcoef(volumes, [r["total per patient"] for r in records])[0, 1]
        print(f"\nCorrelation volume vs time per patient: r = {rho:.2f}")
    shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()