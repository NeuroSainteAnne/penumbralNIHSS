"""
Export the trained simulatedNIHSS models for public release.

Run ONCE on the machine that holds the training results (results/Rajashekar/).
It produces, in --out-dir:
  - simulated_nihss_models.joblib : the 10 cross-validation models for each
    NIHSS subscore (and for the total "all" model), with metadata
  - reference_grid.nii.gz         : an empty image carrying only the geometry
    (shape + affine) on which the models were trained
  - kaffenberger_to_mni.json      : affine transform rebuilding the MNI-space
    atlas from the original Kaffenberger atlas (no atlas data inside)
  - MANIFEST.json                 : versions and checksums

It also checks that the exported models reproduce the hyperacute predictions
stored in dataframe_h0.pkl (patients not used in training only).

Usage:
    python export_models.py --results-dir results/Rajashekar \
        --grid-source atlas/ADHD200_parcellate_400_mydiff.nii.gz \
        --atlas atlas/MRI-atlasV3.nii.gz \
        --atlas-mni atlas/MRI-atlasV3-MNI.nii.gz \
        --out-dir release/
"""
import argparse
import hashlib
import json
import os
import pickle
import platform

import joblib
import nibabel as nib
import numpy as np
import sklearn

# Rajashekar subscores, in the order used during training (features_list keys)
SUBSCORES = ["consciousness", "language", "motor", "sensory", "vision", "neglect"]
# Maximum value of each subscore (and of the total "all" model), as in NIH_max
SUBSCORE_MAX = {"consciousness": 7, "language": 5, "motor": 21, "sensory": 2,
                "vision": 5, "neglect": 2, "all": 42}
N_FOLDS = 10


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="results/Rajashekar")
    p.add_argument("--grid-source", default="atlas/ADHD200_parcellate_400_mydiff.nii.gz",
                   help="Image whose geometry was used for all training masks")
    p.add_argument("--atlas", default="atlas/MRI-atlasV3.nii.gz",
                   help="Original Kaffenberger atlas")
    p.add_argument("--atlas-mni", default="atlas/MRI-atlasV3-MNI.nii.gz",
                   help="Kaffenberger atlas in MNI space, as used for training")
    p.add_argument("--out-dir", default="release")
    p.add_argument("--skip-check", action="store_true")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(args.results_dir, "list_gb.pkl"), "rb") as f:
        list_gb = pickle.load(f)

    groups = SUBSCORES + ["all"]
    for g in groups:
        assert g in list_gb, f"missing group {g} in list_gb.pkl"
        assert len(list_gb[g]) == N_FOLDS, f"{g}: expected {N_FOLDS} folds"

    bundle = {
        "format_version": 1,
        "subscores": SUBSCORES,
        "subscore_max": SUBSCORE_MAX,
        "n_folds": N_FOLDS,
        "aggregation": "median over the 10 fold models, each prediction clipped to [0, max]",
        "models": {g: list(list_gb[g]) for g in groups},
        "feature_extraction": {
            "atlas": "Kaffenberger et al. MRI-atlasV3, affinely registered to MNI152 2009a sym",
            "n_regions": int(list_gb["all"][0].n_features_in_),
            "masker": "nilearn NiftiLabelsMasker(strategy='sum', smoothing_fwhm=1, standardize=False)",
        },
        "sklearn_version": sklearn.__version__,
    }
    models_path = os.path.join(args.out_dir, "simulated_nihss_models.joblib")
    joblib.dump(bundle, models_path, compress=3)

    # Geometry only: no atlas labels are redistributed
    src = nib.load(args.grid_source)
    grid = nib.Nifti1Image(np.zeros(src.shape[:3], dtype=np.uint8), src.affine)
    grid_path = os.path.join(args.out_dir, "reference_grid.nii.gz")
    nib.save(grid, grid_path)

    # Atlas transform (matrix + target grid only, no atlas labels)
    from make_atlas_mni import estimate_transform, apply_transform, compare
    transform = estimate_transform(nib.load(args.atlas), nib.load(args.atlas_mni))
    transform_path = os.path.join(args.out_dir, "kaffenberger_to_mni.json")
    with open(transform_path, "w") as f:
        json.dump(transform, f, indent=2)
    print("Atlas transform check:")
    compare(apply_transform(nib.load(args.atlas), transform), nib.load(args.atlas_mni))

    manifest = {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "nibabel": nib.__version__,
        "files": {os.path.basename(x): sha256(x) for x in [models_path, grid_path, transform_path]},
        "reference_grid_shape": list(src.shape[:3]),
        "reference_grid_affine": src.affine.tolist(),
    }
    with open(os.path.join(args.out_dir, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("Exported to", args.out_dir)

    if args.skip_check:
        return

    # Reproducibility check on patients absent from the training cohort (group == -1),
    # for whom the original pipeline used the median of the 10 fold models.
    with open(os.path.join(args.results_dir, "features_h0.pkl"), "rb") as f:
        feats = pickle.load(f)["tmaxinf_union_adc"]  # = core (DWI ROI AND ADC < 620)
    with open(os.path.join(args.results_dir, "randomization_group_h0.pkl"), "rb") as f:
        rg = pickle.load(f)
    with open(os.path.join(args.results_dir, "dataframe_h0.pkl"), "rb") as f:
        df = pickle.load(f)
    idx = np.array(rg.loc[rg["group"] == -1, "pat"])
    max_diff = 0.0
    for g in groups:
        preds = np.stack([np.clip(m.predict(feats[idx]), 0, SUBSCORE_MAX[g])
                          for m in bundle["models"][g]], axis=1)
        new = np.median(preds, axis=1)
        old = df[g + "_tmaxinf_union_adc"].values[idx]
        max_diff = max(max_diff, float(np.max(np.abs(new - old))))
    print(f"Check on {len(idx)} non-training patients: max |difference| = {max_diff:.2e}")
    if max_diff > 1e-6:
        print("WARNING: exported models do not reproduce the stored predictions.")


if __name__ == "__main__":
    main()