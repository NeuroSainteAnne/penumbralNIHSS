"""
penumbralNIHSS inference from an ischemic core mask already registered to MNI space.

For each patient, the script:
  1. loads the binary core mask (MNI152 2009a sym space) and resamples it, if
     needed, onto the reference grid used for training (nearest neighbour);
  2. counts the lesioned voxels in each of the 116 regions of the Kaffenberger
     atlas (same feature extraction as in training);
  3. predicts the simulatedNIHSS for each Rajashekar subscore with the 10
     cross-validation models (median of the 10 predictions, each clipped to
     the subscore range); the total simulatedNIHSS is the sum of the subscores;
  4. if the detailed clinical NIHSS is provided, computes the penumbralNIHSS
     (clinical minus simulated) for the total score and for each subscore.

Core definition used in the study: DWI lesion AND ADC < 620e-6 mm2/s.
The mask must follow the same definition to obtain comparable values.

Input, either:
  * a single NIfTI mask (--mask), with optional NIHSS items (--nihss: 15
    comma-separated values in the order 1a,1b,1c,2,3,4,5a,5b,6a,6b,7,8,9,10,11,
    where 5a/6a = left and 5b/6b = right);
  * a CSV (--input), one row per patient: id, mask_path [, 15 NIHSS item
    columns, see NIHSS_ITEMS below]. Paths in mask_path are relative to the
    CSV location unless absolute.
Without --output, results are printed to the terminal.

The release folder must contain simulated_nihss_models.joblib,
reference_grid.nii.gz and kaffenberger_to_mni.json. On first use, the
Kaffenberger atlas in MNI space (MRI-atlasV3-MNI.nii.gz) is built from the
original atlas downloaded from the authors (--kaffenberger-atlas) and saved in
the release folder; later runs reuse it.

Usage:
    # first run (builds the MNI atlas)
    python penumbral_nihss_infer.py --mask core_mni.nii.gz \
        --kaffenberger-atlas MRI-atlasV3.nii.gz
    # single patient, results printed
    python penumbral_nihss_infer.py --mask core_mni.nii.gz \
        --nihss 0,1,0,1,2,2,0,3,0,2,0,1,2,1,0
    # batch
    python penumbral_nihss_infer.py --input patients.csv --output results.csv

Research use only. Not a medical device. Not validated outside the
development cohort.
"""
import argparse
import json
import os
import sys
import warnings

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
import sklearn
from nilearn.image import resample_img, resample_to_img
from nilearn.maskers import NiftiLabelsMasker

# NIHSS items expected in the input CSV (column names) and their maximum value
NIHSS_ITEMS = {
    "1a_consciousness": 3, "1b_questions": 2, "1c_commands": 2,
    "2_gaze": 2, "3_visual_fields": 3, "4_facial_palsy": 3,
    "5a_motor_arm_left": 4, "5b_motor_arm_right": 4,
    "6a_motor_leg_left": 4, "6b_motor_leg_right": 4,
    "7_ataxia": 2, "8_sensory": 2, "9_language": 3,
    "10_dysarthria": 2, "11_extinction": 2,
}
# Rajashekar et al. grouping, identical to the one used for training
SUBSCORE_ITEMS = {
    "consciousness": ["1a_consciousness", "1b_questions", "1c_commands"],
    "language": ["9_language", "10_dysarthria"],
    "motor": ["4_facial_palsy", "5a_motor_arm_left", "5b_motor_arm_right",
              "6a_motor_leg_left", "6b_motor_leg_right", "7_ataxia"],
    "sensory": ["8_sensory"],
    "vision": ["2_gaze", "3_visual_fields"],
    "neglect": ["11_extinction"],
}


ATLAS_MNI_NAME = "MRI-atlasV3-MNI.nii.gz"
TRANSFORM_NAME = "kaffenberger_to_mni.json"


def build_atlas_mni(atlas_path, transform_path):
    """Apply the published affine transform to the original Kaffenberger atlas."""
    with open(transform_path) as f:
        transform = json.load(f)
    M = np.array(transform["mni_to_atlas_world"])
    target_affine = np.array(transform["target_affine"])
    src = nib.load(atlas_path)
    data = np.asanyarray(src.dataobj).astype(np.int32)
    moved = nib.Nifti1Image(data, np.linalg.inv(M) @ src.affine)
    out = resample_img(moved, target_affine=target_affine,
                       target_shape=tuple(transform["target_shape"]),
                       interpolation="nearest")
    return nib.Nifti1Image(np.asanyarray(out.dataobj).astype(np.int16), target_affine)


def get_atlas_mni(release_dir, kaffenberger_atlas):
    atlas_mni_path = os.path.join(release_dir, ATLAS_MNI_NAME)
    if os.path.exists(atlas_mni_path):
        return nib.load(atlas_mni_path)
    if not kaffenberger_atlas:
        sys.exit(f"{ATLAS_MNI_NAME} not found in {release_dir}. Download the original "
                 "Kaffenberger atlas (see README) and pass it with --kaffenberger-atlas.")
    transform_path = os.path.join(release_dir, TRANSFORM_NAME)
    if not os.path.exists(transform_path):
        sys.exit(f"{TRANSFORM_NAME} not found in {release_dir}.")
    print(f"Building {ATLAS_MNI_NAME} from {kaffenberger_atlas} ...", file=sys.stderr)
    atlas_mni = build_atlas_mni(kaffenberger_atlas, transform_path)
    nib.save(atlas_mni, atlas_mni_path)
    print(f"Saved to {atlas_mni_path}", file=sys.stderr)
    return atlas_mni


def load_bundle(path):
    bundle = joblib.load(path)
    if bundle.get("sklearn_version") != sklearn.__version__:
        warnings.warn(f"Models were saved with scikit-learn {bundle.get('sklearn_version')}, "
                      f"you are running {sklearn.__version__}. Install the same version "
                      "to guarantee identical predictions.")
    return bundle


def load_mask_on_grid(path, reference):
    img = nib.load(path)
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    img = nib.Nifti1Image((data > 0.5).astype(np.float32), img.affine)
    same_grid = (img.shape[:3] == reference.shape[:3]
                 and np.allclose(img.affine, reference.affine, atol=1e-3))
    if not same_grid:
        img = resample_to_img(img, reference, interpolation="nearest")
    data = (np.asanyarray(img.dataobj) > 0.5).astype(np.float32)
    return nib.Nifti1Image(data, reference.affine), same_grid


def predict_simulated(bundle, features):
    """features: (n_patients, n_regions) -> dict of arrays (n_patients,)"""
    out = {}
    for g in bundle["subscores"] + ["all"]:
        vmax = bundle["subscore_max"][g]
        preds = np.stack([np.clip(m.predict(features), 0, vmax)
                          for m in bundle["models"][g]], axis=1)
        out[g] = np.median(preds, axis=1)
    out["total"] = np.sum([out[g] for g in bundle["subscores"]], axis=0)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--mask", help="Single core mask (NIfTI) in MNI space")
    src.add_argument("--input", help="CSV with id, mask_path and optional NIHSS items")
    p.add_argument("--nihss", help="With --mask: 15 comma-separated NIHSS item values "
                                   "(1a,1b,1c,2,3,4,5a,5b,6a,6b,7,8,9,10,11)")
    p.add_argument("--id", default="patient", help="With --mask: patient identifier")
    p.add_argument("--output", help="Output CSV (default: print to terminal)")
    p.add_argument("--release-dir", default="release",
                   help="Folder with the models, reference grid and atlas transform")
    p.add_argument("--kaffenberger-atlas",
                   help="Original MRI-atlasV3.nii.gz, needed only if the MNI atlas "
                        "is not yet in the release folder")
    args = p.parse_args()

    bundle = load_bundle(os.path.join(args.release_dir, "simulated_nihss_models.joblib"))
    reference = nib.load(os.path.join(args.release_dir, "reference_grid.nii.gz"))
    atlas = get_atlas_mni(args.release_dir, args.kaffenberger_atlas)
    masker = NiftiLabelsMasker(atlas, strategy="sum", smoothing_fwhm=1,
                               standardize=False).fit()

    if args.mask:
        table = pd.DataFrame({"id": [args.id], "mask_path": [os.path.abspath(args.mask)]})
        if args.nihss:
            values = [v.strip() for v in args.nihss.split(",")]
            if len(values) != len(NIHSS_ITEMS):
                sys.exit(f"--nihss needs {len(NIHSS_ITEMS)} values, got {len(values)}")
            for item, v in zip(NIHSS_ITEMS, values):
                table[item] = [float(v)]
        base = os.getcwd()
    else:
        if args.nihss:
            sys.exit("--nihss can only be used with --mask")
        table = pd.read_csv(args.input)
        for col in ("id", "mask_path"):
            if col not in table.columns:
                sys.exit(f"Missing column '{col}' in {args.input}")
        base = os.path.dirname(os.path.abspath(args.input))

    images, volumes = [], []
    for _, row in table.iterrows():
        path = row["mask_path"] if os.path.isabs(row["mask_path"]) \
            else os.path.join(base, row["mask_path"])
        img, same_grid = load_mask_on_grid(path, reference)
        if not same_grid:
            print(f"[{row['id']}] mask resampled onto the reference grid", file=sys.stderr)
        vox_ml = float(np.prod(reference.header.get_zooms()[:3])) / 1000.0
        volumes.append(float(np.asanyarray(img.dataobj).sum()) * vox_ml)
        images.append(img)

    features = np.asarray(masker.transform(images))
    n_expected = bundle["feature_extraction"]["n_regions"]
    if features.shape[1] != n_expected:
        sys.exit(f"Atlas gives {features.shape[1]} regions, models expect {n_expected}.")

    sim = predict_simulated(bundle, features)
    res = pd.DataFrame({"id": table["id"], "core_volume_ml": volumes})
    res["simulatedNIHSS"] = sim["total"]
    res["simulatedNIHSS_all_model"] = sim["all"]
    for g in bundle["subscores"]:
        res[f"simulatedNIHSS_{g}"] = sim[g]

    items = list(NIHSS_ITEMS)
    present = [c for c in items if c in table.columns]
    if present and len(present) < len(items):
        warnings.warn("Some NIHSS item columns are missing: penumbralNIHSS not computed. "
                      f"Missing: {sorted(set(items) - set(present))}")
    elif present:
        clin = table[items].apply(pd.to_numeric, errors="coerce")
        for c, vmax in NIHSS_ITEMS.items():
            bad = (clin[c] < 0) | (clin[c] > vmax)
            if bad.any():
                warnings.warn(f"Out-of-range values in {c} for ids {list(table['id'][bad])}")
        res["clinicalNIHSS"] = clin[items].sum(axis=1, min_count=len(items))
        res["penumbralNIHSS"] = res["clinicalNIHSS"] - res["simulatedNIHSS"]
        for g, its in SUBSCORE_ITEMS.items():
            clin_g = clin[its].sum(axis=1, min_count=len(its))
            res[f"clinicalNIHSS_{g}"] = clin_g
            res[f"penumbralNIHSS_{g}"] = clin_g - res[f"simulatedNIHSS_{g}"]

    res = res.round(2)
    if args.output:
        res.to_csv(args.output, index=False)
        print(f"Wrote {len(res)} patients to {args.output}")
    elif len(res) == 1:
        print(res.iloc[0].to_string())
    else:
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(res.to_string(index=False))


if __name__ == "__main__":
    main()