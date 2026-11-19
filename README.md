# penumbralNIHSS

Inference code for the **penumbralNIHSS**, a score quantifying the clinical–radiological mismatch in acute ischemic stroke from a DWI ischemic core mask and the detailed NIHSS.

> Benzakoun J, Thirion B, Le Berre A, Lemmens R, Wouters A, Naggara O, Oppenheim C, Turc G. *Machine-learning quantification of clinical-radiological mismatch in acute ischemic stroke.* Neuroscience Informatics (in press). [DOI to be added]

**Research use only.** This software is not a medical device, has not been validated outside its development cohort, and must not be used for clinical decision-making.

## What it does

From an ischemic core mask registered to MNI space, the pipeline:

1. counts the lesioned voxels in each region of the Kaffenberger et al. stroke atlas;
2. predicts the **simulatedNIHSS**, i.e. the deficit expected from the core alone, for six NIHSS subscores (consciousness, language, motor, sensory, vision, neglect) using 10 gradient-boosting models per subscore (median of the 10 predictions); the total simulatedNIHSS is the sum of the subscores;
3. if the 15 NIHSS items are provided, computes the **penumbralNIHSS** = clinical NIHSS − simulatedNIHSS, for the total score and for each subscore.

## Repository contents

```
penumbralNIHSS/
├── penumbral_nihss_infer.py          # inference script
├── make_atlas_mni.py                 # maintainer tool (transform estimation)
├── export_models.py                  # maintainer tool (release export)
├── examples/
│   ├── example_patients.csv          # example batch input
│   └── fake_ROI_large_left.nii.gz    # synthetic left MCA-like lesion (installation check)
├── environment.yml
└── release/
    ├── simulated_nihss_models.joblib # trained models (6 subscores + total, 10 folds each)
    ├── reference_grid.nii.gz         # empty image defining the training voxel grid
    ├── kaffenberger_to_mni.json      # affine transform to MNI152 2009a symmetric space
    └── MANIFEST.json                 # versions and checksums
```

The Kaffenberger atlas itself is **not** included (see Step 1). It is built in MNI space automatically on first use.

## Installation

The models were trained with scikit-learn 1.2.2, which requires Python 3.10 or 3.11 and NumPy < 2. The provided conda environment pins these versions:

```bash
git clone https://github.com/[ACCOUNT]/penumbralNIHSS.git
cd penumbralNIHSS
conda env create -f environment.yml
conda activate penumbralnihss
```

Keep the pinned versions (scikit-learn 1.2.2, NumPy < 2, nilearn 0.10.x): the models are stored as scikit-learn objects, and identical predictions are only guaranteed with these versions.

## Step 1 — Download the Kaffenberger atlas

The atlas is distributed by its authors and cannot be redistributed here.

1. Fill in the download form provided by the authors: <https://forms.office.com/r/v4t3sWfbKs>
2. From the files you receive, keep `MRI-atlasV3.nii.gz` (MRI atlas, version 3) and, optionally, `CT-MRI-atlas-lables.txt` (region names).
3. Cite the atlas in any work using this code:
   > Kaffenberger T, Venkatraman V, Steward C, Thijs VN, Bernhardt J, Desmond PM, Campbell BCV, Yassi N. Stroke population-specific neuroanatomical CT-MRI brain atlas. *Neuroradiology.* 2022;64:1557–1567. doi:10.1007/s00234-021-02875-9

## Check your installation

After Step 1 (atlas download), run the script on the synthetic lesion provided in `examples/`, a 72.85 mL left MCA-like core made of spheres placed in MNI space:

```bash
python penumbral_nihss_infer.py --mask examples/fake_ROI_large_left.nii.gz \
    --kaffenberger-atlas MRI-atlasV3.nii.gz
```

Expected output (values should match to the second decimal):

```
id                              patient
core_volume_ml                    72.85
simulatedNIHSS                    14.23
simulatedNIHSS_all_model          14.66
simulatedNIHSS_consciousness        2.7
simulatedNIHSS_language            3.84
simulatedNIHSS_motor               5.03
simulatedNIHSS_sensory             0.84
simulatedNIHSS_vision              1.57
simulatedNIHSS_neglect             0.24
```

To check the batch mode as well:

```bash
python penumbral_nihss_infer.py --input examples/example_patients.csv
```

For the first row, `clinicalNIHSS` should be 16 and `penumbralNIHSS` 1.77 (16 − 14.23).

Different values usually mean different package versions (see Installation) or a different atlas file. This synthetic lesion only checks the installation; it is not a realistic stroke.

## Step 2 — Prepare the core masks

Each patient needs a **binary ischemic core mask registered to MNI152 2009a symmetric space**.

- Core definition used in the study: DWI hyperintense lesion **and** ADC < 620 × 10⁻⁶ mm²/s. Masks built differently (e.g. DWI lesion only) will give different values.
- Registration to MNI space is left to the user (e.g. ANTs, using the b0 or DWI image). Masks on a different voxel grid are automatically resampled onto `reference_grid.nii.gz` (nearest neighbour).
- The models were developed in adults with acute ischemic stroke imaged at 1.5T; lacunar and posterior fossa strokes were not specifically evaluated.

## Step 3 — Run the inference

On the first run, add `--kaffenberger-atlas MRI-atlasV3.nii.gz` (downloaded in Step 1). The script applies `release/kaffenberger_to_mni.json` to the original atlas and saves `release/MRI-atlasV3-MNI.nii.gz`, which reproduces the MNI-space atlas used to train the models (no registration software or MNI template needed). Later runs reuse it.

### Single patient

```bash
python penumbral_nihss_infer.py --mask core_mni.nii.gz \
    --nihss 0,1,0,1,2,2,0,3,0,2,0,1,2,1,0
```

`--nihss` takes the 15 items in this order: 1a, 1b, 1c, 2, 3, 4, 5a (left arm), 5b (right arm), 6a (left leg), 6b (right leg), 7, 8, 9, 10, 11. Without `--nihss`, only the simulatedNIHSS is computed. Results are printed in the terminal; add `--output result.csv` to save them.

### Several patients

Create a CSV file with one row per patient (see `examples/example_patients.csv`):

| Column | Content |
|---|---|
| `id` | Patient identifier |
| `mask_path` | Path to the core mask (absolute, or relative to the CSV) |
| `1a_consciousness` … `11_extinction` | The 15 NIHSS items (optional) |

NIHSS item columns: `1a_consciousness`, `1b_questions`, `1c_commands`, `2_gaze`, `3_visual_fields`, `4_facial_palsy`, `5a_motor_arm_left`, `5b_motor_arm_right`, `6a_motor_leg_left`, `6b_motor_leg_right`, `7_ataxia`, `8_sensory`, `9_language`, `10_dysarthria`, `11_extinction`.

```bash
python penumbral_nihss_infer.py --input patients.csv --output results.csv
```

Use `--release-dir` if the release files are stored elsewhere than `release/`.

## Outputs

| Column | Description |
|---|---|
| `core_volume_ml` | Core volume on the reference grid (mL) |
| `simulatedNIHSS` | Expected NIHSS from the core (sum of subscores) |
| `simulatedNIHSS_<subscore>` | Expected subscore from the core |
| `simulatedNIHSS_all_model` | Output of the model trained directly on the total NIHSS (for information) |
| `clinicalNIHSS`, `clinicalNIHSS_<subscore>` | Clinical scores (if NIHSS items provided) |
| `penumbralNIHSS`, `penumbralNIHSS_<subscore>` | Clinical minus simulated (if NIHSS items provided) |

Subscores follow Rajashekar et al. (Stroke Vasc Neurol 2022): consciousness (1a–1c), language (9, 10), motor (4, 5a–6b, 7), sensory (8), vision (2, 3), neglect (11).

## License

Code: [LICENSE, e.g. MIT]. The Kaffenberger atlas and the MNI template remain under their own terms of use.

## Contact

Dr Johanna Benzakoun — [email]
