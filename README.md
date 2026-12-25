# CALIB_Marker_AprilTag

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `state_spatial.sensor_alignment_fusion` |
| Learning paradigm (method) | non_learning |
| Role | non-learning baseline (counted apart from the models, decision 41) |
| weights_origin | not_applicable (non-learning) |
| evidence_level | not_applicable |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 5).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | non-learning algorithm |
| Data | rendered marker images |
| Verdict | **pass** - above guessing, wrong ids at most 1 % |
| Metric | detection rate with the correct id = **0.9367** (reference: chance / trivial baseline = 0.0017) |
| Compute | CPU, seed 777 |
| Seed repeats (778-781) | 4/4 pass |


## Notes

AprilTag 3 detector (Wang & Olson 2016; Krogius et al. 2019) through the pupil-apriltags wheel; ArUco (Garrido-Jurado et al. 2014) through OpenCV; rendered images, no real camera; 300 images, 1 wrong ids, mean corner error 0.12 px, tags smaller than 40 px 86/98 detected; ArUco 4x4 in the same poses 0.950; 128 s CPU; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/cb_calib.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/cb_calib.py --model apriltag
python - <<'EOF'
import json; print(json.load(open("runs/cbc_apriltag/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
