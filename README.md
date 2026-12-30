# DiPNet: Background Projection with Residual Reliability Control for Infrared Small Target Detection

PyTorch implementation of our infrared small target detection network (DiPNet). [Paper](https://doi.org/10.1109/TGRS.2026.3763550)

![DiPNet background projection and detection architecture](assets/architecture.png)

We make three main contributions.

- We propose **DiPNet**, a two-stage detector that uses differences between an infrared image and its estimated background to locate small targets at the pixel level.
- We train an **image-conditioned background projector** to suppress targets while preserving background structure. Applying the same projector at three attenuation levels reveals which residuals remain stable across projections.
- We introduce the **Residual Reliability Controller (RRC)**. It combines projection consistency, point-source structure and detector semantics into a single reliability map. This map controls feature updates, while its complement limits how much the detector can lower each pixel’s score.

## Requirements

```bash
python -m pip install "torch>=2.2" "numpy>=1.23" "Pillow>=9.1" "scipy>=1.9" "opencv-python-headless>=4.7"
```

## Datasets

[NUAA-SIRST](https://github.com/YimianDai/sirst) · [NUDT-SIRST](https://github.com/YeRen123455/Infrared-Small-Target-Detection) · [IRSTD-1k](https://github.com/RuiZhang97/ISNet)

Use matching PNG filenames for images (`img`) and binary masks (`gt`).

```text
data/NUDT-SIRST/
├── trainval/
│   ├── img/
│   └── gt/
└── test/
    ├── img/
    └── gt/
```

## Train

This release contains source code only. Run both stages in order to train DiPNet from scratch.

```bash
python train.py --stage 1 --data data/NUDT-SIRST --out runs/nudt
python train.py --stage 2 --data data/NUDT-SIRST --out runs/nudt
```

## Test

Stage 2 saves the full model to `runs/nudt/dipnet.pth`. Use this checkpoint for both commands.

```bash
# Evaluate on the test set
python infer.py --weights runs/nudt/dipnet.pth --data data/NUDT-SIRST

# Predict a mask for one image
python infer.py --weights runs/nudt/dipnet.pth --image sample.png --output mask.png
```

## Results

| Dataset | mIoU (%) | nIoU (%) | F1 (%) | Pd (%) | Fa (10⁻⁶) | `--threshold` | `--gain` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NUAA-SIRST | 76.72 | 78.17 | 86.83 | 98.02 | 11.92 | 0.70 | 1.0 |
| NUDT-SIRST | 95.00 | 94.91 | 97.44 | 98.62 | 5.26 | 0.50 | 1.0 |
| IRSTD-1k | 67.58 | 67.20 | 80.65 | 92.26 | 26.64 | 0.58 | 1.5 |

## Citation

```bibtex
@article{fang2026dipnet,
  author  = {Fang, Yiqing and Fan, Guodong and Li, Xingyuan and Ju, Yakun and Li, Jinjiang and Le Callet, Patrick},
  title   = {{DiPNet}: Background Projection with Residual Reliability Control for Infrared Small Target Detection},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  doi     = {10.1109/TGRS.2026.3763550}
}
```
