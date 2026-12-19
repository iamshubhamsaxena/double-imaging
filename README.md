# Inverse Reconstruction of Double Imaging Schlieren

Code and data for the paper:

> S. Saxena and J. F. C. Mota, "Inverse reconstruction of double imaging Schlieren," arXiv:2610.33214 (2026). https://arxiv.org/abs/2610.33214

In a single-mirror Schlieren system, the camera records the object together with a weaker, shifted copy of it (a ghost image). This code removes the ghost by solving a TV-regularised inverse problem with ADMM. The same script runs on synthetic and experimental images.

## Installation

Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

## Running

```bash
python reconstruct.py
```

The script asks two questions:

1. synthetic (1) or experimental (2) data;
2. which image.

It then shows the image and the gradient-correlation curve. Close the plot windows and type the range of shifts to search, for example `17,27`. The script reconstructs the image for every shift in the range, selects the shift with the lowest cost, and shows the result.

To save the results (reconstruction, measurement, masks, costs, figure) in `results/`, add `--save`:

```bash
python reconstruct.py --save
```

## Settings

All settings are at the top of `reconstruct.py`.

| | Synthetic | Experimental |
|---|---|---|
| β | 0.8 | 1.0 |
| λ (TV weight) | per image (`SYNTHETIC_LAMBDA`) | 0.055 |
| Mask | pixels above 5% of the normalised image | aperture mask (threshold, hole filling, 2-px erosion) |
| Blur and magnification | pillbox radius r = 2 px, magnification 1.02 | none |
| Other | true shift 20 px, images resized to 512 × 512 | region of interest rows 237–615, columns 480–870 |

The solver settings are the same in both cases: ADMM tolerances ε_abs = 10⁻⁴ and ε_rel = 10⁻³, at most 2000 ADMM iterations, initial penalty ρ = 5 with residual balancing, and CG tolerance 10⁻⁵ with at most 500 iterations.

## Reproducing the results in the paper

**Table 1, r = 2 px, m = 2%:** run with the default settings.

**Table 1, r = 0, m = 0:** set `blur_true=0, blur_model=0, mag_true=1, mag_model=1` in `SYNTHETIC`.

**Experimental reconstructions:** choose the image and search the range around the expected shift. For example, for DSC04416 search `17,27`; the selected shift is 22 px.

## Data

- `synthetic/data/`: test images used for the synthetic experiments.
- `experimental/data/`: the experimental Schlieren images.

## Citation

If you use this code or data, please cite:

```bibtex
@article{saxena2026inverse,
  title={Inverse Reconstruction of Double Imaging Schlieren},
  author={Saxena, Shubham and Mota, Jo{\~a}o FC},
  journal={arXiv preprint arXiv:2610.33214},
  year={2026}
}
```

## Contact

Shubham Saxena, Heriot-Watt University.
