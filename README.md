# Residual Attention U-Net for small water body mapping

Code and trained weights accompanying the paper:

> Sharifi, S., Andries, A., Morse, S., Murphy, R., Channon, Z., & Sperandio Nascimento, E. A multi-source deep learning approach to small water body mapping: disentangling the roles of S2DR3 super-resolution and LiDAR terrain. Under review.

The model segments surface water from an 11-channel input stack at 1 m pixel size, built from Sentinel-2 imagery super-resolved with S2DR3, four spectral water and vegetation indices, and slope and the Topographic Wetness Index derived from the Environment Agency LiDAR Composite DTM.

## Contents

| File | Description |
| --- | --- |
| `train.py` | Network definition and training procedure (four seeds, stochastic weight averaging) |
| `normalize.py` | Per-channel normalisation with the statistics of the training tiles of the final model (Run 7) |
| `weights/swa_seed{42,123,456,789}.pth` | Trained weights of the four seed models that form the final ensemble (Run 7) |
| `site_boundaries.geojson` | Boundaries of the 18 training (TR1 to TR18), 6 validation (V1 to V6) and 6 test (T1 to T6) sites |

## Configurations

All runs in Table 3 of the paper use the same code. Only `IN_CHANNELS` and the data paths at the top of `train.py` change between runs. The released weights and normalisation statistics belong to Run 7.

| Run | Source | Pixel size | Input channels | `IN_CHANNELS` | Patch size (pixels) |
| --- | --- | --- | --- | --- | --- |
| 1 | S2DR3 | 1 m | Red, Green, Blue, NIR, SWIR1 | 5 | 256 × 256 |
| 2 | S2DR3 | 1 m | AWEIsh, MBWI, MNDWI, NDVI | 4 | 256 × 256 |
| 3 | S2DR3 | 1 m | Slope, TWI | 2 | 256 × 256 |
| 4 | S2DR3 | 1 m | Optical bands and indices | 9 | 256 × 256 |
| 5 | S2DR3 | 1 m | Optical bands, slope and TWI | 7 | 256 × 256 |
| 6 | S2DR3 | 1 m | Indices, slope and TWI | 6 | 256 × 256 |
| 7 | S2DR3 | 1 m | All 11 channels (final model) | 11 | 256 × 256 |
| 8 | S2DR3 | 1 m | Optical bands and SWIR2 (B12) | 6 | 256 × 256 |
| 9 | Bilinear | 1 m | Optical bands | 5 | 256 × 256 |
| 10 | Bilinear | 1 m | Optical bands, slope and TWI | 7 | 256 × 256 |
| 11 | Bilinear | 1 m | All 11 channels | 11 | 256 × 256 |
| 12 | Native | 10 m | Optical bands | 5 | 64 × 64 |
| 13 | Native | 10 m | Optical bands, slope and TWI | 7 | 64 × 64 |
| 14 | Native | 10 m | All 11 channels | 11 | 64 × 64 |

Optical bands are Red, Green, Blue, NIR and SWIR1. In the bilinear runs, Sentinel-2 reflectance was bilinearly resampled from 10 m and 20 m to 1 m. In the native runs, the 20 m SWIR bands were bilinearly resampled to 10 m, slope and TWI were derived from the LiDAR DTM aggregated to 10 m, and the training masks were aggregated to 10 m by majority rule. Normalisation statistics for the bilinear and native runs were computed in the same way from their own training tiles and are not included.

## Requirements

Python 3.10 or later with PyTorch 2.7 or later, NumPy, SciPy and rasterio.

```
pip install -r requirements.txt
```

## Input data

Each input to the final model is a GeoTIFF with 11 bands in the following order:

| Band | Channel | Band | Channel |
| --- | --- | --- | --- |
| 1 | Red | 7 | MBWI |
| 2 | Green | 8 | MNDWI |
| 3 | Blue | 9 | NDVI |
| 4 | NIR | 10 | Slope (degrees) |
| 5 | SWIR1 | 11 | TWI |
| 6 | AWEIsh | | |

Optical bands are Sentinel-2 Level-2A surface reflectance scaled by 10,000. The spectral indices are computed from these scaled values before normalisation. The sites, acquisition dates and LiDAR survey dates are listed in Supplementary Table S1 of the paper, and the site boundaries are provided in `site_boundaries.geojson`.

Sentinel-2 Level-2A imagery and the Environment Agency LiDAR Composite DTM are openly available from the Copernicus Data Space Ecosystem and the Environment Agency. The super-resolved imagery was produced with version 3.0 of the proprietary S2DR3 service of Gamma Earth and is not included, as the S2DR3 licence terms restrict the sharing of its outputs. It can be regenerated with academic access to S2DR3 from the same Sentinel-2 scenes.

## Usage

Normalise the input stacks:

```
python normalize.py INPUT_DIR OUTPUT_DIR
```

To train, place 256 × 256 patches of the normalised stacks and the matching binary masks in `data/train/images`, `data/train/masks`, `data/val/images` and `data/val/masks`, or edit the paths at the top of `train.py`, then run:

```
python train.py
```

To predict with the released weights:

```python
import torch
from train import ResidualAttentionUNet

models = []
for seed in [42, 123, 456, 789]:
    model = ResidualAttentionUNet(in_channels=11)
    ckpt = torch.load(f"weights/swa_seed{seed}.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    models.append(model.eval())

x = ...  # normalised input, tensor of shape (1, 11, 256, 256)
with torch.no_grad():
    prob = torch.stack([torch.sigmoid(m(x)) for m in models]).mean(0)
water = prob >= 0.5
```

The results reported in the paper were obtained on full tiles with overlapping windows and eight-fold test-time augmentation, as described in Section 2.4.

## Licence

The code is released under the MIT Licence. The trained weights were produced from S2DR3 imagery processed for non-commercial research and are released under the Creative Commons Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0).

## Contact

Sahar Sharifi, Centre for Environment and Sustainability, University of Surrey (s.sharifi@surrey.ac.uk)

For questions, bug reports or feedback, please open an issue in this repository.
