# Image data used in the experiments

All images come from the sample set bundled inside the **scikit-image 0.26.0** wheel
(`skimage.data`), so no download is needed and nothing is copied into the repository except the
single demo cover `sample_data/cover.png` (a 400x400 crop of `coffee`).

The licence statement of each image is taken from the scikit-image docstring of the same name.

| Source | Type | Licence / status in the docstring |
|---|---|---|
| astronaut | RGB | public domain (NASA Great Images) |
| camera | gray | CC0 by the photographer (L. Varshney) |
| coffee | RGB | CC0 by the photographer (R. Michetti) |
| rocket | RGB | released into the public domain by SpaceX |
| brick | gray | CC0 (CC0Textures) |
| retina | RGB | CC0 1.0 |
| cell | gray | CC0, dedicated to the public domain |
| chelsea | RGB | CC0 by the photographer (S. van der Walt) |
| coins | gray | "No known copyright restrictions" (Brooklyn Museum) |
| grass | gray | CC0 (CC0Textures) |
| gravel | gray | CC0 (CC0Textures) |
| immunohistochemistry | RGB | "No known copyright restrictions" (CMMI) |
| hubble_deep_field | RGB | public domain |

Excluded because the docstring gives no clear licence: `moon`, `stereo_motorcycle`, `colorwheel`,
and the scikit-learn sample images `china` and `flower`.

**Corpus construction** (`experiments/corpus.py`): 20 random 256x256 crops per source
(13 sources -> 260 clean covers), seed 20261220. Every source is at least 256 px on both sides, so crops are taken at native resolution with no resizing
(an RGBA source would have its alpha channel dropped). Messages are synthetic random text.
The `astronaut` image shows a public figure and is in the public domain; remove it from
`CALIBRATION` in `corpus.py` if your instructor wants a corpus without any photographs of people.

**Comparison images**: 30 RGB covers from the same 260 (see `run_experiments.py`, stage `compare`).

No real personal data is used.

## Test images

`tests/data/coffee.png` and `tests/data/camera.png` are unchanged copies of the scikit-image sample
images "coffee" and "camera" (same licences as above), stored so that the unit tests do not need
scikit-image.
