# miao

[![PyPI version](https://badge.fury.io/py/miao-io.svg)](https://pypi.org/project/miao-io/)

Scalable PyTorch data loaders for OME-NGFF zarr, n5 and precomputed datasets, powered by TensorStore.

## Installation

```bash
pip install miao-io
```

## Quick start

```yaml
# config.yaml
volumes:
  - name: sample_a                 # OME-NGFF zarr on local disk
    path: /data/sample_A.zarr
    image_key: raw
    format: zarr2                  # zarr2, zarr3, n5 or precomputed
    weight: 0.5                    # optional
    # label_key: labels/seg        # optional; set it on every volume or on none

  - name: sample_b                 # N5 on local disk
    path: /data/sample_B.n5
    image_key: volumes/raw
    format: n5

  - name: male_cns                 # Neuroglancer precomputed, read straight from a public bucket
    path: gs://flyem-male-cns
    image_key: em/em-clahe-jpeg
    format: precomputed
    bounding_box: [[12032, 86272], [12544, 44800], [19712, 39424]]   # optional: a box around the tissue

resolutions: [[8, 8, 8], [16, 16, 16], [32, 32, 32]]   # output voxel size per scale
output_axes: lcxyz
patch_size: [64, 64, 64]
samples_per_epoch: 1000
```

```python
from torch.utils.data import DataLoader
from miao import VolumeDataset, load_config

dataset = VolumeDataset(load_config("config.yaml"))
loader = DataLoader(dataset, batch_size=4, shuffle=True)

for batch in loader:
    img = batch["img"]   # batch["label"] holds the labels when the volumes have a `label_key`
```

The three volumes are stored in three formats, and the third is read straight from a public
bucket. [Data sources](#data-sources) describes the formats and bucket URLs.

Runnable notebooks live in [`examples/`](examples/).

## Load and Save Configs

```python
## save a modified version of a config
from miao import VolumeDataset, load_config
cfg = load_config("config.yaml")
cfg.samples_per_epoch = 500
save_config(cfg, "new_config.yaml")
```

## Batch format

Tensors follow `output_axes` with the batch dim prepended, so `output_axes: "lczyx"` yields `img`
as `(B, L, C, Z, Y, X)`. `L` is the number of scales, `Nd` the number of spatial axes.

| Key | Shape | Description |
|---|---|---|
| `img` | `output_axes` order | Image patch per scale |
| `label` | `output_axes` minus `c` | Label patch per scale; empty tensor without a `label_key`. With `label_margin`, each spatial axis is `patch_size + 2 * label_margin` long |
| `bbox` | `(B, L, 2, Nd)` | Patch extent in physical units, world or center-relative (see `bbox_mode`) |
| `pixel_size` | `(B, L, Nd)` | Effective output voxel size, as actually used for that sample |
| `meta` | dict | `volume`, `coordinate`, `resolutions`, `source_levels`, plus `grid_index` in sequential mode |

Spatial entries of `bbox`, `pixel_size` and every `meta` field are in `output_axes` spatial
order.

## Data sources

miao reads every volume through tensorstore, from local disk or from a bucket. A volume's `format`
says how it is stored.

### Formats

| `format` | `path` | `image_key` | Voxel sizes come from |
|---|---|---|---|
| `zarr2`, `zarr3` | The zarr container | The OME-NGFF multiscale group | The group's `multiscales` metadata |
| `n5` | The N5 container | The group that holds `s0`, `s1`, ... | The N5 attributes, by the rules below |
| `precomputed` | The directory that holds the volumes | A volume: a directory with an `info` file | The volume's `info` file |

`label_key` names a volume's labels in the same way as `image_key` names its image.

### N5 and Neuroglancer precomputed stores

A volume can also be an N5 multiscale group or a Neuroglancer precomputed volume. miao reads both
through tensorstore, like zarr. The volume's `format` says which one it is:

```yaml
volumes:
  - name: fafb
    path: /data/fafb_v14.n5
    image_key: volumes/raw           # the multiscale group that holds s0, s1, ...
    format: n5
  - name: optic_lobe
    path: /data/optic-lobe           # the directory that holds both volumes
    image_key: grayscale             # a precomputed volume: a directory with an `info` file
    label_key: segmentation
    format: precomputed
```

Everything else works as it does for zarr: level choice, `bounding_box`, labels and resampling.

Neither format records voxel sizes the way OME-NGFF does. miao therefore reads them the way the
tools that write these formats do. All sizes are in nm.

**N5.** A level's voxel size is a base voxel size times the level's downsampling factors.

- The base is the group's `pixelResolution` (written by n5-viewer and render) or `resolution`. If
  the group has neither, miao uses the first level's.
- The factors are the level's `downsamplingFactors`. If the level has none, miao uses the group's
  `scales` entry for that level.
- If a level has no factors, miao uses the level's own `resolution`.
- If a level has both a `resolution` and factors, the two must agree. Otherwise miao raises an
  error.
- A `pixelResolution` given in micrometers is converted. Sizes without a unit are read as nm.
- A pyramid may start at `s1`.
- The dimensions are x, y, z in the order N5 lists them, unless the group names them in `axes`.
- miao refuses a level with a non-zero `offset`.

**Precomputed.** Each level's `resolution`, `size` and `voxel_offset` come from the volume's `info`
file. The axes are x, y, z. miao drops the channel dimension when there is one channel. With
several channels it is axis `c`.

**Position of the levels.** miao assumes that both kinds of pyramid were built by block averaging.
It therefore places level k at half the difference between its voxel size and level 0's, plus the
level's offset. Most OME-NGFF pyramids record the same per-level translation.

### Reading from a bucket

In every format a volume's `path` may be a URL that tensorstore opens itself: `gs://bucket/dir`,
`s3://bucket/dir`, `https://host/dir` or `file:///dir`. A volume is then read straight from the
bucket, and one config can mix such volumes with local ones:

```yaml
volumes:
  - name: optic_lobe                 # local
    path: /data/optic-lobe
    image_key: grayscale
    format: precomputed
  - name: male_cns                   # in a public bucket
    path: gs://flyem-male-cns
    image_key: em/em-clahe-jpeg
    label_key: v1.0/segmentation
    format: precomputed
```

- A public bucket is read without credentials.
- Nothing is written to disk. A window is downloaded each time it is read; each worker's cache
  (1 GB by default) keeps the most recent data in memory.
- A URL has no directory to list, so the levels of an N5 group are found by asking for `s0`, `s1`,
  ... in turn. Behind a URL an N5 pyramid must start at `s0` or `s1` and have no gaps.
- For a public S3 bucket, `https://<bucket>.s3.amazonaws.com/dir` opens faster than
  `s3://<bucket>/dir`, which first looks for AWS credentials.

### Tensorstore settings

`tensorstore_context` holds settings for the tensorstore context each worker reads through, in
tensorstore's own names. miao sets two of them unless the config does: a 1 GB cache per worker and
64 concurrent file reads.

```yaml
tensorstore_context:
  cache_pool: {total_bytes_limit: 2147483648}    # each worker's cache: 2 GB instead of 1 GB
  file_io_concurrency: {limit: 16}               # file reads at once: 16 instead of 64
  gcs_request_retries: {max_retries: 680}        # gs:// paths: retry for about 6 hours
  http_request_retries: {max_retries: 680}       # http:// and https:// paths: the same
```

- By default tensorstore retries a failed bucket request 32 times, which takes about 15 minutes,
  and then the read raises. `s3://` paths have `s3_request_retries`.
- tensorstore is silent while it retries. So a worker that has waited 30 s for a read says so on
  stderr, and again each time the wait has doubled:
  `[miao] still waiting for a read from volume <name> (<path>) after 30 s`.
- `gcs_request_concurrency`, `http_request_concurrency` and `s3_request_concurrency` (`{limit: n}`)
  cap the requests a worker has open at once, 32 by default.
- A misspelled or invalid setting is refused when the config loads. So are tensorstore's rate
  limiters, which it ignores for a store opened from a URL.

## Resolutions

Scales are addressed by **desired output resolution** — physical voxel size per axis, in the zarr's
OME `coordinateTransformations` unit (e.g. nanometers). One `resolutions` list therefore serves
volumes with wildly different pyramid layouts, and any volume can override it with its own.

Per sample, miao:

1. draws a volume with probability ∝ `weight * size ** size_weighting_exponent`, then a random
   coordinate in its finest-scale (level-0) space;
2. for each requested resolution, picks the coarsest pyramid level whose effective voxel size is
   still ≤ the target on every axis, preferring downsampling — or the finest stored level,
   upsampled, if the target is finer than anything on disk. An axis already coarser than the
   target at the finest level (the z of a 4×4×40 nm store asked for 8 nm) may stay as coarse as it
   is there, so such a store reads its 8×8×40 level rather than shrinking 4×4 down;
3. reads `ceil(patch_size × target_resolution / effective_level_voxel_size)` voxels centered on
   that coordinate and resamples them to `patch_size` — trilinear for images, nearest for labels.

Every crop thus holds the same voxel count while covering a wider physical extent at coarser scales.

### Effective voxel sizes

Every resolution here is an **effective** voxel size: the size of one voxel in the specimen, not in
the microscope. With `exp_factor: F` it is the stored `coordinateTransformations` scale divided by
`F` — a 4× expanded sample imaged at 200 nm holds 50 nm of biology per voxel. `exp_factor` defaults
to `1.0`, so stored and effective sizes are identical for unexpanded data.

Set `exp_factor` only for stores whose OME metadata lacks the correction. A multiscale-level (outer)
`coordinateTransformations` scale is applied automatically, and would otherwise count twice.

Level selection, read extents, `pixel_size` and `meta["resolutions"]` are all in effective units,
which is what lets one `resolutions` list mix expanded and unexpanded volumes. `bounding_box` and
`meta["coordinate"]` are level-0 voxel *indices*, so `exp_factor` does not affect them.

### Random resolution sampling

To train resolution-agnostic models, let each sample draw its own scales. Set
`resolution_sampling` *instead of* `resolutions`, globally or per volume:

```yaml
resolution_sampling:
  strategy: log_uniform     # only option for now (pluggable; gaussian etc. can be added)
  ranges: [[[8], [64]]]     # one or more [min, max] ranges
  n_scales: 3               # scales per range — scalar (all ranges) or list (one per range)
  sort: true                # sort drawn scales fine -> coarse
```

The shape of each bound decides isotropy:

- `[[v], [w]]` is **isotropic** — one value per scale, broadcast to all axes. `[[[1], [4]]]` gives
  cubic voxels between 1 and 4.
- `[[a, b, c], [d, e, f]]` draws **each axis independently**, so `[[[1, 1, 1], [4, 4, 4]]]` may
  yield `[1.8, 3.2, 2.5]` — not the same distribution as `[[[1], [4]]]`.

Ranges stack: `[[[1], [2]], [[4], [8]]]` with `n_scales: [1, 1]` gives two scales, `L` being the sum
across ranges. Draws are log-uniform and redrawn every `__getitem__`.

A volume must hold the window of the coarsest resolution its ranges allow, which is checked when
the dataset is built. Each sample's center is then drawn from the range its own drawn resolutions
allow, so a fine draw's smaller window reaches nearer the edges of the volume (or its
`bounding_box`) than the coarsest draw's could. A volume's `size` for `size_weighting_exponent` is
measured at the finest resolution its ranges allow.

Constraints: exactly one of `resolutions` / `resolution_sampling` per config and per volume
override; `resolution_sampling` rules out `sampling: sequential`; `sample_windows` demands isotropic
ranges.

## Sampling

### Random (default)

Draws `samples_per_epoch` patches per epoch. Each sample picks a volume first — uniformly by
default, so a 512³ ground-truth crop is chosen as often as a whole brain, biasing training toward
small volumes. `size_weighting_exponent` tempers the draw by how much data each volume holds:

```yaml
size_weighting_exponent: 0.3   # p ∝ weight * size ** size_weighting_exponent
```

| Value | Effect |
|---|---|
| `0.0` (default) | size ignored; probabilities come from `weight` alone |
| `0.3` – `0.5` | tempered; the usual choice for a corpus spanning orders of magnitude |
| `1.0` | exactly proportional to reachable content; the largest volumes dominate |

`size` is the number of distinct stored voxels the sampler can reach, measured on the finest pyramid
level any configured scale reads. It is not the raw array size: it accounts for the patch window,
`bounding_box`, and the level actually used, so a crop admitting only one patch center scores one
patch window. It is reported per volume in the dataset summary alongside the resulting probability.
`weight` multiplies the size term, so per-volume overrides keep working.

### Sequential (inference / evaluation)

Walks the whole volume on a deterministic grid instead.

```yaml
sampling: sequential
overlap: 16              # or per-axis list, e.g. [16, 16, 8]
```

```python
dataset = VolumeDataset(config)                            # len() = grid positions, all volumes
loader = DataLoader(dataset, batch_size=4, shuffle=False)   # walk the grid in order

for batch in loader:
    # Use the grid position to stitch predictions into a full volume. Default collate gives one
    # (B,) tensor per spatial axis, in output_axes order; un-batched, dataset[i] gives a plain
    # tuple like (2, 0, 3).
    grid_index = batch["meta"]["grid_index"]
```

The grid tiles the volume at the **first scale's** target resolution, striding one output patch
minus `overlap` worth of physical extent. Coverage is gap-free even on anisotropic source data.
`samples_per_epoch`, `weight` and `size_weighting_exponent` are ignored here, and volumes are
exhausted in order — the grid already visits each in proportion to its sampleable extent.

### Multi-scale windows

By default all scales share one center, nesting finer patches inside coarser ones. With
`sample_windows: true` each coarser level instead drops its patch origin uniformly at random among
the positions that still cover the previous level's patch, staying strictly inside any
`bounding_box`. `resolutions` must then run fine to coarse (non-decreasing voxel size per axis,
e.g. `[[8,8,8], [16,16,16]]`); a coarser resolution first raises.

### Fixing axes (e.g. time series)

`fixed_axes` pins a stored axis to level-0 indices and removes it, so a `t c z y x` time series
samples like a 3D volume. Leave a pinned axis out of `output_axes`, `patch_size` and `resolutions`:

```yaml
volumes:
  - name: fish
    path: /data/timeseries.zarr
    image_key: raw
    format: zarr3
    fixed_axes: {t: 10}        # one frame
    # fixed_axes: {t: [25, 40]}  # a list of frames
    # fixed_axes: {t: "1:25"}    # a range, stop exclusive: frames 1..24
output_axes: lczyx
patch_size: [32, 128, 128]
resolutions: [[200, 108, 108]]   # z, y, x in nm (output_axes order)
```

With several indices, the volume expands into one volume per frame (`fish[t=25]`, `fish[t=40]`), which
split its `weight` evenly. `meta["volume"]` names the frame a sample came from, and sequential mode
walks every frame. Every expanded frame reads the label array at its own index too, so a frame the
labels leave unannotated is sampled with an empty label. Per-frame annotations stored in separate
label arrays therefore need one volume entry per frame, each with its own `label_key` and the one
frame it annotates in `fixed_axes`. Runnable:
[`examples/example_timeseries.ipynb`](examples/example_timeseries.ipynb).

## Augmentation

Two composable modules, both used from one `augment_fn`:

- [`miao.augment`](src/miao/augment.py) — stochastic augmentations. Pure functions: deterministic
  given `rng`, tensors in, tensors out, inputs never mutated.
- [`miao.labels`](src/miao/labels.py) — deterministic label-target transforms.

### Setup

`augment_fn(sample) -> sample` is called once per sample. Pass it to the dataset:

```python
import numpy as np
from miao import VolumeDataset, load_config
from miao.augment import intensity_jitter, rot90isocube

def augment(sample):
    rng = np.random # PyTorch reseeds this per DataLoader worker
    img, lab = rot90isocube(rng, sample["img"], sample["label"], pixel_size=sample["pixel_size"])
    return {**sample, "img": intensity_jitter(rng, img), "label": lab}

dataset = VolumeDataset(load_config("config.yaml"), augment_fn=augment)
```

Or configure it. A bare string names a ready `augment_fn`; a `{factory, kwargs}` mapping names a
callable that *returns* one, keeping composition in code and the swept parameters diffable across
configs — see [`examples/config_augment_fn.yaml`](examples/config_augment_fn.yaml):

```yaml
augment_fn: myproject.augs.augment_sample     # a ready callable
```

```yaml
augment_fn:                                   # or a factory plus its parameters
  factory: miao.augment_std.em_default
  kwargs:
    scale: [0.8, 1.2]
```

The config field and the constructor argument are mutually exclusive. A directly passed callable is
pickled to workers, so it must be a module-level function, `functools.partial`, or class instance;
a factory instead runs once *inside* each worker and may return anything, closures included.
`miao.augment_std.em_default` (cube rotation plus intensity jitter) rotates by default — set
`rotate: false` for anisotropic data. For volumes without labels, skip the empty label sentinel
(`sample["label"].numel() == 0`) instead of transforming it.

### Functions

Geometric ops take `*tensors` and apply one draw to all of them, so images and labels stay aligned.
Photometric ops take the image alone. None is gated internally — apply your own probability in the
closure.

| Function | Applies to | Effect |
|---|---|---|
| `rot90isocube(rng, *tensors, spatial_dims, pixel_size)` | image + labels | One of the 48 cube symmetries. Requires a cubic patch and isotropic voxels |
| `rot90inplane(rng, *tensors, spatial_dims, fixed_axis, pixel_size)` | image + labels | The 16 symmetries that never exchange `fixed_axis`, for anisotropic voxels. Also requires a cubic patch |
| `shift_sections(rng, *tensors, prob=0.05, magnitude=10)` | image + labels | Offsets whole sections within their own plane, modeling imperfect section alignment |
| `drop_sections(rng, img, prob=0.05)` | image **only** | Blanks whole sections, modeling lost or unusable ones |
| `intensity_jitter(rng, img, scale=(0.9, 1.1), shift=(-0.1, 0.1))` | image only | `img * U(*scale) + U(*shift)` |
| `additive_noise(rng, img, scale=0.1)` | image only | Gaussian noise whose std is drawn per sample from `[0, scale]` |
| `percentile_normalize(img, lower=1.0, upper=99.0, clamp=True)` | image only | Rescales intensities to `[0, 1]` by the given percentiles. |
| `draw_rot90(rng)` / `apply_rot90(t, perm, flips, spatial_dims)` | — | Split the draw from the application, to replay one transform across tensors |
| `spatial_dims_for(axes)` | — | Derive `spatial_dims` from a layout string |

Both rotations permute spatial axes, so both require a **cubic patch** — a z-thin patch like
`[8, 32, 32]` raises regardless of which one you use. They differ only in the voxel-size condition:
`rot90isocube` mixes all three axes and so needs isotropic voxels, while `rot90inplane` needs only
the two *free* axes to share one, which is what makes it the option for anisotropic data. Forward
`sample["pixel_size"]` to have the relevant condition asserted per sample, which matters under
`resolution_sampling`.
`drop_sections` is deliberately image-only: an object still passes through a lost section, so
blanking its label would teach the model that a gap is a boundary. Photometric defaults assume
normalized input (~[0, 1]).

Order geometric first, given both tensors, and photometric last, given only the image:

```python
img, lab = rot90inplane(rng, img, lab, fixed_axis=0, pixel_size=sample["pixel_size"])
img, lab = shift_sections(rng, img, lab, prob=0.05, magnitude=10)
img = drop_sections(rng, img, prob=0.05)
img = additive_noise(rng, intensity_jitter(rng, img), scale=0.1)
```

Rotation reorients `img` and `label` only: `bbox` and `meta["coordinate"]` still describe the
original read location. `pixel_size` stays valid either way, since both ops only exchange axes that
share a voxel size.

### Axis layouts (`spatial_dims`)

Every geometric op takes `spatial_dims`: the positions of the spatial axes counted from the end,
listed **in the order they appear in the layout** — `"lcxyz"` gives x, y, z and `"lczyx"` gives
z, y, x, both `(-3, -2, -1)`. The order matters because everything indexes these slots
positionally: `apply_rot90` permutes them, `fixed_axis` names one, and `pixel_size` follows the
same order.

The default `(-3, -2, -1)` is right when `output_axes` puts the spatial axes last (`"lczyx"`,
`"lcxyz"`) and wrong otherwise: `"lzyxc"` pushes the image's to `(-4, -3, -2)`, while the label,
carrying no channel axis, keeps `(-3, -2, -1)`. Pass one tuple per tensor when they differ; a
single tuple still means "the same axes in every tensor". Derive them with `spatial_dims_for`
rather than hard-coding:

```python
from miao.augment import rot90inplane, rot90isocube, spatial_dims_for

img, lab = rot90isocube(
    rng, img, lab,
    spatial_dims=[spatial_dims_for("lzyxc"), spatial_dims_for("lzyx")],   # image, label
)
```

`fixed_axis` indexes the same slot ordering, so it too depends on the layout — 0 for `"lczyx"`,
2 for `"lcxyz"`:

```python
# Serial-section EM: z is coarser, so it must not be permuted into y or x.
axes = "lczyx"                                   # the dataset's output_axes
spatial = [a for a in axes if a in "zyx"]        # -> ['z', 'y', 'x']
img, lab = rot90inplane(
    rng, img, lab,
    spatial_dims=[spatial_dims_for(axes), spatial_dims_for(axes.replace("c", ""))],
    fixed_axis=spatial.index("z"),               # 0 here, 2 for "lcxyz"
    pixel_size=sample["pixel_size"],
)
```

When one call cannot cover everything — per-level tensors that are not stacked yet, say — draw once
and apply the same transform per tensor. `apply_rot90` is deterministic given `(perm, flips)`, so a
recorded draw can be replayed later:

```python
from miao.augment import apply_rot90, draw_rot90

perm, flips = draw_rot90(rng)
levels = [apply_rot90(lvl, perm, flips) for lvl in per_level_tensors]  # same rotation across L
img = apply_rot90(img, perm, flips, spatial_dims=(-4, -3, -2))         # L Z Y X C layout
```

### Randomness

Draw from the `np.random` module and pass it as `rng`. This is correct with no further work:
PyTorch reseeds numpy's global RNG in every DataLoader worker (from the loader's base seed and the
worker id), so streams decorrelate across workers and epochs, and the whole pipeline stays
reproducible by seeding the loader —
`DataLoader(..., generator=torch.Generator().manual_seed(0))`.

For a private `np.random.Generator`, where you create it decides whether workers decorrelate:

| Where it is created | Result |
|---|---|
| In a configured factory, seeded from the global: `default_rng(np.random.randint(2**31))` | Independent per worker, reproducible via the loader seed. The factory runs after the per-worker reseeding |
| In a factory with a fixed seed: `default_rng(0)` | Every worker recreates the same stream — correlated augmentations |
| Captured in a directly passed callable | The Generator's *state* is cloned to every worker — correlated, and only fixable with a `worker_init_fn` |

### Label targets

| Function | Effect |
|---|---|
| `erode_labels(labels, steps=1, only_xy=False)` | Replaces instance borders with background: a `steps`-voxel gap on each side of a touch. `only_xy` compares in-plane neighbors only, for anisotropic data |
| `affinities(labels, neighborhood=NEAREST_NEIGHBORHOOD)` | One foreground affinity map per neighbor offset, stacked `C Z Y X`; 1.0 where a voxel and its offset neighbor share a non-zero label |

Both take a single `Z Y X` volume, so loop over the scale dim. Compose them after the stochastic
augmentations — affinity channels are direction-dependent — with `erode_labels` before `affinities`.

```python
import torch
from miao.labels import affinities, erode_labels

def augment(sample):
    # ... geometric / intensity augmentations first ...
    lab = torch.stack([erode_labels(l) for l in sample["label"]])   # per scale; output_axes lzyx
    return {**sample, "label": lab,
            "affinities": torch.stack([affinities(l) for l in lab])}
```

### Labels beyond the patch

Some targets need labels from outside the patch. An affinity with offset 3 compares each voxel
with the voxel 3 steps away. For voxels near the border of the patch, that neighbor lies outside
the patch.

`label_margin` returns the label for the patch plus a margin on each side:

```yaml
patch_size: [128, 128, 128]
label_margin: [8, 8, 8]      # per axis, in output_axes spatial order
label_margin_fill: -1        # value for margin voxels outside the label array
```

The label then has `patch_size + 2 * label_margin` voxels per spatial axis (144 here), centered on
the image. The image, `bbox` and sampling do not change.

- The margin continues the patch's own voxel grid. The central `patch_size` part of the label is
  identical to the label returned without a margin.
- A margin voxel outside the label array takes the volume's `label_fill`. In a volume without
  `label_fill` it takes `label_margin_fill`, which is then required.
- `label_margin` cannot be combined with `augment_fn`, because the augmentations expect the image
  and the label to have the same shape. Compute the target and augment after collation instead.

## Moving all image processing to the GPU
For workloads that are not compute-bound (_i.e._ small models, small inputs), performing image processing operations like resampling and normalization on the CPU (which is the default option) can be inefficient. 

Setting `defer_image_ops: true` in the config defers all image processing pipeline to a specified "device". Crops are returned at their stored shape and dtype and handed over to the caller. `finish_images()` then performs the same resample, cast, normalization and patch normalization ops, in the same order, on this "device". The default collate can no longer be used with `defer_image_ops: true` because of the potential shape mismatch of the samples within a batch, so a new custom `collate_deferred()` function is used for batching the samples instead. 

With `defer_image_ops: true`, a data loading pipeline would schematically look like this:
```python
from miao import VolumeDataset, collate_deferred, finish_images

loader = DataLoader(VolumeDataset(cfg), batch_size=8, num_workers=8,
                    collate_fn=collate_deferred, pin_memory=True)

for batch in loader:
    batch = finish_images(batch, device="cuda")       # transfer + finish in one
    img, label = batch["img"], batch["label"].cuda()  # labels are not deferred
```

## Configuration reference

Input axes come from OME-NGFF metadata (`multiscales.axes`) and do not need to be specified. Channel
dimensions are picked up automatically when present. Unknown keys are rejected, so typos fail loudly.

### Dataset fields

| Field | Default | Description |
|---|---|---|
| `volumes` | — | List of volumes; see [below](#per-volume-fields) |
| `resolutions` | — | Output voxel size per scale, in `output_axes` spatial order; `len()` is `L`. Mutually exclusive with `resolution_sampling` |
| `resolution_sampling` | — | Draw resolutions per sample instead: `{strategy, ranges, n_scales, sort}` — see [Random resolution sampling](#random-resolution-sampling) |
| `output_axes` | — | Tensor dim order: `l` (scales, required), optional `c` (channel), spatial `x`/`y`/`z`/`t` — e.g. `"lcxyz"` |
| `patch_size` | — | Voxel count per crop, in `output_axes` spatial order |
| `samples_per_epoch` | `1000` | Samples per epoch; ignored in sequential mode |
| `sampling` | `"random"` | `"random"` or `"sequential"` — see [Sampling](#sampling) |
| `size_weighting_exponent` | `0.0` | Weight volumes by how much data they hold — see [Random](#random-default) |
| `overlap` | `0` | Patch overlap in voxels, sequential mode only. Integer or per-axis list; each entry must be `< patch_size` |
| `label_margin` | `None` | Extra label voxels to return beyond each side of the patch, per axis in `output_axes` spatial order — see [Labels beyond the patch](#labels-beyond-the-patch) |
| `label_margin_fill` | `None` | Value for margin voxels that fall outside the label array, in volumes without `label_fill` |
| `sample_windows` | `false` | Randomize each coarser scale's patch origin — see [Multi-scale windows](#multi-scale-windows) |
| `chunk_aligned` | `false` | Keep random patches inside a single stored chunk, per axis where the chunk is at least patch-sized |
| `bbox_mode` | `"absolute"` | `bbox` in world coords, or `"relative"` to the finest-level crop center |
| `image_dtype` | `"float32"` | Output image dtype: `"float32"`, `"bfloat16"` or `"float16"` |
| `tensorstore_context` | `{}` | Settings for each worker's TensorStore context: its cache (1 GB by default), concurrent file reads (64 by default), how long to retry a bucket — see [Tensorstore settings](#tensorstore-settings) |
| `augment_fn` | — | Dotted path to an `augment_fn`, or `{factory, kwargs}` — see [Augmentation](#augmentation) |
| `defer_image_ops` | `false` | Defers image ops, like resampling and normalization, to the GPU — see [Moving all image processing to the GPU](#moving-all-image-processing-to-the-gpu) |

### Per-volume fields

| Field | Default | Description |
|---|---|---|
| `name` | — | Unique name for the volume |
| `path` | — | Path to the OME-NGFF zarr container (an N5 container, or the directory holding precomputed volumes). It may also be a URL — see [Reading from a bucket](#reading-from-a-bucket) |
| `image_key` | — | Group key within the zarr for image data |
| `label_key` | `None` | Optional group key for labels in the same zarr |
| `label_fill` | `None` | Set this (e.g. `-1`) to sample patches larger than the label array: the image is read around the labels, and label voxels outside the label array take this value. The patch center always lies inside the label array, and `bounding_box` still confines the read.  When unset (default), every patch must fit inside the label array |
| `format` | — | How the volume is stored: `"zarr2"`, `"zarr3"`, `"n5"` or `"precomputed"`. Required. For the last two, see [N5 and Neuroglancer precomputed stores](#n5-and-neuroglancer-precomputed-stores) |
| `weight` | `1.0` | Sampling weight; multiplies the size term, so `p ∝ weight * size ** size_weighting_exponent` |
| `exp_factor` | `1.0` | Divides the zarr's metadata voxel size to give the effective one, before level selection — see [Effective voxel sizes](#effective-voxel-sizes) |
| `resolutions` / `resolution_sampling` | — | Per-volume override of the global setting; set at most one |
| `normalize` | `true` | Scale images to [0, 1]: integer dtypes by their max, float dtypes left unchanged |
| `normalize_min` / `normalize_max` | `None` | Set both to clip to that range and map it linearly to [0, 1] |
| `normalize_clip` | `true` | Set to `false` to skip the clip: the `normalize_min` / `normalize_max` window is then a plain linear map, so values outside it fall below 0 or above 1 |
| `patch_normalize` | `false` | Standardize each sample to zero mean / unit variance after `normalize`. Multi-scale: statistics come from the coarsest crop and apply to all scales |
| `bounding_box` | `None` | `[[min, max], ...]` per spatial axis in level-0 voxels. Confines every read extent at every scale, `sample_windows` patches included — not merely the patch center. Must be at least as large as the coarsest window |
| `fixed_axes` | `None` | `{axis: index}`, e.g. `{t: 10}`: pins a stored axis to a level-0 index and removes it, so a time series samples as a 3D volume at that frame. A value may also list indices (`[25, 40]`) or give a `"start:stop[:step]"` range with exclusive stop (`"1:25"`); the volume then expands into one per index (per combination across axes), named e.g. `vol[t=25]`, splitting its `weight` evenly. A pinned axis must not appear in `output_axes`, `patch_size`, `resolutions` or `bounding_box` |

## Recipe: 2D datasets

2D models are often strong baselines in 3D domains. Build one from three degenerate
`VolumeDataset`s — `patch_size` `(1,P,P)`, `(P,1,P)`, `(P,P,1)` — glued with `ConcatDataset`. Each
puts its singleton on a different axis, so a shuffled batch mixes shapes and default collate chokes;
squeeze the thin axis away instead. Runnable:
[`examples/example_2d.ipynb`](examples/example_2d.ipynb).

<details>
<summary><b>Show the recipe</b></summary>

```python
from torch.utils.data import ConcatDataset, DataLoader, default_collate
from miao import MiaoConfig, VolumeDataset, load_config

base = load_config("config.yaml")
P = 128
spatial_order = "".join(c for c in base.output_axes if c in "xyzt")   # "xyz"

def plane_config(cfg: MiaoConfig, thin_axis: str, size: int) -> MiaoConfig:
    """Config for a one-voxel-thick patch, i.e. a plane normal to `thin_axis`."""
    data = cfg.model_dump()
    data["patch_size"] = [1 if c == thin_axis else size for c in spatial_order]
    data["samples_per_epoch"] = cfg.samples_per_epoch // len(spatial_order)
    return MiaoConfig(**data)

dataset = ConcatDataset([VolumeDataset(plane_config(base, ax, P)) for ax in spatial_order])

def make_plane_collate(output_axes: str):
    """Collate 1-voxel-thick samples by squeezing away the singleton spatial axis."""
    img_dim = {c: i for i, c in enumerate(output_axes) if c in "xyzt"}
    label_axes = output_axes.replace("c", "")     # labels carry no channel axis

    def collate(samples):
        squeezed, planes = [], []
        for sample in samples:
            img = sample["img"]
            thin = [c for c, d in img_dim.items() if img.shape[d] == 1]
            if len(thin) != 1:
                raise ValueError(f"expected one singleton spatial axis, found {thin}")
            axis = thin[0]
            sample = dict(sample)
            sample["img"] = img.squeeze(img_dim[axis])
            if sample["label"].numel():           # empty when a volume has no labels
                sample["label"] = sample["label"].squeeze(label_axes.index(axis))
            squeezed.append(sample)
            planes.append("".join(c for c in img_dim if c != axis))
        batch = default_collate(squeezed)
        batch["plane"] = planes                   # e.g. "yz" — one entry per sample
        return batch

    return collate

loader = DataLoader(dataset, batch_size=8, shuffle=True,
                    collate_fn=make_plane_collate(base.output_axes))

for batch in loader:
    img = batch["img"]                # (B, L, C, P, P)
    label = batch["label"]            # (B, L, P, P)
    bbox = batch["bbox"]              # (B, L, 2, Nd) — still 3D
    plane = batch["plane"]            # "yz" / "xz" / "xy", one per sample
```

`bbox` and `pixel_size` keep their full spatial rank, so a plane's position, orientation and
physical thickness all survive collation. Index a single scale out with `batch["img"][:, 0]` for a
`(B, C, H, W)` tensor.

**Caveats**

- `samples_per_epoch` counts per sub-dataset, so `len(ConcatDataset)` is the sum of three. Set them
  unequally to bias the orientation mix.
- Each `VolumeDataset` opens its own TensorStore cache per worker — set `cache_pool` in
  `tensorstore_context` to a third of the size you want in total.
- Both rotations are out, since they want a cubic `patch_size`. Flip and transpose the planes
  yourself.
- Mixing labelled and unlabelled volumes breaks collation: an empty `label` will not stack against a
  real one.
- Under `sampling: sequential`, `overlap` must be smaller than *every* `patch_size` entry, so pass a
  per-axis list with `0` on the thin axis.
- The three orientations are not equivalent on anisotropic data: at 4×4×33 nm an `xy` plane is a
  stored section, while `xz` and `yz` are mostly interpolation along `z`.
- Labels on a coarser voxel grid than the image (say 16 nm labels under an 8 nm image) can sit up to
  half a label voxel off the image: the label read starts on a whole label voxel, which need not be
  where the image read starts. Read counts resolve from the *label* pyramid independently, so check
  both.

</details>

## Requirements

- Python ≥ 3.10, PyTorch ≥ 2.0, TensorStore ≥ 0.1.60
- Zarr datasets following the [OME-NGFF](https://ngff.openmicroscopy.org/latest/) spec (v2 or v3)
