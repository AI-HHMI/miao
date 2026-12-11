"""PyTorch Dataset for multi-scale patch sampling from OME-NGFF zarr volumes."""

from __future__ import annotations

import importlib
import sys
import warnings
from dataclasses import dataclass, replace

import numpy as np
import tensorstore as ts
import torch
import torch.nn.functional as F
import torch.utils.data

from miao.axes import (
    compute_permutation,
    map_patch_size_to_input,
    spatial_axes,
    spatial_indices,
)
from miao.config import AugmentFnConfig, MiaoConfig, ResolutionSampling, VolumeConfig
from miao.formats import read_metadata
from miao.store import check_not_forked, create_context, join_path, open_store
from miao.zarr_meta import OmeMetadata, fix_axes


def _random_patch_origin_covering_fine_extent(
    fine_lo: np.ndarray,
    fine_hi: np.ndarray,
    rel_curr: np.ndarray,
    eff_shape_curr: np.ndarray,
    max_origin: np.ndarray,
    *,
    offset_curr: np.ndarray | None = None,
    fine_roi_lo: np.ndarray | None = None,
    fine_roi_hi_excl: np.ndarray | None = None,
) -> np.ndarray:
    """Sample an integer patch origin at the current scale, such that the patch covers [fine_lo, fine_hi) 
    in finest-index space and is within the valid data region.

    ``fine_*`` are per spatial axis in the same finest-coordinate frame as ``VolumeInfo.min_center``.
    ``rel_curr`` is ``relative_scale_factors`` at the current scale (voxel size ratio vs finest).
    ``max_origin`` is ``spatial_shape - eff_shape`` (largest valid origin per axis, inclusive).

    ``offset_curr`` is the current level's origin offset in the reference frame (zero when the
    level shares level 0's origin), so an index ``i`` at this level sits at reference coordinate
    ``i * rel_curr - offset_curr``. Every bound below is stated on that extent.

    ``fine_roi_lo`` / ``fine_roi_hi_excl`` (if set) bound the patch's finest extent
    ``[origin * rel_curr - offset_curr, (origin + eff_shape) * rel_curr - offset_curr)``
    to ``[fine_roi_lo, fine_roi_hi_excl)``
    — used to keep the patch strictly inside a ``bounding_box`` and over the region a label array
    covers (the intersection of the two). It is a hard constraint; the caller (via
    ``_center_bounds``) guarantees a feasible origin exists, so this does not fail in valid configs.
    """
    rel_curr = rel_curr.astype(np.float64)
    fine_lo = fine_lo.astype(np.float64)
    fine_hi = fine_hi.astype(np.float64)
    eff_f = eff_shape_curr.astype(np.float64)
    # Reference coordinate r sits at index (r + offset_curr) / rel_curr on this level.
    off = np.zeros_like(rel_curr) if offset_curr is None else offset_curr.astype(np.float64)

    # Cover the finer extent AND fit the volume.
    lo = np.maximum(np.ceil((fine_hi + off) / rel_curr - eff_f - 1e-9), 0.0)
    hi = np.minimum(
        np.floor((fine_lo + off) / rel_curr + 1e-9), max_origin.astype(np.float64)
    )
    # Stay inside the region of interest (reference frame), if given.
    if fine_roi_lo is not None:
        lo = np.maximum(lo, np.ceil((fine_roi_lo.astype(np.float64) + off) / rel_curr - 1e-9))
    if fine_roi_hi_excl is not None:
        hi = np.minimum(
            hi,
            np.floor((fine_roi_hi_excl.astype(np.float64) + off) / rel_curr - eff_f + 1e-9),
        )
    if np.any(lo > hi):
        raise ValueError(
            "No patch origin at this scale that covers the finer-level window, fits the volume, "
            "and stays inside the region of interest (bounding_box, and the extent of any label "
            "array) "
            f"(lo={lo.tolist()}, hi={hi.tolist()}, fine_lo={fine_lo.tolist()}, "
            f"fine_hi={fine_hi.tolist()}, rel_curr={rel_curr.tolist()}, "
            f"roi_lo={None if fine_roi_lo is None else fine_roi_lo.tolist()}, "
            f"roi_hi_excl={None if fine_roi_hi_excl is None else fine_roi_hi_excl.tolist()})"
        )

    out = np.empty(len(lo), dtype=np.int64)
    for d in range(len(lo)):
        out[d] = np.random.randint(int(lo[d]), int(hi[d]) + 1)
    return out


def _label_window_roi(
    lbl_start: np.ndarray,
    lbl_sp_shape: np.ndarray,
    lbl_eff: np.ndarray,
    lbl_rel: np.ndarray,
    eff: np.ndarray,
    rel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bounds on an image window's finest-frame extent that keep its label read in the label array.

    ``_center_bounds`` guarantees this for a window centred on the sampled centre, but
    ``sample_windows`` deliberately places coarser windows off-centre and the label read follows
    the window. A label spanning the whole image stays covered anyway; a label *crop* does not,
    and a read that walks off one is silently clamped back into it rather than raising — the
    label then describes a different place than the image patch it is paired with. So re-impose
    the same fit condition on the window's own centre.

    Returns ``(lo, hi)`` for the window extent ``[origin * rel, (origin + eff) * rel)``, i.e. in
    the units ``_random_patch_origin_covering_fine_extent`` takes, so it composes with the
    ``bounding_box`` ROI by plain intersection.
    """
    lbl_eff_half = lbl_eff // 2
    # Centre range keeping lbl_origin inside [0, lbl_sp_shape - lbl_eff]: the volume-fit clause of
    # _center_bounds._apply, evaluated for this label level.
    c_lo = lbl_start + lbl_rel * lbl_eff_half
    c_hi = lbl_start + lbl_rel * (lbl_sp_shape - lbl_eff + lbl_eff_half)
    # The window's centre is (origin + eff // 2) * rel, so restate the range on its extent.
    eff_half = eff // 2
    return c_lo - eff_half * rel, c_hi + (eff - eff_half) * rel


def _nearest_exact_lookup(source: int, target: int, margin: int = 0) -> np.ndarray:
    """Which stored voxel each output voxel takes when `source` voxels are resampled to `target`,
    for the `target` window voxels plus `margin` more output voxels on each side.

    Over the window this is the stored voxel under the output voxel's center, exactly torch's
    `nearest-exact`: `floor((j + 0.5) * scale)` with torch's float32 `scale = source / target`, the
    product rounded to float32 before the floor as its `floorf` does, and clamped to the last
    stored voxel. The image is resampled at output voxel centers too (`align_corners=False`), so
    the labels stay on it; torch's `nearest` takes `floor(j * scale)`, the first stored voxel an
    output voxel overlaps, which shifts the labels against the image whenever the ratio is not a
    whole number.

    The margin continues the same grid past both ends of the window: it holds the stored voxels
    that a longer window on this grid would take. A longer read resampled on its own would use a
    different ratio and drift against the image.

    Indexing the stored ids, unlike interpolating them, keeps every id exact: a float32 resampling
    merges ids beyond 2**24. Returns `(target + 2 * margin,)` int64, relative to the read's first
    stored voxel, so the margin's entries can be negative or greater than `source - 1`.
    """
    scale = np.float32(source) / np.float32(target)
    j = np.arange(-margin, target + margin, dtype=np.float64)
    index = np.floor(((j + 0.5) * np.float64(scale)).astype(np.float32)).astype(np.int64)
    window = slice(margin, margin + target)
    index[window] = np.minimum(index[window], source - 1)
    return index


def _whole(value: float | np.ndarray) -> np.ndarray:
    """Whether a reference-frame offset is a whole number of voxels (per axis)."""
    return np.isclose(value, np.round(value))


def _select_level_for_resolution(
    level_voxels: dict[int, np.ndarray], target: np.ndarray
) -> int:
    """Pick the pyramid level to read from for a desired output resolution.

    Prefers downsampling: among levels whose voxel size is <= ``target`` on every axis,
    returns the coarsest (largest voxel) — the least data to read while still only
    downsampling. An axis that is already coarser than ``target`` at the finest level (the z of
    a 4x4x40 nm store asked for 8 nm) is upsampled whichever level is read, so it does not rule
    a level out as long as the level is no coarser than the finest level on that axis: the
    store reads its 8x8x40 level instead of the 4x4x40 one, rather than interpolating x and y
    down from the finest. When ``target`` is finer than the finest level on every axis, that
    level is returned, and the caller upsamples.

    ``level_voxels`` maps pyramid level index -> spatial voxel size (per axis, same frame
    as ``target``).
    """
    eps = 1e-9
    finest = level_voxels[min(level_voxels, key=lambda lvl: float(np.prod(level_voxels[lvl])))]
    bound = np.maximum(target, finest)
    candidates = [lvl for lvl, v in level_voxels.items() if np.all(v <= bound + eps)]
    return max(candidates, key=lambda lvl: float(np.prod(level_voxels[lvl])))


def _sample_log_uniform(
    spec: ResolutionSampling, n_axes: int, rng: np.random.RandomState
) -> np.ndarray:
    """Draw resolutions log-uniformly from each range. Returns (total_n_scales, n_axes), output
    order. Isotropic ranges (single-value bounds) draw one scalar per scale and broadcast to all
    axes (cubic voxel); per-axis ranges draw each axis independently.
    """
    counts = spec.n_scales_per_range()
    chunks: list[np.ndarray] = []
    for (lo, hi), k in zip(spec.ranges, counts):
        lo_a = np.array(lo, dtype=np.float64)
        hi_a = np.array(hi, dtype=np.float64)
        if lo_a.shape[0] == 1:  # isotropic range
            u = rng.uniform(np.log(lo_a[0]), np.log(hi_a[0]), size=k)
            chunks.append(np.exp(u)[:, None].repeat(n_axes, axis=1))
        else:
            u = rng.uniform(np.log(lo_a), np.log(hi_a), size=(k, n_axes))
            chunks.append(np.exp(u))
    return np.concatenate(chunks, axis=0)


# Strategy registry — add new samplers here (e.g. "gaussian") without touching call sites.
_RESOLUTION_SAMPLERS = {
    "log_uniform": _sample_log_uniform,
}


def _sort_fine_to_coarse(res: np.ndarray) -> np.ndarray:
    """Sort sampled resolutions (n_scales, n_axes) fine-to-coarse by per-scale geometric mean."""
    keys = np.prod(res, axis=1)
    return res[np.argsort(keys, kind="stable")]


def _sample_resolutions(
    spec: ResolutionSampling, n_axes: int, rng: np.random.RandomState
) -> list[list[float]]:
    """Draw a set of resolutions for one sample, in output_axes spatial order."""
    raw = _RESOLUTION_SAMPLERS[spec.strategy](spec, n_axes, rng)
    if spec.sort:
        raw = _sort_fine_to_coarse(raw)
    return [row.tolist() for row in raw]


def _normalize_image_tensor(
    img_tensor: torch.Tensor,
    *,
    normalize: bool,
    normalize_min: float | None,
    normalize_max: float | None,
    image_dtype: np.dtype,
    clip: bool = True,
) -> torch.Tensor:
    """Scale image values to approximately [0, 1] for training (exactly, unless `clip` is off)."""
    if not normalize:
        return img_tensor
    if normalize_min is not None and normalize_max is not None:
        lo = float(normalize_min)
        hi = float(normalize_max)
        if clip:
            img_tensor = img_tensor.clamp(lo, hi)
        return (img_tensor - lo) / (hi - lo)
    if np.issubdtype(image_dtype, np.integer):
        return img_tensor / float(np.iinfo(image_dtype).max)
    return img_tensor


def _coarsest_scale_index(resolutions: list[np.ndarray]) -> int:
    """Index of the coarsest scale — the largest physical crop, since patch_size is shared."""
    return int(np.argmax([float(np.prod(np.asarray(r, dtype=np.float64))) for r in resolutions]))


def _patch_normalize_image_tensor(
    img_tensor: torch.Tensor,
    *,
    l_dim: int,
    ref_level: int,
) -> torch.Tensor:
    """Standardize a sample to zero mean / unit standard deviation.

    Statistics come from a single scale level and are applied to every level, so the scales of a
    multi-scale sample stay on a common intensity scale.
    """
    # `narrow` rather than `index_select`: it needs no index tensor, so there is none to build on
    # the wrong device. The `index_select` this replaces allocated its index on the CPU, which was
    # invisible while this only ever ran in a worker and became a hard failure once `finish_images`
    # began calling it with the image already on an accelerator.
    ref = img_tensor.narrow(l_dim, ref_level, 1).float()
    std = ref.std().clamp_min(1e-8)
    out = (img_tensor.float() - ref.mean()) / std
    return out.to(img_tensor.dtype)


@dataclass
class ScaleResolution:
    """Per-scale resolution of a set of target resolutions to pyramid reads.

    Produced by ``VolumeDataset._resolve_scales`` — either once at init (fixed resolutions) or
    fresh per ``__getitem__`` call (resolution sampling). All lists are length ``n_scales``.
    """

    # Per-scale target output resolution (spatial dims, image storage axis order)
    resolutions: list[np.ndarray]
    # Per-scale chosen image pyramid level to read from
    chosen_levels: list[int]
    # Per-scale spatial scale factors of the chosen level relative to level-0 (voxel ratio)
    relative_scale_factors: list[np.ndarray]
    # Per-scale storage read shape (image spatial axis order); resampled to read_shape on read
    read_shapes: list[np.ndarray]
    # Per-scale chosen label pyramid level (None if no labels)
    label_chosen_levels: list[int] | None
    # Per-scale label spatial scale factors of the chosen label level relative to image level-0
    label_relative_scale_factors: list[np.ndarray] | None
    # Per-scale label storage read shape (label spatial axis order)
    label_read_shapes: list[np.ndarray] | None
    # Per-scale offset to add to a centre before converting it into label voxels
    label_center_offsets: list[np.ndarray] | None = None
    # Per-scale offset to add to a centre before converting it into image voxels at the chosen
    # level. Zero for a level that shares level 0's origin, which is every level of a pyramid
    # written corner-aligned and level 0 of any pyramid.
    image_center_offsets: list[np.ndarray] | None = None


@dataclass
class VolumeInfo:
    """Resolved metadata for a single volume, ready for sampling.

    Holds the resolution-independent static metadata. The per-scale resolution
    (``ScaleResolution``) is cached in ``scales`` when resolutions are fixed, or recomputed per
    sample (``scales is None`` and ``sampling_spec`` is set).
    """

    config: VolumeConfig
    image_meta: OmeMetadata
    label_meta: OmeMetadata | None
    # Full axes strings derived from OME-NGFF metadata (e.g., "zyxc", "zyx")
    img_axes: str
    img_spatial_axes: str
    lbl_axes: str | None
    lbl_spatial_axes: str | None
    # Indices of spatial dims in the OME-NGFF axis arrays
    img_spatial_idx: list[int]
    lbl_spatial_idx: list[int] | None
    # Source image dtype (for normalization)
    image_dtype: np.dtype
    # Level-0 (finest pyramid) absolute spatial voxel size (physical units). This is the
    # reference frame for center coordinates and min_center/max_center.
    finest_voxel_size: np.ndarray
    # Per-level absolute spatial voxel sizes (for on-the-fly level selection)
    img_level_voxels: dict[int, np.ndarray]
    lbl_level_voxels: dict[int, np.ndarray] | None
    # Physical origin of level-0 image (the reference frame's anchor), of every image level, and
    # of every label level.
    img_translation: np.ndarray
    img_level_translations: dict[int, np.ndarray]
    lbl_level_translations: dict[int, np.ndarray] | None
    # Output patch size in image spatial axis order (interpolation target for every scale)
    read_shape: list[int]
    # Valid center coordinate range (spatial dims only, in image spatial axis order, level-0 frame)
    min_center: np.ndarray
    max_center: np.ndarray
    # bounding_box reordered from the config's output_axes spatial order to image storage spatial
    # order, shape (Nd_spatial, 2) as [lo, hi); None when no bounding_box is configured.
    bounding_box: np.ndarray | None = None

    # Cached per-scale resolution (fixed-resolution mode); None when sampling per call
    scales: ScaleResolution | None = None
    # Resolution sampling spec (sampling mode); None when resolutions are fixed
    sampling_spec: ResolutionSampling | None = None

    # Number of distinct stored voxels the sampler can reach, counted on the finest pyramid level
    # any configured scale reads. Unlike a raw voxel count it reflects what this volume can
    # actually deliver: a crop that only admits one patch centre scores one patch window, not its
    # whole array. Drives MiaoConfig.size_weighting_exponent.
    size: float = 1.0
    
    # Smallest safe dtypes for label data (derived from on-disk dtype)
    label_np_dtype: np.dtype = np.dtype(np.int64)
    label_torch_dtype: torch.dtype = torch.int64
    # MiaoConfig.label_margin in image spatial order (labels share it); zeros when unset
    label_margin: np.ndarray | None = None


def _label_dtypes(source_dtype: np.dtype) -> tuple[np.dtype, torch.dtype]:
    """Pick the smallest safe integer dtypes for label data.

    Maps the on-disk label dtype to the narrowest numpy/torch integer type
    that can represent the full value range without overflow.
    """
    if np.issubdtype(source_dtype, np.floating):
        return np.dtype(np.int64), torch.int64

    info = np.iinfo(source_dtype)
    lo, hi = info.min, info.max
    # Check signed types from narrowest to widest
    for np_dt, torch_dt in [
        (np.int8, torch.int8),
        (np.int16, torch.int16),
        (np.int32, torch.int32),
        (np.int64, torch.int64),
    ]:
        ii = np.iinfo(np_dt)
        if ii.min <= lo and ii.max >= hi:
            return np.dtype(np_dt), torch_dt
    return np.dtype(np.int64), torch.int64


def _import_augment_fn(path: str):
    """Import a dotted augmentation callable."""
    module_path, _, name = path.rpartition(".")
    assert module_path and name and not path.startswith("."), (
        "augment_fn must be a dotted path like 'pkg.module.augment', "
        f"got {path!r}"
    )
    fn = getattr(importlib.import_module(module_path), name, None)
    assert callable(fn), (
        f"augment_fn {path!r} must resolve to a callable, got {type(fn).__name__} — "
        f"check that {name!r} exists in module {module_path!r}"
    )
    return fn


def _resolve_augment_fn(spec: str | AugmentFnConfig):
    """Resolve a direct augment_fn path or call a configured factory."""
    if isinstance(spec, str):
        return _import_augment_fn(spec)
    fn = _import_augment_fn(spec.factory)(**spec.kwargs)
    assert callable(fn), (
        f"augment_fn factory {spec.factory!r} must return a callable "
        f"augment_fn(sample) -> sample, got {type(fn).__name__}"
    )
    return fn


_FIRST_NOTICE = 30.0  # seconds a read may take before the worker says that it is waiting


def _result(future: ts.Future, volume: VolumeConfig):
    """The result of a read, waited for as long as it takes. A long wait is reported on stderr:
    after 30 s and then each time it has doubled, so a run waiting for a bucket is not silent."""
    waited, patience = 0.0, _FIRST_NOTICE
    while True:
        try:
            return future.result(timeout=patience)
        except TimeoutError:
            waited += patience
            patience = waited
            print(f"[miao] still waiting for a read from volume {volume.name} ({volume.path}) "
                  f"after {waited:g} s", file=sys.stderr, flush=True)


class VolumeDataset(torch.utils.data.Dataset):
    """Map-style dataset that yields multi-scale random patches from OME-NGFF zarr volumes.

    Each __getitem__ call:
    1. Randomly picks one volume (weighted sampling).
    2. Picks a random coordinate in that volume's finest-scale space.
    3. Extracts patch_size voxels from each requested scale level.
    4. Returns {"img": Tensor, "label": Tensor, "bbox": Tensor,
       "pixel_size": Tensor, "meta": dict}.
       If labels are unavailable, "label" is an empty long tensor.
       "pixel_size" is (L, Nd_spatial) µm/px per level in output spatial axis
       order (matching "bbox"); in resolution-sampling mode it reflects the
       resolutions drawn for that sample.
       Every spatial field in "meta" ("coordinate", "resolutions", and, in
       sequential mode, "grid_index") is reported in output_axes spatial order.

    Tensor shapes are (1, L, *output_axes_dims) where L = number of scale levels; with a
    ``label_margin``, the label's spatial dims are ``patch_size + 2 * label_margin``, centered on
    the image's. Input axes are auto-detected from OME-NGFF metadata.

    ``augment_fn`` (optional) is called once per sample on the finished dict, as
    ``augment_fn(sample) -> sample``. It comes from either the constructor argument or
    ``config.augment_fn`` (a dotted path to a ready augment_fn, or a {factory, kwargs} mapping
    called once in each worker process) — never both. Compose the pure functions from
    ``miao.augment`` in a module-level function (draw randomness from the ``np.random`` module,
    which PyTorch reseeds per worker), forward ``sample["pixel_size"]`` to ``rot90isocube``, and
    skip the label when it is the empty no-label sentinel. A directly passed callable is
    pickled to DataLoader workers, so it must be a module-level function, ``functools.partial``,
    or class instance; a configured factory is instead called once per worker, so it may return
    any callable. Neither may rely on state shared across workers.
    """

    def __init__(self, config: MiaoConfig, augment_fn=None) -> None:
        assert augment_fn is None or config.augment_fn is None, (
            "augmentation may come from the augment_fn argument or config.augment_fn, not both"
        )
        assert augment_fn is None or callable(augment_fn), (
            f"augment_fn must be a callable augment_fn(sample) -> sample, "
            f"got {type(augment_fn).__name__}"
        )
        # The same refusal `MiaoConfig` applies to `config.augment_fn`, on the route the config
        # cannot see: this argument never reaches the validator, so without this the pair is
        # accepted here and the augment_fn is handed a deferred sample. See
        # `MiaoConfig.validate_defer_image_ops` for why that cannot be made to work.
        assert not (config.defer_image_ops and augment_fn is not None), (
            "defer_image_ops=True cannot be combined with an augment_fn: a deferred sample's "
            "image is a list of crops at their stored resolutions, which an augment_fn cannot "
            "transform, and its labels are already resampled so a geometric transform would "
            "de-register the two. Apply augmentation after miao.finish_images instead."
        )
        # The same refusal as `MiaoConfig.validate_label_margin`, for an augment_fn passed to the
        # constructor, which the config validation cannot see.
        assert not (config.label_margin and any(config.label_margin) and augment_fn is not None), (
            "label_margin cannot be combined with an augment_fn: the label is larger than the "
            "image, which the augmentations do not handle. Augment after collation instead."
        )
        if config.augment_fn is not None:
            # Validate the dotted path now (typos fail at construction); the factory call itself
            # is deferred to _get_augment_fn, once per worker process, so its return value never
            # needs to survive pickling.
            spec = config.augment_fn
            _import_augment_fn(spec if isinstance(spec, str) else spec.factory)
        self.config = config
        self.augment_fn = augment_fn
        # Per-worker cache of the factory-built augment_fn (may be an unpicklable closure).
        self._worker_augment_fns: dict[int, object] = {}

        # Read metadata and precompute sampling bounds for each volume
        self._volumes: list[VolumeInfo] = []
        for vol_cfg in config.volumes:
            for sub_cfg in vol_cfg.expand_fixed_axes():
                self._volumes.append(self._resolve_volume(sub_cfg))

        # Normalize sampling weights to probabilities. Runs after resolution because the size
        # term needs each volume's reachable extent.
        weights = np.array(
            [v.config.weight * v.size**config.size_weighting_exponent for v in self._volumes]
        )
        self._probabilities = weights / weights.sum()

        # Build sequential grid before printing summary (summary reports grid size)
        self._grid: list[tuple[int, np.ndarray, tuple]] = []
        if config.sampling == "sequential":
            self._build_sequential_grid()

        # Print summary
        self._print_summary()

        # Per-worker tensorstore handle cache (populated lazily)
        self._worker_stores: dict[int, dict] = {}

    def _print_summary(self) -> None:
        """Print a summary of detected metadata for all volumes."""
        if self.config.sampling == "sequential":
            ov = self.config.overlap
            mode_str = f"sequential, {len(self._grid)} total positions, overlap={ov}"
        else:
            mode_str = f"random, {self.config.samples_per_epoch} samples/epoch"
        print(f"VolumeDataset: {len(self._volumes)} volume(s), "
              f"{mode_str}, "
              f"patch_size={self.config.patch_size}")
        if self.augment_fn is not None or self.config.augment_fn is not None:
            spec = self.config.augment_fn
            if isinstance(spec, AugmentFnConfig):
                print(f"  augment_fn: factory={spec.factory!r}, kwargs={spec.kwargs!r}")
            elif isinstance(spec, str):
                print(f"  augment_fn: {spec!r}")
            else:
                print(f"  augment_fn: {getattr(self.augment_fn, '__module__', '?')}."
                      f"{getattr(self.augment_fn, '__qualname__', type(self.augment_fn).__name__)}")
        for vi, prob in zip(self._volumes, self._probabilities):
            finest_meta = vi.image_meta.scales[0]
            # Get axis unit from OME-NGFF metadata
            units = [ax.get("unit", "") for ax in vi.image_meta.axes]
            unit_str = units[0] if units and all(u == units[0] for u in units if u) else ""
            unit_label = f" {unit_str}" if unit_str else ""
            lines = [
                f"  [{vi.config.name}]",
                f"    image: axes={vi.img_axes!r}, shape={finest_meta.shape}, "
                f"dtype={finest_meta.dtype}",
            ]
            if vi.config.exp_factor != 1.0:
                lines.append(
                    f"    exp_factor: {vi.config.exp_factor} "
                    "(voxel sizes below are effective, i.e. stored / exp_factor)"
                )
            if vi.scales is not None:
                # Fixed: target resolution -> chosen source level (voxel size, storage read shape)
                sc = vi.scales
                for s in range(len(sc.resolutions)):
                    target = sc.resolutions[s].tolist()
                    lvl = sc.chosen_levels[s]
                    lvl_voxel = (sc.relative_scale_factors[s] * vi.finest_voxel_size).tolist()
                    read = sc.read_shapes[s].tolist()
                    lines.append(
                        f"    scale {s}: resolution={target}{unit_label} -> level {lvl} "
                        f"(voxel_size={lvl_voxel}, read {read} -> resample to {vi.read_shape})"
                    )
            else:
                # Sampling: report the spec; resolutions drawn fresh per sample.
                sp = vi.sampling_spec
                lines.append(
                    f"    resolution_sampling: {sp.strategy}, "
                    f"total_scales={sp.total_n_scales()}{unit_label}"
                )
                for (lo, hi), k in zip(sp.ranges, sp.n_scales_per_range()):
                    iso = " (isotropic)" if sp.range_is_isotropic([lo, hi]) else ""
                    lines.append(f"      range {lo}..{hi} x{k}{iso}")
            if vi.label_meta is not None:
                lbl_meta = vi.label_meta.scales[0]
                fill = vi.config.label_fill
                lines.append(
                    f"    label: axes={vi.lbl_axes!r}, shape={lbl_meta.shape}, "
                    f"dtype={lbl_meta.dtype} -> {vi.label_np_dtype}"
                    + ("" if fill is None else f", windows may extend past it (filled with {fill})")
                )
            lines.append(f"    sampling: p={prob:.4g}, size={vi.size:.4g} reachable voxels, "
                         f"center_range=[{vi.min_center.tolist()}, {vi.max_center.tolist()}]")
            if self.config.chunk_aligned:
                sp_chunks = [finest_meta.chunks[i] for i in vi.img_spatial_idx]
                lines.append(f"    chunk_aligned: spatial_chunks={sp_chunks}")
            if vi.config.normalize:
                if (
                    vi.config.normalize_min is not None
                    and vi.config.normalize_max is not None
                ):
                    lines.append(
                        "    normalize: "
                        + ("clamp" if vi.config.normalize_clip else "linear, unclipped,")
                        + f" [{vi.config.normalize_min}, {vi.config.normalize_max}] -> [0, 1]"
                    )
                elif np.issubdtype(vi.image_dtype, np.integer):
                    lines.append(
                        f"    normalize: {vi.image_dtype} -> [0, 1] (divide by dtype max)"
                    )
                else:
                    lines.append(
                        "    normalize: float dtype unchanged "
                        "(set normalize_min and normalize_max to scale)"
                    )
            if vi.config.patch_normalize:
                lines.append(
                    "    patch_normalize: per-sample zero mean / unit std"
                    + (" (stats from the coarsest scale)" if self.config.n_scales > 1 else "")
                )
            print("\n".join(lines))
        dims = ", ".join(c.upper() for c in self.config.output_axes)
        print(f"  output: axes={self.config.output_axes!r}, tensor_shape=({dims})")
        if self.config.label_margin and any(self.config.label_margin):
            print(
                f"  label_margin: {self.config.label_margin} voxels per side (output_axes order); "
                f"off the label array: label_fill, else {self.config.label_margin_fill}"
            )

    def _resolve_volume(self, vol_cfg: VolumeConfig) -> VolumeInfo:
        """Read OME-NGFF metadata and precompute sampling bounds for a volume.

        Each requested output resolution is resolved to a pyramid level (preferring
        downsampling: the coarsest level whose voxel size is still <= the target on every
        axis; the finest level when the target is finer than anything stored, so we
        upsample). Patches are read at that level and resampled to ``patch_size``.
        """
        # Load all pyramid levels so resolution selection can choose among them.
        image_meta = read_metadata(
            vol_cfg.path, vol_cfg.image_key, vol_cfg.format, None
        )

        label_meta = None
        if vol_cfg.label_key:
            label_meta = read_metadata(
                vol_cfg.path, vol_cfg.label_key, vol_cfg.format, None
            )

        # Pinned axes are dropped here, so everything below sees an array without them.
        if vol_cfg.fixed_axes:
            where = f"Volume {vol_cfg.name!r}: "
            image_meta = fix_axes(image_meta, vol_cfg.fixed_axes, where)
            if label_meta is not None:
                label_meta = fix_axes(label_meta, vol_cfg.fixed_axes, where)

        # Derive axes from OME-NGFF metadata
        img_axes = "".join(image_meta.axis_names)
        img_spatial = spatial_axes(img_axes)
        img_sp_idx = spatial_indices(img_axes)
        output_spatial = spatial_axes(self.config.output_axes)

        lbl_axes = None
        lbl_spatial = None
        lbl_sp_idx = None
        if label_meta is not None:
            lbl_axes = "".join(label_meta.axis_names)
            lbl_spatial = spatial_axes(lbl_axes)
            lbl_sp_idx = spatial_indices(lbl_axes)

            # Label read coords are derived from image-order quantities, so a differing
            # spatial axis order silently transposes the label crop (same shape/dtype,
            # undetectable downstream). Reject it explicitly instead.
            #
            # Only spatial order is compared — a channel axis present on one side but not
            # the other (e.g. image "cxyz", label "xyz") is fine.
            if lbl_spatial != img_spatial:
                raise ValueError(
                    f"Volume {vol_cfg.name!r}: label spatial axes {lbl_spatial!r} "
                    f"(from {lbl_axes!r}) do not match image spatial axes {img_spatial!r} "
                    f"(from {img_axes!r}). Reading labels whose axis order differs from the "
                    "image is not supported — the label crop would be transposed relative to "
                    "the image with no other symptom. Point label_key at a label group written "
                    f"in {img_spatial!r} order, or rewrite this one transposed on disk.\n"
                    f"  image_key={vol_cfg.image_key!r}\n"
                    f"  label_key={vol_cfg.label_key!r}"
                )

        # Output patch size in image spatial axis order (interpolation target for every scale)
        read_shape = map_patch_size_to_input(
            self.config.patch_size, img_spatial, output_spatial
        )

        # exp_factor converts the stored (microscope) voxel size to the effective (specimen) one.
        exp = vol_cfg.exp_factor

        # exp_factor and a non-trivial outer (multiscale-level) OME-NGFF transform are two
        # different ways of encoding the same expansion-factor correction. If a zarr's outer
        # transform already carries it, applying exp_factor as well applies it twice.
        if exp != 1.0 and (
            any(s != 1.0 for s in image_meta.outer_scale)
            or (label_meta is not None and any(s != 1.0 for s in label_meta.outer_scale))
        ):
            warnings.warn(
                f"Volume {vol_cfg.name!r}: exp_factor={exp} is set in the config, but this "
                "zarr's OME-NGFF metadata already has a non-trivial multiscale-level (outer) "
                "coordinateTransformations scale. If that outer transform was written to store "
                "the expansion factor, applying exp_factor as well will apply it twice.",
                stacklevel=2,
            )

        # Reference frame: finest pyramid level (index 0) absolute effective spatial voxel size.
        finest_spatial_factors = (
            np.array(image_meta.scales[0].scale_factors, dtype=np.float64)[img_sp_idx] / exp
        )

        # Per-level absolute effective spatial voxel sizes (for level selection)
        img_level_voxels: dict[int, np.ndarray] = {
            lvl: np.array(m.scale_factors, dtype=np.float64)[img_sp_idx] / exp
            for lvl, m in image_meta.scales.items()
        }
        lbl_level_voxels: dict[int, np.ndarray] | None = None
        if label_meta is not None and lbl_sp_idx is not None:
            lbl_level_voxels = {
                lvl: np.array(m.scale_factors, dtype=np.float64)[lbl_sp_idx] / exp
                for lvl, m in label_meta.scales.items()
            }

        # Physical origins, for turning an image position into a label position. Converting between
        # the two arrays needs both a scale factor (the voxels differ in size) and an origin offset
        # (the arrays may start at different physical points).
        #
        # Divided by `exp` for the same reason the voxel sizes are: an expansion factor rescales the
        # physical coordinate system, origins included.
        img_translation = (
            np.array(image_meta.scales[0].translation_or_zeros(), dtype=np.float64)[img_sp_idx]
            / exp
        )
        # Per level, for the same reason the labels are: the levels of one pyramid do not share an 
        # origin. Reading a coarse level as though it started where level 0 does displaces the image 
        # patch by (voxel_L - voxel_0) / 2, and drags the label read along with it.
        img_level_translations: dict[int, np.ndarray] = {
            lvl: np.array(m.translation_or_zeros(), dtype=np.float64)[img_sp_idx] / exp
            for lvl, m in image_meta.scales.items()
        }
        lbl_level_translations: dict[int, np.ndarray] | None = None
        if label_meta is not None and lbl_sp_idx is not None:
            # Per level, not once: a pyramid's levels do not share an origin.
            lbl_level_translations = {
                lvl: np.array(m.translation_or_zeros(), dtype=np.float64)[lbl_sp_idx] / exp
                for lvl, m in label_meta.scales.items()
            }

        # Derive smallest safe label dtypes from on-disk dtype
        if label_meta is not None:
            lbl_np_dt, lbl_torch_dt = _label_dtypes(
                label_meta.scales[0].dtype
            )
        else:
            lbl_np_dt, lbl_torch_dt = np.dtype(np.int64), torch.int64
        if vol_cfg.label_fill is not None:
            bounds = np.iinfo(lbl_np_dt)
            if not bounds.min <= vol_cfg.label_fill <= bounds.max:
                raise ValueError(
                    f"Volume {vol_cfg.name!r}: label_fill={vol_cfg.label_fill} does not fit the "
                    f"{lbl_np_dt} its labels are returned in (from the stored "
                    f"{label_meta.scales[0].dtype}), whose range is [{bounds.min}, {bounds.max}]"
                )
        margin = self.config.label_margin or [0] * len(output_spatial)
        label_margin = np.array(
            map_patch_size_to_input(list(margin), img_spatial, output_spatial), dtype=np.int64
        )
        margin_fill = self.config.label_margin_fill
        if label_meta is not None and vol_cfg.label_fill is None and margin_fill is not None:
            bounds = np.iinfo(lbl_np_dt)
            if not bounds.min <= margin_fill <= bounds.max:
                raise ValueError(
                    f"Volume {vol_cfg.name!r}: label_margin_fill={margin_fill} does not fit the "
                    f"{lbl_np_dt} its labels are returned in (from the stored "
                    f"{label_meta.scales[0].dtype}), whose range is [{bounds.min}, {bounds.max}]"
                )

        # bounding_box is specified in output_axes spatial order; reorder it to image storage
        # spatial order so it can be compared against storage-ordered read extents downstream.
        bounding_box = None
        if vol_cfg.bounding_box is not None:
            bb_perm = compute_permutation(output_spatial, img_spatial)
            bounding_box = np.array(
                [vol_cfg.bounding_box[p] for p in bb_perm], dtype=np.float64
            )

        # Build the static (resolution-independent) volume info first.
        vol_info = VolumeInfo(
            config=vol_cfg,
            image_meta=image_meta,
            label_meta=label_meta,
            img_axes=img_axes,
            img_spatial_axes=img_spatial,
            lbl_axes=lbl_axes,
            lbl_spatial_axes=lbl_spatial,
            img_spatial_idx=img_sp_idx,
            lbl_spatial_idx=lbl_sp_idx,
            image_dtype=image_meta.scales[0].dtype,
            finest_voxel_size=finest_spatial_factors,
            img_level_voxels=img_level_voxels,
            lbl_level_voxels=lbl_level_voxels,
            img_translation=img_translation,
            img_level_translations=img_level_translations,
            lbl_level_translations=lbl_level_translations,
            read_shape=read_shape,
            min_center=np.zeros(len(img_sp_idx), dtype=np.int64),
            max_center=np.zeros(len(img_sp_idx), dtype=np.int64),
            bounding_box=bounding_box,
            label_np_dtype=lbl_np_dt,
            label_torch_dtype=lbl_torch_dt,
            label_margin=label_margin,
        )

        sampling_spec = self.config.resolution_sampling_for(vol_cfg)
        if sampling_spec is not None:
            # Sampling mode: resolutions drawn per __getitem__, and each draw's center is bounded
            # by that draw's own window there. Here the coarsest case (the per-axis max upper
            # bound across all ranges) must fit: it is the largest physical extent, so a volume
            # it fits holds every draw. min_center/max_center keep its (narrowest) range.
            vol_info.sampling_spec = sampling_spec
            n_axes = len(output_spatial)
            bound_res = [sampling_spec.max_resolution(n_axes)]
            scale_res = self._resolve_scales(vol_info, bound_res)
        else:
            # Fixed mode: resolve once and cache.
            effective_res = self.config.resolutions_for(vol_cfg)
            scale_res = self._resolve_scales(vol_info, effective_res)
            vol_info.scales = scale_res

        # _center_bounds folds in the volume fit and the strict bounding_box (extent-based).
        min_center, max_center = self._center_bounds(vol_info, scale_res)
        vol_info.min_center = np.ceil(min_center).astype(np.int64)
        vol_info.max_center = np.floor(max_center).astype(np.int64)

        if np.any(vol_info.min_center > vol_info.max_center):
            window = "coarsest sampled resolution" if sampling_spec is not None else "resolutions"
            label_note = ""
            if label_meta is not None:
                img_lo, img_hi = self._center_bounds(replace(vol_info, label_meta=None), scale_res)
                if np.all(np.ceil(img_lo) <= np.floor(img_hi)):
                    label_note = (
                        f" The image on its own admits centres "
                        f"{np.ceil(img_lo).astype(np.int64).tolist()}.."
                        f"{np.floor(img_hi).astype(np.int64).tolist()}, so it is the label "
                        f"({vol_cfg.label_key!r}) the window does not fit: a label array smaller "
                        "than the patch window, or one whose OME-NGFF translation places it "
                        "outside the region the image can offer, leaves nowhere to sample."
                        + (
                            " label_fill lets windows extend past a label crop. "
                            if vol_cfg.label_fill is None else ""
                        )
                    )
            raise ValueError(
                f"Volume {vol_cfg.name!r}: no valid sampling region — the patch window does not "
                f"fit the volume at the requested {window} (patch_size={self.config.patch_size}, "
                f"min_center={vol_info.min_center.tolist()} > "
                f"max_center={vol_info.max_center.tolist()}).{label_note} Use a finer max "
                f"resolution, a smaller patch_size, or a larger volume. This also may happen if exp_factor and the OME-NGFF outer transform both encode the same expansion factor, effectively applying it twice."
            )

        # Reachable stored voxels, measured on the finest level any scale reads. In sampling mode
        # that is the finest draw, measured with its own center range: it reads a finer level and
        # reaches further than the coarsest draw -- otherwise `size` is understated.
        if sampling_spec is not None:
            size_res = self._resolve_scales(
                vol_info, [sampling_spec.min_resolution(len(output_spatial))]
            )
            size_lo, size_hi = self._center_bounds(vol_info, size_res)
            size_lo, size_hi = np.ceil(size_lo), np.floor(size_hi)
        else:
            size_res = scale_res
            size_lo, size_hi = vol_info.min_center, vol_info.max_center
        finest_level = min(size_res.chosen_levels)
        at_finest = [i for i, lv in enumerate(size_res.chosen_levels) if lv == finest_level]
        # Several scales can resolve to one level; take the largest window so `size` does not
        # depend on the order `resolutions` happens to be written in.
        window = np.max([size_res.read_shapes[i] for i in at_finest], axis=0).astype(np.float64)
        rel = size_res.relative_scale_factors[at_finest[0]]
        level_shape = np.array(
            image_meta.scales[finest_level].shape, dtype=np.float64
        )[img_sp_idx]
        reachable = (size_hi - size_lo) / rel + window
        vol_info.size = float(np.prod(np.minimum(reachable, level_shape)))
        return vol_info

    def _resolve_scales(
        self, vol_info: VolumeInfo, resolutions_output_order: list
    ) -> ScaleResolution:
        """Resolve a set of target resolutions (output_axes spatial order) to per-scale pyramid
        reads. Pure function of the volume's static metadata; called once (fixed mode) or per
        sample (sampling mode)."""
        output_spatial = spatial_axes(self.config.output_axes)
        img_spatial = vol_info.img_spatial_axes
        lbl_spatial = vol_info.lbl_spatial_axes
        finest = vol_info.finest_voxel_size
        read_shape_arr = np.array(vol_info.read_shape, dtype=np.float64)
        has_labels = vol_info.label_meta is not None and vol_info.lbl_level_voxels is not None

        resolutions: list[np.ndarray] = []
        chosen_levels: list[int] = []
        relative_scale_factors: list[np.ndarray] = []
        read_shapes: list[np.ndarray] = []
        image_center_offsets: list[np.ndarray] = []
        label_chosen_levels: list[int] | None = [] if has_labels else None
        label_relative_scale_factors: list[np.ndarray] | None = [] if has_labels else None
        label_read_shapes: list[np.ndarray] | None = [] if has_labels else None
        label_center_offsets: list[np.ndarray] | None = [] if has_labels else None

        for target_out in resolutions_output_order:
            img_target = np.array(
                map_patch_size_to_input(list(target_out), img_spatial, output_spatial),
                dtype=np.float64,
            )
            resolutions.append(img_target)
            img_lvl = _select_level_for_resolution(vol_info.img_level_voxels, img_target)
            img_voxel = vol_info.img_level_voxels[img_lvl]
            chosen_levels.append(img_lvl)
            relative_scale_factors.append(img_voxel / finest)
            # Same quantity as label_center_offsets, for the image's own level: the origin
            # difference against the reference frame, in reference-frame units. Identically zero
            # at level 0, so a single-level read is unaffected.
            image_center_offsets.append(
                (vol_info.img_translation - vol_info.img_level_translations[img_lvl]) / finest
            )
            # Storage voxels to read so that, after resampling to read_shape, the output patch
            # has voxel size `target`: read = patch * target / level_voxel.
            read_shapes.append(np.ceil(read_shape_arr * img_target / img_voxel).astype(np.int64))

            if has_labels:
                lbl_target = np.array(
                    map_patch_size_to_input(list(target_out), lbl_spatial, output_spatial),
                    dtype=np.float64,
                )
                lbl_lvl = _select_level_for_resolution(vol_info.lbl_level_voxels, lbl_target)
                lbl_voxel = vol_info.lbl_level_voxels[lbl_lvl]
                lbl_patch = np.array(
                    map_patch_size_to_input(self.config.patch_size, lbl_spatial, output_spatial),
                    dtype=np.float64,
                )
                label_chosen_levels.append(lbl_lvl)
                label_relative_scale_factors.append(lbl_voxel / finest)
                label_read_shapes.append(
                    np.ceil(lbl_patch * lbl_target / lbl_voxel).astype(np.int64)
                )
                # Express the origin difference in finest-image-voxel units
                lbl_translation = (
                    vol_info.lbl_level_translations[lbl_lvl]
                    if vol_info.lbl_level_translations is not None
                    else np.zeros_like(finest)
                )
                label_center_offsets.append(
                    (vol_info.img_translation - lbl_translation) / finest
                )

        return ScaleResolution(
            resolutions=resolutions,
            chosen_levels=chosen_levels,
            relative_scale_factors=relative_scale_factors,
            read_shapes=read_shapes,
            image_center_offsets=image_center_offsets,
            label_chosen_levels=label_chosen_levels,
            label_relative_scale_factors=label_relative_scale_factors,
            label_read_shapes=label_read_shapes,
            label_center_offsets=label_center_offsets,
        )

    def _center_bounds(
        self, vol_info: VolumeInfo, scale_res: ScaleResolution
    ) -> tuple[np.ndarray, np.ndarray]:
        """Valid center coordinate range (spatial dims, level-0 frame) for a ScaleResolution.

        Keeps every scale's (image and label) read extent inside the volume and, when a
        ``bounding_box`` is set, strictly inside that box. The bounding box constrains the read
        *extent* (not just the center), so a centered patch placed at any returned center lies
        fully within the box; the most restrictive (coarsest/largest) scale dominates. A volume
        with ``label_fill`` keeps only its centres on the label array, not its label reads.
        """
        img_sp_idx = vol_info.img_spatial_idx
        finest_spatial_shape = np.array(vol_info.image_meta.scales[0].shape)[img_sp_idx]
        min_center = np.zeros(len(img_sp_idx), dtype=np.float64)
        max_center = finest_spatial_shape.copy().astype(np.float64)

        # bounding_box (image storage spatial order, reference-frame [lo, hi)); None if unset.
        bb = vol_info.bounding_box

        def _apply(
            rel: np.ndarray,
            eff: np.ndarray,
            sp_shape: np.ndarray,
            start: float | np.ndarray = 0.0,
            quantize: np.ndarray | None = None,
            quantize_offset: float | np.ndarray = 0.0,
        ) -> None:
            """Constrain the centre range so this array's read fits inside it.

            `start` is where the array begins in the reference frame, which is zero for the image
            and non-zero for a label declaring a different origin: such a label occupies
            [start, start + sp_shape * rel) rather than [0, sp_shape * rel). Without it the valid
            centre range is computed as though a label crop sat at the image's origin, which
            collapses to an empty range as soon as a bounding_box points at where the crop really is.

            `quantize_offset` goes with `quantize`: the image centre grid is
            {k * quantize - quantize_offset}, not {k * quantize}, once the image level declares an
            origin of its own.

            `quantize` (label calls only) is the *image* scale's relative factor. A label read is
            anchored on the centre of the image window, and that centre is floored onto the image
            level's voxel grid, so it can sit below the sampled centre — by a whole image voxel,
            which is several label voxels when the label pyramid is shallower than the image's.
            Rounding the lower bound up to that grid keeps the anchor inside the label array, so
            the read never has to be clamped back into it. It is a no-op when the bound already
            lands on the grid, which is the case for a label spanning the whole image.

            Only the volume fit shifts. The bounding_box clauses below are already expressed in the
            image's coordinates, so they are independent of where the label array starts.
            """
            nonlocal min_center, max_center
            eff_half = np.floor(eff / 2)
            # Volume fit (centered patch within [start, start + sp_shape) at this level).
            lo_fit = start + rel * eff_half
            if quantize is not None:
                lo_fit = (
                    np.ceil((lo_fit + quantize_offset) / quantize - 1e-9) * quantize
                    - quantize_offset
                )
            min_center = np.maximum(min_center, lo_fit)
            max_center = np.minimum(max_center, start + rel * (sp_shape - eff + eff_half))
            if bb is not None:
                # Strict bbox on the read extent. A centered patch spans (ref frame, worst-case
                # over the floor()/eff//2 quantization) [center - (eff_half + 1)*rel,
                # center + ceil(eff/2)*rel]; keep that inside [bb_lo, bb_hi). The extra voxel is
                # the floor's worst case, so it is kept only where the read's anchor can fall
                # below the center. A read of the store's own voxels (rel 1) on a whole-voxel
                # origin -- and, for a label, anchored on such an image read -- starts at
                # center - eff_half exactly (centers are whole voxels), and the slack would only
                # make a box exactly one window long collapse.
                ceil_half = np.ceil(eff / 2)
                exact = np.isclose(rel, 1.0) & _whole(start)
                if quantize is not None:
                    exact &= np.isclose(quantize, 1.0) & _whole(quantize_offset)
                slack = np.where(exact, 0.0, 1.0)
                min_center = np.maximum(min_center, bb[:, 0] + (eff_half + slack) * rel)
                max_center = np.minimum(max_center, bb[:, 1] - ceil_half * rel)

        for s in range(len(scale_res.resolutions)):
            img_sp_shape = np.array(
                vol_info.image_meta.scales[scale_res.chosen_levels[s]].shape, dtype=np.float64
            )[img_sp_idx]
            # The image array begins at minus its own level's offset, exactly as the label does.
            img_start = (
                -scale_res.image_center_offsets[s]
                if scale_res.image_center_offsets is not None
                else 0.0
            )
            _apply(
                scale_res.relative_scale_factors[s],
                scale_res.read_shapes[s].astype(np.float64),
                img_sp_shape,
                img_start,
            )

            if (
                vol_info.label_meta is not None
                and scale_res.label_relative_scale_factors is not None
                and scale_res.label_chosen_levels is not None
                and scale_res.label_read_shapes is not None
                and vol_info.lbl_spatial_idx is not None
            ):
                lbl_sp_shape = np.array(
                    vol_info.label_meta.scales[scale_res.label_chosen_levels[s]].shape,
                    dtype=np.float64,
                )[vol_info.lbl_spatial_idx]
                # label_center_offsets is (image_origin - label_origin) in reference-frame units,
                # so the label array begins at minus that.
                lbl_start = (
                    -scale_res.label_center_offsets[s]
                    if scale_res.label_center_offsets is not None
                    else 0.0
                )
                # With label_fill the label read may reach past the array -- the part outside is
                # filled -- so only the window's centre has to lie on it. 
                lbl_read = scale_res.label_read_shapes[s].astype(np.float64)
                if vol_info.config.label_fill is not None:
                    lbl_read = np.ones_like(lbl_read)
                _apply(
                    scale_res.label_relative_scale_factors[s],
                    lbl_read,
                    lbl_sp_shape,
                    lbl_start,
                    quantize=scale_res.relative_scale_factors[s],
                    quantize_offset=(
                        scale_res.image_center_offsets[s]
                        if scale_res.image_center_offsets is not None
                        else 0.0
                    ),
                )

        if bb is not None and np.any(np.ceil(min_center) > np.floor(max_center)):
            raise ValueError(
                f"Volume {vol_info.config.name!r}: bounding_box "
                f"{vol_info.config.bounding_box} is too small to contain the requested "
                f"window(s) at patch_size={self.config.patch_size}. Valid center range "
                f"collapsed (min_center={np.ceil(min_center).tolist()} > "
                f"max_center={np.floor(max_center).tolist()})."
            )

        return min_center, max_center

    def _build_sequential_grid(self) -> None:
        """Precompute flat list of (vol_idx, center, grid_index) for sequential sampling.

        center is in the level-0 reference frame (image spatial axis order, matching
        min_center/max_center). grid_index is a tuple of per-axis position indices within the
        grid for that volume, useful for stitching patch predictions back into a full-volume
        output.

        The grid tiles the volume at the first scale's target resolution: the stride is one
        output patch (minus overlap) worth of physical extent, expressed in reference voxels.
        """
        from itertools import product as iproduct

        output_spatial = spatial_axes(self.config.output_axes)
        ov = self.config.overlap
        if isinstance(ov, int):
            ov = [ov] * len(self.config.patch_size)

        for vol_idx, vol_info in enumerate(self._volumes):
            # Map overlap from output_axes spatial order → input (storage) spatial order
            overlap_input = map_patch_size_to_input(
                ov, vol_info.img_spatial_axes, output_spatial
            )

            # Scale-0 output voxel size in reference (level-0) voxels per axis. Sequential mode
            # always uses fixed resolutions (sampling is rejected by config validation).
            assert vol_info.scales is not None
            ref_per_patch_voxel = vol_info.scales.resolutions[0] / vol_info.finest_voxel_size
            stride = (
                (np.array(vol_info.read_shape) - np.array(overlap_input)) * ref_per_patch_voxel
            )

            ranges: list[list[int]] = []
            for i in range(len(vol_info.read_shape)):
                lo = int(vol_info.min_center[i])
                hi = int(vol_info.max_center[i])
                step = max(1, int(round(stride[i])))
                positions = list(range(lo, hi + 1, step))
                if not positions:
                    raise ValueError(
                        f"Volume {vol_info.config.name!r}: no valid center positions "
                        f"along spatial axis {i} (min_center={lo} > max_center={hi}). "
                        f"Volume may be too small for the requested patch_size."
                    )
                if positions[-1] < hi:
                    positions.append(hi)
                ranges.append(positions)

            for grid_idx in iproduct(*[range(len(r)) for r in ranges]):
                center = np.array(
                    [ranges[ax][grid_idx[ax]] for ax in range(len(ranges))]
                )
                self._grid.append((vol_idx, center, grid_idx))

    def _get_worker_id(self) -> int:
        worker_info = torch.utils.data.get_worker_info()
        return worker_info.id if worker_info is not None else 0

    def _get_augment_fn(self):
        """The effective augment_fn: the argument, or the configured factory built per worker.

        The factory call runs once in each worker process (like the tensorstore handles), so
        its return value never crosses a process boundary and may be any callable — a nested
        closure included.
        """
        if self.augment_fn is not None or self.config.augment_fn is None:
            return self.augment_fn
        worker_id = self._get_worker_id()
        if worker_id not in self._worker_augment_fns:
            self._worker_augment_fns[worker_id] = _resolve_augment_fn(self.config.augment_fn)
        return self._worker_augment_fns[worker_id]

    def __getstate__(self):
        # Factory-built augment_fns may be unpicklable closures; workers rebuild their own.
        return {**self.__dict__, "_worker_augment_fns": {}}

    def _get_stores(self) -> dict:
        """Lazily create tensorstore handles for the current worker."""
        # Before the cache: a forked worker inherits the handles the parent opened for worker 0.
        check_not_forked()
        worker_id = self._get_worker_id()
        if worker_id not in self._worker_stores:
            ctx = create_context(self.config.tensorstore_context)
            stores: dict = {}
            for vol_info in self._volumes:
                vol_name = vol_info.config.name
                zarr_path = vol_info.config.path  # a local path or a URL (miao.store.is_url)
                store_fmt = vol_info.config.format
                stores[vol_name] = {"img": {}, "label": {}}

                # Which pyramid levels to open: the union of cached chosen levels in fixed mode,
                # or all levels in sampling mode (any level may be selected per call).
                if vol_info.scales is not None:
                    img_levels = sorted(set(vol_info.scales.chosen_levels))
                    lbl_levels = (
                        sorted(set(vol_info.scales.label_chosen_levels))
                        if vol_info.scales.label_chosen_levels is not None
                        else []
                    )
                else:
                    img_levels = sorted(vol_info.image_meta.scales.keys())
                    lbl_levels = (
                        sorted(vol_info.label_meta.scales.keys())
                        if vol_info.label_meta is not None
                        else []
                    )

                for level in img_levels:
                    img_array_path = join_path(
                        zarr_path,
                        vol_info.config.image_key,
                        vol_info.image_meta.scales[level].path,
                    )
                    stores[vol_name]["img"][level] = open_store(
                        img_array_path, store_fmt, ctx,
                        vol_info.image_meta.scales[level].fixed_index,
                    )

                if vol_info.config.label_key and vol_info.label_meta:
                    for level in lbl_levels:
                        lbl_array_path = join_path(
                            zarr_path,
                            vol_info.config.label_key,
                            vol_info.label_meta.scales[level].path,
                        )
                        stores[vol_name]["label"][level] = open_store(
                            lbl_array_path, store_fmt, ctx,
                            vol_info.label_meta.scales[level].fixed_index,
                        )

            self._worker_stores[worker_id] = stores
        return self._worker_stores[worker_id]

    def __len__(self) -> int:
        if self.config.sampling == "sequential":
            return len(self._grid)
        return self.config.samples_per_epoch

    def _build_img_slices(
        self, origin: np.ndarray, read_shape: np.ndarray, vol_info: VolumeInfo
    ) -> tuple:
        """Build slices for image array: spatial dims get crop, channel gets slice(None)."""
        slices = []
        sp_i = 0
        for dim_i, _ax_char in enumerate(vol_info.img_axes):
            if dim_i in vol_info.img_spatial_idx:
                slices.append(slice(int(origin[sp_i]), int(origin[sp_i] + read_shape[sp_i])))
                sp_i += 1
            else:
                slices.append(slice(None))  # channel dim: take all
        return tuple(slices)

    def _sample_chunk_aligned_center(
        self,
        vol_info: VolumeInfo,
        min_center: np.ndarray | None = None,
        max_center: np.ndarray | None = None,
    ) -> np.ndarray:
        """Sample a random patch center constrained to lie within a single chunk.

        For each spatial axis:
          - If chunk_size >= patch_size: pick a random chunk, then a random
            center within it such that the full patch fits inside one chunk.
          - If chunk_size < patch_size: fall back to unconstrained random.

        `min_center`/`max_center` is the sample's valid center range: a resolution draw's own,
        or by default the volume's. Returns center array in image spatial axis order.
        """
        if min_center is None:
            min_center, max_center = vol_info.min_center, vol_info.max_center
        # Level 0 is the finest pyramid level and the frame center coordinates live in.
        full_chunks = vol_info.image_meta.scales[0].chunks
        spatial_chunks = [full_chunks[i] for i in vol_info.img_spatial_idx]

        center = np.empty(len(vol_info.img_spatial_idx), dtype=np.int64)

        for ax in range(len(vol_info.img_spatial_idx)):
            chunk_sz = spatial_chunks[ax]
            patch_sz = vol_info.read_shape[ax]
            lo = int(min_center[ax])
            hi = int(max_center[ax])

            if chunk_sz < patch_sz:
                center[ax] = np.random.randint(lo, hi + 1)
                continue

            half = patch_sz // 2
            spatial_extent = vol_info.image_meta.scales[0].shape[
                vol_info.img_spatial_idx[ax]
            ]
            n_chunks = int(np.ceil(spatial_extent / chunk_sz))

            valid_chunks: list[tuple[int, int]] = []
            for ci in range(n_chunks):
                chunk_start = ci * chunk_sz
                # Valid center range within this chunk (patch fits entirely):
                c_lo = chunk_start + half
                c_hi = chunk_start + chunk_sz - patch_sz + half
                if c_hi < c_lo:
                    continue
                # Clamp to volume's valid center range
                c_lo = max(c_lo, lo)
                c_hi = min(c_hi, hi)
                if c_lo <= c_hi:
                    valid_chunks.append((c_lo, c_hi))

            if not valid_chunks:
                center[ax] = np.random.randint(lo, hi + 1)
                continue

            # Weight chunks by valid range width for uniform spatial coverage
            widths = np.array(
                [c_hi - c_lo + 1 for c_lo, c_hi in valid_chunks], dtype=np.float64
            )
            probs = widths / widths.sum()
            chunk_idx = np.random.choice(len(valid_chunks), p=probs)
            c_lo, c_hi = valid_chunks[chunk_idx]
            center[ax] = np.random.randint(c_lo, c_hi + 1)

        return center

    def __getitem__(self, idx: int) -> dict:
        stores = self._get_stores()

        # Pick volume (and center in sequential mode) based on sampling strategy
        grid_index: tuple | None = None
        if self.config.sampling == "sequential":
            vol_idx, center, grid_index = self._grid[idx]
        else:
            vol_idx = np.random.choice(len(self._volumes), p=self._probabilities)
        vol_info = self._volumes[vol_idx]
        vol_stores = stores[vol_info.config.name]
        output_spatial = spatial_axes(self.config.output_axes)
        spatial_perm = compute_permutation(vol_info.img_spatial_axes, output_spatial)

        # Per-scale reads: cached (fixed resolutions) or freshly drawn (resolution sampling). A
        # drawn set gets its own center range: a fine draw's smaller window can sit nearer the
        # edges than the coarsest draw's, whose range is the one stored at construction.
        min_center, max_center = vol_info.min_center, vol_info.max_center
        if vol_info.scales is not None:
            scales = vol_info.scales
        else:
            sampled = _sample_resolutions(
                vol_info.sampling_spec, len(output_spatial), np.random
            )
            scales = self._resolve_scales(vol_info, sampled)
            lo, hi = self._center_bounds(vol_info, scales)
            min_center, max_center = np.ceil(lo).astype(np.int64), np.floor(hi).astype(np.int64)

        # Determine image intermediate axes after stacking: "l" + img_axes
        # Handle channel mismatch:
        #   - img has c, output doesn't: squeeze c before stacking
        #   - img lacks c, output has c: unsqueeze c after stacking
        #   - both have or neither has c: direct permute
        has_img_channel = "c" in vol_info.img_axes
        wants_channel = "c" in self.config.output_axes
        squeeze_channel = has_img_channel and not wants_channel
        add_channel = not has_img_channel and wants_channel

        if squeeze_channel:
            img_intermediate = "l" + vol_info.img_spatial_axes
        else:
            img_intermediate = "l" + vol_info.img_axes

        # If we need to add a channel dim, we'll unsqueeze after stacking
        # and insert 'c' into the intermediate string at the end
        if add_channel:
            img_intermediate_for_perm = img_intermediate + "c"
        else:
            img_intermediate_for_perm = img_intermediate
        img_perm = compute_permutation(img_intermediate_for_perm, self.config.output_axes)

        # Label intermediate/output handling:
        # - labels are returned without channel axis
        # - if label storage has 'c', squeeze it before stacking/permuting
        lbl_output_axes = self.config.output_axes.replace("c", "")
        has_lbl_channel = vol_info.lbl_axes is not None and "c" in vol_info.lbl_axes
        if vol_info.lbl_axes is not None:
            if has_lbl_channel:
                lbl_intermediate = "l" + spatial_axes(vol_info.lbl_axes)
            else:
                lbl_intermediate = "l" + vol_info.lbl_axes
            lbl_perm = compute_permutation(lbl_intermediate, lbl_output_axes)

        # Pick center coordinate (random mode only; sequential already set center above)
        if self.config.sampling == "random":
            if self.config.chunk_aligned:
                center = self._sample_chunk_aligned_center(vol_info, min_center, max_center)
            else:
                center = np.array(
                    [np.random.randint(lo, hi + 1) for lo, hi in zip(min_center, max_center)]
                )

        read_shape = np.array(vol_info.read_shape)
        target_size = tuple(int(s) for s in read_shape)  # interpolation target
        img_crops: list[np.ndarray] = []
        label_crops: list[np.ndarray] = []
        bboxes: list[np.ndarray] = []

        # When sample_windows samples a coarser scale's origin off-center, constrain its read
        # extent to the bounding_box (reference / level-0 voxels) so every window stays strictly
        # inside the box. Without a bounding_box, covering + volume bounds apply, plus — added per
        # scale below — the extent of the label array. The box is a hard constraint here;
        # _center_bounds guarantees a feasible origin exists.
        sample_roi_lo: np.ndarray | None = None
        sample_roi_hi_excl: np.ndarray | None = None
        n_scales = len(scales.resolutions)
        if self.config.sample_windows and n_scales > 1 and vol_info.bounding_box is not None:
            bb = vol_info.bounding_box  # image storage spatial order, reference-frame [lo, hi)
            sample_roi_lo = bb[:, 0]
            sample_roi_hi_excl = bb[:, 1]

        # Phase 1: Compute slices and issue all reads concurrently via ts.Batch
        img_futures: list[ts.Future] = []
        lbl_futures: list[ts.Future | None] = []
        # Per scale, for a label read that reaches past the label array (label_fill, label_margin):
        # where the part read sits in the full read, and the full read's shape. None for a read
        # inside it.
        lbl_pads: list[tuple[np.ndarray, np.ndarray] | None] = []
        # Per scale and spatial axis, the stored voxel each output voxel takes, relative to the
        # start of the full read (`_nearest_exact_lookup`). None without labels.
        lbl_lookups: list[list[np.ndarray] | None] = []

        # Whether this sample reads labels at all; needed before the per-scale label block below
        # because the label extent also constrains where a sample_windows window may be placed.
        reads_labels = bool(
            vol_info.config.label_key
            and vol_info.label_meta is not None
            and vol_info.lbl_axes is not None
            and vol_info.lbl_spatial_idx is not None
            and scales.label_chosen_levels is not None
            and scales.label_relative_scale_factors is not None
            and scales.label_read_shapes is not None
        )

        prev_origin: np.ndarray | None = None
        prev_eff_shape: np.ndarray | None = None
        prev_rel: np.ndarray | None = None
        prev_offset: np.ndarray | None = None

        with ts.Batch() as batch:
            for s in range(n_scales):
                level = scales.chosen_levels[s]
                rel_factors = scales.relative_scale_factors[s]
                eff_shape = scales.read_shapes[s]
                eff_half = eff_shape // 2
                # Origin difference between this image level and the reference frame, in
                # reference-frame units: reference coordinate r is index (r + img_offset) /
                # rel_factors here, and index i is reference coordinate i * rel_factors -
                # img_offset. Zero unless the pyramid gives its levels separate origins.
                img_offset = (
                    scales.image_center_offsets[s]
                    if scales.image_center_offsets is not None
                    else np.zeros_like(rel_factors)
                )

                if self.config.sample_windows and s > 0:
                    assert (
                        prev_origin is not None
                        and prev_eff_shape is not None
                        and prev_rel is not None
                        and prev_offset is not None
                    )
                    if not np.all(rel_factors + 1e-9 >= prev_rel):
                        raise AssertionError(
                            "sample_windows requires `resolutions` ordered from higher resolution "
                            "to lower (non-decreasing relative_scale_factors per axis). "
                            f"At scale index {s - 1} -> {s}, prev_rel={prev_rel.tolist()} but "
                            f"current rel={rel_factors.tolist()}."
                        )
                    fine_lo = prev_origin.astype(np.float64) * prev_rel - prev_offset
                    fine_hi = (
                        prev_origin + prev_eff_shape
                    ).astype(np.float64) * prev_rel - prev_offset
                    img_sp_shape = np.array(
                        vol_info.image_meta.scales[level].shape, dtype=np.int64
                    )[vol_info.img_spatial_idx]
                    max_origin = img_sp_shape - eff_shape
                    roi_lo, roi_hi = sample_roi_lo, sample_roi_hi_excl
                    if reads_labels:
                        # Also keep the window over the labelled region, so the label read that
                        # follows it does not have to be clamped back into the label array.
                        roi_lbl_start = (
                            -scales.label_center_offsets[s]
                            if scales.label_center_offsets is not None
                            else np.zeros_like(rel_factors)
                        )
                        roi_lbl_shape = np.array(
                            vol_info.label_meta.scales[scales.label_chosen_levels[s]].shape,
                            dtype=np.float64,
                        )[vol_info.lbl_spatial_idx]
                        # With label_fill only the window's centre must lie on the label array
                        lbl_roi_read = scales.label_read_shapes[s].astype(np.float64)
                        if vol_info.config.label_fill is not None:
                            lbl_roi_read = np.ones_like(lbl_roi_read)
                        lbl_roi_lo, lbl_roi_hi = _label_window_roi(
                            roi_lbl_start,
                            roi_lbl_shape,
                            lbl_roi_read,
                            scales.label_relative_scale_factors[s],
                            eff_shape.astype(np.float64),
                            rel_factors,
                        )
                        roi_lo = lbl_roi_lo if roi_lo is None else np.maximum(roi_lo, lbl_roi_lo)
                        roi_hi = lbl_roi_hi if roi_hi is None else np.minimum(roi_hi, lbl_roi_hi)
                    origin = _random_patch_origin_covering_fine_extent(
                        fine_lo,
                        fine_hi,
                        rel_factors,
                        eff_shape,
                        max_origin,
                        offset_curr=img_offset,
                        fine_roi_lo=roi_lo,
                        fine_roi_hi_excl=roi_hi,
                    )
                else:
                    center_at_level = np.floor(
                        (center + img_offset) / rel_factors
                    ).astype(np.int64)
                    origin = center_at_level - eff_half
                    # Clamp into the valid range: per-level floor() rounding can nudge the origin
                    # a voxel out of bounds.
                    img_sp_shape = np.array(
                        vol_info.image_meta.scales[level].shape, dtype=np.int64
                    )[vol_info.img_spatial_idx]
                    origin = np.clip(origin, 0, img_sp_shape - eff_shape)

                prev_origin = origin
                prev_eff_shape = np.asarray(eff_shape, dtype=np.int64).copy()
                prev_rel = rel_factors.astype(np.float64).copy()
                prev_offset = np.asarray(img_offset, dtype=np.float64).copy()

                voxel_size = vol_info.finest_voxel_size
                phys_min = (
                    (origin * rel_factors - img_offset) * voxel_size
                ).astype(np.float64)
                phys_max = (
                    ((origin + eff_shape) * rel_factors - img_offset) * voxel_size
                ).astype(np.float64)
                bbox = np.stack(
                    [phys_min[list(spatial_perm)], phys_max[list(spatial_perm)]]
                )
                bboxes.append(bbox)

                img_slices = self._build_img_slices(origin, eff_shape, vol_info)
                img_futures.append(vol_stores["img"][level][img_slices].read(batch=batch))

                if reads_labels:
                    lbl_level = scales.label_chosen_levels[s]
                    lbl_rel_factors = scales.label_relative_scale_factors[s]
                    lbl_eff_shape = scales.label_read_shapes[s]
                    lbl_eff_half = lbl_eff_shape // 2
                    # Origin difference between the image and this label level, in the same
                    # finest-image-voxel units as the center
                    lbl_offset = (
                        scales.label_center_offsets[s]
                        if scales.label_center_offsets is not None
                        else 0.0
                    )
                    # Anchor the label on the image window that was actually read, not on the
                    # requested centre. `origin` is a whole number of voxels *at this level*, so
                    # at a coarser level it sits up to one level-voxel off `center` (and the clip
                    # above can move it further); anchoring on `center` instead lets the label
                    # describe a region the paired image patch does not show.
                    center_fine = (
                        origin.astype(np.float64) + eff_half.astype(np.float64)
                    ) * rel_factors - img_offset
                    # Nearest, not floor. The label index is generally fractional and flooring always
                    # moves it toward the origin, which is a systematic bias of up to a whole voxel.
                    # Rounding leaves at most half. Use floor(x + 0.5) rather than np.round, because
                    # np.round breaks ties to even and that would make the exact-half case depend on
                    # the parity of the index.
                    lbl_center = np.floor(
                        (center_fine + lbl_offset) / lbl_rel_factors + 0.5
                    ).astype(np.int64)
                    lbl_origin = lbl_center - lbl_eff_half
                    lbl_sp_shape = np.array(
                        vol_info.label_meta.scales[lbl_level].shape, dtype=np.int64
                    )[vol_info.lbl_spatial_idx]
                    if vol_info.config.label_fill is None:
                        # Clamp into the label volume (same per-level rounding concern as the
                        # image).
                        lbl_origin = np.clip(lbl_origin, 0, lbl_sp_shape - lbl_eff_shape)
                    # For each axis, look up which stored voxel each output voxel takes (margin
                    # included), relative to the window's read. Read the box these voxels span.
                    lookup = [
                        _nearest_exact_lookup(int(n), int(p), int(m))
                        for n, p, m in zip(lbl_eff_shape, target_size, vol_info.label_margin)
                    ]
                    box_lo = lbl_origin + np.array([index[0] for index in lookup])
                    box_hi = lbl_origin + np.array([index[-1] + 1 for index in lookup])
                    lbl_lookups.append([index - index[0] for index in lookup])
                    # The box can reach past the label array, with label_fill or because of the
                    # margin. Then only the part on the array is read, and Phase 2 places it inside
                    # a box-shaped block of the fill value.
                    read_lo = np.clip(box_lo, 0, lbl_sp_shape)
                    read_hi = np.clip(box_hi, 0, lbl_sp_shape)
                    inside = np.array_equal(read_lo, box_lo) and np.array_equal(read_hi, box_hi)
                    lbl_pads.append(None if inside else (read_lo - box_lo, box_hi - box_lo))
                    # Build label slices from label axes metadata:
                    # spatial dims get cropped; non-spatial dims (e.g. channel) take all.
                    lbl_slices = []
                    sp_i = 0
                    for dim_i, _ax_char in enumerate(vol_info.lbl_axes):
                        if dim_i in vol_info.lbl_spatial_idx:
                            lbl_slices.append(slice(int(read_lo[sp_i]), int(read_hi[sp_i])))
                            sp_i += 1
                        else:
                            lbl_slices.append(slice(None))
                    lbl_futures.append(vol_stores["label"][lbl_level][tuple(lbl_slices)].read(batch=batch))
                else:
                    lbl_futures.append(None)
                    lbl_pads.append(None)
                    lbl_lookups.append(None)

        # Phase 2: Collect results (the reads were issued when the batch exited)
        for img_future, lbl_future, lbl_pad, lbl_lookup in zip(
            img_futures, lbl_futures, lbl_pads, lbl_lookups
        ):
            patch = np.asarray(_result(img_future, vol_info.config))
            if has_img_channel and not wants_channel:
                c_idx = vol_info.img_axes.index("c")
                patch = np.squeeze(patch, axis=c_idx)

            # Resample the storage read to the output patch_size (downsample or upsample).
            has_channel_in_patch = has_img_channel and not squeeze_channel
            if has_channel_in_patch:
                sp_shape = tuple(patch.shape[i] for i in vol_info.img_spatial_idx)
            else:
                sp_shape = tuple(patch.shape)

            if sp_shape != target_size and self.config.defer_image_ops:
                # Left at its stored shape and dtype for `finish_images` to resample on device.
                # Nothing else in this loop touches the image, so the crop simply passes through.
                pass
            elif sp_shape != target_size:
                patch_t = torch.from_numpy(patch).float()
                if has_channel_in_patch:
                    # Rearrange to (C, spatial...) so F.interpolate sees (N,C,D,H,W)
                    c_pos = vol_info.img_axes.index("c")
                    perm = [c_pos] + list(vol_info.img_spatial_idx)
                    inv_perm = [0] * len(perm)
                    for i, p in enumerate(perm):
                        inv_perm[p] = i
                    patch_t = patch_t.permute(perm)
                    patch_t = F.interpolate(
                        patch_t.unsqueeze(0),
                        size=target_size, mode="trilinear", align_corners=False,
                    ).squeeze(0)
                    patch_t = patch_t.permute(inv_perm)
                else:
                    # Spatial only — add batch + channel dims
                    patch_t = F.interpolate(
                        patch_t.unsqueeze(0).unsqueeze(0),
                        size=target_size, mode="trilinear", align_corners=False,
                    ).squeeze(0).squeeze(0)
                patch = patch_t.numpy()

            img_crops.append(patch)

            if lbl_future is not None:
                lbl = np.asarray(_result(lbl_future, vol_info.config))

                if has_lbl_channel and vol_info.lbl_axes is not None:
                    c_idx = vol_info.lbl_axes.index("c")
                    lbl = np.squeeze(lbl, axis=c_idx)

                if lbl_pad is not None:
                    # A read that reached past the label array: its part on the array goes back
                    # where it was cut from, everything else is the fill. In the returned label
                    # type, which a negative fill fits and the stored (e.g. uint8) type may not.
                    offset, full_shape = lbl_pad
                    fill = (
                        vol_info.config.label_fill
                        if vol_info.config.label_fill is not None
                        else self.config.label_margin_fill
                    )
                    filled = np.full(
                        tuple(int(n) for n in full_shape), fill, dtype=vol_info.label_np_dtype
                    )
                    filled[tuple(
                        slice(int(o), int(o) + n) for o, n in zip(offset, lbl.shape)
                    )] = lbl
                    lbl = filled

                # Resample labels with nearest-neighbor (the stored voxel under each output voxel's
                # center) by looking the stored ids up, one spatial axis at a time: interpolating
                # them would round them through float32, which merges ids beyond 2**24
                # (connectomics segment ids are ~1e17). The lookup includes the margin, on the
                # window's own grid. An axis read at the target size with no margin is left alone.
                for axis, index in enumerate(lbl_lookup):
                    if len(index) != lbl.shape[axis] or index[-1] != len(index) - 1:
                        lbl = np.take(lbl, index, axis=axis)
                label_crops.append(lbl.astype(vol_info.label_np_dtype, copy=False))

        from miao.config import IMAGE_DTYPE_MAP
        _img_dtype = IMAGE_DTYPE_MAP[self.config.image_dtype]

        deferred: dict | None = None
        if self.config.defer_image_ops:
            # Per level, not stacked: the levels still have their stored shapes, and stacking is
            # exactly what resampling makes possible. `finish_images` resamples each to
            # `target_size` and then repeats the steps below verbatim.
            img_tensor = [torch.from_numpy(np.ascontiguousarray(c)) for c in img_crops]
            deferred = {
                "target_size": list(target_size),
                "img_perm": list(img_perm),
                "add_channel": add_channel,
                "has_channel": has_img_channel and not squeeze_channel,
                "channel_pos": vol_info.img_axes.index("c") if "c" in vol_info.img_axes else -1,
                # Indices into the crop the worker actually hands over, not into the stored
                # axes: when the channel is squeezed off above, the crop is spatial-only and
                # `img_spatial_idx` (an index into `img_axes`) points past its last axis. The
                # label path shifts the same indices for the same reason.
                "spatial_idx": (
                    list(range(len(vol_info.img_spatial_idx)))
                    if squeeze_channel
                    else list(vol_info.img_spatial_idx)
                ),
                "image_dtype": self.config.image_dtype,
                "normalize": bool(vol_info.config.normalize),
                # -inf as "unset": None does not survive the default collate, and no real
                # normalization bound is infinite.
                "normalize_min": float(
                    vol_info.config.normalize_min
                    if vol_info.config.normalize_min is not None
                    else float("-inf")
                ),
                "normalize_max": float(
                    vol_info.config.normalize_max
                    if vol_info.config.normalize_max is not None
                    else float("-inf")
                ),
                "normalize_clip": bool(vol_info.config.normalize_clip),
                "integer_source": bool(np.issubdtype(vol_info.image_dtype, np.integer)),
                "source_max": float(
                    np.iinfo(vol_info.image_dtype).max
                    if np.issubdtype(vol_info.image_dtype, np.integer)
                    else 0.0
                ),
                "patch_normalize": bool(vol_info.config.patch_normalize),
                "l_dim": self.config.output_axes.index("l"),
                "ref_level": _coarsest_scale_index(scales.resolutions),
            }
        else:
            # Stack across levels → (L, *storage_axes), then permute to output_axes
            img_stacked = torch.from_numpy(np.stack(img_crops))
            if add_channel:
                img_stacked = img_stacked.unsqueeze(-1)  # add singleton C at end
            img_tensor = img_stacked.permute(img_perm).to(_img_dtype)
            img_tensor = _normalize_image_tensor(
                img_tensor,
                normalize=vol_info.config.normalize,
                normalize_min=vol_info.config.normalize_min,
                normalize_max=vol_info.config.normalize_max,
                image_dtype=vol_info.image_dtype,
                clip=vol_info.config.normalize_clip,
            )
            if vol_info.config.patch_normalize:
                img_tensor = _patch_normalize_image_tensor(
                    img_tensor,
                    l_dim=self.config.output_axes.index("l"),
                    ref_level=_coarsest_scale_index(scales.resolutions),
                )
        if label_crops:
            label_tensor = torch.from_numpy(np.stack(label_crops)).permute(lbl_perm).to(vol_info.label_torch_dtype)
        else:
            # Keep output collate-friendly for default PyTorch DataLoader.
            label_tensor = torch.empty(0, dtype=vol_info.label_torch_dtype)

        # Stack bboxes: (L, 2, Nd_spatial) in output spatial order, physical units
        bbox_arr = np.stack(bboxes)
        if self.config.bbox_mode == "relative":
            # Make relative to the center of the finest-level crop
            finest_center = (bbox_arr[0, 0] + bbox_arr[0, 1]) / 2.0
            bbox_arr = bbox_arr - finest_center
        bbox_tensor = torch.from_numpy(bbox_arr).float()

        # Per-level physical pixel size: (L, Nd_spatial) in output spatial order,
        # matching `bbox`. `scales.resolutions` is in image storage spatial order,
        # so reorder with `spatial_perm` (as bbox does). Recomputed per sample, so
        # this reflects the actually-drawn resolutions in sampling mode.
        pixel_size_arr = np.stack(
            [np.asarray(res, dtype=np.float64)[list(spatial_perm)] for res in scales.resolutions]
        )
        pixel_size_tensor = torch.from_numpy(pixel_size_arr).float()

        # `center`, `scales.resolutions`, and `grid_index` are all in image storage spatial order;
        # reorder each to output_axes spatial order (via `spatial_perm`, as bbox/pixel_size do) so
        # every spatial field in `meta` is reported in output_axes order.
        coordinate_out = center[list(spatial_perm)].tolist()
        resolutions_out = [
            np.asarray(res, dtype=np.float64)[list(spatial_perm)].tolist()
            for res in scales.resolutions
        ]
        grid_index_out = (
            tuple(int(grid_index[p]) for p in spatial_perm)
            if grid_index is not None
            else None
        )

        x = {
            "img": img_tensor,
            "label": label_tensor,
            "bbox": bbox_tensor,
            "pixel_size": pixel_size_tensor,
            "meta": {
                "volume": vol_info.config.name,
                "coordinate": coordinate_out,
                "resolutions": resolutions_out,
                "source_levels": scales.chosen_levels,
                # grid_index only present in sequential mode; None breaks DataLoader collation
                **({"grid_index": grid_index_out} if grid_index_out is not None else {}),
            },
            **({"deferred": deferred} if deferred is not None else {}),
        }

        augment_fn = self._get_augment_fn()
        if augment_fn:
            x = augment_fn(x)
            assert isinstance(x, dict) and "img" in x, (
                f"augment_fn must return the sample dict, got {type(x).__name__}. If "
                "config.augment_fn is a bare dotted path, it must name a ready "
                "augment_fn(sample) -> sample — factories need the {factory, kwargs} mapping."
            )

        return x


# --------------------------------------------------------------------------------------------
# Deferred image ops: `MiaoConfig.defer_image_ops`
#
# The pair below is the other half of that flag. They exist here, beside the code they replace,
# because they have to stay in step with it: `finish_images` performs the same resample, cast,
# normalization and patch normalization that `__getitem__` would have, in the same order, and a
# change to one that is not mirrored in the other is a silent difference in what a model trains
# on. `tests/test_defer_image_ops.py` pins them equal.
# --------------------------------------------------------------------------------------------


def collate_deferred(samples: list[dict]) -> dict:
    """Collate samples whose images are still at their stored shapes.

    The default collate cannot be used, and the reason is the point of the flag: two samples come
    from different volumes, so their crops have different read shapes until something resamples
    them. Images and their `deferred` descriptors are therefore kept as lists, in sample order,
    and everything else goes through the default collate unchanged.
    """
    from torch.utils.data import default_collate

    if not samples:
        raise ValueError("collate_deferred received an empty batch")
    if "deferred" not in samples[0]:
        raise KeyError(
            "collate_deferred expects samples produced with defer_image_ops=True; this batch "
            "carries no 'deferred' key. Use the default collate, or set defer_image_ops."
        )
    rest = [{k: v for k, v in s.items() if k not in ("img", "deferred")} for s in samples]
    batch = default_collate(rest)
    batch["img"] = [s["img"] for s in samples]
    batch["deferred"] = [s["deferred"] for s in samples]
    return batch


def finish_images(batch: dict, device: "torch.device | str" = "cpu") -> dict:
    """Resample and normalize a `collate_deferred` batch, returning the standard stacked image.

    Equivalent to what `VolumeDataset.__getitem__` does with `defer_image_ops=False`, moved to
    whichever device is asked for. The returned batch has the same `img` a default-collated batch
    would: `(B, *output_axes)` in `image_dtype`, normalized.

    Per sample rather than over the whole batch, since read shape, axis permutation and
    normalization policy are all properties of the volume a sample was drawn from, and a batch
    spans volumes. The expensive part is the interpolation, which runs on `device` either way.
    """
    from miao.config import IMAGE_DTYPE_MAP

    if "deferred" not in batch:
        return batch
    out_dtype = None
    finished: list[torch.Tensor] = []
    for crops, spec in zip(batch["img"], batch["deferred"], strict=True):
        target = tuple(int(s) for s in spec["target_size"])
        levels: list[torch.Tensor] = []
        for crop in crops:
            crop = crop.to(device, non_blocking=True)
            spatial = tuple(int(crop.shape[i]) for i in spec["spatial_idx"])
            if spatial != target:
                work = crop.float()
                if spec["has_channel"]:
                    perm = [int(spec["channel_pos"])] + [int(i) for i in spec["spatial_idx"]]
                    inverse = [0] * len(perm)
                    for position, axis in enumerate(perm):
                        inverse[axis] = position
                    work = F.interpolate(
                        work.permute(perm).unsqueeze(0),
                        size=target, mode="trilinear", align_corners=False,
                    ).squeeze(0).permute(inverse)
                else:
                    work = F.interpolate(
                        work.unsqueeze(0).unsqueeze(0),
                        size=target, mode="trilinear", align_corners=False,
                    ).squeeze(0).squeeze(0)
                crop = work
            levels.append(crop)

        stacked = torch.stack(levels)
        if spec["add_channel"]:
            stacked = stacked.unsqueeze(-1)
        out_dtype = IMAGE_DTYPE_MAP[spec["image_dtype"]]
        image = stacked.permute([int(p) for p in spec["img_perm"]]).to(out_dtype)

        if spec["normalize"]:
            low, high = float(spec["normalize_min"]), float(spec["normalize_max"])
            if low != float("-inf") and high != float("-inf"):
                if spec["normalize_clip"]:
                    image = image.clamp(low, high)
                image = (image - low) / (high - low)
            elif spec["integer_source"]:
                image = image / float(spec["source_max"])
        if spec["patch_normalize"]:
            image = _patch_normalize_image_tensor(
                image, l_dim=int(spec["l_dim"]), ref_level=int(spec["ref_level"])
            )
        finished.append(image)

    out = {k: v for k, v in batch.items() if k != "deferred"}
    out["img"] = torch.stack(finished).to(out_dtype)
    return out
