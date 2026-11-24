"""YAML config loading and pydantic validation."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

if TYPE_CHECKING:
    import torch

VALID_IMAGE_DTYPES = {"float32", "bfloat16", "float16"}


def __getattr__(name: str):
    if name == "IMAGE_DTYPE_MAP":
        import torch

        # Mapping from config string to torch dtype for image tensors.
        return {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

class ResolutionSampling(BaseModel):
    """Spec for randomly sampling output resolutions per __getitem__ call.

    An alternative to a fixed `resolutions` list. Resolutions are drawn from one or more ranges
    (physical voxel size, same unit as the zarr's OME coordinateTransformations — e.g. nm), then
    sorted fine-to-coarse. The drawn resolutions are reported in meta["resolutions"].

    `ranges` is a list of `[min, max]` pairs. Each bound is either a per-spatial-axis list
    (output_axes spatial order, like patch_size) or a single-element list `[v]`, which is
    isotropic — the value is broadcast to all axes. Examples::

        ranges: [[[1, 1, 1], [4, 4, 4]]]          # one range, 1 -> 4 per axis
        ranges: [[[1], [4]]]                       # same, isotropic shorthand
        ranges: [[[1, 1, 1], [2, 2, 2]], [[4, 4, 4], [8, 8, 8]]]   # two ranges

    `n_scales` is the number of scales to draw from each range, either a list (one entry per
    range) or a scalar applied to every range. The total number of scales (the stacked 'l'
    dimension) is the sum.
    """

    # Reject unknown keys so typos and removed fields fail loudly.
    model_config = ConfigDict(extra="forbid")

    # Sampling strategy. Only "log_uniform" is implemented; the dataset dispatches through a
    # registry, so additional strategies (e.g. gaussian) can be added without schema changes.
    strategy: Literal["log_uniform"] = "log_uniform"
    # [[min, max], ...] — each bound is a per-axis list or single-element (isotropic) list.
    ranges: list[list[list[float]]]
    # Scales to draw per range: a scalar (same for all ranges) or a list (one per range).
    n_scales: Union[int, list[int]] = 1
    sort: bool = True  # sort the sampled scales fine-to-coarse

    def n_scales_per_range(self) -> list[int]:
        """Number of scales to draw from each range."""
        if isinstance(self.n_scales, int):
            return [self.n_scales] * len(self.ranges)
        return list(self.n_scales)

    def total_n_scales(self) -> int:
        """Total number of scales (the stacked 'l' dimension)."""
        return sum(self.n_scales_per_range())

    @staticmethod
    def range_is_isotropic(rng: list[list[float]]) -> bool:
        """A range is isotropic when its bounds are given as single values."""
        return len(rng[0]) == 1

    def max_resolution(self, n_axes: int) -> list[float]:
        """Per-axis coarsest (largest) upper bound across all ranges (output spatial order)."""
        out = [0.0] * n_axes
        for _lo, hi in self.ranges:
            hi_axes = hi * n_axes if len(hi) == 1 else hi
            out = [max(out[i], hi_axes[i]) for i in range(n_axes)]
        return out

    def min_resolution(self, n_axes: int) -> list[float]:
        """Per-axis finest (smallest) lower bound across all ranges (output spatial order)."""
        out = [float("inf")] * n_axes
        for lo, _hi in self.ranges:
            lo_axes = lo * n_axes if len(lo) == 1 else lo
            out = [min(out[i], lo_axes[i]) for i in range(n_axes)]
        return out


def _fixed_indices(name: str, spec: Union[int, list[int], str]) -> list[int]:
    """Indices a fixed_axes value selects: an int, a list of ints, or "start:stop[:step]"."""
    if isinstance(spec, str):
        try:
            parts = [int(p) for p in spec.split(":")]
        except ValueError:
            parts = []
        if len(parts) not in (2, 3):
            raise ValueError(
                f"fixed_axes {name}={spec!r}: a string must be a 'start:stop[:step]' range"
            )
        indices = list(range(*parts))
    else:
        indices = [spec] if isinstance(spec, int) else list(spec)
    if not indices:
        raise ValueError(f"fixed_axes {name}={spec!r} selects no index")
    if min(indices) < 0:
        raise ValueError(f"fixed_axes index must be >= 0, got {name}={spec!r}")
    if len(set(indices)) != len(indices):
        raise ValueError(f"fixed_axes {name}={spec!r} repeats an index")
    return indices


class VolumeConfig(BaseModel):
    """Configuration for a single volume: OME-NGFF zarr, N5 or Neuroglancer precomputed."""

    # Reject unknown keys so typos and removed fields (e.g. the old aug_rot) fail loudly.
    model_config = ConfigDict(extra="forbid")

    name: str
    path: str
    image_key: str
    # How the volume is stored. "precomputed" is Neuroglancer precomputed. For "n5" and
    # "precomputed", `path` may be a URL such as gs://bucket/dir instead of a local path.
    format: Literal["zarr2", "zarr3", "n5", "precomputed"]
    # Optional per-volume override of the global MiaoConfig.resolutions. Each inner list is the
    # desired output voxel size per spatial axis (physical units, same unit as the zarr's OME
    # coordinateTransformations scale), in output_axes spatial order — like patch_size.
    resolutions: Optional[list[list[float]]] = None
    # Optional per-volume override of the global MiaoConfig.resolution_sampling.
    resolution_sampling: Optional[ResolutionSampling] = None
    # Divides the voxel sizes read from the zarr's OME coordinateTransformations. Applied to the image and label pyramids
    # alike, before any level selection or resampling. Leave at 1.0 for unexpanded data.
    exp_factor: float = 1.0
    label_key: Optional[str] = None
    # The label value given to the voxels of a window that fall outside the label array. Unset (the
    # default), every window lies inside the label array, so a label crop smaller than the window
    # cannot be sampled at all. Set -- to a value the loss ignores, such as -1 -- a window may reach
    # past the crop, its image taken from the surrounding volume within `bounding_box`, as long as
    # its centre lies on the label array; the part of its label read outside the array takes this
    # value. It must fit the integer type labels are returned in (int16 for a uint8 label array).
    label_fill: Optional[int] = None
    weight: float = 1.0
    normalize: bool = True  # scale images to [0, 1]; see normalize_min / normalize_max
    # If both set: clip to [normalize_min, normalize_max] then linear map to [0, 1].
    # If both omitted: integer images use [0, dtype_max]; float images are unchanged.
    normalize_min: Optional[float] = None
    normalize_max: Optional[float] = None
    # False: the window is a plain linear map, (x - normalize_min) / (normalize_max - normalize_min),
    # with no clip, so values past it fall outside [0, 1] (percentile normalization without
    # clipping). Needs normalize_min and normalize_max.
    normalize_clip: bool = True
    # If True, additionally standardize each returned sample to zero mean / unit standard
    # deviation (applied after the `normalize` scaling above). With multiple scales, the
    # statistics are taken from the coarsest-resolution (largest physical extent) crop and
    # applied to every scale, so the scales stay on a common intensity scale.
    patch_normalize: bool = False
    # [[min_0, max_0], ...] in finest-scale voxels, output_axes spatial order (like patch_size).
    # Strictly contains every window's read extent (all scales, including coarser sample_windows
    # patches), not just the patch center. Must be at least as large as the coarsest window.
    bounding_box: Optional[list[list[int]]] = None
    # Pin stored axes to level-0 indices, e.g. {"t": 10}. A pinned axis is removed before
    # sampling, so it must not appear in output_axes, patch_size, resolutions or bounding_box.
    # Each value is an index, a list of indices ([25, 40]) or a "start:stop[:step]" range with an
    # exclusive stop ("1:25" is 1..24). Several indices expand the volume into one per index (one
    # per combination across axes), named e.g. "vol[t=25]", which split its weight evenly.
    fixed_axes: Optional[dict[str, Union[int, list[int], str]]] = None

    @field_validator("fixed_axes")
    @classmethod
    def validate_fixed_axes(cls, v):
        for name, spec in (v or {}).items():
            _fixed_indices(name, spec)
        return v

    def expand_fixed_axes(self) -> list["VolumeConfig"]:
        """One copy of this volume per combination of fixed indices, each pinned to one index."""
        if not self.fixed_axes:
            return [self]
        names = list(self.fixed_axes)
        combos = list(itertools.product(
            *(_fixed_indices(n, self.fixed_axes[n]) for n in names)
        ))
        if len(combos) == 1:
            return [self.model_copy(update={"fixed_axes": dict(zip(names, combos[0]))})]
        return [
            self.model_copy(update={
                "name": f"{self.name}[{','.join(f'{n}={i}' for n, i in zip(names, combo))}]",
                "fixed_axes": dict(zip(names, combo)),
                "weight": self.weight / len(combos),
            })
            for combo in combos
        ]

    @field_validator("weight")
    @classmethod
    def validate_weight(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"weight must be positive, got {v}")
        return v

    @field_validator("exp_factor")
    @classmethod
    def validate_exp_factor(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"exp_factor must be positive, got {v}")
        return v

    @model_validator(mode="before")
    @classmethod
    def refuse_zarr_version(cls, data):
        # `zarr_version` was replaced by `format`: name the new key in the error.
        if isinstance(data, dict) and "zarr_version" in data:
            raise ValueError(
                f"Volume {data.get('name')!r}: `zarr_version` was replaced by `format`. "
                f"Write `format: {data['zarr_version']}` instead."
            )
        return data

    @model_validator(mode="after")
    def validate_label_fill(self) -> "VolumeConfig":
        if self.label_fill is not None and self.label_key is None:
            raise ValueError(
                f"Volume {self.name!r}: label_fill is set but there is no label_key, so there is "
                "no label read for it to fill"
            )
        return self

    @model_validator(mode="after")
    def validate_normalize_range(self) -> "VolumeConfig":
        lo, hi = self.normalize_min, self.normalize_max
        if (lo is None) ^ (hi is None):
            raise ValueError(
                "normalize_min and normalize_max must both be set or both omitted"
            )
        if lo is not None and hi is not None:
            if hi <= lo:
                raise ValueError(
                    f"normalize_max must be greater than normalize_min, got {lo} and {hi}"
                )
        elif not self.normalize_clip:
            raise ValueError(
                f"Volume {self.name!r}: normalize_clip is false but there is no normalize_min / "
                "normalize_max window for it to leave unclipped"
            )
        return self

    def to_yaml(
        self,
        path: str | Path | None = None,
        *,
        exclude_none: bool = True,
        exclude_defaults: bool = False,
        sort_keys: bool = False,
        **yaml_kwargs,
    ) -> str:
        """Serialize volume configuration to a YAML string, and optionally write to a file."""
        data = self.model_dump(
            mode="json",
            exclude_none=exclude_none,
            exclude_defaults=exclude_defaults,
        )
        yaml_str = yaml.safe_dump(data, sort_keys=sort_keys, **yaml_kwargs)
        if path is not None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "w") as f:
                f.write(yaml_str)
        return yaml_str


class AugmentFnConfig(BaseModel):
    """A dotted-path factory plus kwargs, resolved to an augment_fn once in each worker.

    ``factory`` names a callable (e.g. ``myproject.augs.make_em_default``) that is imported and
    called once with ``kwargs``; it must return a callable ``augment_fn(sample) -> sample``.
    Composition stays in code (the factory body); the parameters worth sweeping between
    experiments live here, diffable across configs.

    The factory is called once per DataLoader worker process, so its return value never
    crosses a process boundary — it may be any callable, a nested closure included. The dotted
    path is validated at dataset construction; the call itself — and therefore any kwargs
    error — surfaces at the first sample in each worker.
    """

    # Reject unknown keys so typos fail loudly.
    model_config = ConfigDict(extra="forbid")

    factory: str
    kwargs: dict = Field(default_factory=dict)


class MiaoConfig(BaseModel):
    """Top-level configuration for miaio dataset."""

    # Reject unknown keys so typos and removed fields fail loudly.
    model_config = ConfigDict(extra="forbid")

    volumes: list[VolumeConfig]
    # A dotted string names an augment_fn(sample) -> sample directly. A {factory, kwargs}
    # mapping is called once in each DataLoader worker and must return that callable. Mutually
    # exclusive with passing augment_fn= to VolumeDataset directly.
    augment_fn: Optional[Union[str, AugmentFnConfig]] = None

    # Desired output resolutions, one per scale. Each inner list is the output voxel size per
    # spatial axis (physical units, same unit as the zarr's OME coordinateTransformations scale),
    # in output_axes spatial order — like patch_size. Used as the default for every volume; a
    # volume may override via VolumeConfig.resolutions. The number of scales (the stacked 'l'
    # dimension) is len(resolutions).
    #
    # Exactly one of `resolutions` / `resolution_sampling` must be set (globally and for any
    # per-volume override). `resolution_sampling` draws resolutions randomly per sample instead.
    resolutions: Optional[list[list[float]]] = None
    resolution_sampling: Optional[ResolutionSampling] = None
    output_axes: str
    patch_size: list[int]
    bbox_mode: Literal["absolute", "relative"] = "absolute"
    samples_per_epoch: int = 1000
    # Settings for the tensorstore context each worker reads through, in tensorstore's own names.
    # miao sets a 1 GB cache (`cache_pool`) and 64 concurrent file reads (`file_io_concurrency`)
    # unless they are set here. See the README, "Tensorstore settings".
    tensorstore_context: dict[str, Any] = Field(default_factory=dict)
    sampling: Literal["random", "sequential"] = "random"
    # Exponent for automatic volume-size weighting in `sampling: random` mode. Volume i is drawn
    # with probability proportional to
    #     volumes[i].weight * size_i ** size_weighting_exponent
    # where size_i is the number of distinct stored voxels the sampler can reach in that volume
    # (see VolumeInfo.size). 0.0 ignores size and reproduces weight-only sampling; 1.0 is exactly
    # proportional to reachable content; 0.3-0.5 is the usual choice for a corpus spanning several
    # orders of magnitude in size. Ignored when sampling == "sequential", whose grid is already
    # size-proportional.
    size_weighting_exponent: float = 0.0
    overlap: Union[int, list[int]] = 0  # voxels; in output_axes spatial order (same as patch_size)
    # Extra label voxels to return beyond each side of the window, per spatial axis in output_axes
    # order (like patch_size), at each scale's output resolution. The label then covers the window
    # plus this margin. The margin continues the window's own voxel grid, so the window part of the
    # label is exactly what a read without a margin returns. Use it for targets that need labels
    # beyond the window, such as affinities and local shape descriptors. Sampling, the image and
    # `bbox` are unchanged. A margin voxel that falls off the label array takes the volume's
    # `label_fill`, or `label_margin_fill` for a volume without one.
    label_margin: Optional[list[int]] = None
    label_margin_fill: Optional[int] = None

    # If True, each coarser scale's patch origin is sampled uniformly at random such that the patch
    # still covers the previous (finer) scale's patch in finest-index space. Requires scales in
    # each volume's `scales` list to be ordered fine-to-coarse (non-decreasing relative voxel size).
    sample_windows: bool = False
    image_dtype: str = "float32"  # output image tensor dtype: "float32", "bfloat16", or "float16"
    chunk_aligned: bool = False  # constrain random patches to stay within a single chunk
    # Hand the image's resampling and normalization to the caller instead of doing them in the
    # worker, so they can run on an accelerator (prevents GPU starvation). Off by default.
    #
    # What changes for the caller: `sample["img"]` becomes a *list* of per-scale crops in storage
    # axis order and stored dtype, because the scales have different read shapes until something
    # resamples them and so cannot be stacked; `sample["deferred"]` carries everything needed to
    # finish. Batches of them cannot go through the default collate for the same reason, use
    # `miao.collate_deferred`, then `miao.finish_images(batch, device=...)`, which performs exactly
    # the steps `__getitem__` would have. Labels are unaffected and are still resampled here:
    # nearest-neighbour on an integer array is cheap.
    defer_image_ops: bool = False

    @field_validator("size_weighting_exponent")
    @classmethod
    def validate_size_weighting_exponent(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"size_weighting_exponent must be >= 0, got {v}")
        return v

    @model_validator(mode="before")
    @classmethod
    def refuse_replaced_keys(cls, data: Any) -> Any:
        """Two settings that were keys of their own now live in `tensorstore_context`."""
        replaced = {
            "cache_bytes": "cache_pool: {total_bytes_limit: <bytes>}",
            "file_io_concurrency": "file_io_concurrency: {limit: <n>}",
        }
        if isinstance(data, dict):
            for key, entry in replaced.items():
                if key in data:
                    raise ValueError(
                        f"`{key}` was replaced by `tensorstore_context`. Write "
                        f"`tensorstore_context: {{{entry}}}` instead."
                    )
        return data

    @field_validator("tensorstore_context")
    @classmethod
    def validate_tensorstore_context(cls, v: dict[str, Any]) -> dict[str, Any]:
        """Refuse a setting that would be ignored or misread, when the config loads rather than
        at a worker's first read."""
        if not v:
            return v
        # tensorstore applies a rate limiter only to a store whose own spec names it, and miao
        # opens a bucket store from its URL, so one set here would limit nothing.
        ignored = sorted(k for k in v if k.endswith("_rate_limiter"))
        if ignored:
            raise ValueError(
                f"tensorstore_context cannot set {ignored}: tensorstore ignores a rate limiter "
                "for a store opened from a URL, which is how miao opens bucket stores"
            )
        from miao.store import create_context

        create_context(v)  # tensorstore refuses an unknown name or an invalid value here
        return v

    @model_validator(mode="after")
    def validate_defer_image_ops(self) -> "MiaoConfig":
        """`augment_fn` cannot run on a deferred sample, so refuse the pair rather than break.

        A deferred sample's image is a list of crops at their stored resolutions, and an
        `augment_fn` written against the finished tensor sees a list where it expects an array. The
        failure is an `AttributeError` several frames inside a dataloader worker, which says
        nothing about the configuration that caused it -- and geometric augmentation is worse than
        a crash if it half-works, because the labels here are already resampled and shifting an
        image by a voxel count at a different resolution silently de-registers the pair.

        An augmentation that wants both must run after `finish_images`, where the image and its
        labels are on the device and back at the same resolution.
        """
        if self.defer_image_ops and self.augment_fn is not None:
            raise ValueError(
                "defer_image_ops=True cannot be combined with augment_fn: a deferred sample's "
                "image is a list of crops at their stored resolutions, which an augment_fn cannot "
                "transform, and its labels are already resampled so a geometric transform would "
                "de-register the two. Apply augmentation after miao.finish_images instead."
            )
        return self

    @field_validator("image_dtype")
    @classmethod
    def validate_image_dtype(cls, v: str) -> str:
        if v not in VALID_IMAGE_DTYPES:
            raise ValueError(
                f"image_dtype must be one of {VALID_IMAGE_DTYPES}, got {v!r}"
            )
        return v

    @field_validator("output_axes")
    @classmethod
    def validate_output_axes(cls, v: str) -> str:
        valid_chars = set("ltxyzc")
        if not set(v).issubset(valid_chars):
            raise ValueError(
                f"output_axes must only contain characters from {{l, t, x, y, z, c}}, got {v!r}"
            )
        if len(v) != len(set(v)):
            raise ValueError(f"output_axes must not contain duplicates, got {v!r}")
        if "l" not in v:
            raise ValueError(
                f"output_axes must contain 'l' (scale level dimension), got {v!r}"
            )
        return v

    def resolutions_for(self, vol: VolumeConfig) -> Optional[list[list[float]]]:
        """Return the effective fixed resolutions for a volume (override or global), or None
        when this volume uses resolution sampling."""
        if vol.resolutions is not None:
            return vol.resolutions
        if vol.resolution_sampling is not None:
            return None  # per-volume override selects sampling; ignore global fixed list
        return self.resolutions

    def resolution_sampling_for(self, vol: VolumeConfig) -> Optional[ResolutionSampling]:
        """Return the effective resolution sampling spec for a volume (override or global),
        or None when this volume uses fixed resolutions."""
        if vol.resolution_sampling is not None:
            return vol.resolution_sampling
        if vol.resolutions is not None:
            return None  # per-volume override selects fixed resolutions; ignore global sampling
        return self.resolution_sampling

    def is_sampling(self, vol: VolumeConfig) -> bool:
        """Whether this volume draws resolutions randomly per sample."""
        return self.resolution_sampling_for(vol) is not None

    @property
    def n_scales(self) -> int:
        """Number of scales (the stacked 'l' dimension)."""
        if self.resolutions is not None:
            return len(self.resolutions)
        if self.resolution_sampling is not None:
            return self.resolution_sampling.total_n_scales()
        # Mixed/invalid global config is caught by validators; fall back to the first volume.
        vol = self.volumes[0]
        if vol.resolutions is not None:
            return len(vol.resolutions)
        return vol.resolution_sampling.total_n_scales()

    @model_validator(mode="after")
    def validate_patch_size_dims(self) -> "MiaoConfig":
        from miao.axes import spatial_axes

        n_spatial = len(spatial_axes(self.output_axes))
        if len(self.patch_size) != n_spatial:
            raise ValueError(
                f"patch_size has {len(self.patch_size)} elements but "
                f"output_axes {self.output_axes!r} has {n_spatial} spatial dimensions"
            )
        for vol in self.volumes:
            if vol.bounding_box is not None and len(vol.bounding_box) != n_spatial:
                raise ValueError(
                    f"Volume {vol.name!r}: bounding_box has {len(vol.bounding_box)} entries but "
                    f"output_axes {self.output_axes!r} has {n_spatial} spatial dimensions"
                )
        return self

    @model_validator(mode="after")
    def validate_resolutions(self) -> "MiaoConfig":
        from miao.axes import spatial_axes

        n_spatial = len(spatial_axes(self.output_axes))

        def _check_fixed(res: list[list[float]], where: str) -> None:
            if len(res) == 0:
                raise ValueError(f"{where} must contain at least one resolution")
            for i, r in enumerate(res):
                if len(r) != n_spatial:
                    raise ValueError(
                        f"{where}[{i}] has {len(r)} elements but output_axes "
                        f"{self.output_axes!r} has {n_spatial} spatial dimensions"
                    )
                if any(v <= 0 for v in r):
                    raise ValueError(f"{where}[{i}]={r} must have all positive values")

        def _check_sampling(spec: ResolutionSampling, where: str) -> None:
            if len(spec.ranges) == 0:
                raise ValueError(f"{where} must contain at least one range")
            for j, rng in enumerate(spec.ranges):
                if len(rng) != 2:
                    raise ValueError(
                        f"{where} ranges[{j}] must be [min, max], got {rng}"
                    )
                lo, hi = rng
                if len(lo) != len(hi):
                    raise ValueError(
                        f"{where} ranges[{j}] min/max length mismatch: {lo} vs {hi}"
                    )
                if len(lo) not in (1, n_spatial):
                    raise ValueError(
                        f"{where} ranges[{j}] bounds must have 1 (isotropic) or {n_spatial} "
                        f"elements (output_axes {self.output_axes!r} spatial dims), got {len(lo)}"
                    )
                if any(v <= 0 for v in lo + hi):
                    raise ValueError(f"{where} ranges[{j}]={rng} must have all positive values")
                if any(h < l for l, h in zip(lo, hi)):
                    raise ValueError(
                        f"{where} ranges[{j}] requires min[i] <= max[i] per axis, got {lo}, {hi}"
                    )
            ns = spec.n_scales
            if isinstance(ns, list):
                if len(ns) != len(spec.ranges):
                    raise ValueError(
                        f"{where} n_scales has {len(ns)} entries but there are "
                        f"{len(spec.ranges)} ranges"
                    )
                if any(k < 1 for k in ns):
                    raise ValueError(f"{where} n_scales entries must each be >= 1, got {ns}")
            elif ns < 1:
                raise ValueError(f"{where} n_scales must be >= 1, got {ns}")

        def _exactly_one(res, samp, where: str) -> None:
            if (res is None) == (samp is None):
                raise ValueError(
                    f"{where}: exactly one of `resolutions` / `resolution_sampling` must be set"
                )

        # Global: exactly one of the two must be set.
        _exactly_one(self.resolutions, self.resolution_sampling, "config")
        if self.resolutions is not None:
            _check_fixed(self.resolutions, "resolutions")
        if self.resolution_sampling is not None:
            _check_sampling(self.resolution_sampling, "resolution_sampling")

        for vol in self.volumes:
            # A volume may not set both override fields.
            if vol.resolutions is not None and vol.resolution_sampling is not None:
                raise ValueError(
                    f"Volume {vol.name!r}: set at most one of `resolutions` / "
                    "`resolution_sampling` as an override"
                )
            if vol.resolutions is not None:
                _check_fixed(vol.resolutions, f"Volume {vol.name!r} resolutions")
            if vol.resolution_sampling is not None:
                _check_sampling(
                    vol.resolution_sampling, f"Volume {vol.name!r} resolution_sampling"
                )

            # Every volume must resolve to the same number of scales.
            res = self.resolutions_for(vol)
            samp = self.resolution_sampling_for(vol)
            n = len(res) if res is not None else samp.total_n_scales()
            if n != self.n_scales:
                raise ValueError(
                    f"Volume {vol.name!r} defines {n} scales but the config defines "
                    f"{self.n_scales} — all volumes must define the same number of scales"
                )
        return self

    @model_validator(mode="after")
    def validate_sampling_constraints(self) -> "MiaoConfig":
        any_sampling = self.is_sampling_any()
        if any_sampling and self.sampling == "sequential":
            raise ValueError(
                "resolution_sampling is incompatible with sampling='sequential' "
                "(the sequential grid is built from a fixed first-scale resolution)"
            )
        if self.sample_windows and any_sampling:
            for vol in self.volumes:
                samp = self.resolution_sampling_for(vol)
                if samp is not None and not all(
                    ResolutionSampling.range_is_isotropic(r) for r in samp.ranges
                ):
                    raise ValueError(
                        f"Volume {vol.name!r}: sample_windows with resolution_sampling requires "
                        "every range to be isotropic (single-value bounds, e.g. [[1], [4]]) — "
                        "per-axis-independent draws cannot guarantee the per-axis fine-to-coarse "
                        "ordering sample_windows needs"
                    )
        return self

    def is_sampling_any(self) -> bool:
        return any(self.is_sampling(vol) for vol in self.volumes)

    @model_validator(mode="after")
    def validate_sample_windows_ordering(self) -> "MiaoConfig":
        if not self.sample_windows:
            return self
        for vol in self.volumes:
            res = self.resolutions_for(vol)
            if res is None:
                continue  # sampling mode: ordering enforced by sort + isotropic constraint
            for i in range(1, len(res)):
                prev = res[i - 1]
                curr = res[i]
                if any(c + 1e-9 < p for c, p in zip(curr, prev)):
                    raise ValueError(
                        f"sample_windows requires resolutions ordered fine-to-coarse "
                        f"(non-decreasing per axis). For volume {vol.name!r}, resolution "
                        f"index {i - 1}->{i} is {prev} -> {curr}."
                    )
        return self

    @model_validator(mode="after")
    def validate_unique_names(self) -> "MiaoConfig":
        names = [v.name for v in self.volumes]
        if len(names) != len(set(names)):
            raise ValueError("Volume names must be unique")
        return self

    @model_validator(mode="after")
    def validate_fixed_axes_not_output(self) -> "MiaoConfig":
        for vol in self.volumes:
            clash = sorted(set(vol.fixed_axes or {}) & set(self.output_axes))
            if clash:
                raise ValueError(
                    f"Volume {vol.name!r}: fixed_axes {clash} also appear in output_axes "
                    f"{self.output_axes!r}; a fixed axis is removed, so drop it from output_axes"
                )
        return self

    @model_validator(mode="after")
    def validate_label_margin(self) -> "MiaoConfig":
        if self.label_margin is None:
            if self.label_margin_fill is not None:
                raise ValueError("label_margin_fill is set but label_margin is not, so nothing uses it")
            return self
        if len(self.label_margin) != len(self.patch_size):
            raise ValueError(
                f"label_margin has {len(self.label_margin)} elements but patch_size has "
                f"{len(self.patch_size)} — they must match (both in output_axes spatial order)"
            )
        if any(m < 0 for m in self.label_margin):
            raise ValueError(f"label_margin must be >= 0 on every axis, got {self.label_margin}")
        if not any(self.label_margin):
            return self
        unfilled = [v.name for v in self.volumes if v.label_key is not None and v.label_fill is None]
        if unfilled and self.label_margin_fill is None:
            raise ValueError(
                f"label_margin can reach past the label arrays of {unfilled}, which set no "
                "label_fill: set label_margin_fill to the value those margin voxels take (e.g. -1)"
            )
        if self.augment_fn is not None:
            # miao's augmentations transform the image and the label as equal-sized arrays.
            raise ValueError(
                "label_margin cannot be combined with augment_fn: the label is larger than the "
                "image, which the augmentations do not handle. Augment after collation instead."
            )
        return self

    @model_validator(mode="after")
    def validate_overlap(self) -> "MiaoConfig":
        if self.sampling != "sequential":
            return self
        ov = self.overlap if isinstance(self.overlap, list) else [self.overlap] * len(self.patch_size)
        if len(ov) != len(self.patch_size):
            raise ValueError(
                f"overlap has {len(ov)} elements but patch_size has {len(self.patch_size)} — "
                "they must match (both in output_axes spatial order)"
            )
        for i, (o, p) in enumerate(zip(ov, self.patch_size)):
            if o < 0:
                raise ValueError(f"overlap[{i}]={o} must be >= 0")
            if o >= p:
                raise ValueError(
                    f"overlap[{i}]={o} must be < patch_size[{i}]={p} (stride would be <= 0)"
                )
        return self

    def to_yaml(
        self,
        path: str | Path | None = None,
        *,
        exclude_none: bool = True,
        exclude_defaults: bool = False,
        sort_keys: bool = False,
        **yaml_kwargs,
    ) -> str:
        """Serialize configuration to a YAML string, and optionally write to a file.

        Args:
            path: Optional destination path. If provided, writes YAML to this file.
            exclude_none: Whether to omit fields with None values (default: True).
            exclude_defaults: Whether to omit fields with default values (default: False).
            sort_keys: Whether to sort keys alphabetically (default: False, preserving model field order).
            **yaml_kwargs: Additional keyword arguments forwarded to yaml.safe_dump.

        Returns:
            The YAML string representation.
        """
        data = self.model_dump(
            mode="json",
            exclude_none=exclude_none,
            exclude_defaults=exclude_defaults,
        )
        yaml_str = yaml.safe_dump(data, sort_keys=sort_keys, **yaml_kwargs)
        if path is not None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "w") as f:
                f.write(yaml_str)
        return yaml_str


def load_config(path: str | Path) -> MiaoConfig:
    """Load and validate a YAML config file."""
    path = Path(path)
    with open(path) as f:
        data = yaml.safe_load(f)
    return MiaoConfig(**data)


def save_config(
    config: MiaoConfig,
    path: str | Path,
    *,
    exclude_none: bool = True,
    exclude_defaults: bool = False,
    sort_keys: bool = False,
    **yaml_kwargs,
) -> None:
    """Save a MiaoConfig to a YAML file."""
    config.to_yaml(
        path=path,
        exclude_none=exclude_none,
        exclude_defaults=exclude_defaults,
        sort_keys=sort_keys,
        **yaml_kwargs,
    )

