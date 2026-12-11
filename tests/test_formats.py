"""N5 and Neuroglancer precomputed stores read like OME-NGFF zarr (miao.formats).

One pyramid -- an image and its labels -- is written as OME-NGFF zarr (zarr2, the reference, and
zarr3), as N5 in each of the three metadata conventions found on the Janelia cluster, and as
precomputed. Every copy must give miao the same levels and the same patches as the zarr2 one.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path

import numpy as np
import pytest
import tensorstore as ts
import yaml
from pydantic import ValidationError
from torch.utils.data import DataLoader

from conftest import _create_ome_ngff_zarr2

import miao.store
from miao.config import MiaoConfig, VolumeConfig
from miao.dataset import VolumeDataset
from miao.formats import read_metadata
from miao.store import ForkedProcessError, create_context, is_url, join_path, open_store

SHAPE = (64, 64, 48)  # level 0, x y z
VOXEL = [8.0, 8.0, 8.0]  # nm
LEVELS = 3
XYZ_NM = [{"name": n, "type": "space", "unit": "nanometer"} for n in "xyz"]


def _pyramid(img0: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Image (uint8, block means) and label (uint64, strided picks) arrays per level, x y z."""
    blocks = [s // 4 for s in SHAPE]
    lbl0 = np.arange(np.prod(blocks), dtype=np.uint64).reshape(blocks) + np.uint64(2**40)
    lbl0 = lbl0.repeat(4, 0).repeat(4, 1).repeat(4, 2)
    imgs, lbls = [img0], [lbl0]
    for k in range(1, LEVELS):
        f = 2**k
        s = [n // f for n in SHAPE]
        imgs.append(img0.reshape(s[0], f, s[1], f, s[2], f).mean((1, 3, 5)).astype(np.uint8))
        lbls.append(lbl0[::f, ::f, ::f])
    return imgs, lbls


IMGS, LBLS = _pyramid(np.random.RandomState(0).randint(0, 256, SHAPE).astype(np.uint8))


def _zarr(root: Path, imgs=IMGS, base_translation=None) -> dict:
    for key, arrays, dtype in (("raw", imgs, "uint8"), ("labels/seg", LBLS, "uint64")):
        _create_ome_ngff_zarr2(
            root, key, SHAPE, num_scales=LEVELS, axes=XYZ_NM, dtype=dtype,
            base_scale_factors=VOXEL, half_voxel_shift=True, base_translation=base_translation,
            data_fn=lambda shape, level, a=arrays: a[level],
        )
    return {"path": str(root), "image_key": "raw", "format": "zarr2", "label_key": "labels/seg"}


def _zarr3(root: Path) -> dict:
    """The pyramid as OME-NGFF 0.5: zarr3 arrays `0`, `1`, ... in a group whose zarr.json holds the
    multiscales, with the per-level translations that `_zarr` writes."""
    for key, arrays in (("raw", IMGS), ("labels/seg", LBLS)):
        datasets = []
        for k, data in enumerate(arrays):
            store = ts.open(
                {"driver": "zarr3", "kvstore": {"driver": "file", "path": str(root / key / str(k))},
                 "metadata": {"shape": list(data.shape), "data_type": str(data.dtype),
                              "chunk_grid": {"name": "regular",
                                             "configuration": {"chunk_shape": [16, 16, 16]}}}},
                create=True, delete_existing=True,
            ).result()
            store[...] = data
            voxel = [v * 2**k for v in VOXEL]
            transforms: list[dict] = [{"type": "scale", "scale": voxel}]
            if k:
                transforms.append({"type": "translation",
                                   "translation": [(v - v0) / 2 for v, v0 in zip(voxel, VOXEL)]})
            datasets.append({"path": str(k), "coordinateTransformations": transforms})
        (root / key / "zarr.json").write_text(json.dumps({
            "zarr_format": 3, "node_type": "group",
            "attributes": {"ome": {"version": "0.5",
                                   "multiscales": [{"axes": XYZ_NM, "datasets": datasets}]}}}))
    return {"path": str(root), "image_key": "raw", "format": "zarr3", "label_key": "labels/seg"}


def _n5_array(path: Path, data: np.ndarray, attrs: dict) -> None:
    store = ts.open(
        {"driver": "n5", "kvstore": {"driver": "file", "path": str(path)},
         "metadata": {"dimensions": list(data.shape), "blockSize": [16, 16, 16],
                      "dataType": str(data.dtype), "compression": {"type": "gzip"}}},
        create=True, delete_existing=True,
    ).result()
    store[...] = data
    meta = json.loads((path / "attributes.json").read_text())
    (path / "attributes.json").write_text(json.dumps({**meta, **attrs}))


BASE = {"dimensions": VOXEL, "unit": "nm"}
# (attributes of level k, attributes of the multiscale group), as the cluster's N5s write them.
N5_CONVENTIONS = {
    # FAFB v14: each level's own `resolution`, `downsamplingFactors` from s1 on.
    "resolution": (
        lambda k: {"resolution": [v * 2**k for v in VOXEL],
                   **({"downsamplingFactors": [2**k] * 3} if k else {})},
        {},
    ),
    # render export of the male CNS: the base `pixelResolution` on the group and on every level.
    "pixelResolution": (
        lambda k: {"pixelResolution": BASE, "downsamplingFactors": [2**k] * 3},
        {"pixelResolution": BASE},
    ),
    # render export of D. yakuba: base and factors on the group only.
    "scales": (
        lambda k: {},
        {"pixelResolution": BASE, "scales": [[2**k] * 3 for k in range(LEVELS)]},
    ),
}


def _n5(root: Path, convention: str, first_level: int = 0) -> dict:
    level_attrs, group_attrs = N5_CONVENTIONS[convention]
    for key, arrays in (("raw", IMGS), ("seg", LBLS)):
        for k in range(first_level, LEVELS):
            _n5_array(root / key / f"s{k}", arrays[k], level_attrs(k))
        (root / key / "attributes.json").write_text(json.dumps({"n5": "2.0.0", **group_attrs}))
    return {"path": str(root), "image_key": "raw", "label_key": "seg", "format": "n5"}


def _precomputed(root: Path, offset=(0, 0, 0), channels: list[list[np.ndarray]] | None = None) -> dict:
    """`channels`: per channel, its image arrays per level (default: IMGS alone)."""
    channels = channels or [IMGS]
    for key, kind, encoding in (("raw", "image", "raw"), ("seg", "segmentation",
                                                          "compressed_segmentation")):
        for k in range(LEVELS):
            data = (np.stack([c[k] for c in channels], axis=-1) if key == "raw"
                    else LBLS[k][..., None])
            scale = {"resolution": [v * 2**k for v in VOXEL], "encoding": encoding,
                     "chunk_size": [16, 16, 16], "size": list(data.shape[:3]),
                     "voxel_offset": [o // 2**k for o in offset]}
            if encoding == "compressed_segmentation":
                scale["compressed_segmentation_block_size"] = [8, 8, 8]
            store = ts.open(
                {"driver": "neuroglancer_precomputed",
                 "kvstore": {"driver": "file", "path": str(root / key)},
                 "multiscale_metadata": {"type": kind, "data_type": str(data.dtype),
                                         "num_channels": data.shape[-1]},
                 "scale_metadata": scale},
                open=True, create=True,
            ).result()
            store[...] = data
    return {"path": str(root), "image_key": "raw", "label_key": "seg", "format": "precomputed"}


@pytest.fixture(scope="module")
def stores(tmp_path_factory) -> dict:
    base = tmp_path_factory.mktemp("formats")
    out = {"zarr": _zarr(base / "ref.zarr"), "zarr3": _zarr3(base / "ref3.zarr")}
    for convention in N5_CONVENTIONS:
        out[f"n5-{convention}"] = _n5(base / f"{convention}.n5", convention)
    out["precomputed"] = _precomputed(base / "precomputed")
    return out


COPIES = ["zarr3", *(f"n5-{c}" for c in N5_CONVENTIONS), "precomputed"]


def _meta(entry: dict, key: str):
    return read_metadata(entry["path"], entry[key], entry["format"])


def _dataset(entry: dict, **settings) -> VolumeDataset:
    cfg = {"volumes": [{"name": "v", **entry}], "output_axes": "lcxyz", "patch_size": [8, 8, 8]}
    return VolumeDataset(MiaoConfig(**{**cfg, **settings}))


def _draws(ds: VolumeDataset, n: int = 8) -> list[dict]:
    np.random.seed(0)
    return [ds[i] for i in range(n)]


def _assert_same_patches(a: VolumeDataset, b: VolumeDataset) -> None:
    for x, y in zip(_draws(a), _draws(b)):
        assert x["meta"]["resolutions"] == y["meta"]["resolutions"]
        np.testing.assert_array_equal(x["img"].numpy(), y["img"].numpy())
        assert ("label" in x) == ("label" in y)
        if "label" in x:
            np.testing.assert_array_equal(x["label"].numpy(), y["label"].numpy())


# --- every copy describes and delivers the zarr pyramid ---------------------------------------------


@pytest.mark.parametrize("copy", COPIES)
@pytest.mark.parametrize("key", ["image_key", "label_key"])
def test_levels_match_zarr(stores, copy, key):
    ref, got = _meta(stores["zarr"], key), _meta(stores[copy], key)
    assert got.axis_names == ref.axis_names == ["x", "y", "z"]
    assert sorted(got.scales) == sorted(ref.scales)
    for level, want in ref.scales.items():
        have = got.scales[level]
        assert have.shape == want.shape and have.dtype == want.dtype
        np.testing.assert_allclose(have.scale_factors, want.scale_factors)
        np.testing.assert_allclose(have.translation_or_zeros(), want.translation_or_zeros())


@pytest.mark.parametrize("copy", COPIES)
@pytest.mark.parametrize("settings", [
    {"resolutions": [[8, 8, 8]]},
    {"resolutions": [[32, 32, 32]]},  # level 2
    {"resolutions": [[8, 8, 8], [16, 16, 16]]},
    {"resolution_sampling": {"ranges": [[[8], [32]]], "n_scales": 1}},
], ids=["8nm", "32nm", "ladder", "sampled"])
def test_patches_match_zarr(stores, copy, settings):
    _assert_same_patches(_dataset(stores["zarr"], **settings), _dataset(stores[copy], **settings))


# --- N5 metadata --------------------------------------------------------------------------------


def test_n5_pyramid_without_s0(tmp_path):
    """The male CNS export starts at s1: level 0 is then s1, half a base voxel off the grid."""
    entry = _n5(tmp_path / "m.n5", "pixelResolution", first_level=1)
    meta = _meta(entry, "image_key")
    assert [s.path for s in meta.scales.values()] == ["s1", "s2"]
    np.testing.assert_allclose(meta.scales[0].scale_factors, [16, 16, 16])
    np.testing.assert_allclose(meta.scales[0].translation, [4, 4, 4])
    sample = _dataset(entry, resolutions=[[16, 16, 16]])[0]
    assert sample["img"].shape == (1, 1, 8, 8, 8)


def test_n5_micrometer_pixel_resolution(tmp_path):
    _n5_array(tmp_path / "um.n5" / "s0", IMGS[0], {})
    (tmp_path / "um.n5" / "attributes.json").write_text(
        json.dumps({"pixelResolution": {"dimensions": [0.008] * 3, "unit": "um"}}))
    meta = read_metadata(tmp_path, "um.n5", "n5")
    np.testing.assert_allclose(meta.scales[0].scale_factors, VOXEL)


def test_n5_single_dataset(tmp_path):
    """A group that is itself an array is a one-level pyramid."""
    _n5_array(tmp_path / "one", IMGS[0], {"resolution": VOXEL})
    meta = read_metadata(tmp_path, "one", "n5")
    assert list(meta.scales) == [0] and meta.scales[0].path == ""
    np.testing.assert_allclose(meta.scales[0].scale_factors, VOXEL)


@pytest.mark.parametrize("level_attrs, group_attrs, message", [
    ({}, {}, "no voxel size"),
    ({"resolution": [8, 8, 8], "downsamplingFactors": [2, 2, 2]}, {"pixelResolution": BASE},
     "disagrees"),
    ({"resolution": [8, 8, 8], "offset": [8, 0, 0]}, {}, "offset"),
    ({}, {"pixelResolution": {"dimensions": VOXEL, "unit": "furlong"}}, "unit"),
], ids=["no-voxel-size", "inconsistent", "offset", "unit"])
def test_n5_metadata_miao_cannot_trust_is_refused(tmp_path, level_attrs, group_attrs, message):
    _n5_array(tmp_path / "bad.n5" / "s1", IMGS[1], level_attrs)
    (tmp_path / "bad.n5" / "attributes.json").write_text(json.dumps(group_attrs))
    with pytest.raises(ValueError, match=message):
        read_metadata(tmp_path, "bad.n5", "n5")


# --- Neuroglancer precomputed -------------------------------------------------------------------


def test_precomputed_voxel_offset_is_a_translation(tmp_path):
    """A precomputed volume whose array starts at a voxel offset reads like a zarr store whose
    levels are translated by that offset."""
    entry = _precomputed(tmp_path / "off", offset=(8, 4, 0))
    ref = _zarr(tmp_path / "off.zarr", base_translation=[64.0, 32.0, 0.0])
    for level, want in _meta(ref, "image_key").scales.items():
        np.testing.assert_allclose(_meta(entry, "image_key").scales[level].translation,
                                   want.translation)
    _assert_same_patches(_dataset(ref, resolutions=[[16, 16, 16]]),
                         _dataset(entry, resolutions=[[16, 16, 16]]))


def test_precomputed_single_channel_opens_as_xyz_from_zero(tmp_path):
    entry = _precomputed(tmp_path / "p", offset=(8, 4, 0))
    key = _meta(entry, "image_key").scales[0].path
    store = open_store(Path(entry["path"]) / "raw" / key, "precomputed")
    assert store.rank == 3 and list(store.domain.inclusive_min) == [0, 0, 0]
    np.testing.assert_array_equal(store.read().result(), IMGS[0])


def test_precomputed_channels_are_pinned_with_fixed_axes(tmp_path):
    """A multi-channel volume keeps a c axis, which fixed_axes pins (and a pinned axis may not be in
    output_axes). Such volumes carry no labels, so the copies compared here are image-only."""
    inverted = [255 - a for a in IMGS]
    entry = _precomputed(tmp_path / "two", channels=[IMGS, inverted])
    assert _meta(entry, "image_key").axis_names == ["x", "y", "z", "c"]
    ref = _zarr(tmp_path / "inv.zarr", imgs=inverted)
    image_only = {k: v for k, v in entry.items() if k != "label_key"}
    settings = {"resolutions": [[8, 8, 8]], "output_axes": "lxyz"}
    _assert_same_patches(
        _dataset({k: v for k, v in ref.items() if k != "label_key"}, **settings),
        _dataset({**image_only, "fixed_axes": {"c": 1}}, **settings),
    )


# --- URL paths ------------------------------------------------------------------------------------


def _url(entry: dict) -> dict:
    """The same store named by a `file://` URL. It is read through tensorstore's key-value stores,
    the way a `gs://` or `https://` path is, and needs no network."""
    return {**entry, "path": Path(entry["path"]).as_uri()}


def test_urls_and_local_paths_are_told_apart():
    for url in ("gs://bucket/dir", "s3://bucket", "https://host/dir/", "file:///dir"):
        assert is_url(url)
    for local in ("/nrs/lab/volume.n5", "relative/dir", "C:/dir", Path("/nrs/lab")):
        assert not is_url(local)
    assert join_path("gs://bucket/dir/", "", "s0") == "gs://bucket/dir/s0"
    assert join_path("gs://bucket", "em/jpeg", "8x8x8") == "gs://bucket/em/jpeg/8x8x8"
    assert join_path("/nrs/lab", "", "s0") == Path("/nrs/lab/s0")
    assert join_path("/nrs/lab", "raw", "") == Path("/nrs/lab/raw")


URL_COPIES = ["zarr", *COPIES]  # every format, the zarr2 reference included


@pytest.mark.parametrize("copy", URL_COPIES)
@pytest.mark.parametrize("key", ["image_key", "label_key"])
def test_url_levels_match_local(stores, copy, key):
    assert _meta(_url(stores[copy]), key) == _meta(stores[copy], key)


@pytest.mark.parametrize("copy", URL_COPIES)
@pytest.mark.parametrize("settings", [
    {"resolutions": [[8, 8, 8]]},
    {"resolutions": [[8, 8, 8], [16, 16, 16]]},
    {"resolution_sampling": {"ranges": [[[8], [32]]], "n_scales": 1}},
], ids=["8nm", "ladder", "sampled"])
def test_url_patches_match_local(stores, copy, settings):
    _assert_same_patches(_dataset(stores[copy], **settings),
                         _dataset(_url(stores[copy]), **settings))


def test_local_and_url_volumes_mix_in_one_dataset(stores):
    """One config with a local volume and a volume behind a URL samples both."""
    ds = _dataset(stores["precomputed"], resolutions=[[8, 8, 8]])
    mixed = VolumeDataset(MiaoConfig(
        volumes=[{"name": "local", **stores["precomputed"]},
                 {"name": "url", **_url(stores["n5-scales"])}],
        resolutions=[[8, 8, 8]], output_axes="lcxyz", patch_size=[8, 8, 8]))
    np.random.seed(0)
    samples = [mixed[i] for i in range(32)]
    assert {s["meta"]["volume"] for s in samples} == {"local", "url"}
    assert all(s["img"].shape == ds[0]["img"].shape for s in samples)


def test_url_n5_pyramid_without_s0(tmp_path):
    """Behind a URL the levels are found by asking for s0, s1, ...; s0 may be the one missing."""
    entry = _n5(tmp_path / "m.n5", "pixelResolution", first_level=1)
    meta = _meta(_url(entry), "image_key")
    assert [s.path for s in meta.scales.values()] == ["s1", "s2"]
    assert meta == _meta(entry, "image_key")


def test_url_n5_single_dataset(tmp_path):
    _n5_array(tmp_path / "one", IMGS[0], {"resolution": VOXEL})
    assert read_metadata(tmp_path.as_uri(), "one", "n5") == read_metadata(tmp_path, "one", "n5")


def test_url_precomputed_level_opens_like_the_local_one(tmp_path):
    entry = _precomputed(tmp_path / "p", offset=(8, 4, 0))
    key = _meta(entry, "image_key").scales[0].path
    store = open_store(join_path(_url(entry)["path"], "raw", key), "precomputed")
    assert store.rank == 3 and list(store.domain.inclusive_min) == [0, 0, 0]
    np.testing.assert_array_equal(store.read().result(), IMGS[0])


def test_url_without_a_store_is_refused(tmp_path):
    with pytest.raises(ValueError, match="No N5 dataset"):
        read_metadata(tmp_path.as_uri(), "missing.n5", "n5")
    with pytest.raises(ValueError, match="No Neuroglancer precomputed"):
        read_metadata(tmp_path.as_uri(), "missing", "precomputed")
    with pytest.raises(FileNotFoundError, match="No .zattrs found"):
        read_metadata(tmp_path.as_uri(), "missing.zarr", "zarr2")
    with pytest.raises(FileNotFoundError, match="No zarr.json found"):
        read_metadata(tmp_path.as_uri(), "missing.zarr", "zarr3")


# --- forked processes ------------------------------------------------------------------------------
# tensorstore aborts a process forked from one that has read through it, at the child's first read.
# miao refuses that read first, with an error that says how to start DataLoader workers instead.


def test_a_read_in_a_forked_process_is_refused_with_what_to_do(stores, monkeypatch):
    url = _url(stores["precomputed"])
    monkeypatch.setattr(miao.store, "_io_pid", os.getpid() + 1)  # as if forked from that process
    with pytest.raises(ForkedProcessError, match='multiprocessing_context="forkserver"'):
        read_metadata(url["path"], "raw", "precomputed")
    with pytest.raises(ForkedProcessError, match="with forkserver instead"):
        open_store(join_path(url["path"], "raw", "8_8_8"), "precomputed")
    # Local precomputed and N5 metadata are plain files, read without tensorstore.
    assert _meta(stores["precomputed"], "image_key") is not None


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="no fork")
def test_forked_dataloader_workers_fail_with_what_to_do(stores):
    ds = _dataset(_url(stores["precomputed"]), resolutions=[[8, 8, 8]])
    ds[0]  # the parent reads, and caches handles a forked worker 0 would inherit
    loader = DataLoader(ds, batch_size=1, num_workers=1, multiprocessing_context="fork")
    with pytest.raises(ForkedProcessError, match="with forkserver instead"):
        next(iter(loader))


# --- tensorstore context settings -------------------------------------------------------------------

RETRIES = {"gcs_request_retries": {"max_retries": 680}, "http_request_retries": {"max_retries": 680}}
MINIMAL = {"volumes": [{"name": "v", "path": "/x", "image_key": "raw", "format": "zarr2"}],
           "resolutions": [[8, 8, 8]], "output_axes": "lcxyz", "patch_size": [8, 8, 8]}


def test_context_settings_reach_the_context():
    spec = create_context(RETRIES).spec.to_json()
    assert spec["gcs_request_retries"] == {"max_retries": 680}
    assert spec["http_request_retries"] == {"max_retries": 680}
    assert "gcs_request_retries" not in create_context().spec.to_json()


def test_miao_sets_a_cache_and_a_file_read_limit_unless_the_settings_do():
    spec = create_context(RETRIES).spec.to_json()
    assert spec["cache_pool"]["total_bytes_limit"] == 1 << 30
    assert spec["file_io_concurrency"]["limit"] == 64
    spec = create_context({"cache_pool": {"total_bytes_limit": 1 << 20}}).spec.to_json()
    assert spec["cache_pool"]["total_bytes_limit"] == 1 << 20
    assert spec["file_io_concurrency"]["limit"] == 64


def test_a_dataset_opens_its_stores_with_the_configured_context(stores, monkeypatch):
    """A worker's context carries `tensorstore_context`, and the patches read through it are the
    same."""
    import miao.dataset

    seen = []
    real = miao.dataset.create_context

    def spy(*args):
        seen.append(args)
        return real(*args)

    monkeypatch.setattr(miao.dataset, "create_context", spy)
    entry = _url(stores["precomputed"])
    _assert_same_patches(_dataset(entry, resolutions=[[8, 8, 8]]),
                         _dataset(entry, resolutions=[[8, 8, 8]], tensorstore_context=RETRIES))
    assert [args[0] for args in seen] == [{}, RETRIES]


@pytest.mark.parametrize("settings, message", [
    ({"gcs_request_retrys": {"max_retries": 680}}, "Invalid context resource identifier"),
    ({"gcs_request_retries": {"max_retrys": 680}}, "extra members"),
    ({"gcs_request_retries": {"max_retries": 0}}, "Expected integer in the range"),
    ({"experimental_gcs_rate_limiter": {"read_rate": 20}}, "ignores a rate limiter"),
], ids=["unknown name", "unknown key", "invalid value", "rate limiter"])
def test_context_settings_miao_cannot_pass_on_are_refused(settings, message):
    """At load time, not at a worker's first read."""
    with pytest.raises(ValidationError, match=message):
        MiaoConfig(**MINIMAL, tensorstore_context=settings)


@pytest.mark.parametrize("key, value, write", [
    ("cache_bytes", 1 << 30, "cache_pool: {total_bytes_limit: <bytes>}"),
    ("file_io_concurrency", 64, "file_io_concurrency: {limit: <n>}"),
])
def test_the_two_keys_tensorstore_context_replaced_say_what_to_write(key, value, write):
    with pytest.raises(ValidationError) as refused:
        MiaoConfig(**MINIMAL, **{key: value})
    assert f"`{key}` was replaced by `tensorstore_context`" in str(refused.value)
    assert f"`tensorstore_context: {{{write}}}`" in str(refused.value)


def test_a_config_with_context_settings_loads_from_its_own_dump():
    """mia-train expands a config by dumping it and loading the dump."""
    cfg = MiaoConfig(**MINIMAL, tensorstore_context=RETRIES)
    for dump in (cfg.model_dump(), cfg.model_dump(mode="json")):
        assert MiaoConfig(**dump).tensorstore_context == RETRIES
    assert MiaoConfig(**MiaoConfig(**MINIMAL).model_dump()).tensorstore_context == {}


# --- config ---------------------------------------------------------------------------------------


FORMATS = ["zarr2", "zarr3", "n5", "precomputed"]


def test_format_is_required_and_takes_four_values():
    vol = {"name": "v", "path": "/x", "image_key": "raw"}
    for fmt in FORMATS:
        assert VolumeConfig(**vol, format=fmt).format == fmt
    with pytest.raises(ValidationError, match="format"):
        VolumeConfig(**vol)
    with pytest.raises(ValidationError):
        VolumeConfig(**vol, format="hdf5")


def test_zarr_version_error_names_format():
    """`zarr_version` was replaced by `format`. The error says what to write."""
    vol = {"name": "v", "path": "/x", "image_key": "raw"}
    with pytest.raises(ValidationError, match="Write `format: zarr3` instead"):
        VolumeConfig(**vol, zarr_version="zarr3")


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_config_loads_from_its_own_dump(fmt):
    cfg = MiaoConfig(volumes=[{"name": "v", "path": "/x", "image_key": "raw", "format": fmt}],
                     resolutions=[[8, 8, 8]], output_axes="lcxyz", patch_size=[8, 8, 8])
    for dump in (cfg.model_dump(), cfg.model_dump(mode="json")):
        assert MiaoConfig(**dump).volumes[0].format == fmt


def test_a_saved_config_states_every_volumes_format(stores, tmp_path):
    cfg = MiaoConfig(volumes=[{"name": k, **stores[k]} for k in ("zarr", "precomputed")],
                     resolutions=[[8, 8, 8]], output_axes="lcxyz", patch_size=[8, 8, 8])
    saved = yaml.safe_load(cfg.to_yaml(tmp_path / "config.yaml"))
    assert [v["format"] for v in saved["volumes"]] == ["zarr2", "precomputed"]
