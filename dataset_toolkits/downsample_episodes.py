#!/usr/bin/env python3
"""Build a compact-resolution derivative of completed MI-World episodes.

RGB streams are decoded and encoded at the requested size.  The uint16 instance
mask is read sequentially from its compressed NPY member and resized with exact
nearest-neighbour sampling, so object IDs are never interpolated.  Everything
else in data.npz is retained unchanged.
"""

from __future__ import annotations

import argparse
import copy
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np


METADATA_FILES = {"manifest.json", "training_metadata.json", "validation.json"}


def _read_npy_header(handle):
    version = np.lib.format.read_magic(handle)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(handle)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(handle)
    if version == (3, 0):
        return np.lib.format._read_array_header(handle, version)
    raise ValueError(f"unsupported NPY version: {version}")


def _read_exact(handle, size: int) -> bytes:
    chunks = bytearray(size)
    view = memoryview(chunks)
    offset = 0
    while offset < size:
        count = handle.readinto(view[offset:])
        if not count:
            raise EOFError(f"NPY member ended after {offset} of {size} bytes")
        offset += count
    return bytes(chunks)


def downsample_mask_member(
    source_npz: Path, output_npy: Path, *, height: int, width: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Stream instance_mask.npy and write a nearest-neighbour NPY derivative."""
    with zipfile.ZipFile(source_npz) as archive, archive.open("instance_mask.npy") as source:
        shape, fortran_order, dtype = _read_npy_header(source)
        dtype = np.dtype(dtype)
        if fortran_order or len(shape) != 4:
            raise ValueError(f"expected C-order (T,A,H,W) mask, got {shape=}, {fortran_order=}")
        if dtype != np.dtype(np.uint16):
            raise ValueError(f"instance mask must be uint16, got {dtype}")
        frames, agents, source_height, source_width = map(int, shape)
        if height > source_height or width > source_width:
            raise ValueError("this command only supports spatial downsampling")
        y_indices = np.floor(np.arange(height) * source_height / height).astype(np.intp)
        x_indices = np.floor(np.arange(width) * source_width / width).astype(np.intp)
        output_shape = (frames, agents, height, width)
        target = np.lib.format.open_memmap(
            output_npy, mode="w+", dtype=dtype, shape=output_shape, fortran_order=False
        )
        frame_bytes = source_height * source_width * dtype.itemsize
        for frame_index in range(frames):
            for agent_index in range(agents):
                raw = _read_exact(source, frame_bytes)
                frame = np.frombuffer(raw, dtype=dtype).reshape(source_height, source_width)
                target[frame_index, agent_index] = frame[y_indices[:, None], x_indices]
        target.flush()
        del target
        if source.read(1):
            raise ValueError("unexpected trailing bytes in instance_mask.npy")
    return tuple(map(int, shape)), output_shape


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _probe_video(path: Path) -> dict[str, int | float]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries",
            "stream=width,height,nb_read_frames,r_frame_rate", "-of", "json", str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = map(int, stream["r_frame_rate"].split("/"))
    return {
        "width": int(stream["width"]), "height": int(stream["height"]),
        "frames": int(stream["nb_read_frames"]), "fps": numerator / denominator,
    }


def _rewrite_npz(source: Path, destination: Path, mask_npy: Path) -> None:
    """Copy existing compressed members verbatim and replace only the mask.

    Recompressing obs_voxel_mt would inflate hundreds of MiB per episode just
    to reproduce identical bytes.  The local ZIP records are therefore copied
    as-is; ZipInfo offsets are adjusted before Python writes a fresh central
    directory and the new mask member.
    """
    with zipfile.ZipFile(source, "r") as source_archive:
        ordered = sorted(source_archive.infolist(), key=lambda info: info.header_offset)
        boundaries = [info.header_offset for info in ordered[1:]] + [source_archive.start_dir]
        with zipfile.ZipFile(
            destination, "w", compression=zipfile.ZIP_DEFLATED,
            compresslevel=6, allowZip64=True,
        ) as target_archive:
            for info, end_offset in zip(ordered, boundaries):
                if info.filename == "instance_mask.npy":
                    continue
                source_archive.fp.seek(info.header_offset)
                record = source_archive.fp.read(end_offset - info.header_offset)
                cloned = copy.copy(info)
                cloned.header_offset = target_archive.fp.tell()
                target_archive.fp.write(record)
                target_archive.filelist.append(cloned)
                target_archive.NameToInfo[cloned.filename] = cloned
                target_archive._didModify = True
            target_archive.start_dir = target_archive.fp.tell()
            target_archive.write(
                mask_npy, arcname="instance_mask.npy",
                compress_type=zipfile.ZIP_DEFLATED, compresslevel=6,
            )


def convert_episode(
    source: Path, destination: Path, *, height: int, width: int, scratch_root: Path | None
) -> dict[str, object]:
    done = destination / "conversion.json"
    if done.exists():
        return {"episode": source.name, "status": "already_complete"}
    validation = json.loads((source / "validation.json").read_text())
    if not validation.get("usable"):
        return {"episode": source.name, "status": "skipped_not_usable"}
    manifest = json.loads((source / "manifest.json").read_text())
    source_height, source_width = int(manifest["height"]), int(manifest["width"])
    partial = destination.with_name(f".{destination.name}.partial-{os.getpid()}")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    started = time.time()
    try:
        for path in source.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(source)
            if path.name in METADATA_FILES or path.name == "data.npz" or path.suffix == ".mp4":
                continue
            _link_or_copy(path, partial / relative)

        video_probes = {}
        for name in manifest["agent_video_files"]:
            target = partial / name
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(source / name),
                    "-vf", f"scale={width}:{height}:flags=lanczos", "-c:v", "libx264",
                    "-preset", "veryfast", "-threads", "2", "-crf", "25",
                    "-pix_fmt", "yuv420p", str(target),
                ],
                check=True,
            )
            video_probes[name] = _probe_video(target)
        os.link(partial / manifest["agent_video_files"][0], partial / manifest["video_file"])

        scratch_root = scratch_root or partial
        scratch_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="miworld-mask-", dir=scratch_root) as temp_dir:
            mask_npy = Path(temp_dir) / "instance_mask.npy"
            source_mask_shape, output_mask_shape = downsample_mask_member(
                source / "data.npz", mask_npy, height=height, width=width
            )
            _rewrite_npz(source / "data.npz", partial / "data.npz", mask_npy)

        expected_frames = int(manifest["frames"])
        for name, probe in video_probes.items():
            if (probe["width"], probe["height"], probe["frames"]) != (
                width, height, expected_frames
            ):
                raise ValueError(f"bad derived video {name}: {probe}")
        with np.load(partial / "data.npz", allow_pickle=False) as dense:
            mask = dense["instance_mask"]
            if mask.shape != output_mask_shape or mask.dtype != np.uint16:
                raise ValueError(f"bad derived mask: {mask.shape}, {mask.dtype}")

        manifest.update({"width": width, "height": height})
        manifest["spatial_derivative"] = {
            "source_episode": str(source.resolve()),
            "source_resolution": [source_height, source_width],
            "output_resolution": [height, width],
            "rgb_filter": "lanczos",
            "instance_mask_filter": "nearest_floor_index",
            "instance_mask_source_shape": list(source_mask_shape),
            "instance_mask_output_shape": list(output_mask_shape),
        }
        (partial / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        metadata = json.loads((source / "training_metadata.json").read_text())
        metadata["data_sha256"] = hashlib.sha256((partial / "data.npz").read_bytes()).hexdigest()
        metadata["spatial_derivative"] = manifest["spatial_derivative"]
        (partial / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        validation["spatial_derivative_valid"] = True
        validation["spatial_derivative_resolution"] = [height, width]
        (partial / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
        conversion = {
            "schema_version": "miworld-spatial-derivative-v1",
            "source_episode": str(source.resolve()), "height": height, "width": width,
            "video_probes": video_probes, "mask_shape": list(output_mask_shape),
            "elapsed_seconds": time.time() - started,
        }
        (partial / "conversion.json").write_text(json.dumps(conversion, indent=2) + "\n")
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial.rename(destination)
        return {"episode": source.name, "status": "converted", **conversion}
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


def discover_episodes(source_root: Path):
    for split in sorted(path for path in source_root.iterdir() if path.is_dir()):
        if split.name.startswith((".", "_")) or split.name in {"code", "control", "queue", "queue_logs"}:
            continue
        for episode in sorted(split.iterdir()):
            if episode.is_dir() and (episode / "manifest.json").exists() and (
                episode / "validation.json"
            ).exists():
                yield split.name, episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--scratch-root", type=Path)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--shard-indices",
        help="comma-separated shard indices assigned to this process; overrides --shard-index",
    )
    args = parser.parse_args()
    if args.source_root.resolve() == args.output_root.resolve():
        raise ValueError("output-root must differ from source-root")
    shard_indices = (
        {int(value) for value in args.shard_indices.split(",")}
        if args.shard_indices else {args.shard_index}
    )
    if args.num_shards < 1 or not shard_indices or any(
        index < 0 or index >= args.num_shards for index in shard_indices
    ):
        raise ValueError("all shard indices must be in [0, num-shards)")
    jobs = [
        job for index, job in enumerate(discover_episodes(args.source_root))
        if index % args.num_shards in shard_indices
    ]
    if args.limit is not None:
        jobs = jobs[: args.limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    provenance = {
        "schema_version": "miworld-derived-dataset-v1",
        "source_root": str(args.source_root.resolve()),
        "resolution": [args.height, args.width],
        "rgb_filter": "lanczos", "instance_mask_filter": "nearest_floor_index",
    }
    provenance_path = args.output_root / "DERIVATION.json"
    try:
        with provenance_path.open("x") as handle:
            handle.write(json.dumps(provenance, indent=2) + "\n")
    except FileExistsError:
        # Multiple shards start at once. Another process may have created the
        # file but not finished writing it yet, so tolerate that short race.
        existing = None
        for _ in range(50):
            try:
                existing = json.loads(provenance_path.read_text())
                break
            except (json.JSONDecodeError, OSError):
                time.sleep(0.1)
        if existing is None:
            raise RuntimeError(
                f"could not read complete provenance: {provenance_path}"
            )
        if existing != provenance:
            raise ValueError(f"output root has a different derivation contract: {existing}")

    def run(job):
        split, source = job
        return convert_episode(
            source, args.output_root / split / source.name,
            height=args.height, width=args.width, scratch_root=args.scratch_root,
        )

    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            try:
                print(json.dumps(future.result(), ensure_ascii=False), flush=True)
            except Exception as exc:
                failed += 1
                split, source = futures[future]
                print(json.dumps({
                    "episode": str(source), "split": split, "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }, ensure_ascii=False), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
