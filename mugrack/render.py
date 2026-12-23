"""Offscreen review frames and a few short trajectory videos.

Review images do not include the detector prediction. Time stamps mark the
panels so a fall and a hang can be told apart without reading the CSV.
Saved joint positions are replayed to generate review panels, closeups, and video frames.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'osmesa')

import mujoco
import numpy as np

from mugrack.scene import resolve_scene

# 5x7 glyphs, '#' is ink. Enough for the panel stamps.
_FONT = {
    '0': ('###', '# #', '# #', '# #', '###'),
    '1': (' # ', '## ', ' # ', ' # ', '###'),
    '2': ('###', '  #', '###', '#  ', '###'),
    '3': ('###', '  #', '###', '  #', '###'),
    '4': ('# #', '# #', '###', '  #', '  #'),
    '5': ('###', '#  ', '###', '  #', '###'),
    '6': ('###', '#  ', '###', '# #', '###'),
    '7': ('###', '  #', '  #', '  #', '  #'),
    '8': ('###', '# #', '###', '# #', '###'),
    '9': ('###', '# #', '###', '  #', '###'),
    's': (' ##', '#  ', ' # ', '  #', '## '),
    't': ('###', ' # ', ' # ', ' # ', ' # '),
    '=': ('   ', '###', '   ', '###', '   '),
    ' ': ('   ', '   ', '   ', '   ', '   '),
}


def write_png(path: Path, rgb: np.ndarray) -> None:
    import struct
    import zlib

    image = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width, channels = image.shape
    if channels != 3:
        raise ValueError('expected HxWx3 uint8 image')
    raw = b''.join(b'\x00' + image[y].tobytes() for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b'\x89PNG\r\n\x1a\n'
    png += chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress(raw, 9))
    png += chunk(b'IEND', b'')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _stamp(image: np.ndarray, text: str) -> None:
    scale = 3
    x0, y0 = 8, 8
    cursor = x0
    for char in text:
        glyph = _FONT.get(char, _FONT[' '])
        for row, bits in enumerate(glyph):
            for col, bit in enumerate(bits):
                if bit != '#':
                    continue
                y = y0 + row * scale
                x = cursor + col * scale
                image[y:y + scale, x:x + scale] = (0, 0, 0)
                image[y + 1:y + scale + 1, x + 1:x + scale + 1] = (255, 255, 255)
        cursor += (3 + 1) * scale


def _camera(mug_xyz) -> mujoco.MjvCamera:
    mug = np.asarray(mug_xyz, dtype=float)
    rack = np.array([0.08, 0.0, 0.20])
    look = 0.55 * rack + 0.45 * np.array([mug[0], mug[1], float(np.clip(mug[2], 0.02, 0.6))])
    span = float(np.linalg.norm(np.array([mug[0], mug[1], mug[2]]) - look))
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = look
    camera.distance = float(np.clip(1.05 + span, 1.15, 2.4))
    camera.azimuth = 132.0
    camera.elevation = -24.0
    return camera


def _close_camera(mug_xyz) -> mujoco.MjvCamera:
    mug = np.asarray(mug_xyz, dtype=float)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [mug[0], mug[1], mug[2] + 0.08]
    camera.distance = 0.45
    camera.azimuth = 115.0
    camera.elevation = -18.0
    return camera


def _apply_qpos(model, data, qpos) -> None:
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[: len(qpos)] = qpos
    mujoco.mj_forward(model, data)


def make_renderer(model, width: int, height: int) -> mujoco.Renderer:
    if int(model.vis.global_.offwidth) < width:
        model.vis.global_.offwidth = width
    if int(model.vis.global_.offheight) < height:
        model.vis.global_.offheight = height
    return mujoco.Renderer(model, height=height, width=width)


def _grab(renderer, data, camera) -> np.ndarray:
    renderer.update_scene(data, camera=camera)
    frame = renderer.render()
    return np.ascontiguousarray(frame, dtype=np.uint8)


def _index_at(times: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(times - target)))


def review_image(model, renderer, times, qpos, labels) -> np.ndarray:
    data = mujoco.MjData(model)
    final = qpos[-1, :3]
    camera = _camera(final)
    panels = []
    for label, index in labels:
        _apply_qpos(model, data, qpos[index])
        frame = _grab(renderer, data, camera)
        _stamp(frame, label)
        panels.append(frame)
    top = np.concatenate(panels[0:2], axis=1)
    bottom = np.concatenate(panels[2:4], axis=1)
    return np.concatenate([top, bottom], axis=0)


def render_reviews(model_path: Path, jobs: list[dict], out_dir: Path, width: int = 320, height: int = 240) -> list[Path]:
    """Write a 4-panel PNG per job.

    Each job needs ``trial_id``, ``trajectory`` (npz with time and qpos).
    """
    model = mujoco.MjModel.from_xml_path(str(resolve_scene(model_path)))
    renderer = make_renderer(model, width, height)
    written = []
    try:
        for job in jobs:
            with np.load(job['trajectory']) as blob:
                times = np.asarray(blob['time'], dtype=float)
                qpos = np.asarray(blob['qpos'], dtype=float)
            indices = [
                ('t=0s', _index_at(times, 0.0)),
                ('t=2s', _index_at(times, 2.0)),
                ('t=8s', _index_at(times, 8.0)),
                ('t=15s', len(times) - 1),
            ]
            image = review_image(model, renderer, times, qpos, indices)
            path = Path(out_dir) / f"{job['trial_id']}.png"
            write_png(path, image)
            written.append(path)
    finally:
        renderer.close()
    return written


def render_closeups(model_path: Path, jobs: list[dict], out_dir: Path, width: int = 640, height: int = 480) -> list[Path]:
    """Final-time close view for trials whose 4-panel image is hard to judge."""
    model = mujoco.MjModel.from_xml_path(str(resolve_scene(model_path)))
    renderer = make_renderer(model, width, height)
    data = mujoco.MjData(model)
    written = []
    try:
        for job in jobs:
            with np.load(job['trajectory']) as blob:
                qpos = np.asarray(blob['qpos'][-1], dtype=float)
            _apply_qpos(model, data, qpos)
            frame = _grab(renderer, data, _close_camera(qpos[:3]))
            path = Path(out_dir) / f"{job['trial_id']}_close.png"
            write_png(path, frame)
            written.append(path)
    finally:
        renderer.close()
    return written


def fixed_rack_camera() -> mujoco.MjvCamera:
    """One camera for the representative clips so the rack stays in the same place."""
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.10, 0.0, 0.24]
    camera.distance = 1.55
    camera.azimuth = 132.0
    camera.elevation = -22.0
    return camera


def render_video(
    model_path: Path,
    trajectory: Path,
    out_path: Path,
    fps: int = 20,
    width: int = 480,
    height: int = 360,
    *,
    stride: int = 1,
    camera: mujoco.MjvCamera | None = None,
    label: str | None = None,
) -> Path:
    model = mujoco.MjModel.from_xml_path(str(resolve_scene(model_path)))
    renderer = make_renderer(model, width, height)
    data = mujoco.MjData(model)
    try:
        with np.load(trajectory) as blob:
            qpos = np.asarray(blob['qpos'], dtype=float)
        if camera is None:
            camera = _camera(qpos[-1, :3])
        frames = []
        for row in qpos[:: max(1, stride)]:
            _apply_qpos(model, data, row)
            frames.append(_grab(renderer, data, camera))
    finally:
        renderer.close()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = b''.join(np.ascontiguousarray(frame, dtype=np.uint8).tobytes() for frame in frames)
    command = [
        'ffmpeg', '-y', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps),
        '-i', '-', '-an', '-vcodec', 'libx264', '-pix_fmt', 'yuv420p', str(out_path),
    ]
    subprocess.run(command, input=raw, check=True)
    if label:
        _burn_label(out_path, label)
    return out_path


def _burn_label(path: Path, text: str) -> None:
    """Draw the trial id and outcome on the clip. Spaces are allowed; colons are not."""
    font = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    safe = text.replace(':', ' ').replace("'", '')
    labeled = path.with_suffix('.labeled.mp4')
    filt = (
        f"drawtext=fontfile={font}:text='{safe}':fontsize=22:fontcolor=white:"
        "box=1:boxcolor=black@0.55:boxborderw=8:x=16:y=16"
    )
    subprocess.run(
        ['ffmpeg', '-y', '-loglevel', 'error', '-i', str(path), '-vf', filt, '-an',
         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(labeled)],
        check=True,
    )
    labeled.replace(path)


def representative_video_ids(trials: list[dict]) -> list[str]:
    """Six review videos: both baselines, one clear success, one miss, two borderline."""
    wanted = (
        ('baseline_success', 1),
        ('baseline_miss', 1),
        ('clear_success', 1),
        ('obvious_miss', 1),
        ('borderline', 2),
    )
    chosen = []
    for category, count in wanted:
        got = 0
        for trial in trials:
            if trial.get('category') == category:
                chosen.append(trial['trial_id'])
                got += 1
                if got == count:
                    break
    return chosen
