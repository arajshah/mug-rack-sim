"""Build mug/rack MJCF without modifying the two baseline scene files.

Generated scenes use a 0.002 s timestep with implicitfast integration.
Scene generation supports custom mug poses, collision geometry, and rack peg endpoints.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from mugrack.spatial import (
    CUP_CENTER,
    CUP_HALF_HEIGHT,
    CUP_RADIUS,
    HANDLE_FROMTO,
    HANDLE_RADIUS,
    NOMINAL_PEG_FROMTO,
    format_fromto,
    parse_fromto,
    quat_normalize,
)

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets'

INERTIAL_POS = np.array([0.0, 0.01, 0.11])
INERTIAL_MASS = 0.35
INERTIAL_DIAG = np.array([0.0018, 0.0018, 0.0011])
POLE_RADIUS = 0.0375
BASE_RADIUS = 0.15


def _fmt(value) -> str:
    return f'{float(value):.6g}'


def _vec(values) -> str:
    return ' '.join(_fmt(v) for v in values)


def build_scene_xml(
    mug_pos,
    mug_quat=None,
    *,
    peg_endpoints=None,
    mug_scale: float = 1.0,
    pole_radius: float = POLE_RADIUS,
    show_collision: bool = False,
    meshdir: Path | None = None,
    mug: dict | None = None,
) -> str:
    """Return MJCF text for one placement and optional geometry change.

    ``mug_scale`` uniformly scales the mug collision geoms, the visual mesh,
    and the inertia (mass with volume, inertia with length^5). Peg endpoint
    overrides replace the named capsule fromto pairs. Collision primitives
    stay convex, which is required for the handle opening to exist.
    """
    if mug_scale <= 0:
        raise ValueError('mug_scale must be positive')
    scale = float(mug_scale)
    meshdir = Path(meshdir) if meshdir is not None else ASSETS
    peg_fromto = dict(NOMINAL_PEG_FROMTO)
    if peg_endpoints:
        for name, endpoints in peg_endpoints.items():
            if name not in peg_fromto:
                raise KeyError(name)
            a, b = endpoints
            peg_fromto[name] = format_fromto(a, b)

    if show_collision:
        mesh_rgba = '0.66 0.46 0.22 0.25'
        peg_rgba = '0.62 0.42 0.18 1'
        rack_rgba = '0.45 0.45 0.45 0.45'
    else:
        mesh_rgba = '0.66 0.46 0.22 1'
        peg_rgba = '0 0 0 0'
        rack_rgba = '0 0 0 0'

    mesh_scale = ''
    if abs(scale - 1.0) > 1e-12:
        mesh_scale = f' scale="{_fmt(scale)} {_fmt(scale)} {_fmt(scale)}"'

    quat = None if mug_quat is None else quat_normalize(mug_quat)
    quat_attr = ''
    if quat is not None and not np.allclose(quat, [1, 0, 0, 0], atol=1e-12):
        quat_attr = f' quat="{_vec(quat)}"'

    cup_pos = CUP_CENTER * scale
    cup_radius = CUP_RADIUS * scale
    cup_half = CUP_HALF_HEIGHT * scale
    inertial_pos = INERTIAL_POS * scale
    mass = INERTIAL_MASS * scale ** 3
    inertia = INERTIAL_DIAG * scale ** 5

    mug_visual_rgba = '0.20 0.56 0.81 1'
    cup_rgba = '0 0 0 0'
    handle_rgba = '0 0 0 0'
    handle_geom = []
    for name, fromto in HANDLE_FROMTO.items():
        a, b = parse_fromto(fromto)
        handle_geom.append((name, (a * scale, b * scale), HANDLE_RADIUS * scale))
    if mug is not None:
        cup_pos = np.asarray(mug['cup_center'], dtype=float)
        cup_radius = float(mug['cup_radius'])
        cup_half = float(mug['cup_half'])
        inertial_pos = np.asarray(mug['inertial_pos'], dtype=float)
        mass = float(mug['mass'])
        inertia = np.asarray(mug['diaginertia'], dtype=float)
        handle_geom = [
            (name, (np.asarray(a, dtype=float), np.asarray(b, dtype=float)), float(mug['handle_radius']))
            for name, (a, b) in zip(HANDLE_FROMTO, mug['capsules'])
        ]
        if mug.get('primitive_visual'):
            mug_visual_rgba = '0.20 0.56 0.81 0'
            cup_rgba = '0.20 0.56 0.81 0.28'
            handle_rgba = '0.12 0.32 0.58 0.95'
    handle_lines = []
    for name, (a, b), radius in handle_geom:
        handle_lines.append(
            f'      <geom name="{name}" type="capsule" fromto="{format_fromto(a, b)}" '
            f'size="{_fmt(radius)}" density="0" rgba="{handle_rgba}" friction="1.5 0.005 0.0001"/>'
        )

    peg_lines = []
    for name, fromto in peg_fromto.items():
        peg_lines.append(
            f'      <geom name="{name}" type="capsule" fromto="{fromto}" size="0.0125" '
            f'rgba="{peg_rgba}" friction="1.5 0.005 0.0001"/>'
        )

    body = f'''<mujoco model="mug-and-rack">
  <compiler angle="radian" meshdir="{meshdir}"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="640" offheight="480"/>
  </visual>
  <asset>
    <mesh name="rack_visual" file="rack_meters.obj"/>
    <mesh name="mug_visual" file="mug_upright.obj"{mesh_scale}/>
  </asset>
  <worldbody>
    <light pos="0 -1 1.6" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="1.2 1.2 0.01" rgba="0.8 0.82 0.84 1" friction="1.2 0.005 0.0001"/>
    <body name="rack" pos="0 0 0">
      <geom name="rack_visual" type="mesh" mesh="rack_visual" contype="0" conaffinity="0" density="0" rgba="{mesh_rgba}"/>
      <geom name="rack_base" type="cylinder" pos="0 0 0.00625" size="{_fmt(BASE_RADIUS)} 0.00625" rgba="{rack_rgba}" friction="1.5 0.005 0.0001"/>
      <geom name="rack_pole" type="cylinder" pos="0 0 0.275" size="{_fmt(pole_radius)} 0.275" rgba="{rack_rgba}" friction="1.5 0.005 0.0001"/>
{chr(10).join(peg_lines)}
    </body>
    <body name="mug" pos="{_vec(mug_pos)}"{quat_attr}>
      <freejoint name="mug_free"/>
      <inertial pos="{_vec(inertial_pos)}" mass="{_fmt(mass)}" diaginertia="{_vec(inertia)}"/>
      <geom name="mug_visual" type="mesh" mesh="mug_visual" contype="0" conaffinity="0" density="0" rgba="{mug_visual_rgba}"/>
      <geom name="mug_cup" type="cylinder" pos="{_vec(cup_pos)}" size="{_fmt(cup_radius)} {_fmt(cup_half)}" density="0" rgba="{cup_rgba}" friction="1.3 0.005 0.0001"/>
{chr(10).join(handle_lines)}
    </body>
  </worldbody>
</mujoco>
'''
    return body


def resolve_scene(ref: str | Path) -> Path:
    path = Path(ref)
    if path.is_absolute():
        return path
    return ROOT / path


def write_scene(path: Path, mug_pos, mug_quat=None, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_scene_xml(mug_pos, mug_quat, **kwargs))
    return path
