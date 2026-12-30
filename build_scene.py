#!/usr/bin/env python3
"""Prepare Skye's OBJ files and an initial mug-on-rack MuJoCo scene.

This starter uses visually faithful OBJ geometry but approximate *convex primitive*
collision geometry. The mug handle needs multiple collision capsules to leave its
opening clear; a single concave mesh geom would collide as its convex hull.

The object scale, colliders and initial pose are exploratory approximations, not
measurements validated by Skye or ground-truth success conditions.
The handle opening stays clear because the handle is built from several capsules, not one concave mesh.
The module generates two baseline scene XML files with different initial mug positions.
Collision geometry uses convex primitives rather than the visual meshes.
Each generated scene is checked for XML syntax before it is written to disk.
"""
from pathlib import Path
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
ASSETS = HERE / 'assets'
SCALE = 0.05  # mesh units -> metres, assumed for this first visualization


def rewrite_vertices(src: Path, dst: Path, transform):
    if not src.exists():
        raise FileNotFoundError(f'Missing mesh: {src}')
    lines = []
    # Transform vertex positions while preserving all other OBJ records.
    for line in src.read_text().splitlines():
        if line.startswith('v '):
            _, x, y, z = line.split()[:4]
            x, y, z = transform(float(x), float(y), float(z))
            lines.append(f'v {x:.9g} {y:.9g} {z:.9g}')
        else:
            lines.append(line)
    dst.write_text('\n'.join(lines) + '\n')


def _prepare_meshes():
    # The mug's raw coordinates have its axis along Y, with base at Y=0.
    # Center its body, rotate Y -> Z, and let the handle point along +Y.
    rewrite_vertices(
        ASSETS / 'm1.obj', ASSETS / 'mug_upright.obj',
        lambda x, y, z: (
            SCALE * (x - 11.94085),
            SCALE * (-z - 4.863153),
            SCALE * y,
        ),
    )
    # Rack OBJ already has its axis along +Z.
    rewrite_vertices(
        ASSETS / 'mug_tree_min_b2_rot.obj', ASSETS / 'rack_meters.obj',
        lambda x, y, z: (SCALE * x, SCALE * y, SCALE * z),
    )

HEADER = '''<mujoco model="mug-and-rack">
  <compiler angle="radian" meshdir="assets"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <asset>
    <mesh name="rack_visual" file="rack_meters.obj"/>
    <mesh name="mug_visual" file="mug_upright.obj"/>
  </asset>
  <worldbody>
    <light pos="0 -1 1.6" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="1.2 1.2 0.01" rgba="0.8 0.82 0.84 1" friction="1.2 0.005 0.0001"/>
    <body name="rack" pos="0 0 0">
      <geom name="rack_visual" type="mesh" mesh="rack_visual" contype="0" conaffinity="0" density="0" rgba="0.66 0.46 0.22 1"/>
      <!-- Rack collision uses 1 base + 1 pole + 4 sloping pegs; a single rack mesh would use its convex hull. -->
      <geom name="rack_base" type="cylinder" pos="0 0 0.00625" size="0.15 0.00625" rgba="0 0 0 0" friction="1.5 0.005 0.0001"/>
      <geom name="rack_pole" type="cylinder" pos="0 0 0.275" size="0.0375 0.275" rgba="0 0 0 0" friction="1.5 0.005 0.0001"/>
      <geom name="rack_peg_x_pos" type="capsule" fromto="0 0 0.194 0.15 0 0.265" size="0.0125" rgba="0 0 0 0" friction="1.5 0.005 0.0001"/>
      <geom name="rack_peg_x_neg" type="capsule" fromto="0 0 0.194 -0.15 0 0.265" size="0.0125" rgba="0 0 0 0" friction="1.5 0.005 0.0001"/>
      <geom name="rack_peg_y_pos" type="capsule" fromto="0 0 0.394 0 0.14 0.466" size="0.0125" rgba="0 0 0 0" friction="1.5 0.005 0.0001"/>
      <geom name="rack_peg_y_neg" type="capsule" fromto="0 0 0.394 0 -0.14 0.466" size="0.0125" rgba="0 0 0 0" friction="1.5 0.005 0.0001"/>
    </body>
    <body name="mug" pos="MUG_X MUG_Y MUG_Z">
      <freejoint name="mug_free"/>
      <inertial pos="0 0.01 0.11" mass="0.35" diaginertia="0.0018 0.0018 0.0011"/>
      <geom name="mug_visual" type="mesh" mesh="mug_visual" contype="0" conaffinity="0" density="0" rgba="0.20 0.56 0.81 1"/>
      <!-- Approximate collision proxy: cup + 4 handle segments, leaving a real hole. -->
      <geom name="mug_cup" type="cylinder" pos="0 0 0.107" size="0.076 0.105" density="0" rgba="0 0 0 0" friction="1.3 0.005 0.0001"/>
      <geom name="mug_handle_lower" type="capsule" fromto="0 0.069 0.063 0 0.114 0.078" size="0.010" density="0" rgba="0 0 0 0" friction="1.5 0.005 0.0001"/>
      <geom name="mug_handle_outer_lower" type="capsule" fromto="0 0.114 0.078 0 0.132 0.133" size="0.010" density="0" rgba="0 0 0 0" friction="1.5 0.005 0.0001"/>
      <geom name="mug_handle_outer_upper" type="capsule" fromto="0 0.132 0.133 0 0.105 0.165" size="0.010" density="0" rgba="0 0 0 0" friction="1.5 0.005 0.0001"/>
      <geom name="mug_handle_upper" type="capsule" fromto="0 0.105 0.165 0 0.069 0.165" size="0.010" density="0" rgba="0 0 0 0" friction="1.5 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
'''

# Initial placements are guesses deliberately exposed for tuning.
# Mug x=0.115 puts its handle loop across the rack's +X peg.
# y=-0.102 puts the loop hole near y=0; z=0.128 puts its center at peg height.
SCENARIOS = {
    'mug_on_rack.xml': (0.115, -0.102, 0.128),
    'mug_miss.xml': (0.42, -0.102, 0.128),
}


def main():
    """Rewrite visual meshes and the two baseline scene files.

    Importing this module does not write anything. The baseline scenes are the
    reference placements; trial and geometry XMLs are written elsewhere.
    """
    _prepare_meshes()
    for filename, (x, y, z) in SCENARIOS.items():
        content = HEADER.replace('MUG_X', str(x)).replace('MUG_Y', str(y)).replace('MUG_Z', str(z))
        ET.fromstring(content)  # XML syntax validation; does not compile MuJoCo model
        (HERE / filename).write_text(content)
        print(f'Created {HERE / filename} (mug pos=({x}, {y}, {z}))')
    print('Prepared visual meshes: assets/mug_upright.obj, assets/rack_meters.obj')


if __name__ == '__main__':
    main()
