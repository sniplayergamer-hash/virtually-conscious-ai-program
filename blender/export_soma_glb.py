"""Export SOMA's MPFB female head bust + eyes + animation Shape Keys to static/soma_head.glb."""
import math
import bpy
import bmesh
from mathutils import Vector

OUT_GLB = r"c:\Users\mehme\Desktop\soma_mind\static\soma_head.glb"

human = bpy.data.objects.get("SomaFemale")
eye_l = bpy.data.objects.get("SomaEye_L")
eye_r = bpy.data.objects.get("SomaEye_R")
if not human or not eye_l or not eye_r:
    raise RuntimeError("SomaFemale / SomaEye_L / SomaEye_R sahnede bulunamadi!")

# Clean any previous export temp objects
for name in ("ExportSomaBust", "ExportSomaEye_L", "ExportSomaEye_R"):
    old = bpy.data.objects.get(name)
    if old:
        bpy.data.objects.remove(old, do_unlink=True)

# 1. Bake evaluated mesh (with Mask modifiers active so helpers are excluded, Subsurf=1 for smooth silhouette)
sub_mod = human.modifiers.get("SomaSubsurf")
prev_sub_levels = sub_mod.levels if sub_mod else None
if sub_mod:
    sub_mod.levels = 1
bpy.context.view_layer.update()

deps = bpy.context.evaluated_depsgraph_get()
eval_obj = human.evaluated_get(deps)
eval_mesh = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=deps)

if sub_mod and prev_sub_levels is not None:
    sub_mod.levels = prev_sub_levels

bust = bpy.data.objects.new("ExportSomaBust", eval_mesh)
bpy.context.collection.objects.link(bust)

# Compute head pivot from eyes
eye_l_w = eye_l.matrix_world.translation.copy()
eye_r_w = eye_r.matrix_world.translation.copy()
eye_z = 0.5 * (eye_l_w.z + eye_r_w.z)
eye_y = 0.5 * (eye_l_w.y + eye_r_w.y)
pivot = Vector((0.0, eye_y + 0.028, eye_z - 0.015))
lip_z_local = (eye_z - 0.056) - pivot.z
eye_z_local = eye_z - pivot.z
eye_y_local = eye_y - pivot.y

# Crop below upper chest (z < eye_z - 0.25) and shift so head pivot is at (0, 0, 0)
bm = bmesh.new()
bm.from_mesh(bust.data)
to_del = [v for v in bm.verts if v.co.z < (eye_z - 0.24)]
if to_del:
    bmesh.ops.delete(bm, geom=to_del, context="VERTS")
for v in bm.verts:
    v.co -= pivot
bm.normal_update()
bm.to_mesh(bust.data)
bm.free()

for poly in bust.data.polygons:
    poly.use_smooth = True

# 2. Add clean Morph Targets (Shape Keys) for real-time Three.js animation
def gauss(x, y, z, cx, cy, cz, sx, sy, sz):
    return math.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2 + ((z - cz) / sz) ** 2))


basis = bust.shape_key_add(name="Basis", from_mix=False)


def add_sk(name: str, fn):
    sk = bust.shape_key_add(name=name, from_mix=False)
    for i, v in enumerate(basis.data):
        sk.data[i].co = fn(v.co.copy())
    return sk


add_sk(
    "blink",
    lambda c: Vector((
        c.x,
        c.y,
        c.z - 0.0115 * (
            gauss(c.x, 0.0, c.z, -0.028, 0.0, eye_z_local + 0.008, 0.016, 1.0, 0.009)
            + gauss(c.x, 0.0, c.z, 0.028, 0.0, eye_z_local + 0.008, 0.016, 1.0, 0.009)
        ),
    )) if c.y < eye_y_local + 0.018 else c,
)

add_sk(
    "jaw_open",
    lambda c: Vector((
        c.x,
        c.y + 0.005 * gauss(abs(c.x), 0.0, c.z, 0.0, 0.0, lip_z_local - 0.022, 0.042, 1.0, 0.032),
        c.z - 0.018 * gauss(abs(c.x), 0.0, c.z, 0.0, 0.0, lip_z_local - 0.016, 0.036, 1.0, 0.028),
    )) if (c.y < eye_y_local + 0.035 and c.z < lip_z_local + 0.002) else c,
)

add_sk(
    "smile",
    lambda c: Vector((
        c.x + math.copysign(0.006, c.x) * gauss(abs(c.x), 0.0, c.z, 0.024, 0.0, lip_z_local, 0.016, 1.0, 0.013),
        c.y + 0.005 * gauss(abs(c.x), 0.0, c.z, 0.024, 0.0, lip_z_local, 0.016, 1.0, 0.013),
        c.z + 0.008 * gauss(abs(c.x), 0.0, c.z, 0.024, 0.0, lip_z_local, 0.016, 1.0, 0.013),
    )) if c.y < eye_y_local + 0.025 else c,
)

add_sk(
    "brow_up",
    lambda c: Vector((
        c.x,
        c.y,
        c.z + 0.008 * gauss(abs(c.x), 0.0, c.z, 0.026, 0.0, eye_z_local + 0.022, 0.028, 1.0, 0.012),
    )) if c.y < eye_y_local + 0.025 else c,
)

# 3. Duplicate eyes shifted by -pivot so they sit in exact sockets
def clone_eye(src_obj, new_name: str):
    m = src_obj.data.copy()
    obj = bpy.data.objects.new(new_name, m)
    bpy.context.collection.objects.link(obj)
    obj.location = src_obj.matrix_world.translation - pivot
    return obj


ex_l = clone_eye(eye_l, "ExportSomaEye_L")
ex_r = clone_eye(eye_r, "ExportSomaEye_R")

# Select only export objects and write GLB
bpy.ops.object.select_all(action="DESELECT")
for o in (bust, ex_l, ex_r):
    o.select_set(True)
bpy.context.view_layer.objects.active = bust

bpy.ops.export_scene.gltf(
    filepath=OUT_GLB,
    export_format="GLB",
    use_selection=True,
    export_yup=True,
    export_apply=False,
    export_morph=True,
    export_materials="EXPORT",
)

# Remove temporary export clones so the user's Blender scene stays clean
for o in (bust, ex_l, ex_r):
    bpy.data.objects.remove(o, do_unlink=True)

import os
RESULT = {
    "glb_path": OUT_GLB,
    "size_kb": round(os.path.getsize(OUT_GLB) / 1024, 1),
    "shape_keys": ["Basis", "blink", "jaw_open", "smile", "brow_up"],
}
