"""Build SOMA matching Image #1: realistic young female human (MPFB2 + MakeHuman System Assets:
young_caucasian_female skin, long01 wavy dark hair, eyebrow002, eyelashes02, high-poly eyes),
then export clean bust + hair + eyes + lashes + brows + Shape Keys to static/soma_head.glb."""
import math
import os
import bpy
import bmesh
from mathutils import Vector

from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService
from bl_ext.blender_org.mpfb.services.assetservice import AssetService
from bl_ext.blender_org.mpfb.services.materialservice import MaterialService

OUT_BLEND = r"c:\Users\mehme\Desktop\soma_mind\blender\soma_head.blend"
OUT_GLB = r"c:\Users\mehme\Desktop\soma_mind\static\soma_head.glb"

# 1. Clean scene
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
for col in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
    for item in list(col):
        if item.users == 0:
            col.remove(item)

# 2. Create real-meter young female human
human = HumanService.create_human(
    mask_helpers=True,
    detailed_helpers=True,
    extra_vertex_groups=True,
    feet_on_ground=True,
    scale=0.1,
)
human.name = "SomaFemale"

for prop, val in (
    ("MPFB_HUM_gender", 0.0),
    ("MPFB_HUM_age", 0.36),
    ("MPFB_HUM_muscle", 0.30),
    ("MPFB_HUM_weight", 0.38),
    ("MPFB_HUM_proportions", 0.55),
    ("MPFB_HUM_african", 0.0),
    ("MPFB_HUM_asian", 0.08),
    ("MPFB_HUM_caucasian", 0.92),
):
    if hasattr(human, prop):
        try:
            setattr(human, prop, val)
        except Exception:
            pass
TargetService.reapply_macro_details(human)

# Apply photorealistic young female human skin (Makeskin -> clean Image Texture Principled BSDF for glTF!)
skins = AssetService.list_mhmat_assets("skins")
skin_path = next((s for s in skins if "young_caucasian_female" in str(s).lower()), skins[0] if skins else None)
if skin_path:
    HumanService.set_character_skin(skin_path, human, skin_type="MAKESKIN", material_instances=False)

# Ensure skin material is strictly OPAQUE (no accidental Alpha link causing nose/mouth cutouts in glTF!)
for mat in human.data.materials:
    if not mat or not mat.use_nodes:
        continue
    if hasattr(mat, "blend_method"):
        mat.blend_method = "OPAQUE"
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf:
        for lnk in list(bsdf.inputs["Alpha"].links):
            nt.links.remove(lnk)
        bsdf.inputs["Alpha"].default_value = 1.0
        bsdf.inputs["Roughness"].default_value = 0.50
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.35

# 3. Attach real MPFB Eyes, Eyebrows, Eyelashes, and Long Wavy Hair
def pick_asset(kind: str, preferred_sub: str):
    items = AssetService.list_mhclo_assets(kind)
    for it in items:
        if preferred_sub in str(it).lower():
            return it
    return items[0] if items else None


eye_obj = HumanService.add_mhclo_asset(pick_asset("eyes", "high-poly"), human, asset_type="eyes", subdiv_levels=1, material_type="MAKESKIN")
brow_obj = HumanService.add_mhclo_asset(pick_asset("eyebrows", "eyebrow002"), human, asset_type="eyebrows", subdiv_levels=0, material_type="MAKESKIN")
lash_obj = HumanService.add_mhclo_asset(pick_asset("eyelashes", "eyelashes02"), human, asset_type="eyelashes", subdiv_levels=0, material_type="MAKESKIN")
hair_obj = HumanService.add_mhclo_asset(pick_asset("hair", "long01"), human, asset_type="hair", subdiv_levels=0, material_type="MAKESKIN")

# Darken hair, brows, and lashes to rich natural dark brunette (matching Image #1!)
def tint_dark_brunette(obj, tint=(0.14, 0.10, 0.09, 1.0), rough=0.42):
    if not obj or not obj.data.materials:
        return
    for mat in obj.data.materials:
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        bsdf.inputs["Roughness"].default_value = rough
        if bsdf.inputs["Base Color"].is_linked:
            src_sock = bsdf.inputs["Base Color"].links[0].from_socket
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 0.85
            mix.inputs["B"].default_value = tint
            nt.links.new(src_sock, mix.inputs["A"])
            nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        else:
            bsdf.inputs["Base Color"].default_value = tint


tint_dark_brunette(hair_obj, (0.12, 0.09, 0.08, 1.0), 0.45)
tint_dark_brunette(brow_obj, (0.09, 0.07, 0.06, 1.0), 0.50)
tint_dark_brunette(lash_obj, (0.04, 0.04, 0.05, 1.0), 0.35)

# Smooth shading on all meshes
for o in (human, eye_obj, brow_obj, lash_obj, hair_obj):
    if o and o.type == "MESH":
        for p in o.data.polygons:
            p.use_smooth = True

# 4. Measure exact evaluated eye & mouth coordinates for framing + bust crop
mask_states = []
for mod in human.modifiers:
    if mod.type == "MASK":
        mask_states.append((mod, mod.show_viewport))
        mod.show_viewport = False
bpy.context.view_layer.update()

deps = bpy.context.evaluated_depsgraph_get()
ev_h = human.evaluated_get(deps)
ev_m = ev_h.to_mesh()
mw = human.matrix_world


def vg_center(vg_name: str):
    vg = human.vertex_groups.get(vg_name)
    if not vg:
        return None
    idx = vg.index
    pts = [mw @ v.co for v in ev_m.vertices if any(g.group == idx and g.weight > 0.3 for g in v.groups)]
    if not pts:
        return None
    return sum(pts, Vector((0.0, 0.0, 0.0))) / len(pts)


eye_l_w = vg_center("helper-l-eye") or Vector((0.028, -0.103, 1.386))
eye_r_w = vg_center("helper-r-eye") or Vector((-0.028, -0.103, 1.386))
teeth_u = vg_center("helper-upper-teeth")
teeth_l = vg_center("helper-lower-teeth")
ev_h.to_mesh_clear()

for mod, prev in mask_states:
    mod.show_viewport = prev
bpy.context.view_layer.update()

eye_z = 0.5 * (eye_l_w.z + eye_r_w.z)
eye_y = 0.5 * (eye_l_w.y + eye_r_w.y)
lip_z = 0.5 * (teeth_u.z + teeth_l.z) if (teeth_u and teeth_l) else (eye_z - 0.056)
pivot = Vector((0.0, eye_y + 0.028, eye_z - 0.022))

# 5. Cinematic Blue-Cyan Studio Lighting & Front Portrait Camera matching Image #1!
world = bpy.context.scene.world
if world is None:
    world = bpy.data.worlds.new("SomaWorld")
    bpy.context.scene.world = world
world.use_nodes = True
bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
if bg:
    bg.inputs["Color"].default_value = (0.008, 0.018, 0.032, 1.0)
    bg.inputs["Strength"].default_value = 0.4


def add_light(name, loc, target, energy, color, size=0.45):
    ldata = bpy.data.lights.new(name, type="AREA")
    ldata.energy = energy
    ldata.color = color
    ldata.size = size
    lobj = bpy.data.objects.new(name, ldata)
    bpy.context.collection.objects.link(lobj)
    lobj.location = Vector(loc)
    lobj.rotation_euler = (Vector(target) - lobj.location).to_track_quat("-Z", "Y").to_euler()
    return lobj


add_light("KeyLight_CyanFront", (0.20, eye_y - 0.52, eye_z + 0.08), pivot, 14.0, (0.58, 0.88, 1.0), 0.55)
add_light("RimLight_ElectricBlue", (-0.42, eye_y + 0.20, eye_z + 0.05), pivot, 22.0, (0.05, 0.72, 1.0), 0.45)
add_light("FillLight_WarmSkin", (-0.32, eye_y - 0.48, eye_z + 0.14), pivot, 6.5, (1.0, 0.86, 0.76), 0.60)

cam_data = bpy.data.cameras.new("SomaPortraitCam")
cam_data.lens = 85.0
cam_obj = bpy.data.objects.new("SomaPortraitCam", cam_data)
bpy.context.collection.objects.link(cam_obj)
cam_obj.location = Vector((0.0, eye_y - 0.39, eye_z - 0.015))
cam_obj.rotation_euler = (Vector((0.0, eye_y + 0.01, eye_z - 0.025)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.scene.camera = cam_obj

for ws in bpy.data.workspaces:
    if ws.name.lower() in ("layout", "yerleşim"):
        bpy.context.window.workspace = ws
        break
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        for space in area.spaces:
            if space.type == "VIEW_3D":
                space.shading.type = "RENDERED"
                space.overlay.show_overlays = False
                space.region_3d.view_perspective = "CAMERA"

bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)

# 6. Build Clean Export Clones (Bust + Eyes + Brows + Lashes + Hair) centered at (0,0,0) with Shape Keys
def bake_export_clone(src_obj, new_name: str, crop_z: float | None = None, body_only: bool = False):
    d = bpy.context.evaluated_depsgraph_get()
    ev = src_obj.evaluated_get(d)
    m = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=d)
    obj = bpy.data.objects.new(new_name, m)
    bpy.context.collection.objects.link(obj)

    # Identify non-body helper vertices before bmesh ops if requested
    body_keep_indices = None
    if body_only:
        vg_body = src_obj.vertex_groups.get("body")
        if vg_body is not None:
            b_idx = vg_body.index
            body_keep_indices = {
                v.index
                for v in obj.data.vertices
                if any(g.group == b_idx and g.weight > 0.1 for g in v.groups)
            }

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    mw_s = src_obj.matrix_world
    for v in bm.verts:
        v.co = (mw_s @ v.co) - pivot

    to_del = set()
    if body_keep_indices is not None and len(body_keep_indices) > 1000:
        for v in bm.verts:
            if v.index not in body_keep_indices:
                to_del.add(v)
    if crop_z is not None:
        z_lim = crop_z - pivot.z
        for v in bm.verts:
            if v.co.z < z_lim:
                to_del.add(v)
    if to_del:
        bmesh.ops.delete(bm, geom=list(to_del), context="VERTS")

    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


exp_bust = bake_export_clone(human, "ExportSomaBust", crop_z=eye_z - 0.28, body_only=True)
exp_eyes = bake_export_clone(eye_obj, "ExportSomaEyes") if eye_obj else None
exp_brows = bake_export_clone(brow_obj, "ExportSomaBrows") if brow_obj else None
exp_lashes = bake_export_clone(lash_obj, "ExportSomaLashes") if lash_obj else None
exp_hair = bake_export_clone(hair_obj, "ExportSomaHair") if hair_obj else None

# Nudge eyeballs slightly deeper (+0.0022m into socket) so outer cornea rim never pokes through eyelids
if exp_eyes is not None:
    bm_e = bmesh.new()
    bm_e.from_mesh(exp_eyes.data)
    for v in bm_e.verts:
        v.co.y += 0.0022
    bm_e.normal_update()
    bm_e.to_mesh(exp_eyes.data)
    bm_e.free()

# Sculpt soft natural waves & fullness into ExportSomaHair lower strands (matching Image #1)
if exp_hair is not None:
    bm_h = bmesh.new()
    bm_h.from_mesh(exp_hair.data)
    for v in bm_h.verts:
        # Lower strands below forehead get gentle natural waves & slight outward volume
        w = max(0.0, min(1.0, (0.04 - v.co.z) * 4.5))
        if w > 0.0:
            v.co.x += math.sin(v.co.z * 38.0 + v.co.y * 12.0) * 0.0075 * w
            v.co.y += math.cos(v.co.z * 32.0 + v.co.x * 16.0) * 0.0055 * w
            v.co.x *= 1.0 + 0.08 * w
    bm_h.normal_update()
    bm_h.to_mesh(exp_hair.data)
    bm_h.free()

# Add Shape Keys on ExportSomaBust
eye_z_loc = eye_z - pivot.z
eye_y_loc = eye_y - pivot.y
lip_z_loc = lip_z - pivot.z


def gauss(x, y, z, cx, cy, cz, sx, sy, sz):
    return math.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2 + ((z - cz) / sz) ** 2))


basis = exp_bust.shape_key_add(name="Basis", from_mix=False)


def add_sk(name: str, fn):
    sk = exp_bust.shape_key_add(name=name, from_mix=False)
    for i, v in enumerate(basis.data):
        sk.data[i].co = fn(v.co.copy())
    return sk


add_sk(
    "blink",
    lambda c: Vector((
        c.x,
        c.y,
        c.z - 0.0115 * (
            gauss(c.x, 0.0, c.z, -0.028, 0.0, eye_z_loc + 0.008, 0.016, 1.0, 0.009)
            + gauss(c.x, 0.0, c.z, 0.028, 0.0, eye_z_loc + 0.008, 0.016, 1.0, 0.009)
        ),
    )) if c.y < eye_y_loc + 0.018 else c,
)
add_sk(
    "jaw_open",
    lambda c: Vector((
        c.x,
        c.y + 0.005 * gauss(abs(c.x), 0.0, c.z, 0.0, 0.0, lip_z_loc - 0.022, 0.042, 1.0, 0.032),
        c.z - 0.018 * gauss(abs(c.x), 0.0, c.z, 0.0, 0.0, lip_z_loc - 0.016, 0.036, 1.0, 0.028),
    )) if (c.y < eye_y_loc + 0.035 and c.z < lip_z_loc + 0.002) else c,
)
add_sk(
    "smile",
    lambda c: Vector((
        c.x + math.copysign(0.006, c.x) * gauss(abs(c.x), 0.0, c.z, 0.024, 0.0, lip_z_loc, 0.016, 1.0, 0.013),
        c.y + 0.005 * gauss(abs(c.x), 0.0, c.z, 0.024, 0.0, lip_z_loc, 0.016, 1.0, 0.013),
        c.z + 0.008 * gauss(abs(c.x), 0.0, c.z, 0.024, 0.0, lip_z_loc, 0.016, 1.0, 0.013),
    )) if c.y < eye_y_loc + 0.025 else c,
)
add_sk(
    "brow_up",
    lambda c: Vector((
        c.x,
        c.y,
        c.z + 0.008 * gauss(abs(c.x), 0.0, c.z, 0.026, 0.0, eye_z_loc + 0.022, 0.028, 1.0, 0.012),
    )) if c.y < eye_y_loc + 0.025 else c,
)

export_objs = [o for o in (exp_bust, exp_eyes, exp_brows, exp_lashes, exp_hair) if o is not None]
bpy.ops.object.select_all(action="DESELECT")
for o in export_objs:
    o.select_set(True)
bpy.context.view_layer.objects.active = exp_bust

bpy.ops.export_scene.gltf(
    filepath=OUT_GLB,
    export_format="GLB",
    use_selection=True,
    export_yup=True,
    export_apply=False,
    export_morph=True,
    export_materials="EXPORT",
    export_image_format="AUTO",
)

for o in export_objs:
    bpy.data.objects.remove(o, do_unlink=True)

RESULT = {
    "ok": True,
    "glb_path": OUT_GLB,
    "size_kb": round(os.path.getsize(OUT_GLB) / 1024, 1),
    "parts": [o for o, obj in (("bust", True), ("eyes", eye_obj is not None), ("brows", brow_obj is not None), ("lashes", lash_obj is not None), ("hair", hair_obj is not None)) if obj],
}
