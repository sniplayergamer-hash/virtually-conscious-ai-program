"""Build SOMA head-only 3D female model matching reference portrait (MPFB2 + MakeHuman assets):
tied-back dark wavy hair (ponytail01), fuller dark brows, luminous blue-green eyes, sculpted delicate jaw & fuller lips,
direct pixel-buffer texture baking + cyan-blue holographic neural circuit Emission map -> static/soma_head.glb."""
import math
import os
import bpy
import bmesh
import numpy as np
from mathutils import Vector

from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService
from bl_ext.blender_org.mpfb.services.assetservice import AssetService

OUT_BLEND = r"c:\Users\mehme\Desktop\soma_mind\blender\soma_head.blend"
OUT_GLB = r"c:\Users\mehme\Desktop\soma_mind\static\soma_head.glb"
OUT_PREVIEW = r"c:\Users\mehme\Desktop\soma_mind\blender\soma_head_preview.png"

# 1. Clean scene
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
for col in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
    for item in list(col):
        if item.users == 0:
            col.remove(item)

# 2. Create young female human matching reference proportions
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
    ("MPFB_HUM_age", 0.30),
    ("MPFB_HUM_muscle", 0.25),
    ("MPFB_HUM_weight", 0.34),
    ("MPFB_HUM_proportions", 0.56),
    ("MPFB_HUM_african", 0.0),
    ("MPFB_HUM_asian", 0.12),
    ("MPFB_HUM_caucasian", 0.88),
):
    if hasattr(human, prop):
        try:
            setattr(human, prop, val)
        except Exception:
            pass
TargetService.reapply_macro_details(human)

# Apply young_caucasian_female MAKESKIN (strictly OPAQUE for glTF)
skins = AssetService.list_mhmat_assets("skins")
skin_path = next((s for s in skins if "young_caucasian_female" in str(s).lower()), skins[0] if skins else None)
if skin_path:
    HumanService.set_character_skin(skin_path, human, skin_type="MAKESKIN", material_instances=False)


def make_holo_circuit_image(size: int = 1024):
    """Generate a packed 1024x1024 delicate cyan-blue holographic neural micro-dot & trace texture."""
    rng = np.random.default_rng(42)
    arr = np.zeros((size, size, 4), dtype=np.float32)

    # Fine 1px dotted micro-data traces (cyan #00c8ff, no thick white bars)
    for _ in range(160):
        x = int(rng.integers(40, size - 40))
        y = int(rng.integers(40, size - 40))
        length = int(rng.integers(14, 64))
        horiz = bool(rng.integers(0, 2))
        bright = float(rng.uniform(0.25, 0.75))
        step = int(rng.integers(2, 5))
        if horiz:
            for dx in range(0, min(length, size - 2 - x), step):
                arr[y, x + dx, 0] = 0.02 * bright
                arr[y, x + dx, 1] = 0.75 * bright
                arr[y, x + dx, 2] = 1.00 * bright
                arr[y, x + dx, 3] = 1.0
        else:
            for dy in range(0, min(length, size - 2 - y), step):
                arr[y + dy, x, 0] = 0.02 * bright
                arr[y + dy, x, 1] = 0.75 * bright
                arr[y + dy, x, 2] = 1.00 * bright
                arr[y + dy, x, 3] = 1.0

    # Delicate glowing neural micro-nodes
    yy, xx = np.ogrid[:size, :size]
    for _ in range(380):
        cx = int(rng.integers(20, size - 20))
        cy = int(rng.integers(20, size - 20))
        r = float(rng.uniform(1.0, 3.2))
        bright = float(rng.uniform(0.30, 0.85))
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mask = r2 <= (r * 2.0) ** 2
        falloff = np.exp(-r2[mask] / (r * r * 0.85))
        arr[mask, 0] = np.maximum(arr[mask, 0], 0.03 * bright * falloff)
        arr[mask, 1] = np.maximum(arr[mask, 1], 0.80 * bright * falloff)
        arr[mask, 2] = np.maximum(arr[mask, 2], 1.00 * bright * falloff)
        arr[mask, 3] = 1.0

    arr[:, :, 3] = 1.0
    img = bpy.data.images.new("SomaHoloCircuit", width=size, height=size, alpha=True)
    img.pixels.foreach_set(arr.ravel())
    img.pack()
    return img


holo_img = make_holo_circuit_image(1024)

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
        bsdf.inputs["Roughness"].default_value = 0.44
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.40
        # Attach native glTF emissiveTexture for cyan neural circuit glow
        em_node = nt.nodes.new("ShaderNodeTexImage")
        em_node.image = holo_img
        em_color_inp = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
        if em_color_inp is not None:
            nt.links.new(em_node.outputs["Color"], em_color_inp)
        em_str_inp = bsdf.inputs.get("Emission Strength")
        if em_str_inp is not None:
            em_str_inp.default_value = 1.35


def pick_asset(kind: str, preferred_subs: tuple[str, ...]):
    items = AssetService.list_mhclo_assets(kind)
    for sub in preferred_subs:
        for it in items:
            if sub in str(it).lower():
                return it
    return items[0] if items else None


eye_obj = HumanService.add_mhclo_asset(pick_asset("eyes", ("high-poly",)), human, asset_type="eyes", subdiv_levels=1, material_type="MAKESKIN")
brow_obj = HumanService.add_mhclo_asset(pick_asset("eyebrows", ("eyebrow005", "eyebrow008", "eyebrow002")), human, asset_type="eyebrows", subdiv_levels=0, material_type="MAKESKIN")
lash_obj = HumanService.add_mhclo_asset(pick_asset("eyelashes", ("eyelashes02",)), human, asset_type="eyelashes", subdiv_levels=0, material_type="MAKESKIN")
hair_obj = HumanService.add_mhclo_asset(pick_asset("hair", ("ponytail01", "bob02", "long01")), human, asset_type="hair", subdiv_levels=0, material_type="MAKESKIN")


def bake_pixel_tint(obj, mode: str, rough: float):
    """Modify underlying TEX_IMAGE pixel buffers directly so glTF 2.0 exports exact colors."""
    if not obj or not obj.data.materials:
        return
    for mat in obj.data.materials:
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bsdf.inputs["Roughness"].default_value = rough
        for node in nt.nodes:
            if node.type != "TEX_IMAGE" or not node.image:
                continue
            src_img = node.image
            img = src_img.copy()
            img.name = f"{src_img.name}_{mode}"
            w, h = img.size
            if w > 0 and h > 0:
                px = np.array(img.pixels[:], dtype=np.float32).reshape(-1, 4)
                if mode == "dark_espresso":
                    px[:, 0] = np.clip(px[:, 0] * 0.14, 0.0, 1.0)
                    px[:, 1] = np.clip(px[:, 1] * 0.11, 0.0, 1.0)
                    px[:, 2] = np.clip(px[:, 2] * 0.11, 0.0, 1.0)
                elif mode == "blue_green_iris":
                    # Preserve bright white sclera & black pupil; shift mid-tone brown iris -> luminous teal/blue-green
                    luma = 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]
                    is_iris = (luma > 0.06) & (luma < 0.72) & ((px[:, 0] - px[:, 2]) > 0.02)
                    px[is_iris, 0] = np.clip(px[is_iris, 0] * 0.38, 0.0, 1.0)
                    px[is_iris, 1] = np.clip(px[is_iris, 1] * 1.45 + 0.08, 0.0, 1.0)
                    px[is_iris, 2] = np.clip(px[is_iris, 2] * 1.85 + 0.14, 0.0, 1.0)
                img.pixels.foreach_set(px.ravel())
                img.pack()
                node.image = img


bake_pixel_tint(hair_obj, "dark_espresso", rough=0.44)
bake_pixel_tint(brow_obj, "dark_espresso", rough=0.48)
bake_pixel_tint(lash_obj, "dark_espresso", rough=0.35)
bake_pixel_tint(eye_obj, "blue_green_iris", rough=0.06)

for o in (human, eye_obj, brow_obj, lash_obj, hair_obj):
    if o and o.type == "MESH":
        for p in o.data.polygons:
            p.use_smooth = True

# 3. Measure exact evaluated eye & mouth coordinates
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

# 4. Studio Cyan-Blue + Warm Skin 3-Point Lighting & 85mm Portrait Camera
world = bpy.context.scene.world
if world is None:
    world = bpy.data.worlds.new("SomaWorld")
    bpy.context.scene.world = world
world.use_nodes = True
bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
if bg:
    bg.inputs["Color"].default_value = (0.005, 0.012, 0.024, 1.0)
    bg.inputs["Strength"].default_value = 0.35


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


add_light("KeyLight_CyanFront", (0.20, eye_y - 0.56, eye_z + 0.08), pivot, 4.0, (0.45, 0.88, 1.0), 0.55)
add_light("RimLight_ElectricBlue", (-0.42, eye_y + 0.20, eye_z + 0.05), pivot, 11.0, (0.05, 0.78, 1.0), 0.45)
add_light("FillLight_WarmSkin", (-0.32, eye_y - 0.50, eye_z + 0.14), pivot, 2.4, (1.0, 0.82, 0.72), 0.60)

cam_data = bpy.data.cameras.new("SomaPortraitCam")
cam_data.lens = 85.0
cam_obj = bpy.data.objects.new("SomaPortraitCam", cam_data)
bpy.context.collection.objects.link(cam_obj)
cam_obj.location = Vector((0.0, eye_y - 0.44, eye_z - 0.015))
cam_obj.rotation_euler = (Vector((0.0, eye_y + 0.01, eye_z - 0.020)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.scene.camera = cam_obj

bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)

# 5. Build Head-Only Export Clones with clean level neck trim
def bake_export_clone(src_obj, new_name: str, crop_z: float | None = None):
    d = bpy.context.evaluated_depsgraph_get()
    ev = src_obj.evaluated_get(d)
    m = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=d)
    obj = bpy.data.objects.new(new_name, m)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    mw_s = src_obj.matrix_world
    for v in bm.verts:
        v.co = (mw_s @ v.co) - pivot

    if crop_z is not None:
        z_lim = crop_z - pivot.z
        to_del = [v for v in bm.verts if v.co.z < z_lim]
        if to_del:
            bmesh.ops.delete(bm, geom=to_del, context="VERTS")
        # Snap boundary neck ring cleanly to level z_lim so there are no jagged triangles
        for v in bm.verts:
            if abs(v.co.z - z_lim) < 0.014:
                v.co.z = z_lim

    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


head_crop_z = eye_z - 0.19
exp_head = bake_export_clone(human, "ExportSomaHead", crop_z=head_crop_z)
exp_eyes = bake_export_clone(eye_obj, "ExportSomaEyes") if eye_obj else None
exp_brows = bake_export_clone(brow_obj, "ExportSomaBrows") if brow_obj else None
exp_lashes = bake_export_clone(lash_obj, "ExportSomaLashes") if lash_obj else None
exp_hair = bake_export_clone(hair_obj, "ExportSomaHair", crop_z=head_crop_z - 0.02) if hair_obj else None

if exp_eyes is not None:
    bm_e = bmesh.new()
    bm_e.from_mesh(exp_eyes.data)
    for v in bm_e.verts:
        v.co.y += 0.0020
    bm_e.normal_update()
    bm_e.to_mesh(exp_eyes.data)
    bm_e.free()

# Subtle wavy temple strands on ExportSomaHair matching reference portrait
if exp_hair is not None:
    bm_h = bmesh.new()
    bm_h.from_mesh(exp_hair.data)
    for v in bm_h.verts:
        w = max(0.0, min(1.0, (0.04 - v.co.z) * 4.5))
        if w > 0.0:
            v.co.x += math.sin(v.co.z * 42.0 + v.co.y * 14.0) * 0.0065 * w
            v.co.y += math.cos(v.co.z * 36.0 + v.co.x * 16.0) * 0.0045 * w
    bm_h.normal_update()
    bm_h.to_mesh(exp_hair.data)
    bm_h.free()

# 6. Facial likeness sculpting on ExportSomaHead BEFORE Shape Keys (delicate jaw + fuller slightly parted lips)
eye_z_loc = eye_z - pivot.z
eye_y_loc = eye_y - pivot.y
lip_z_loc = lip_z - pivot.z


def gauss(x, y, z, cx, cy, cz, sx, sy, sz):
    return math.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2 + ((z - cz) / sz) ** 2))


bm_sculpt = bmesh.new()
bm_sculpt.from_mesh(exp_head.data)
for v in bm_sculpt.verts:
    c = v.co
    if c.y < eye_y_loc + 0.032:
        # Subtle heart-shaped jaw taper
        jaw_w = gauss(abs(c.x), 0.0, c.z, 0.042, 0.0, lip_z_loc - 0.018, 0.028, 1.0, 0.026)
        c.x *= 1.0 - 0.065 * jaw_w
        # Fuller lips + natural slight resting parting
        lip_w = gauss(abs(c.x), 0.0, c.z, 0.0, 0.0, lip_z_loc, 0.022, 1.0, 0.011)
        c.y -= 0.0018 * lip_w
        if c.z < lip_z_loc - 0.001:
            low_lip_w = gauss(abs(c.x), 0.0, c.z, 0.0, 0.0, lip_z_loc - 0.006, 0.018, 1.0, 0.007)
            c.z -= 0.0020 * low_lip_w
bm_sculpt.normal_update()
bm_sculpt.to_mesh(exp_head.data)
bm_sculpt.free()

# 7. Add 7 Facial + Viseme Shape Keys on ExportSomaHead (all initialized to 0.0)
basis = exp_head.shape_key_add(name="Basis", from_mix=False)


def add_sk(name: str, fn):
    sk = exp_head.shape_key_add(name=name, from_mix=False)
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
add_sk(
    "vis_aaa",
    lambda c: Vector((
        c.x,
        c.y + 0.004 * gauss(abs(c.x), 0.0, c.z, 0.0, 0.0, lip_z_loc - 0.014, 0.030, 1.0, 0.024),
        c.z - 0.014 * gauss(abs(c.x), 0.0, c.z, 0.0, 0.0, lip_z_loc - 0.010, 0.026, 1.0, 0.020),
    )) if (c.y < eye_y_loc + 0.032 and c.z < lip_z_loc + 0.003) else c,
)
add_sk(
    "vis_eee",
    lambda c: Vector((
        c.x + math.copysign(0.007, c.x) * gauss(abs(c.x), 0.0, c.z, 0.022, 0.0, lip_z_loc, 0.015, 1.0, 0.012),
        c.y + 0.002 * gauss(abs(c.x), 0.0, c.z, 0.022, 0.0, lip_z_loc, 0.015, 1.0, 0.012),
        c.z + 0.002 * gauss(abs(c.x), 0.0, c.z, 0.022, 0.0, lip_z_loc, 0.015, 1.0, 0.012),
    )) if c.y < eye_y_loc + 0.025 else c,
)
add_sk(
    "vis_woo",
    lambda c: Vector((
        c.x - math.copysign(0.0055, c.x) * gauss(abs(c.x), 0.0, c.z, 0.018, 0.0, lip_z_loc, 0.016, 1.0, 0.014),
        c.y - 0.0065 * gauss(abs(c.x), 0.0, c.z, 0.0, 0.0, lip_z_loc, 0.022, 1.0, 0.014),
        c.z,
    )) if c.y < eye_y_loc + 0.025 else c,
)

if exp_head.data.shape_keys:
    exp_head.data.shape_keys.use_relative = True
    for kb in exp_head.data.shape_keys.key_blocks:
        kb.value = 0.0
    exp_head.active_shape_key_index = 0

export_objs = [o for o in (exp_head, exp_eyes, exp_brows, exp_lashes, exp_hair) if o is not None]
bpy.ops.object.select_all(action="DESELECT")
for o in export_objs:
    o.select_set(True)
bpy.context.view_layer.objects.active = exp_head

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

# 8. Render quick preview of the head-only model before cleanup
for obj in (human, eye_obj, brow_obj, lash_obj, hair_obj):
    if obj:
        obj.hide_render = True
for o in export_objs:
    o.location = pivot
    o.hide_render = False

scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "BLENDER_EEVEE"
scene.render.resolution_x = 640
scene.render.resolution_y = 800
scene.render.filepath = OUT_PREVIEW
bpy.ops.render.render(write_still=True)

for o in export_objs:
    bpy.data.objects.remove(o, do_unlink=True)

print("SOMA_HEAD_EXPORT_OK:", OUT_GLB, round(os.path.getsize(OUT_GLB) / 1024, 1), "KB")
