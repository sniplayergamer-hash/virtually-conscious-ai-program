"""Build SOMA's realistic feminine bionic cybernetic face using MPFB2 inside live Blender 5.3."""
import math
import bpy
import bmesh
from mathutils import Vector

# 1. Clean scene
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
for mesh in list(bpy.data.meshes):
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)
for mat in list(bpy.data.materials):
    if mat.users == 0:
        bpy.data.materials.remove(mat)

# 2. Create real-meter (scale=0.1) MPFB feminine human
from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService

human = HumanService.create_human(
    mask_helpers=True,
    detailed_helpers=True,
    extra_vertex_groups=True,
    feet_on_ground=True,
    scale=0.1,
)
human.name = "SomaFemale"

# Apply feminine, youthful, sculpted macro proportions
for prop, val in (
    ("MPFB_HUM_gender", 0.0),
    ("MPFB_HUM_age", 0.40),
    ("MPFB_HUM_muscle", 0.32),
    ("MPFB_HUM_weight", 0.40),
    ("MPFB_HUM_proportions", 0.55),
    ("MPFB_HUM_african", 0.05),
    ("MPFB_HUM_asian", 0.10),
    ("MPFB_HUM_caucasian", 0.85),
):
    if hasattr(human, prop):
        try:
            setattr(human, prop, val)
        except Exception:
            pass

try:
    TargetService.reapply_macro_details(human)
except Exception as e:
    print("reapply_macro_details note:", e)

# Temporarily disable Mask modifiers so helper-l-eye, helper-r-eye, helper-upper-teeth are present in eval_mesh!
mask_states = []
for mod in human.modifiers:
    if mod.type == "MASK":
        mask_states.append((mod, mod.show_viewport))
        mod.show_viewport = False

bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
eval_human = human.evaluated_get(depsgraph)
eval_mesh = eval_human.to_mesh()

def vgroup_center(obj, mesh_eval, vg_name: str):
    vg = obj.vertex_groups.get(vg_name)
    if not vg:
        return None
    idx = vg.index
    mw = obj.matrix_world
    pts = [mw @ v.co for v in mesh_eval.vertices if any(g.group == idx and g.weight > 0.3 for g in v.groups)]
    if not pts:
        return None
    avg = sum(pts, Vector((0.0, 0.0, 0.0))) / len(pts)
    rad = max((p - avg).length for p in pts)
    return avg, rad, pts


eye_l_info = vgroup_center(human, eval_mesh, "helper-l-eye")
eye_r_info = vgroup_center(human, eval_mesh, "helper-r-eye")
teeth_u_info = vgroup_center(human, eval_mesh, "helper-upper-teeth")
teeth_l_info = vgroup_center(human, eval_mesh, "helper-lower-teeth")
lash_l_info = vgroup_center(human, eval_mesh, "helper-l-eyelashes-1")
lash_r_info = vgroup_center(human, eval_mesh, "helper-r-eyelashes-1")

max_z = max((human.matrix_world @ v.co).z for v in eval_mesh.vertices)
eval_human.to_mesh_clear()

# Restore Mask modifiers so helper geometry stays hidden!
for mod, prev in mask_states:
    mod.show_viewport = prev
bpy.context.view_layer.update()

eye_l_pos, eye_l_rad = (eye_l_info[0], eye_l_info[1]) if eye_l_info else (Vector((0.031, -0.088, max_z - 0.115)), 0.012)
eye_r_pos, eye_r_rad = (eye_r_info[0], eye_r_info[1]) if eye_r_info else (Vector((-0.031, -0.088, max_z - 0.115)), 0.012)
eye_z = 0.5 * (eye_l_pos.z + eye_r_pos.z)
eye_y = 0.5 * (eye_l_pos.y + eye_r_pos.y)
lip_z = 0.5 * (teeth_u_info[0].z + teeth_l_info[0].z) if (teeth_u_info and teeth_l_info) else (eye_z - 0.060)
head_center = Vector((0.0, eye_y + 0.020, eye_z - 0.015))

# Smooth shading + Subsurf
for poly in human.data.polygons:
    poly.use_smooth = True
sub = human.modifiers.new("SomaSubsurf", "SUBSURF")
sub.levels = 1
sub.render_levels = 2

# 3. Bionic Silver-Ceramic + Cheek/Temple Dark-Gold Micro-Circuitry Shader
mat_skin = bpy.data.materials.new("SomaBionicSkin")
mat_skin.use_nodes = True
nt = mat_skin.node_tree
nt.nodes.clear()

out = nt.nodes.new("ShaderNodeOutputMaterial")
out.location = (1000, 0)
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
bsdf.location = (650, 0)
nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

tc = nt.nodes.new("ShaderNodeTexCoord")
tc.location = (-1000, 0)
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
sep.location = (-800, 140)
nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

abs_x = nt.nodes.new("ShaderNodeMath")
abs_x.operation = "ABSOLUTE"
abs_x.location = (-580, 240)
nt.links.new(sep.outputs["X"], abs_x.inputs[0])

# Organic jagged cybernetic seam edge on cheeks/temples (matching reference photo!)
seam_noise = nt.nodes.new("ShaderNodeTexNoise")
seam_noise.location = (-780, 340)
seam_noise.inputs["Scale"].default_value = 34.0
seam_noise.inputs["Detail"].default_value = 6.0
nt.links.new(tc.outputs["Object"], seam_noise.inputs["Vector"])

seam_ofs = nt.nodes.new("ShaderNodeMath")
seam_ofs.operation = "MULTIPLY_ADD"
seam_ofs.location = (-580, 360)
seam_ofs.inputs[1].default_value = 0.020
seam_ofs.inputs[2].default_value = -0.010
nt.links.new(seam_noise.outputs["Fac"], seam_ofs.inputs[0])

x_warped = nt.nodes.new("ShaderNodeMath")
x_warped.operation = "ADD"
x_warped.location = (-400, 260)
nt.links.new(abs_x.outputs["Value"], x_warped.inputs[0])
nt.links.new(seam_ofs.outputs["Value"], x_warped.inputs[1])

circ_mask = nt.nodes.new("ShaderNodeValToRGB")
circ_mask.location = (-200, 260)
circ_mask.color_ramp.elements[0].position = 0.044
circ_mask.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
circ_mask.color_ramp.elements[1].position = 0.056
circ_mask.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
nt.links.new(x_warped.outputs["Value"], circ_mask.inputs["Fac"])

# Fine cybernetic micro-circuitry
vor = nt.nodes.new("ShaderNodeTexVoronoi")
vor.location = (-580, -40)
vor.feature = "DISTANCE_TO_EDGE"
vor.distance = "CHEBYCHEV"
vor.inputs["Scale"].default_value = 280.0
nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

vor_ramp = nt.nodes.new("ShaderNodeValToRGB")
vor_ramp.location = (-340, -40)
vor_ramp.color_ramp.elements[0].position = 0.0
vor_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
vor_ramp.color_ramp.elements[1].position = 0.055
vor_ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
nt.links.new(vor.outputs["Distance"], vor_ramp.inputs["Fac"])

circ_traces = nt.nodes.new("ShaderNodeMath")
circ_traces.operation = "MULTIPLY"
circ_traces.location = (-40, 100)
nt.links.new(circ_mask.outputs["Color"], circ_traces.inputs[0])
nt.links.new(vor_ramp.outputs["Color"], circ_traces.inputs[1])

mix_base = nt.nodes.new("ShaderNodeMix")
mix_base.data_type = "RGBA"
mix_base.location = (220, 240)
mix_base.inputs["A"].default_value = (0.64, 0.74, 0.82, 1.0)     # Polished cool silver-ceramic
mix_base.inputs["B"].default_value = (0.022, 0.025, 0.032, 1.0)  # Deep obsidian bionic carbon
nt.links.new(circ_mask.outputs["Color"], mix_base.inputs["Factor"])

mix_gold = nt.nodes.new("ShaderNodeMix")
mix_gold.data_type = "RGBA"
mix_gold.location = (420, 240)
mix_gold.inputs["B"].default_value = (0.94, 0.78, 0.46, 1.0)     # Champagne-gold micro-traces
nt.links.new(circ_traces.outputs["Value"], mix_gold.inputs["Factor"])
nt.links.new(mix_base.outputs["Result"], mix_gold.inputs["A"])
nt.links.new(mix_gold.outputs["Result"], bsdf.inputs["Base Color"])

bsdf.inputs["Metallic"].default_value = 0.86
rough_map = nt.nodes.new("ShaderNodeMapRange")
rough_map.location = (280, -20)
rough_map.inputs["From Min"].default_value = 0.0
rough_map.inputs["From Max"].default_value = 1.0
rough_map.inputs["To Min"].default_value = 0.15
rough_map.inputs["To Max"].default_value = 0.34
nt.links.new(circ_mask.outputs["Color"], rough_map.inputs["Value"])
nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

if "Coat Weight" in bsdf.inputs:
    bsdf.inputs["Coat Weight"].default_value = 0.75
    bsdf.inputs["Coat Roughness"].default_value = 0.07

bump = nt.nodes.new("ShaderNodeBump")
bump.location = (380, -240)
bump.inputs["Strength"].default_value = 0.40
bump.inputs["Distance"].default_value = 0.0022
nt.links.new(circ_traces.outputs["Value"], bump.inputs["Height"])
nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

if "Emission Color" in bsdf.inputs:
    bsdf.inputs["Emission Color"].default_value = (0.90, 0.74, 0.40, 1.0)
    em_mul = nt.nodes.new("ShaderNodeMath")
    em_mul.operation = "MULTIPLY"
    em_mul.location = (340, -140)
    em_mul.inputs[1].default_value = 0.40
    nt.links.new(circ_traces.outputs["Value"], em_mul.inputs[0])
    nt.links.new(em_mul.outputs["Value"], bsdf.inputs["Emission Strength"])

# Warm rose-bronze satin metallic lips
mat_lips = bpy.data.materials.new("SomaMetallicLips")
mat_lips.use_nodes = True
lbsdf = next((n for n in mat_lips.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
lbsdf.inputs["Base Color"].default_value = (0.48, 0.32, 0.26, 1.0)
lbsdf.inputs["Metallic"].default_value = 0.56
lbsdf.inputs["Roughness"].default_value = 0.22
if "Coat Weight" in lbsdf.inputs:
    lbsdf.inputs["Coat Weight"].default_value = 0.70

    # Assign lip material using evaluated polygon centers (post-shape-key!)
    # (Done right after appending materials)
human.data.materials.clear()
human.data.materials.append(mat_skin)
human.data.materials.append(mat_lips)

# Assign lip material using unmasked evaluated polygon centers (so indices match human.data.polygons 1:1!)
for mod, _prev in mask_states:
    mod.show_viewport = False
bpy.context.view_layer.update()
eval_human2 = human.evaluated_get(bpy.context.evaluated_depsgraph_get())
eval_mesh2 = eval_human2.to_mesh()
mw = human.matrix_world
for idx_p, poly in enumerate(eval_mesh2.polygons):
    c = mw @ poly.center
    if c.y < eye_y + 0.012 and abs(c.x) < 0.026 and (lip_z - 0.013) < c.z < (lip_z + 0.012):
        if idx_p < len(human.data.polygons):
            human.data.polygons[idx_p].material_index = 1
eval_human2.to_mesh_clear()
for mod, prev in mask_states:
    mod.show_viewport = prev
bpy.context.view_layer.update()

# 4. Exact Anatomical Glowing Electric-Blue Eyeballs fitted into MPFB sockets!
def build_eye(name: str, center: Vector, radius: float):
    r = max(0.0115, min(0.0135, radius * 0.96))
    emesh = bpy.data.meshes.new(name + "Mesh")
    eobj = bpy.data.objects.new(name, emesh)
    bpy.context.collection.objects.link(eobj)
    bm_e = bmesh.new()
    bmesh.ops.create_uvsphere(bm_e, u_segments=48, v_segments=32, radius=r)
    bm_e.to_mesh(emesh)
    bm_e.free()
    for p in emesh.polygons:
        p.use_smooth = True
    eobj.location = center
    eobj.parent = human

    emat = bpy.data.materials.new(name + "Mat")
    emat.use_nodes = True
    ent = emat.node_tree
    ent.nodes.clear()
    eout = ent.nodes.new("ShaderNodeOutputMaterial")
    eout.location = (700, 0)
    ebsdf = ent.nodes.new("ShaderNodeBsdfPrincipled")
    ebsdf.location = (380, 0)
    ebsdf.inputs["Roughness"].default_value = 0.02
    if "Coat Weight" in ebsdf.inputs:
        ebsdf.inputs["Coat Weight"].default_value = 1.0
    ent.links.new(ebsdf.outputs["BSDF"], eout.inputs["Surface"])

    etc = ent.nodes.new("ShaderNodeTexCoord")
    etc.location = (-780, 0)
    esep = ent.nodes.new("ShaderNodeSeparateXYZ")
    esep.location = (-580, 40)
    ent.links.new(etc.outputs["Object"], esep.inputs["Vector"])

    # Exact circular radial distance from front optical axis: sqrt(X^2 + Z^2) / r
    ex2 = ent.nodes.new("ShaderNodeMath")
    ex2.operation = "MULTIPLY"
    ex2.location = (-400, 140)
    ent.links.new(esep.outputs["X"], ex2.inputs[0])
    ent.links.new(esep.outputs["X"], ex2.inputs[1])

    ez2 = ent.nodes.new("ShaderNodeMath")
    ez2.operation = "MULTIPLY"
    ez2.location = (-400, -20)
    ent.links.new(esep.outputs["Z"], ez2.inputs[0])
    ent.links.new(esep.outputs["Z"], ez2.inputs[1])

    er2 = ent.nodes.new("ShaderNodeMath")
    er2.operation = "ADD"
    er2.location = (-260, 80)
    ent.links.new(ex2.outputs["Value"], er2.inputs[0])
    ent.links.new(ez2.outputs["Value"], er2.inputs[1])

    erad = ent.nodes.new("ShaderNodeMath")
    erad.operation = "SQRT"
    erad.location = (-130, 80)
    ent.links.new(er2.outputs["Value"], erad.inputs[0])

    # Normalize radial distance: 0..r*0.58 -> [0, 1] (pupil ~0.22*r, glowing electric-blue iris 0.22..0.48*r)
    ymap = ent.nodes.new("ShaderNodeMapRange")
    ymap.location = (0, 80)
    ymap.inputs["From Min"].default_value = 0.0
    ymap.inputs["From Max"].default_value = r * 0.56
    ent.links.new(erad.outputs["Value"], ymap.inputs["Value"])

    col_ramp = ent.nodes.new("ShaderNodeValToRGB")
    col_ramp.location = (150, 140)
    cr = col_ramp.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.002, 0.003, 0.008, 1.0)   # Jet black circular pupil
    e0 = cr.elements.new(0.34)
    e0.color = (0.002, 0.003, 0.008, 1.0)
    e1 = cr.elements.new(0.40)
    e1.color = (0.0, 0.68, 1.0, 1.0)                    # Vivid electric cyan-blue iris
    e2 = cr.elements.new(0.76)
    e2.color = (0.0, 0.16, 0.52, 1.0)                   # Deep sapphire limbal ring
    cr.elements[-1].position = 0.86
    cr.elements[-1].color = (0.86, 0.90, 0.94, 1.0)     # Clean sclera
    ent.links.new(ymap.outputs["Result"], col_ramp.inputs["Fac"])
    ent.links.new(col_ramp.outputs["Color"], ebsdf.inputs["Base Color"])

    if "Emission Color" in ebsdf.inputs:
        ebsdf.inputs["Emission Color"].default_value = (0.0, 0.64, 1.0, 1.0)
        eramp = ent.nodes.new("ShaderNodeValToRGB")
        eramp.location = (150, -140)
        erc = eramp.color_ramp
        erc.elements[0].position = 0.0
        erc.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        em0 = erc.elements.new(0.36)
        em0.color = (0.0, 0.0, 0.0, 1.0)
        em1 = erc.elements.new(0.42)
        em1.color = (1.0, 1.0, 1.0, 1.0)
        em2 = erc.elements.new(0.74)
        em2.color = (0.45, 0.45, 0.45, 1.0)
        erc.elements[-1].position = 0.85
        erc.elements[-1].color = (0.0, 0.0, 0.0, 1.0)
        ent.links.new(ymap.outputs["Result"], eramp.inputs["Fac"])
        emul = ent.nodes.new("ShaderNodeMath")
        emul.operation = "MULTIPLY"
        emul.location = (310, -140)
        emul.inputs[1].default_value = 3.2
        ent.links.new(eramp.outputs["Color"], emul.inputs[0])
        ent.links.new(emul.outputs["Value"], ebsdf.inputs["Emission Strength"])

    eobj.data.materials.append(emat)
    return eobj


build_eye("SomaEye_L", eye_l_pos, eye_l_rad)
build_eye("SomaEye_R", eye_r_pos, eye_r_rad)

# 5. Cinematic Studio World & 3-Point Portrait Lighting
world = bpy.context.scene.world
if world is None:
    world = bpy.data.worlds.new("SomaWorld")
    bpy.context.scene.world = world
world.use_nodes = True
bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
if bg:
    bg.inputs["Color"].default_value = (0.012, 0.022, 0.034, 1.0)
    bg.inputs["Strength"].default_value = 0.5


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


add_light("KeyLight_CoolSilver", (-0.45, eye_y - 0.58, eye_z + 0.18), head_center, 11.5, (0.82, 0.93, 1.0), 0.65)
add_light("RimLight_Cyan", (0.44, eye_y + 0.25, eye_z + 0.15), head_center, 16.0, (0.28, 0.74, 1.0), 0.40)
add_light("FillLight_WarmGold", (0.40, eye_y - 0.48, eye_z - 0.12), head_center, 5.5, (1.0, 0.80, 0.62), 0.65)

# 6. Close-up 3/4 Portrait Camera matching the reference photo!
cam_data = bpy.data.cameras.new("SomaPortraitCam")
cam_data.lens = 80.0
cam_obj = bpy.data.objects.new("SomaPortraitCam", cam_data)
bpy.context.collection.objects.link(cam_obj)
cam_obj.location = Vector((-0.165, eye_y - 0.34, eye_z - 0.005))
cam_obj.rotation_euler = (Vector((0.010, eye_y + 0.015, eye_z - 0.018)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.scene.camera = cam_obj

# Switch to Layout workspace and RENDERED camera view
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

# Save .blend file automatically so nothing is lost!
bpy.ops.wm.save_as_mainfile(filepath=r"c:\Users\mehme\Desktop\soma_mind\blender\soma_head.blend")

RESULT = {
    "human": human.name,
    "verts": len(human.data.vertices),
    "eye_l": [round(x, 4) for x in eye_l_pos],
    "eye_r": [round(x, 4) for x in eye_r_pos],
    "lip_z": round(lip_z, 4),
    "saved_blend": r"c:\Users\mehme\Desktop\soma_mind\blender\soma_head.blend",
}
