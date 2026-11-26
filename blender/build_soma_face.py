"""Build SOMA's bionic silver-ceramic cybernetic head with glowing electric-blue eyes,
cheek/temple micro-circuitry, warm metallic lips, studio lighting, and animation Shape Keys
directly inside the live Blender 5.3 viewport."""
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


def gauss(x, y, z, cx, cy, cz, sx, sy, sz):
    return math.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2 + ((z - cz) / sz) ** 2))


def sculpt_head_vertex(co: Vector) -> Vector:
    """Deform a unit sphere into a sculpted feminine/androgynous human head & upper neck."""
    x, y, z = co.x, co.y, co.z
    # Base cranial / facial oval (front is -Y, up is +Z, right is +X)
    nx = x * 0.78
    ny = y * 0.92
    nz = z * 1.08

    # Taper jaw/chin below z < 0.05
    if nz < 0.05:
        t = min(1.0, (0.05 - nz) / 1.15)
        jaw_taper = 1.0 - 0.42 * (t ** 1.35)
        nx *= jaw_taper
        # Slight chin forward projection
        if ny < 0.0:
            ny -= 0.10 * gauss(nx, ny, nz, 0.0, -0.68, -0.78, 0.22, 0.35, 0.20)

    # Smooth neck extension at bottom-back
    if nz < -0.72:
        t_neck = min(1.0, (-0.72 - nz) / 0.38)
        nz -= 0.45 * t_neck
        nx = nx * (1.0 - 0.22 * t_neck)
        ny = ny + 0.16 * t_neck

    # Forehead & cranium fullness
    if nz > 0.25:
        nx *= 1.0 + 0.05 * math.sin(min(1.0, (nz - 0.25) / 0.8) * math.pi)

    # Only sculpt facial features on the front hemisphere (ny < 0.15)
    if ny < 0.15:
        ax = abs(nx)
        # Brow ridge
        ny -= 0.065 * gauss(ax, 0.0, nz, 0.22, 0.0, 0.28, 0.24, 1.0, 0.09)
        # Orbital eye sockets (recessed inward)
        ny += 0.165 * gauss(ax, 0.0, nz, 0.26, 0.0, 0.13, 0.145, 1.0, 0.105)
        # Upper & lower eyelid ridges
        ny -= 0.045 * gauss(ax, 0.0, nz, 0.26, 0.0, 0.205, 0.13, 1.0, 0.035)
        ny -= 0.032 * gauss(ax, 0.0, nz, 0.26, 0.0, 0.055, 0.12, 1.0, 0.032)

        # Cheekbones (zygomatic arches)
        ny -= 0.075 * gauss(ax, 0.0, nz, 0.44, 0.0, -0.06, 0.18, 1.0, 0.16)
        nx += math.copysign(0.045, nx) * gauss(ax, 0.0, nz, 0.48, 0.0, -0.05, 0.16, 1.0, 0.18)
        # Subtle cheek hollow under cheekbone
        ny += 0.042 * gauss(ax, 0.0, nz, 0.38, 0.0, -0.34, 0.16, 1.0, 0.16)

        # Nose bridge + tip + nostrils
        ny -= 0.14 * gauss(ax, 0.0, nz, 0.0, 0.0, 0.04, 0.075, 1.0, 0.18)
        ny -= 0.22 * gauss(ax, 0.0, nz, 0.0, 0.0, -0.17, 0.085, 1.0, 0.09)
        ny -= 0.085 * gauss(ax, 0.0, nz, 0.095, 0.0, -0.20, 0.055, 1.0, 0.055)
        # Slight nostril indentation underneath
        nz += 0.025 * gauss(ax, 0.0, nz, 0.06, 0.0, -0.24, 0.04, 1.0, 0.03)

        # Philtrum groove
        ny += 0.028 * gauss(ax, 0.0, nz, 0.0, 0.0, -0.31, 0.04, 1.0, 0.06)

        # Upper & lower lips (sculpted fuller bionic lips)
        lip_w = 0.20
        upper_z = -0.385 + 0.018 * math.cos(min(1.0, ax / 0.09) * math.pi) * math.exp(-((ax / 0.12) ** 2))
        ny -= 0.115 * gauss(ax, 0.0, nz, 0.0, 0.0, upper_z, lip_w, 1.0, 0.048)
        ny -= 0.11 * gauss(ax, 0.0, nz, 0.0, 0.0, -0.47, lip_w * 0.88, 1.0, 0.052)
        # Mouth parting cleft
        ny += 0.075 * gauss(ax, 0.0, nz, 0.0, 0.0, -0.428, lip_w * 0.92, 1.0, 0.018)
        # Labiomental groove under lower lip
        ny += 0.045 * gauss(ax, 0.0, nz, 0.0, 0.0, -0.58, 0.16, 1.0, 0.06)

    return Vector((nx, ny, nz))


# 2. Create high-res head mesh
mesh = bpy.data.meshes.new("SomaHeadMesh")
head_obj = bpy.data.objects.new("SomaHead", mesh)
bpy.context.collection.objects.link(head_obj)

bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=96, v_segments=64, radius=1.0)
for v in bm.verts:
    v.co = sculpt_head_vertex(v.co)
bm.normal_update()
bm.to_mesh(mesh)
bm.free()

# Smooth shading + Subdivision modifier for silky ceramic contours
for poly in mesh.polygons:
    poly.use_smooth = True
sub = head_obj.modifiers.new("Subsurf", "SUBSURF")
sub.levels = 1
sub.render_levels = 2

# 3. Add Shape Keys (Blendshapes) for Soma Mind live animation
basis = head_obj.shape_key_add(name="Basis", from_mix=False)


def add_shape_key(name: str, deform_fn):
    sk = head_obj.shape_key_add(name=name, from_mix=False)
    for i, v in enumerate(basis.data):
        sk.data[i].co = deform_fn(v.co.copy())
    return sk


add_shape_key("blink_L", lambda c: Vector((c.x, c.y, c.z - 0.075 * gauss(c.x, 0.0, c.z, -0.26, 0.0, 0.20, 0.14, 1.0, 0.06))) if c.y < -0.2 else c)
add_shape_key("blink_R", lambda c: Vector((c.x, c.y, c.z - 0.075 * gauss(c.x, 0.0, c.z, 0.26, 0.0, 0.20, 0.14, 1.0, 0.06))) if c.y < -0.2 else c)
add_shape_key("jaw_open", lambda c: Vector((c.x, c.y + 0.03 * gauss(abs(c.x), 0.0, c.z, 0.0, 0.0, -0.58, 0.35, 1.0, 0.26), c.z - 0.14 * gauss(abs(c.x), 0.0, c.z, 0.0, 0.0, -0.56, 0.32, 1.0, 0.22))) if (c.y < -0.15 and c.z < -0.43) else c)
add_shape_key("smile", lambda c: Vector((c.x + math.copysign(0.04, c.x) * gauss(abs(c.x), 0.0, c.z, 0.20, 0.0, -0.43, 0.12, 1.0, 0.09), c.y + 0.03 * gauss(abs(c.x), 0.0, c.z, 0.20, 0.0, -0.43, 0.12, 1.0, 0.09), c.z + 0.06 * gauss(abs(c.x), 0.0, c.z, 0.20, 0.0, -0.43, 0.12, 1.0, 0.09))) if c.y < -0.2 else c)
add_shape_key("brow_up", lambda c: Vector((c.x, c.y, c.z + 0.055 * gauss(abs(c.x), 0.0, c.z, 0.24, 0.0, 0.29, 0.22, 1.0, 0.09))) if c.y < -0.2 else c)
add_shape_key("brow_furrow", lambda c: Vector((c.x - math.copysign(0.025, c.x) * gauss(abs(c.x), 0.0, c.z, 0.14, 0.0, 0.27, 0.14, 1.0, 0.08), c.y, c.z - 0.04 * gauss(abs(c.x), 0.0, c.z, 0.14, 0.0, 0.27, 0.14, 1.0, 0.08))) if c.y < -0.2 else c)

# 4. Bionic Silver-Ceramic + Cheek/Temple Micro-Circuitry + Warm Metallic Lips Material
mat_head = bpy.data.materials.new("SomaBionicSkin")
mat_head.use_nodes = True
nt = mat_head.node_tree
nt.nodes.clear()

out = nt.nodes.new("ShaderNodeOutputMaterial")
out.location = (900, 0)
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
bsdf.location = (550, 0)
nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

tex_coord = nt.nodes.new("ShaderNodeTexCoord")
tex_coord.location = (-900, 0)
sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
sep_xyz.location = (-700, 120)
nt.links.new(tex_coord.outputs["Object"], sep_xyz.inputs["Vector"])

# |X| for temple/cheek circuitry mask
abs_x = nt.nodes.new("ShaderNodeMath")
abs_x.operation = "ABSOLUTE"
abs_x.location = (-500, 220)
nt.links.new(sep_xyz.outputs["X"], abs_x.inputs[0])

# Circuit mask: stronger on sides/cheeks (|X| > 0.34)
circ_ramp = nt.nodes.new("ShaderNodeValToRGB")
circ_ramp.location = (-300, 260)
circ_ramp.color_ramp.elements[0].position = 0.32
circ_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
circ_ramp.color_ramp.elements[1].position = 0.50
circ_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
nt.links.new(abs_x.outputs["Value"], circ_ramp.inputs["Fac"])

# Procedural micro-circuit pattern (Voronoi Chebychev + Brick)
vor = nt.nodes.new("ShaderNodeTexVoronoi")
vor.location = (-500, -40)
vor.feature = "DISTANCE_TO_EDGE"
vor.distance = "CHEBYCHEV"
vor.inputs["Scale"].default_value = 26.0
nt.links.new(tex_coord.outputs["Object"], vor.inputs["Vector"])

vor_ramp = nt.nodes.new("ShaderNodeValToRGB")
vor_ramp.location = (-280, -40)
vor_ramp.color_ramp.elements[0].position = 0.0
vor_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
vor_ramp.color_ramp.elements[1].position = 0.08
vor_ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
nt.links.new(vor.outputs["Distance"], vor_ramp.inputs["Fac"])

# Multiply circuit lines by side-cheek mask
circ_lines = nt.nodes.new("ShaderNodeMath")
circ_lines.operation = "MULTIPLY"
circ_lines.location = (-40, 100)
nt.links.new(circ_ramp.outputs["Color"], circ_lines.inputs[0])
nt.links.new(vor_ramp.outputs["Color"], circ_lines.inputs[1])

# Base color mix: Cool silver-ceramic (#9cb0bf) -> dark carbon-gold circuitry on sides
mix_side = nt.nodes.new("ShaderNodeMix")
mix_side.data_type = "RGBA"
mix_side.location = (180, 240)
mix_side.inputs["A"].default_value = (0.58, 0.68, 0.76, 1.0)   # Cool silver-ceramic face
mix_side.inputs["B"].default_value = (0.04, 0.045, 0.055, 1.0)  # Dark obsidian bionic side panels
nt.links.new(circ_ramp.outputs["Color"], mix_side.inputs["Factor"])

mix_gold = nt.nodes.new("ShaderNodeMix")
mix_gold.data_type = "RGBA"
mix_gold.location = (350, 220)
mix_gold.inputs["B"].default_value = (0.85, 0.68, 0.36, 1.0)   # Warm gold micro-traces
nt.links.new(circ_lines.outputs["Value"], mix_gold.inputs["Factor"])
nt.links.new(mix_side.outputs["Result"], mix_gold.inputs["A"])
nt.links.new(mix_gold.outputs["Result"], bsdf.inputs["Base Color"])

# Metallic & Roughness
bsdf.inputs["Metallic"].default_value = 0.84
rough_mix = nt.nodes.new("ShaderNodeMapRange")
rough_mix.location = (220, -40)
rough_mix.inputs["From Min"].default_value = 0.0
rough_mix.inputs["From Max"].default_value = 1.0
rough_mix.inputs["To Min"].default_value = 0.19
rough_mix.inputs["To Max"].default_value = 0.38
nt.links.new(circ_ramp.outputs["Color"], rough_mix.inputs["Value"])
nt.links.new(rough_mix.outputs["Result"], bsdf.inputs["Roughness"])

# Coat for glossy ceramic highlights
if "Coat Weight" in bsdf.inputs:
    bsdf.inputs["Coat Weight"].default_value = 0.65
    bsdf.inputs["Coat Roughness"].default_value = 0.10

# Micro-circuit Bump relief
bump = nt.nodes.new("ShaderNodeBump")
bump.location = (300, -240)
bump.inputs["Strength"].default_value = 0.45
bump.inputs["Distance"].default_value = 0.015
nt.links.new(circ_lines.outputs["Value"], bump.inputs["Height"])
nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

# Subtle warm-gold/cyan emission inside side circuit traces
if "Emission Color" in bsdf.inputs:
    bsdf.inputs["Emission Color"].default_value = (0.78, 0.62, 0.30, 1.0)
    emit_scale = nt.nodes.new("ShaderNodeMath")
    emit_scale.operation = "MULTIPLY"
    emit_scale.location = (260, -140)
    emit_scale.inputs[1].default_value = 0.65
    nt.links.new(circ_lines.outputs["Value"], emit_scale.inputs[0])
    nt.links.new(emit_scale.outputs["Value"], bsdf.inputs["Emission Strength"])

# Warm metallic satin lips material (assigned to lip faces!)
mat_lips = bpy.data.materials.new("SomaMetallicLips")
mat_lips.use_nodes = True
lbsdf = next((n for n in mat_lips.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
if lbsdf is None:
    lbsdf = mat_lips.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
lbsdf.inputs["Base Color"].default_value = (0.48, 0.34, 0.29, 1.0)
lbsdf.inputs["Metallic"].default_value = 0.62
lbsdf.inputs["Roughness"].default_value = 0.26
if "Coat Weight" in lbsdf.inputs:
    lbsdf.inputs["Coat Weight"].default_value = 0.55

head_obj.data.materials.append(mat_head)
head_obj.data.materials.append(mat_lips)

for poly in head_obj.data.polygons:
    c = poly.center
    if c.y < -0.52 and abs(c.x) < 0.23 and -0.53 < c.z < -0.34:
        poly.material_index = 1

# 5. Glowing Electric-Blue Cybernetic Eyes (Left & Right)
def build_eye(name: str, x_pos: float):
    emesh = bpy.data.meshes.new(name + "Mesh")
    eobj = bpy.data.objects.new(name, emesh)
    bpy.context.collection.objects.link(eobj)
    bm_e = bmesh.new()
    bmesh.ops.create_uvsphere(bm_e, u_segments=48, v_segments=32, radius=0.118)
    bm_e.to_mesh(emesh)
    bm_e.free()
    for p in emesh.polygons:
        p.use_smooth = True
    eobj.location = Vector((x_pos, -0.68, 0.13))
    eobj.parent = head_obj

    # Sclera + Glowing Electric Blue Iris + Black Pupil shader using Object -Y axis
    emat = bpy.data.materials.new(name + "Mat")
    emat.use_nodes = True
    ent = emat.node_tree
    ent.nodes.clear()
    eout = ent.nodes.new("ShaderNodeOutputMaterial")
    eout.location = (700, 0)
    ebsdf = ent.nodes.new("ShaderNodeBsdfPrincipled")
    ebsdf.location = (380, 0)
    ebsdf.inputs["Roughness"].default_value = 0.04
    if "Coat Weight" in ebsdf.inputs:
        ebsdf.inputs["Coat Weight"].default_value = 1.0
    ent.links.new(ebsdf.outputs["BSDF"], eout.inputs["Surface"])

    etc = ent.nodes.new("ShaderNodeTexCoord")
    etc.location = (-600, 0)
    esep = ent.nodes.new("ShaderNodeSeparateXYZ")
    esep.location = (-400, 0)
    ent.links.new(etc.outputs["Object"], esep.inputs["Vector"])

    # Distance from front center (-Y) via Y coordinate: front pole is -0.118
    # Iris ring around Y in [-0.118, -0.095], pupil at Y < -0.111
    col_ramp = ent.nodes.new("ShaderNodeValToRGB")
    col_ramp.location = (-120, 120)
    cr = col_ramp.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.01, 0.01, 0.02, 1.0)     # Deep pupil
    e1 = cr.elements.new(0.28)
    e1.color = (0.0, 0.55, 1.0, 1.0)                   # Electric blue iris inner
    e2 = cr.elements.new(0.62)
    e2.color = (0.0, 0.22, 0.65, 1.0)                  # Deep sapphire outer iris ring
    cr.elements[-1].position = 0.72
    cr.elements[-1].color = (0.76, 0.80, 0.84, 1.0)    # Sclera white-silver

    # Map Y from [-0.118, -0.080] -> [0, 1]
    ymap = ent.nodes.new("ShaderNodeMapRange")
    ymap.location = (-260, 80)
    ymap.inputs["From Min"].default_value = -0.118
    ymap.inputs["From Max"].default_value = -0.082
    ent.links.new(esep.outputs["Y"], ymap.inputs["Value"])
    ent.links.new(ymap.outputs["Result"], col_ramp.inputs["Fac"])
    ent.links.new(col_ramp.outputs["Color"], ebsdf.inputs["Base Color"])

    # Iris glow emission
    if "Emission Color" in ebsdf.inputs:
        ebsdf.inputs["Emission Color"].default_value = (0.02, 0.62, 1.0, 1.0)
        eramp = ent.nodes.new("ShaderNodeValToRGB")
        eramp.location = (-120, -140)
        erc = eramp.color_ramp
        erc.elements[0].position = 0.0
        erc.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        em1 = erc.elements.new(0.28)
        em1.color = (1.0, 1.0, 1.0, 1.0)
        em2 = erc.elements.new(0.58)
        em2.color = (0.6, 0.6, 0.6, 1.0)
        erc.elements[-1].position = 0.70
        erc.elements[-1].color = (0.0, 0.0, 0.0, 1.0)
        ent.links.new(ymap.outputs["Result"], eramp.inputs["Fac"])

        emul = ent.nodes.new("ShaderNodeMath")
        emul.operation = "MULTIPLY"
        emul.location = (160, -140)
        emul.inputs[1].default_value = 3.2
        ent.links.new(eramp.outputs["Color"], emul.inputs[0])
        ent.links.new(emul.outputs["Value"], ebsdf.inputs["Emission Strength"])

    eobj.data.materials.append(emat)
    return eobj


eye_l = build_eye("SomaEye_L", -0.26)
eye_r = build_eye("SomaEye_R", 0.26)

# 6. Moody Studio World & Cinematic Lighting
world = bpy.context.scene.world
if world is None:
    world = bpy.data.worlds.new("SomaWorld")
    bpy.context.scene.world = world
world.use_nodes = True
bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
if bg:
    bg.inputs["Color"].default_value = (0.015, 0.025, 0.038, 1.0)
    bg.inputs["Strength"].default_value = 0.6


def add_light(name, ltype, loc, rot, energy, color, size=1.5):
    ldata = bpy.data.lights.new(name, type=ltype)
    ldata.energy = energy
    ldata.color = color
    if ltype == "AREA":
        ldata.size = size
    lobj = bpy.data.objects.new(name, ldata)
    bpy.context.collection.objects.link(lobj)
    lobj.location = loc
    lobj.rotation_euler = rot
    return lobj


add_light("KeyLight_Cool", "AREA", (-1.8, -2.2, 1.2), (math.radians(62), 0.0, math.radians(-38)), 160.0, (0.78, 0.92, 1.0), 2.2)
add_light("RimLight_Blue", "AREA", (2.1, 0.8, 1.1), (math.radians(68), 0.0, math.radians(115)), 140.0, (0.25, 0.68, 1.0), 1.8)
add_light("FillLight_Warm", "AREA", (1.6, -2.0, -0.5), (math.radians(105), 0.0, math.radians(36)), 45.0, (1.0, 0.82, 0.66), 2.5)

# 7. Portrait Camera (3/4 cinematic angle matching reference)
cam_data = bpy.data.cameras.new("SomaCamera")
cam_data.lens = 75.0
cam_obj = bpy.data.objects.new("SomaCamera", cam_data)
bpy.context.collection.objects.link(cam_obj)
cam_obj.location = Vector((-1.15, -2.95, 0.12))
direction = Vector((0.0, -0.15, 0.02)) - cam_obj.location
cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
bpy.context.scene.camera = cam_obj

# Switch viewport shading to MATERIAL / RENDERED so user sees metallic skin & glowing blue eyes live!
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        for space in area.spaces:
            if space.type == "VIEW_3D":
                space.shading.type = "RENDERED"
                space.region_3d.view_perspective = "CAMERA"

RESULT = {
    "objects": [o.name for o in bpy.data.objects],
    "verts": len(head_obj.data.vertices),
    "shape_keys": [k.name for k in head_obj.data.shape_keys.key_blocks],
}
