"""HEX6 영상 Blender 렌더 — rec_hex6.py 가 뽑은 데이터로 장면을 세우고 Cycles (GPU) 로 프레임마다 렌더.

실행 (엘리스 터미널)
  ~/blender -b --python render_hex6.py -- --rec ~/rec/stills --out ~/render/stills --samples 64
  ~/blender -b --python render_hex6.py -- --rec ~/rec/full --out ~/render/full --samples 32 --start 0 --end 299

옵션
  --samples N      경로 추적 샘플 (기본 64) · AI 노이즈 제거 (OIDN) 가 늘 켜져 있음
  --scale P        해상도 % (기본 100 = 1920x1080)
  --rules FILE     재질 규칙 JSON (부품 이름 정규식 → 재질값 덮어쓰기) — "프레임은 무광으로" 같은 수정은 여기서
  --start/--end    프레임 번호 범위 (중간에 끊겼을 때 이어서) · 이미 있는 파일은 건너뜀
  --app DIR        HEX6_Studio 폴더 (HMI 화면 같은 그림 파일을 찾을 때)
  LPM 장면 · 사이클 장면의 LPM 작은 창도 Blender 로 렌더 (앱 LPM 화면의 장면 · 카메라를 녹화해 둠)
결과: out/r_000000.png … (3D 만) → compose 단계에서 글자 화면 (ov/) 과 합침
"""
import argparse
import json
import math
import os
import re
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector


def log(msg):
    print(f"[렌더] {msg}", flush=True)


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--scale", type=int, default=100)
    ap.add_argument("--rules", default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--app", default=None)
    ap.add_argument("--cpu", action="store_true", help="GPU 대신 CPU (시험용)")
    ap.add_argument("--bounces", type=int, default=8)
    ap.add_argument("--real-floor", action="store_true", help="바닥을 반광택 실제 바닥으로 (기본: 그림자만 받는 바닥)")
    return ap.parse_args(argv)


A = args()
REC = os.path.expanduser(A.rec)
OUT = os.path.expanduser(A.out)
os.makedirs(OUT, exist_ok=True)
META = json.load(open(os.path.join(REC, "meta.json"), encoding="utf-8"))
MM = 0.001   # 앱 = mm → Blender = m
LPM_OFF = 200.0   # LPM 3D (앱의 LPM 화면 = 따로 있는 장면) 은 Blender 안에서 200 m 떨어진 곳에 둠 → 서로 안 보이고 그림자도 안 섞임
RULES = []
if A.rules:
    for r in json.load(open(os.path.expanduser(A.rules), encoding="utf-8")):
        RULES.append((re.compile(r["match"]), r.get("set", {}), r.get("note", "")))
    log(f"재질 규칙 {len(RULES)} 개 읽음")


# ---------------------------------------------------------------- 장면 · 렌더 설정
def setup_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x, sc.render.resolution_y = META["W"], META["H"]
    sc.render.resolution_percentage = A.scale
    sc.render.use_persistent_data = True          # 프레임 사이 형상 다시 안 올림
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    cy = sc.cycles
    dev = "CPU"
    if not A.cpu:
        cp = bpy.context.preferences.addons["cycles"].preferences
        for be in ("OPTIX", "CUDA"):
            try:
                cp.compute_device_type = be
            except TypeError:
                continue
            cp.get_devices()
            gp = [d for d in cp.devices if d.type == be]
            if gp:
                for d in cp.devices:
                    d.use = (d.type == be)
                dev = f"{be} · {gp[0].name}"
                cy.device = "GPU"
                break
    log(f"렌더 장치: {dev}")
    cy.samples = A.samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.use_denoising = True
    cy.denoiser = "OPENIMAGEDENOISE"
    try:
        cy.denoising_use_gpu = cy.device == "GPU"
    except AttributeError:
        pass
    cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    cy.max_bounces = A.bounces
    cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces = 4, 6, 8
    cy.transparent_max_bounces = 24                 # 반투명 커버 · 스킨이 여러 겹
    cy.caustics_reflective = cy.caustics_refractive = False
    cy.sample_clamp_indirect = 10
    sc.view_settings.view_transform = "AgX"         # 앱 스튜디오 모드 = AgX 톤 매핑 (노출 0.95)
    sc.view_settings.exposure = math.log2(0.95)
    return sc


# ---------------------------------------------------------------- 조명 (pathtrace.js 핀 조명 그대로)
def env_image(env, W=1024, Hh=512):
    """앱 envTexture 와 같은 값 (장비 좌표 Z 위). Blender 등장방형 규칙으로 방향을 만들어 계산."""
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(Hh) + 0.5) / Hh
    lon = (u - 0.5) * 2 * np.pi
    lat = (v - 0.5) * np.pi
    LON, LAT = np.meshgrid(lon, lat)
    d = np.stack([-np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)], -1)   # Blender: u = atan2(y, -x)
    z = d[..., 2]
    lo, hz, hi = (np.array(env[k]) for k in ("lo", "hz", "hi"))
    t_dn = np.clip(-z * 2.2, 0, 1)[..., None]
    t_up = np.clip(z * 1.6, 0, 1)[..., None]
    rgb = np.where((z < 0)[..., None], hz + (lo - hz) * t_dn, hz + (hi - hz) * t_up)

    def sstep(a, b, x):
        t = np.clip((x - a) / (b - a), 0, 1)
        return t * t * (3 - 2 * t)

    for p in env["pins"]:
        n = np.array(p["d"], float)
        dist = np.linalg.norm(n)
        n /= dist
        up = np.array([0, 1, 0.0]) if abs(n[2]) > 0.95 else np.array([0, 0, 1.0])
        pu = np.cross(up, n)
        pu /= np.linalg.norm(pu)
        pv = np.cross(n, pu)
        hu, hv = p["w"] / 2 / dist, p["h"] / 2 / dist
        dn = d @ n
        m = dn > 0.2
        dn_s = np.where(m, dn, 1)
        a = (d @ pu) / dn_s
        c = (d @ pv) / dn_s
        f = (1 - sstep(hu * 0.6, hu, np.abs(a))) * (1 - sstep(hv * 0.6, hv, np.abs(c))) * p["k"]
        f = np.where(m, f, 0)[..., None]
        rgb = rgb + f * np.array(p.get("c", [1, 1, 1]))
    img = bpy.data.images.new("HEX6_env", W, Hh, alpha=False, float_buffer=True)
    px = np.concatenate([rgb, np.ones((Hh, W, 1))], -1).astype(np.float32)
    img.pixels.foreach_set(px.ravel())
    img.pack()
    return img


def setup_world(env):
    w = bpy.data.worlds.new("HEX6_world")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    tex = nt.nodes.new("ShaderNodeTexEnvironment")
    tex.image = env_image(env)
    bg_light = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(tex.outputs["Color"], bg_light.inputs["Color"])
    # 카메라가 직접 보는 배경 = 위 짙은 남색 → 아래 회색 그라디언트 (앱 경로 추적 배경과 같은 색)
    co = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(co.outputs["Generated"], sep.inputs["Vector"])
    mp = nt.nodes.new("ShaderNodeMapRange")
    mp.inputs["From Min"].default_value, mp.inputs["From Max"].default_value = -1, 1
    nt.links.new(sep.outputs["Z"], mp.inputs["Value"])
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = 1 / env["bg"]["exponent"]
    nt.links.new(mp.outputs["Result"], pw.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    lin = lambda c: [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]   # 앱 색 (sRGB) → 선형
    ramp.color_ramp.elements[0].color = (*lin(env["bg"]["bottom"]), 1)
    ramp.color_ramp.elements[1].color = (*lin(env["bg"]["top"]), 1)
    nt.links.new(pw.outputs[0], ramp.inputs["Fac"])
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(ramp.outputs["Color"], bg_cam.inputs["Color"])
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_light.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def srgb_hex(h):
    c = [((h >> 16) & 255) / 255, ((h >> 8) & 255) / 255, (h & 255) / 255]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


def setup_floor(env):
    f = env["floor"]
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, 0))
    ob = bpy.context.active_object
    ob.name = "HEX6_floor"
    m = bpy.data.materials.new("HEX6_floor")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*srgb_hex(f["color"]), 1)
    b.inputs["Roughness"].default_value = f["roughness"]
    b.inputs["Coat Weight"].default_value = f["clearcoat"]
    b.inputs["Coat Roughness"].default_value = f["clearcoatRoughness"]
    ob.data.materials.append(m)
    ob.is_shadow_catcher = not A.real_floor   # 기본: 앱 화면처럼 바닥은 그림자만 (배경 그라디언트 위) · --real-floor 면 반광택 바닥


# ---------------------------------------------------------------- 재질 (three MeshPhysicalMaterial → Principled BSDF)
MATS = {}
IMG = {}


def find_image(url):
    if not url or url == "canvas":
        return None
    if url in IMG:
        return IMG[url]
    rel = re.sub(r"^https?://[^/]+/", "", url).split("?")[0]
    cands = []
    if A.app:
        app = os.path.expanduser(A.app)
        cands += [os.path.join(app, "EFEM_HEX6", "studio", "web", rel), os.path.join(app, "studio", "web", rel), os.path.join(app, rel)]
    img = None
    for c in cands:
        if os.path.isfile(c):
            img = bpy.data.images.load(c)
            break
    IMG[url] = img
    return img


def rule_for(name):
    out = {}
    for rx, st, _ in RULES:
        if rx.search(name or ""):
            out.update(st)
    return out


def cut_variant(m):
    """카메라 앞 자르는 면에 걸친 부품: 카메라 광선에서 뒷면을 투명하게 → 잘린 프로파일 속이 검게 안 보이고 앱처럼 잘려 나감."""
    key = ("cut", m.name)
    if key in MATS:
        return MATS[key]
    c = m.copy()
    c.name = m.name + "_cut"
    nt = c.node_tree
    out = nt.nodes["Material Output"]
    src = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].links else None
    if src is not None:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        lp = nt.nodes.new("ShaderNodeLightPath")
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        nt.links.new(geo.outputs["Backfacing"], mul.inputs[0])
        nt.links.new(lp.outputs["Is Camera Ray"], mul.inputs[1])
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mx = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(mul.outputs[0], mx.inputs["Fac"])
        nt.links.new(src, mx.inputs[1])
        nt.links.new(tr.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs["Surface"])
    MATS[key] = c
    return c


def make_mat(mid, s, skin=False, rule=None):
    key = (mid, skin, json.dumps(rule or {}, sort_keys=True))
    if key in MATS:
        return MATS[key]
    s = dict(s)
    if rule:
        for k, v in rule.items():
            s[{"color": "c", "roughness": "r", "metalness": "mt", "opacity": "op", "clearcoat": "cc"}.get(k, k)] = v
        if "op" in rule or "opacity" in rule:
            s["tr"] = s["op"] < 1
    m = bpy.data.materials.new(f"m{mid}{'_skin' if skin else ''}")
    m.use_nodes = True
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    b = nt.nodes["Principled BSDF"]
    if not s.get("vis", True):
        nt.nodes.remove(b)
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        nt.links.new(tr.outputs[0], out.inputs["Surface"])
        MATS[key] = m
        return m
    c = s.get("c") or [0.8, 0.8, 0.8]
    alpha = s["op"] if s.get("tr") else 1.0
    if skin and s.get("tr"):            # pathtrace.js: 반투명 스킨은 더 맑게 (× 0.45, 클리어코트 끔)
        alpha *= 0.45
        s["cc"] = 0
    if s["t"] == "MeshBasicMaterial":   # 조명 안 받는 색 (빨간 회전 표식 · 화면 등) = 발광
        nt.nodes.remove(b)
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*c, 1)
        em.inputs["Strength"].default_value = 1.0
        img = find_image(s.get("map"))
        if img:
            tx = nt.nodes.new("ShaderNodeTexImage")
            tx.image = img
            nt.links.new(tx.outputs["Color"], em.inputs["Color"])
        if alpha < 0.999:
            tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            mx = nt.nodes.new("ShaderNodeMixShader")
            mx.inputs["Fac"].default_value = alpha
            nt.links.new(tr.outputs[0], mx.inputs[1])
            nt.links.new(em.outputs[0], mx.inputs[2])
            nt.links.new(mx.outputs[0], out.inputs["Surface"])
        else:
            nt.links.new(em.outputs[0], out.inputs["Surface"])
        MATS[key] = m
        return m
    I = b.inputs
    I["Base Color"].default_value = (*c, 1)
    I["Metallic"].default_value = s.get("mt") or 0.0
    I["Roughness"].default_value = s["r"] if s.get("r") is not None else 0.5
    I["Alpha"].default_value = alpha
    I["Coat Weight"].default_value = s.get("cc", 0)
    I["Coat Roughness"].default_value = s.get("ccr", 0)
    I["Sheen Weight"].default_value = s.get("sh", 0)
    if s.get("shc"):
        I["Sheen Tint"].default_value = (*s["shc"], 1)
    I["Sheen Roughness"].default_value = s.get("shr", 0.3) or 0.3
    I["Anisotropic"].default_value = s.get("an", 0)
    I["Transmission Weight"].default_value = s.get("tm", 0)
    I["IOR"].default_value = s.get("ior", 1.5) or 1.5
    if s.get("ir"):
        I["Thin Film Thickness"].default_value = 400 * s["ir"]
        I["Thin Film IOR"].default_value = s.get("iri") or 1.3
    if s.get("e") and (s.get("ei") or 0) > 0 and max(s["e"]) > 0:
        I["Emission Color"].default_value = (*s["e"], 1)
        I["Emission Strength"].default_value = s["ei"]
    img = find_image(s.get("map"))
    if img:
        tx = nt.nodes.new("ShaderNodeTexImage")
        tx.image = img
        nt.links.new(tx.outputs["Color"], I["Base Color"])
    if s.get("vc"):
        at = nt.nodes.new("ShaderNodeVertexColor")
        at.layer_name = "Col"
        nt.links.new(at.outputs["Color"], I["Base Color"])
    MATS[key] = m
    return m


# ---------------------------------------------------------------- 형상
MESH = {}


def make_mesh(gid, flat):
    key = (gid, flat)
    if key in MESH:
        return MESH[key]
    z = np.load(os.path.join(REC, "geoms", f"g{gid:05d}.npz"))
    pos = z["pos"].astype(np.float32)
    nv = len(pos) // 3
    idx = z["idx"].astype(np.int32) if "idx" in z.files else np.arange(nv, dtype=np.int32)
    nt = len(idx) // 3
    idx = idx[:nt * 3]
    me = bpy.data.meshes.new(f"g{gid}")
    me.vertices.add(nv)
    me.vertices.foreach_set("co", pos)
    me.loops.add(len(idx))
    me.loops.foreach_set("vertex_index", idx)
    me.polygons.add(nt)
    me.polygons.foreach_set("loop_start", np.arange(0, len(idx), 3, dtype=np.int32))
    me.update(calc_edges=False)
    if "uv" in z.files:
        uv = z["uv"].reshape(-1, 2)[idx]
        lay = me.uv_layers.new(name="UV")
        lay.data.foreach_set("uv", uv.ravel())
    if "col" in z.files:
        ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        col = z["col"].reshape(-1, 3)
        ca.data.foreach_set("color", np.concatenate([col, np.ones((len(col), 1), np.float32)], 1).ravel())
    if not flat and "nrm" in z.files:
        me.polygons.foreach_set("use_smooth", np.ones(nt, dtype=bool))
        n = z["nrm"].reshape(-1, 3)
        try:
            me.normals_split_custom_set_from_vertices(n)
        except Exception:
            pass
    else:
        me.polygons.foreach_set("use_smooth", np.zeros(nt, dtype=bool))
    MESH[key] = me
    return me


# ---------------------------------------------------------------- 노드 · 프레임 적용
def mat4(e):
    return Matrix(((e[0], e[4], e[8], e[12]), (e[1], e[5], e[9], e[13]), (e[2], e[6], e[10], e[14]), (e[3], e[7], e[11], e[15])))


def new_cam(name):
    cam = bpy.data.cameras.new(name)
    cam.sensor_fit = "VERTICAL"
    ob = bpy.data.objects.new(name, cam)
    bpy.context.scene.collection.objects.link(ob)
    return ob


class Stage:
    def __init__(self):
        self.roots = {}    # 'main' · 'lpm' → 빈 객체 (mm → m 축척)
        self.obj = {}      # id → object
        self.info = {}     # id → dict(p, k, n, cat, vis, geo, mat)
        self.cam = new_cam("HEX6_cam")
        self.cam2 = new_cam("LPM_cam")
        bpy.context.scene.camera = self.cam
        self.cam2_rec = None
        self.vis_dirty = True

    def add(self, a):
        i = a["id"]
        self.info[i] = {"p": a["p"], "k": a["k"], "n": a["n"], "cat": a["cat"], "vis": True, "geo": None, "mat": None, "w": a.get("w", "main")}
        if a["k"] == "root":
            w = a.get("w", "main")
            if w not in self.roots:
                r = bpy.data.objects.new(f"{w.upper()}_root", None)
                bpy.context.scene.collection.objects.link(r)
                r.scale = (MM, MM, MM)
                r.location = (LPM_OFF if w == "lpm" else 0.0, 0, 0)
                self.roots[w] = r
            self.obj[i] = self.roots[w]
            return
        ob = bpy.data.objects.new(f"{i}_{a['n'][:40]}" if a["n"] else f"{i}", None if a["k"] == "node" else bpy.data.meshes.new("tmp"))
        bpy.context.scene.collection.objects.link(ob)
        par = self.obj.get(a["p"], self.roots.get("main"))
        ob.parent = par
        ob.matrix_parent_inverse = Matrix.Identity(4)
        self.obj[i] = ob

    def set_mesh(self, i, gid, mid):
        inf = self.info[i]
        ob = self.obj[i]
        s = META["mats"][str(mid)]
        flat = bool(s.get("fl"))
        if inf["geo"] != (gid, flat):
            ob.data = make_mesh(gid, flat)
            if len(ob.data.materials) == 0:
                ob.data.materials.append(None)
            inf["geo"] = (gid, flat)
        ob.material_slots[0].link = "OBJECT"
        inf["base"] = make_mat(mid, s, skin=(inf["cat"] == "skin"), rule=rule_for(inf["n"]))
        inf["cut"] = False
        ob.material_slots[0].material = inf["base"]
        inf["mat"] = mid

    def cut_near(self, near_m):
        """앱: 따라가기 장면은 카메라 앞 900 mm 를 잘라 냄 (near). 그 면에 걸친 부품만 뒷면 투명 재질로 바꿈."""
        bpy.context.view_layer.update()
        inv = self.cam.matrix_world.inverted()
        n = 0
        for i, inf in self.info.items():
            if inf["k"] != "mesh" or inf.get("base") is None or inf.get("w", "main") != "main":
                continue
            ob = self.obj[i]
            want = False
            if near_m > 0.2 and not ob.hide_render:
                M = inv @ ob.matrix_world
                ds = [-(M @ Vector(c)).z for c in ob.bound_box]
                want = min(ds) < near_m < max(ds) or (max(ds) <= near_m and max(ds) > 0)
            if want != inf["cut"]:
                ob.material_slots[0].material = cut_variant(inf["base"]) if want else inf["base"]
                inf["cut"] = want
            n += want
        return n

    def apply(self, fr):
        for a in fr["add"]:
            self.add(a)
        for x in fr["xf"]:
            ob = self.obj.get(x[0])
            if ob is not None and self.info[x[0]]["k"] != "root":
                ob.matrix_basis = mat4(x[1:])
        for i, gid, mid in fr["mat"]:
            self.set_mesh(i, gid, mid)
        for i, v in fr["vis"]:
            self.info[i]["vis"] = bool(v)
            self.vis_dirty = True
        if self.vis_dirty:
            eff = {}

            def ev(i):
                if i in eff:
                    return eff[i]
                inf = self.info.get(i)
                if inf is None:
                    return True
                r = inf["vis"] and (inf["p"] < 0 or ev(inf["p"]))
                eff[i] = r
                return r

            for i, ob in self.obj.items():
                if self.info[i]["k"] == "root":
                    continue
                h = not ev(i)
                if ob.hide_render != h:
                    ob.hide_render = h
            self.vis_dirty = False
        c = fr["cam"]
        M = mat4(c["m"])
        loc, rot, _ = M.decompose()
        self.cam.matrix_world = Matrix.LocRotScale(loc * MM, rot, None)
        fov = math.radians(c["fov"])
        if c.get("zoom", 1) not in (0, 1):
            fov = 2 * math.atan(math.tan(fov / 2) / c["zoom"])
        self.cam.data.angle = fov
        self.cam.data.clip_start = max(0.001, c["near"] * MM)
        self.cam.data.clip_end = c["far"] * MM
        self.cut_near(c["near"] * MM)
        self.cam2_rec = fr.get("cam2")

    def aim_lpm(self, W, H):
        """LPM 카메라 → 영상 비율 (W:H) 로 가운데 자른 화면 (film.js crop 과 같음)."""
        c = self.cam2_rec
        if not c:
            return False
        M = mat4(c["m"])
        loc, rot, _ = M.decompose()
        self.cam2.matrix_world = Matrix.LocRotScale(loc * MM + Vector((LPM_OFF, 0, 0)), rot, None)
        tv = math.tan(math.radians(c["fov"]) / 2) / (c.get("zoom") or 1)
        a, t = c["aspect"], W / H
        if a < t:
            tv *= a / t
        self.cam2.data.angle = 2 * math.atan(tv)
        self.cam2.data.clip_start = max(0.001, c["near"] * MM)
        self.cam2.data.clip_end = c["far"] * MM
        return True


# ---------------------------------------------------------------- 실행
def main():
    t_all = time.time()
    sc = setup_scene()
    setup_world(META["env"])
    setup_floor(META["env"])
    st = Stage()
    scenes = META["scenes"]
    starts = np.cumsum([0] + [s_["dur"] for s_ in scenes])
    frames = [json.loads(l) for l in open(os.path.join(REC, "frames.jsonl"), encoding="utf-8")]
    end = len(frames) - 1 if A.end is None else min(A.end, len(frames) - 1)
    W, H = META["W"] * A.scale // 100, META["H"] * A.scale // 100
    log(f"프레임 {len(frames)} 개 중 {A.start} ~ {end} 렌더 · 샘플 {A.samples} · {W}x{H}")
    done = 0
    t0 = time.time()
    tpath = os.path.join(OUT, "_times.json")
    times = json.load(open(tpath, encoding="utf-8")) if os.path.isfile(tpath) else {}   # 프레임별 렌더 시간 (속도 비교용)
    for fr in frames:
        i = fr["i"]
        st.apply(fr)                    # 앞 프레임 변화는 건너뛰는 범위라도 모두 쌓아야 함
        if i < A.start or i > end:
            continue
        path = os.path.join(OUT, f"r_{i:06d}.png")
        if os.path.isfile(path):
            continue
        k = max(0, int(np.searchsorted(starts, fr["ft"], side="right")) - 1)
        sid = scenes[min(k, len(scenes) - 1)]["id"]
        tf = time.time()
        full = bool(fr.get("lpmFull")) and st.aim_lpm(W, H)
        sc.camera = st.cam2 if full else st.cam
        sc.render.resolution_x, sc.render.resolution_y = META["W"], META["H"]
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        ins = fr.get("inset")
        if ins and not full and st.aim_lpm(ins[2], ins[3]):
            # 사이클 장면 오른쪽 LPM 작은 창: LPM 카메라로 작은 크기 렌더 → 3D 화면의 같은 자리에 붙임 (글자 화면에 구멍이 뚫려 있음)
            f = A.scale / 100
            iw, ih = max(16, round(ins[2] * f)), max(16, round(ins[3] * f))
            sc.camera = st.cam2
            sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = iw, ih, 100
            tmp = os.path.join(OUT, "_inset.png")
            sc.render.filepath = tmp
            bpy.ops.render.render(write_still=True)
            sc.render.resolution_percentage = A.scale
            big = bpy.data.images.load(path)
            sm = bpy.data.images.load(tmp)
            bw, bh = big.size
            bp = np.empty(bw * bh * 4, np.float32); big.pixels.foreach_get(bp); bp = bp.reshape(bh, bw, 4)
            spx = np.empty(iw * ih * 4, np.float32); sm.pixels.foreach_get(spx); spx = spx.reshape(ih, iw, 4)
            x0, ytop = round(ins[0] * f), round(ins[1] * f)
            y0 = bh - ytop - ih                      # Blender 그림은 아래가 0 행
            x1, y1 = min(bw, x0 + iw), min(bh, y0 + ih)
            if x0 >= 0 and y0 >= 0 and x1 > x0 and y1 > y0:
                bp[y0:y1, x0:x1] = spx[:y1 - y0, :x1 - x0]
                big.pixels.foreach_set(bp.ravel())
                big.filepath_raw = path
                big.file_format = "PNG"
                big.save()
            bpy.data.images.remove(big)
            bpy.data.images.remove(sm)
            os.remove(tmp)
        done += 1
        times[str(i)] = round(time.time() - tf, 3)
        if done % 10 == 1 or i == end:
            json.dump(times, open(tpath, "w", encoding="utf-8"))
        el = time.time() - t0
        log(f"프레임 {i} (t={fr['ft']:.2f} s, {sid}{' · LPM 화면' if full else ''}{' · LPM 작은 창' if ins and not full else ''}) · {time.time() - tf:.1f} s · 평균 {el / done:.1f} s/프레임 · 남은 {max(0, end - i)} 개")
    json.dump(times, open(tpath, "w", encoding="utf-8"))
    log(f"완료: {OUT} · {done} 장 렌더 · 전체 {time.time() - t_all:.0f} s")


main()
