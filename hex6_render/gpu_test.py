# Blender GPU 렌더 테스트 — setup_render.sh 가 실행함 (기본 큐브 장면, 1920x1080, 256 샘플)
import bpy, time, os
cp = bpy.context.preferences.addons["cycles"].preferences
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "GPU"
sc.cycles.samples = 256
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1920, 1080, 100
sc.cycles.use_denoising = True
for be in ("OPTIX", "CUDA"):
    try:
        cp.compute_device_type = be
    except TypeError:
        print(f"[테스트] {be}: 이 Blender 에서 지원 안 됨"); continue
    cp.get_devices()
    gpus = [d for d in cp.devices if d.type == be]
    for d in cp.devices:
        d.use = (d.type == be)
    if not gpus:
        print(f"[테스트] {be}: GPU 를 찾지 못함"); continue
    sc.cycles.denoiser = "OPTIX" if be == "OPTIX" else "OPENIMAGEDENOISE"
    sc.render.filepath = os.path.expanduser(f"~/gpu_test_{be}.png")
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"[테스트] {be}: {gpus[0].name} → 1920x1080, 256샘플, {time.time() - t:.1f}초")
