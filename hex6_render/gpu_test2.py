# Blender GPU 속도 진단 — 시간이 어디서 걸리는지 나눠서 잼 (기본 큐브 장면, 1920x1080)
# 실행: ~/blender -b --factory-startup --python ~/gpu_test2.py 2>&1 | grep '\[진단\]'
import bpy, time, os
cp = bpy.context.preferences.addons["cycles"].preferences
sc = bpy.context.scene
print(f"[진단] CPU 코어 수: {os.cpu_count()}")
cp.compute_device_type = "CUDA"
cp.get_devices()
for d in cp.devices:
    d.use = (d.type == "CUDA")
print("[진단] 장치: " + ", ".join(f"{d.name}({d.type}, 사용={d.use})" for d in cp.devices))
sc.render.engine = "CYCLES"
sc.cycles.device = "GPU"
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1920, 1080, 100
sc.render.use_persistent_data = True
sc.render.filepath = os.path.expanduser("~/gpu_test2.png")

def run(label, spp, dn, dn_gpu=True):
    sc.cycles.samples = spp
    sc.cycles.use_denoising = dn
    if dn:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
        try:
            sc.cycles.denoising_use_gpu = dn_gpu
        except AttributeError:
            pass
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"[진단] {label}: {time.time() - t:.1f}초")

run("① 1샘플 (첫 실행: 커널 불러오기 포함)", 1, False)
run("② 1샘플 (두 번째)", 1, False)
run("③ 64샘플, 노이즈 제거 없음", 64, False)
run("④ 256샘플, 노이즈 제거 없음", 256, False)
run("⑤ 64샘플 + 노이즈 제거 (GPU)", 64, True, True)
run("⑥ 64샘플 + 노이즈 제거 (CPU)", 64, True, False)
