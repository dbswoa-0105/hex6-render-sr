// HEX6 Studio 영상 녹화기 (Blender 렌더용) — 화면 없는 크롬에서 앱 안에 주입해 씀. 앱 파일은 고치지 않음.
// 앱의 '고화질 영상' (pathtrace.js) 과 같은 방식으로 시간을 1/fps 씩 넘기며 (film.apply) 장면을 세우고,
// 프레임마다 바뀐 것만 뽑음: 노드 (그룹 · 메시) 의 로컬 행렬 · 보임 · 재질 상태 · 카메라 + 글자 화면 (자막 · 축 값) 투명 PNG.
(() => {
  if (window.REC) return;
  const H = window.HEX, V = H.V, F = H.film;
  const raf = () => new Promise(r => requestAnimationFrame(() => r()));
  const R = {
    nodes: new Map(),        // Object3D → id
    info: [],                // id → { last: { m, vis, mat, geo } }
    geoms: new Map(),        // 형상 키 → id
    geomSrc: [],             // id → BufferGeometry (아직 안 보낸 것)
    mats: new Map(),         // 재질 상태 JSON → id
    W: 1920, H: 1080, oc: null, ox: null, excl: new Set(),
  };

  // ---------- 녹화 준비 (pathtrace.js prep 과 같은 상태) ----------
  const say = m => console.log('[REC] ' + m);
  async function init(opt = {}) {
    R.W = opt.W || 1920; R.H = opt.H || 1080;
    // 1) 가장 먼저: 화면 합성 끄기 + 3D 그리기 멈춤. 크롬이 소프트웨어로 1920×1080 · 삼각형 350 만 개를 그리면 한 장에 수십 초
    say('준비 1/6 화면 합성 끄기 · 3D 그리기 멈춤');
    const css = document.createElement('style');
    css.textContent = 'html{visibility:hidden!important} *,*::before,*::after{animation:none!important;transition:none!important}';
    document.head.appendChild(css);
    V.paused = true;
    // 메인 3D 화면의 실제 그리기를 끔 (녹화에는 필요 없음 — Blender 가 그림). 작업 공간 · 재질 모드를 바꿀 때
    // 앱이 그 자리에서 바로 한 장씩 그리는데, 소프트웨어 렌더라 한 장에 수십 초 ~ 수 분 걸려 멈춘 것처럼 보였음
    R.render0 = V.renderer.render;
    V.renderer.render = function () {};
    const click = s => { const b = document.querySelector(s); if (b) b.click(); V.paused = true; return !!b; };   // 작업 공간 바꾸기가 V.paused 를 풀므로 바로 다시 멈춤
    say('준비 2/6 EFEM › 영상 작업 공간 · 스튜디오 재질');
    click('[data-mod=efem]'); click('#rail button[data-ws="ef-film"]');
    if (V.mode !== 'studio') click('[data-mode=studio]');
    await raf(); V.paused = true;
    say('준비 3/6 영상 콘티 · 로봇 동작 데이터 (앱 서버 계산)');
    F.st.offline = true; F.stop(); await F.prep(); V.paused = true;
    V.renderer.setPixelRatio(1); V.renderer.setSize(R.W, R.H, false);
    V.camera.aspect = R.W / R.H; V.camera.updateProjectionMatrix();
    // 경로 추적에서 빼는 것 = Blender 에서도 뺌: 접지 그림자 그림 · 표시 · 강조 · 해석 그룹 · 바닥 (Blender 가 바닥을 따로 만듦)
    for (const o of [V.blob, V.markGroup, V.hl, V.swingGroup, V.feGroup, V.floor, V.grid]) if (o) R.excl.add(o);
    R.oc = document.createElement('canvas'); R.oc.width = R.W; R.oc.height = R.H;
    R.ox = R.oc.getContext('2d');
    say('준비 4/6 LPM 3D 불러오기');
    if (H.lpmpip && H.lpmpip.ensure) { try { await H.lpmpip.ensure(); } catch (e) { say('LPM 불러오기 실패: ' + e.message); } }
    // LPM 3D 화면: 앱 코드는 그대로 두고, 그릴 때 불리는 장면 훅 (Scene.onBeforeRender) 으로 장면 · 카메라 · 렌더러를 얻음.
    // 얻은 뒤에는 LPM 렌더러의 실제 그리기를 건너뜀 (Blender 가 그림 · 소프트웨어 렌더 시간 없앰). 상태 갱신 (시퀀스 · 덮개) 은 그대로 돎.
    say('준비 5/6 LPM 화면 연결');
    lpmPause(false);
    const THREE = await import('three');
    const P3 = THREE.Object3D.prototype, o3 = P3.onBeforeRender;
    await new Promise(res => {
      const done = () => { P3.onBeforeRender = o3; res(); };
      P3.onBeforeRender = function (rd, sc, cam) {
        if (this.isScene) {
          const lc = R.lpmCanvas();
          if (lc && rd && rd.domElement === lc) {
            R.LS = { scene: this, camera: cam, renderer: rd };
            if (!R.lpmDraw) rd.render = () => {};
            done();
          }
        }
        return o3.apply(this, arguments);
      };
      setTimeout(done, 90000);
    });
    for (let i = 0; i < 5; i++) await raf();
    V.paused = true;
    say('준비 6/6 완료' + (R.LS ? '' : ' (LPM 화면 없음 — LPM 장면은 비게 됨)'));
    return { total: F.total(), scenes: F.scenes().map(s => ({ id: s.id, title: s.title, dur: +s.dur || 0 })), three: window.__THREE__ || '' };
  }

  function lpmPause(on) { const A = H.lpmpip && H.lpmpip.api; if (A && A.pause) A.pause(on); }

  // ---------- 판별 ----------
  function excluded(o) {
    for (let p = o; p; p = p.parent) if (R.excl.has(p)) return true;
    return false;
  }
  function kind(o) {
    if (o.isInstancedMesh || o.isLine || o.isPoints || o.isSprite || o.isLight || o.isCamera) return null;   // 경로 추적에서도 숨김
    if (o.isMesh) {
      const m = Array.isArray(o.material) ? o.material[0] : o.material;
      if (!m || m.isShadowMaterial) return null;
      return 'mesh';
    }
    return 'node';
  }
  const r5 = x => Math.round(x * 1e5) / 1e5;
  const col = c => c ? [r5(c.r), r5(c.g), r5(c.b)] : null;
  function matState(m) {
    if (Array.isArray(m)) m = m[0];
    const s = {
      t: m.type, c: col(m.color), op: Math.round(m.opacity * 50) / 50, tr: !!m.transparent, vis: m.visible !== false,
      r: m.roughness != null ? r5(m.roughness) : null, mt: m.metalness != null ? r5(m.metalness) : null,
      e: m.emissive ? [m.emissive.r, m.emissive.g, m.emissive.b].map(v => Math.round(v * 20) / 20) : null, ei: m.emissiveIntensity != null ? Math.round(m.emissiveIntensity * 20) / 20 : null,
      cc: m.clearcoat || 0, ccr: m.clearcoatRoughness || 0, sh: m.sheen || 0, shc: col(m.sheenColor), shr: m.sheenRoughness || 0,
      ir: m.iridescence || 0, iri: m.iridescenceIOR || 0, an: m.anisotropy || 0, tm: m.transmission || 0, ior: m.ior || 1.5,
      th: m.thickness || 0, fl: !!m.flatShading, sd: m.side || 0, vc: !!m.vertexColors,
      map: m.map && m.map.image ? (m.map.image.currentSrc || m.map.image.src || 'canvas') : null,
    };
    return JSON.stringify(s);
  }
  function geomKey(g) {
    const p = g.attributes.position;
    return g.uuid + ':' + (p ? p.version : 0);
  }
  function eq16(a, b) {
    if (!a) return false;
    for (let i = 0; i < 16; i++) if (Math.abs(a[i] - b[i]) > 1e-6 * (1 + Math.abs(b[i]))) return false;
    return true;
  }

  // ---------- 한 프레임: 장면 세우기 → 바뀐 것만 ----------
  async function step(ft, dt, snap, opt = {}) {
    F.apply(ft, dt, snap);
    V.controls.update();
    V.scene.updateMatrixWorld(true);
    lpmPause(false); await raf(); await raf();   // LPM 화면이 자기 상태 (시퀀스 · 덮개 투명도) 를 갱신하도록
    const out = { ft, add: [], xf: [], vis: [], mat: [], newGeoms: [], newMats: [], cam: null, cam2: null, ov: null, lpmFull: false, inset: null, scene: F.st.cur ? F.st.cur.i : -1 };
    const seen = new Set();
    const walk = (o, pid, w) => {
      if (excluded(o)) return;
      const k = pid < 0 ? 'root' : kind(o);
      if (!k) return;
      let id = R.nodes.get(o);
      if (id === undefined) {
        id = R.info.length; R.nodes.set(o, id); R.info.push({ last: {} });
        const u = o.userData || {};
        out.add.push({ id, p: pid, k, n: o.name || u.name || '', cat: u.cat || '', g: u.g || (o.material && o.material.userData && o.material.userData.g) || '', w });
      }
      seen.add(id);
      const L = R.info[id].last;
      if (k !== 'root') {
        const m = o.matrix.elements;
        if (!eq16(L.m, m)) { L.m = Array.from(m); out.xf.push([id, ...L.m.map(r5)]); }
      }
      const v = o.visible !== false;
      if (L.vis !== v) { L.vis = v; out.vis.push([id, v ? 1 : 0]); }
      if (k === 'mesh') {
        const gk = geomKey(o.geometry);
        let gid = R.geoms.get(gk);
        if (gid === undefined) { gid = R.geomSrc.length; R.geoms.set(gk, gid); R.geomSrc.push(o.geometry); out.newGeoms.push(gid); }
        const ms = matState(o.material);
        let mid = R.mats.get(ms);
        if (mid === undefined) { mid = R.mats.size; R.mats.set(ms, mid); out.newMats.push([mid, JSON.parse(ms)]); }
        if (L.geo !== gid || L.mat !== mid) { L.geo = gid; L.mat = mid; out.mat.push([id, gid, mid]); }
      }
      for (const c of o.children) walk(c, id, w);
    };
    walk(V.scene, -1, 'main');
    if (R.LS && R.LS.scene) walk(R.LS.scene, -1, 'lpm');
    // 장면에서 빠진 노드 = 숨김
    for (const [o, id] of R.nodes) if (!seen.has(id) && R.info[id].last.vis) { R.info[id].last.vis = false; out.vis.push([id, 0]); }
    const c = V.camera;
    out.cam = { m: Array.from(c.matrixWorld.elements).map(r5), fov: c.fov, near: c.near, far: c.far, aspect: c.aspect, zoom: c.zoom };
    if (R.LS && R.LS.camera) {
      const c2 = R.LS.camera, lc = R.lpmCanvas(); c2.updateMatrixWorld();
      out.cam2 = { m: Array.from(c2.matrixWorld.elements).map(r5), fov: c2.fov, near: c2.near, far: c2.far, aspect: c2.aspect, zoom: c2.zoom, cw: lc ? lc.width : 0, ch: lc ? lc.height : 0 };
    }
    if (opt.ref) { R.render0.call(V.renderer, V.scene, V.camera); out.ref = V.renderer.domElement.toDataURL('image/jpeg', 0.85); }   // 비교용: 앱 자체 화면 (WebGL)
    if (opt.overlay !== false) { const o = overlay(); out.ov = o.png; out.lpmFull = o.full; out.inset = o.inset; }
    return out;
  }

  // ---------- 글자 화면 (자막 · 축 값 · 장면 칩 · 진행 막대) 만 투명 PNG ----------
  // film.draw 는 [배경 칠 → 3D 화면 붙이기 → 글자] 순서. 3D 화면 (메인 3D 캔버스) 과 첫 배경 칠만 건너뜀.
  // LPM 화면 (LPM 장면 전체 · 작은 창) 은 지금은 앱 그림 그대로 둠 (Blender LPM 렌더를 켜면 여기서 건너뜀).
  function overlay() {
    const x = R.ox, main = V.renderer.domElement;
    x.setTransform(1, 0, 0, 1, 0, 0); x.clearRect(0, 0, R.W, R.H);
    let first = true; const res = { full: false, inset: null };
    const lc = R.lpmCanvas();
    const P = new Proxy(x, {
      get(t, p) {
        if (p === 'fillRect') return (a, b, w, h) => { if (first && a === 0 && b === 0 && w === R.W && h === R.H) { first = false; return; } first = false; t.fillRect(a, b, w, h); };
        if (p === 'drawImage') return (img, ...a) => {
          if (img === main) return;
          if (lc && img === lc) {   // LPM 화면 = Blender 가 그림: 자리만 기록 (전체 화면 · 작은 창) 하고 그 자리를 투명하게 뚫음
            const [dx, dy, dw, dh] = a.slice(-4);
            if (dx === 0 && dy === 0 && Math.abs(dw - R.W) < 1 && Math.abs(dh - R.H) < 1) res.full = true;
            else { res.inset = [dx, dy, dw, dh].map(v => Math.round(v * 100) / 100); t.clearRect(dx, dy, dw, dh); }
            return;
          }
          t.drawImage(img, ...a);
        };
        const v = t[p];
        return typeof v === 'function' ? v.bind(t) : v;
      },
      set(t, p, v) { t[p] = v; return true; },
    });
    F.draw(P, R.W, R.H);
    res.png = R.oc.toDataURL('image/png');
    return res;
  }
  R.lpmDraw = false;   // true = 비교용으로 LPM 도 앱이 직접 그림
  R.lpmCanvas = () => (H.lpmpip && H.lpmpip.api && H.lpmpip.api.canvas) || null;

  // ---------- 형상 꺼내기 (base64) ----------
  function b64(typed) {
    const u8 = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
    let s = ''; const CH = 0x8000;
    for (let i = 0; i < u8.length; i += CH) s += String.fromCharCode.apply(null, u8.subarray(i, i + CH));
    return btoa(s);
  }
  function flat(attr, n) {
    if (!attr) return null;
    if (!attr.isInterleavedBufferAttribute && attr.array instanceof Float32Array && attr.itemSize === n && !attr.normalized) return attr.array;
    const out = new Float32Array(attr.count * n);
    for (let i = 0; i < attr.count; i++) { out[i * n] = attr.getX(i); if (n > 1) out[i * n + 1] = attr.getY(i); if (n > 2) out[i * n + 2] = attr.getZ(i); }
    return out;
  }
  function geom(gid) {
    const g = R.geomSrc[gid]; if (!g) return null;
    const A = g.attributes, pos = flat(A.position, 3);
    let idx = null;
    if (g.index) idx = g.index.array instanceof Uint32Array ? g.index.array : Uint32Array.from(g.index.array);
    const o = { gid, nv: A.position.count, pos: b64(pos), nrm: A.normal ? b64(flat(A.normal, 3)) : null, idx: idx ? b64(idx) : null, ni: idx ? idx.length : 0,
      uv: A.uv ? b64(flat(A.uv, 2)) : null, col: A.color ? b64(flat(A.color, 3)) : null };
    R.geomSrc[gid] = null;   // 보냈으면 놓아줌
    return o;
  }

  // ---------- 핀 조명 (pathtrace.js 의 envTexture 와 같은 값) — Blender 에서 같은 HDR 을 만듦 ----------
  const ENV = {
    pins: [
      { d: [-34, -26, 28], w: 40, h: 24, k: 6 }, { d: [-46, 4, 22], w: 70, h: 7, k: 8 }, { d: [6, -48, 22], w: 70, h: 7, k: 6 },
      { d: [0, 0, 56], w: 46, h: 30, k: 3.2 }, { d: [36, 34, 16], w: 26, h: 16, k: 6, c: [0.87, 0.92, 1] }, { d: [40, -18, 10], w: 14, h: 9, k: 5 },
      { d: [-52, -6, 6], w: 30, h: 18, k: 4.5 },
    ],
    lo: [0.55, 0.57, 0.6], hz: [0.10, 0.11, 0.13], hi: [0.006, 0.012, 0.035],
    bg: { top: [0x04 / 255, 0x07 / 255, 0x0e / 255], bottom: [0x3a / 255, 0x40 / 255, 0x4b / 255], exponent: 1.6 },
    floor: { color: 0x23272e, roughness: 0.38, clearcoat: 0.3, clearcoatRoughness: 0.25 },
  };

  const geoms = gids => gids.map(geom);
  window.REC = { init, step, geom, geoms, overlay, ENV, R };
})();
