// WebGL2 Gaussian splatting, adapted from the local EWA renderer.
// Scene coordinates and reference poses are calibrated in export.py.
(() => {
  'use strict';

  const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
  const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));

  const VS_SRC = `#version 300 es
  precision highp float;
  precision highp int;

  layout(location = 0) in vec2 aCorner;
  layout(location = 1) in uint aSplatId;

  uniform highp sampler2D uTexPos;
  uniform highp sampler2D uTexCovA;
  uniform highp sampler2D uTexCovB;
  uniform highp sampler2D uTexColor;
  uniform highp sampler2D uTexSh;

  uniform mat4 uView;
  uniform mat4 uProj;
  uniform vec3 uEye;
  uniform vec2 uViewport;
  uniform vec2 uFocal;
  uniform mat3 uShRot;
  uniform int uRenderMode;
  uniform int uShDegree;
  uniform float uSh1Scale;
  uniform float uSh2Scale;
  uniform float uDpr;

  out vec4 vColor;
  out vec2 vUvStd;

  const float C1 = 0.4886025119029199;
  const float C2_0 = 1.0925484305920792;
  const float C2_1 = -1.0925484305920792;
  const float C2_2 = 0.31539156525252005;
  const float C2_3 = -1.0925484305920792;
  const float C2_4 = 0.5462742152960396;

  vec4 fetchSh4(int id, int k) {
    int idx = (id << 3) + k;
    ivec2 stc = ivec2(idx & 2047, idx >> 11);
    return (texelFetch(uTexSh, stc, 0) * 255.0 - 128.0) / 127.0;
  }

  void main() {
    int id = int(aSplatId);
    ivec2 tc = ivec2(id & 2047, id >> 11);

    vec4 posCov00 = texelFetch(uTexPos, tc, 0);
    vec3 pos = posCov00.xyz;
    vec4 pCamGl = uView * vec4(pos, 1.0);
    float z = -pCamGl.z;
    if (z <= 0.002) {
      gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
      return;
    }

    vec4 baseCol = texelFetch(uTexColor, tc, 0);
    if (baseCol.a < (1.0 / 255.0)) {
      gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
      return;
    }

    vec4 clipCenter = uProj * pCamGl;
    vec2 ndcCenter = clipCenter.xy / clipCenter.w;

    vec2 uvStd = 3.0 * aCorner;
    vUvStd = uvStd;

    // View-dependent SH shading (degree 1 and optional degree 2)
    vec3 rgb = baseCol.rgb;
    if (uShDegree >= 1) {
      vec3 dir = uShRot * normalize(pos - uEye);
      vec4 b0 = fetchSh4(id, 0);
      vec4 b1 = fetchSh4(id, 1);
      vec4 b2 = fetchSh4(id, 2);
      // 9 bytes of SH1: [c0(r,g,b), c1(r,g,b), c2(r,g,b)]
      vec3 k0 = vec3(b0.x, b0.y, b0.z) * uSh1Scale;
      vec3 k1 = vec3(b0.w, b1.x, b1.y) * uSh1Scale;
      vec3 k2 = vec3(b1.z, b1.w, b2.x) * uSh1Scale;
      rgb += C1 * (-dir.y * k0 + dir.z * k1 - dir.x * k2);

      if (uShDegree >= 2) {
        vec4 b3 = fetchSh4(id, 3);
        vec4 b4 = fetchSh4(id, 4);
        vec4 b5 = fetchSh4(id, 5);
        // 15 bytes of SH2 starting at byte 9: b2.yzw, b3.xyzw, b4.xyzw, b5.xyzw
        vec3 c0 = vec3(b2.y, b2.z, b2.w) * uSh2Scale;
        vec3 c1 = vec3(b3.x, b3.y, b3.z) * uSh2Scale;
        vec3 c2 = vec3(b3.w, b4.x, b4.y) * uSh2Scale;
        vec3 c3 = vec3(b4.z, b4.w, b5.x) * uSh2Scale;
        vec3 c4 = vec3(b5.y, b5.z, b5.w) * uSh2Scale;
        float xx = dir.x * dir.x;
        float yy = dir.y * dir.y;
        float zz = dir.z * dir.z;
        rgb += C2_0 * (dir.x * dir.y) * c0
             + C2_1 * (dir.y * dir.z) * c1
             + C2_2 * (2.0 * zz - xx - yy) * c2
             + C2_3 * (dir.x * dir.z) * c3
             + C2_4 * (xx - yy) * c4;
      }
      rgb = max(rgb, vec3(0.0));
    }
    vColor = vec4(rgb, baseCol.a);

    if (uRenderMode == 1) {
      // Gaussian Centers Point Cloud mode
      float rPx = 0.90 * uDpr;
      vec2 ndcOff = (aCorner * rPx) * (2.0 / uViewport);
      if (abs(ndcCenter.x) > 1.05 || abs(ndcCenter.y) > 1.05) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
      }
      gl_Position = vec4(ndcCenter + ndcOff, 0.0, 1.0);
      return;
    }

    vec4 covA = texelFetch(uTexCovA, tc, 0);
    vec4 covB = texelFetch(uTexCovB, tc, 0);
    mat3 cov3d = mat3(
      posCov00.w, covA.x, covA.y,
      covA.x,     covA.z, covA.w,
      covA.y,     covA.w, covB.x
    );

    float invZ = 1.0 / z;
    float invZ2 = invZ * invZ;
    float limX = 1.3 * (0.5 * uViewport.x / uFocal.x);
    float limY = 1.3 * (0.5 * uViewport.y / uFocal.y);
    float tx = clamp(pCamGl.x * invZ, -limX, limX) * z;
    float ty = clamp(pCamGl.y * invZ, -limY, limY) * z;

    // GLSL mat3 is column-major: T = J_gl * mat3(uView)
    mat3 J = mat3(
      uFocal.x * invZ, 0.0, 0.0,
      0.0, uFocal.y * invZ, 0.0,
      uFocal.x * tx * invZ2, uFocal.y * ty * invZ2, 0.0
    );
    mat3 W = mat3(uView);
    mat3 T = J * W;
    mat3 cov2d = T * cov3d * transpose(T);

    float a = cov2d[0][0] + 0.3;
    float b = cov2d[0][1];
    float c = cov2d[1][1] + 0.3;
    float det = a * c - b * b;
    if (det <= 1e-6) {
      gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
      return;
    }

    float mid = 0.5 * (a + c);
    float halfDiff = 0.5 * (a - c);
    float disc = sqrt(max(0.0, halfDiff * halfDiff + b * b));
    float lambda1 = mid + disc;
    float lambda2 = max(0.1, mid - disc);

    vec2 v1;
    if (abs(b) < 1e-7 && abs(a - c) < 1e-7) {
      v1 = vec2(1.0, 0.0);
    } else if (a >= c) {
      v1 = normalize(vec2(lambda1 - c, b));
    } else {
      v1 = normalize(vec2(b, lambda1 - a));
    }
    vec2 v2 = vec2(-v1.y, v1.x);

    float maxSigma = 0.5 * max(uViewport.x, uViewport.y);
    float sig1 = min(sqrt(lambda1), maxSigma);
    float sig2 = min(sqrt(lambda2), maxSigma);

    vec2 pxOffset = v1 * (uvStd.x * sig1) + v2 * (uvStd.y * sig2);
    vec2 ndcOff = pxOffset * (2.0 / uViewport);

    vec2 maxExtentNdc = (abs(v1) * (3.0 * sig1) + abs(v2) * (3.0 * sig2)) * (2.0 / uViewport);
    if (ndcCenter.x + maxExtentNdc.x < -1.05 || ndcCenter.x - maxExtentNdc.x > 1.05 ||
        ndcCenter.y + maxExtentNdc.y < -1.05 || ndcCenter.y - maxExtentNdc.y > 1.05) {
      gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
      return;
    }

    gl_Position = vec4(ndcCenter + ndcOff, 0.0, 1.0);
  }
  `;

  const FS_SRC = `#version 300 es
  precision highp float;
  precision highp int;

  uniform int uRenderMode;
  in vec4 vColor;
  in vec2 vUvStd;
  out vec4 outColor;

  void main() {
    if (uRenderMode == 1) {
      float r2 = dot(vUvStd, vUvStd);
      if (r2 > 9.0) discard;
      float alpha = max(0.60, vColor.a);
      outColor = vec4(vColor.rgb * alpha, alpha);
      return;
    }

    float A = -0.5 * dot(vUvStd, vUvStd);
    if (A < -4.5) discard;
    float alpha = min(0.99, vColor.a * exp(A));
    if (alpha < (1.0 / 255.0)) discard;
    outColor = vec4(vColor.rgb * alpha, alpha);
  }
  `;


  function lensScale(camera, w, h) {
    const [iw, ih] = camera.lens;
    return Math.min(w / iw, h / ih);
  }

  function perspective(camera, w, h) {
    const [iw, ih, fx, fy, cx, cy] = camera.lens;
    const s = lensScale(camera, w, h);
    // The vertex shader performs depth clipping and uses a sorted alpha pass.
    return new Float32Array([
      2 * fx * s / w, 0, 0, 0,
      0, 2 * fy * s / h, 0, 0,
      (iw - 2 * cx) * s / w, (2 * cy - ih) * s / h, -1, -1,
      0, 0, -0.002, 0,
    ]);
  }

  function axes({yaw, pitch, roll}) {
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const cu = Math.cos(pitch), su = Math.sin(pitch);
    const cr = Math.cos(roll), sr = Math.sin(roll);
    return {
      right: [cr*c + sr*s*su, -sr*cu, -cr*s + sr*c*su],
      up: [sr*c - cr*s*su, cr*cu, -sr*s - cr*c*su],
      back: [cu*s, su, cu*c],
    };
  }

  function lookAt({right:r, up:u, back:b}, eye) {
    const offset = axis => -axis[0]*eye[0] - axis[1]*eye[1] - axis[2]*eye[2];
    return new Float32Array([
      r[0], u[0], b[0], 0,
      r[1], u[1], b[1], 0,
      r[2], u[2], b[2], 0,
      offset(r), offset(u), offset(b), 1,
    ]);
  }

  function bytes(encoded, length) {
    const data = atob(encoded);
    if (data.length !== length) throw new Error('Dữ liệu mô hình không đầy đủ.');
    const result = new Uint8Array(length);
    for (let i = 0; i < length; i++) result[i] = data.charCodeAt(i);
    return result;
  }

  function unpackCovariance() {
    // The model stores a symmetric 3×3 covariance as six half-precision floats.
    const lut = new Float32Array(65536);
    for (let i = 0; i < lut.length; i++) {
      const e = (i >> 10) & 31;
      const m = i & 1023;
      const abs = e ? (1 + m / 1024) * 2 ** (e - 15) : m * 2 ** -24;
      lut[i] = (i & 32768 ? -abs : abs) / SCENE_META.covScale;
    }
    const halves = new Uint16Array(bytes(B64_COV, SCENE_META.splatCount * 12).buffer);
    return Float32Array.from(halves, half => lut[half]);
  }


  // Camera translation cannot change the ordering of the depths.
  // Two stable radix passes on signed float keys avoid a fixed scene bound.
  function depthOrder(positions) {
    const n = positions.length / 3;
    const depths = new Float32Array(n);
    const keys = new Uint32Array(depths.buffer);
    const bins = new Uint32Array(65536);
    const indices = new Uint32Array(n);
    const tmp = new Uint32Array(n);
    function prefix() {
      for (let i = 0, start = 0; i < bins.length; i++) {
        const size = bins[i];
        bins[i] = start;
        start += size;
      }
    }
    return view => {
      bins.fill(0);
      for (let i = 0, j = 0; i < n; i++, j += 3) {
        depths[i] = positions[j]*view[2] + positions[j+1]*view[6] + positions[j+2]*view[10];
        keys[i] ^= keys[i] >>> 31 ? 0xffffffff : 0x80000000;
        bins[keys[i] & 65535]++;
      }
      prefix();
      for (let i = 0; i < n; i++) tmp[bins[keys[i] & 65535]++] = i;
      bins.fill(0);
      for (let i = 0; i < n; i++) bins[keys[i] >>> 16]++;
      prefix();
      for (let i = 0; i < n; i++) indices[bins[keys[tmp[i]] >>> 16]++] = tmp[i];
      return indices;
    };
  }

  function prepareRenderer(gl, canvas) {
    const count = SCENE_META.splatCount;

    function compileShader(type, src) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        throw new Error("Shader error: " + gl.getShaderInfoLog(s));
      }
      return s;
    }

    const prog = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, VS_SRC], [gl.FRAGMENT_SHADER, FS_SRC]]) {
      const shader = compileShader(type, source);
      gl.attachShader(prog, shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error("Program link error: " + gl.getProgramInfoLog(prog));
    }

    const uLoc = {
      uTexPos: gl.getUniformLocation(prog, "uTexPos"),
      uTexCovA: gl.getUniformLocation(prog, "uTexCovA"),
      uTexCovB: gl.getUniformLocation(prog, "uTexCovB"),
      uTexColor: gl.getUniformLocation(prog, "uTexColor"),
      uTexSh: gl.getUniformLocation(prog, "uTexSh"),
      uView: gl.getUniformLocation(prog, "uView"),
      uProj: gl.getUniformLocation(prog, "uProj"),
      uEye: gl.getUniformLocation(prog, "uEye"),
      uViewport: gl.getUniformLocation(prog, "uViewport"),
      uFocal: gl.getUniformLocation(prog, "uFocal"),
      uShRot: gl.getUniformLocation(prog, "uShRot"),
      uRenderMode: gl.getUniformLocation(prog, "uRenderMode"),
      uShDegree: gl.getUniformLocation(prog, "uShDegree"),
      uSh1Scale: gl.getUniformLocation(prog, "uSh1Scale"),
      uSh2Scale: gl.getUniformLocation(prog, "uSh2Scale"),
      uDpr: gl.getUniformLocation(prog, "uDpr"),
    };

    // Static VAO: unit quad corners + dynamic instanced sorted splat IDs
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const cornerBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, cornerBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    const idBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, idBuf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);

    function makeTex2D(unit, internalFmt, w, h, fmt, type, data) {
      const tex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, fmt, type, data);
    }

    const width = 2048;
    const height = Math.ceil(count / width);
    if (height * 8 > gl.getParameter(gl.MAX_TEXTURE_SIZE)) {
      throw new Error('Mô hình vượt giới hạn đồ họa của thiết bị này.');
    }
    const texels = width * height;
    const positions = new Float32Array(bytes(B64_POS, count * 12).buffer);
    const covariance = unpackCovariance();
    const pos = new Float32Array(texels * 4);
    const covA = new Float32Array(texels * 4);
    const covB = new Float32Array(texels);
    const color = new Uint8Array(texels * 4);
    color.set(bytes(B64_RGBA, count * 4));
    const sh1 = B64_SH1 && bytes(B64_SH1, count * 9);
    const sh2 = B64_SH2 && bytes(B64_SH2, count * 15);
    const shHeight = Math.ceil(count * 8 / width);
    const sh = new Uint8Array(width * shHeight * 4);
    for (let i = 0; i < count; i++) {
      const p = i * 4;
      pos[p] = positions[i * 3];
      pos[p + 1] = positions[i * 3 + 1];
      pos[p + 2] = positions[i * 3 + 2];
      pos[p + 3] = covariance[i * 6];
      for (let k = 0; k < 4; k++) covA[p + k] = covariance[i * 6 + k + 1];
      covB[i] = covariance[i * 6 + 5];
      if (sh1) for (let k = 0; k < 9; k++) sh[i * 32 + k] = sh1[i * 9 + k] ^ 128;
      if (sh2) for (let k = 0; k < 15; k++) sh[i * 32 + 9 + k] = sh2[i * 15 + k] ^ 128;
    }
    makeTex2D(0, gl.RGBA32F, width, height, gl.RGBA, gl.FLOAT, pos);
    makeTex2D(1, gl.RGBA32F, width, height, gl.RGBA, gl.FLOAT, covA);
    makeTex2D(2, gl.R32F, width, height, gl.RED, gl.FLOAT, covB);
    makeTex2D(3, gl.RGBA8, width, height, gl.RGBA, gl.UNSIGNED_BYTE, color);
    makeTex2D(4, gl.RGBA8, width, shHeight, gl.RGBA, gl.UNSIGNED_BYTE, sh);

    const sort = depthOrder(positions);
    let lastYaw, lastPitch;
    gl.bindBuffer(gl.ARRAY_BUFFER, idBuf);
    gl.bufferData(gl.ARRAY_BUFFER, count * 4, gl.DYNAMIC_DRAW);
    gl.useProgram(prog);
    gl.uniform1i(uLoc.uTexPos, 0);
    gl.uniform1i(uLoc.uTexCovA, 1);
    gl.uniform1i(uLoc.uTexCovB, 2);
    gl.uniform1i(uLoc.uTexColor, 3);
    gl.uniform1i(uLoc.uTexSh, 4);
    gl.uniformMatrix3fv(uLoc.uShRot, false, SCENE_META.shRotColMajor);
    gl.uniform1i(uLoc.uShDegree, SCENE_META.shDegree);
    gl.uniform1f(uLoc.uSh1Scale, SCENE_META.sh1Scale);
    gl.uniform1f(uLoc.uSh2Scale, SCENE_META.sh2Scale);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(0, 0, 0, 0);

    function draw(camera, renderMode) {
      const cssW = Math.max(1, canvas.clientWidth);
      const cssH = Math.max(1, canvas.clientHeight);
      const dpr = Math.min(window.devicePixelRatio || 1, 2, 4096 / Math.max(cssW, cssH));
      const w = Math.max(1, Math.round(cssW * dpr));
      const h = Math.max(1, Math.round(cssH * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
      const { yaw, pitch, dist, target } = camera;
      const orientation = axes(camera);
      const eye = target.map((x, i) => x + dist * orientation.back[i]);
      const view = lookAt(orientation, eye);
      const proj = perspective(camera, w, h);
      if (lastYaw !== yaw || lastPitch !== pitch) {
        gl.bindBuffer(gl.ARRAY_BUFFER, idBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, sort(view));
        lastYaw = yaw;
        lastPitch = pitch;
      }
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniformMatrix4fv(uLoc.uView, false, view);
      gl.uniformMatrix4fv(uLoc.uProj, false, proj);
      gl.uniform3fv(uLoc.uEye, eye);
      gl.uniform2f(uLoc.uViewport, w, h);
      gl.uniform2f(uLoc.uFocal, 0.5 * w * proj[0], 0.5 * h * proj[5]);
      gl.uniform1i(uLoc.uRenderMode, renderMode);
      gl.uniform1f(uLoc.uDpr, dpr);
      gl.bindVertexArray(vao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
    }

    return {draw};
  }

  function createViewer(canvas, onChange) {
    const gl = canvas.getContext('webgl2', {
      alpha: true, premultipliedAlpha: true, antialias: false, depth: false,
      powerPreference: 'high-performance',
    });
    if (!gl) throw new Error('Không thể khởi tạo WebGL 2.');
    let renderer = prepareRenderer(gl, canvas);
    const poses = SCENE_META.cameras;
    const copyPose = i => ({...poses[i], target: [...poses[i].target]});
    let active = SCENE_META.active;
    const camera = copyPose(active);
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    const pointers = new Map();
    canvas.style.touchAction = 'none';
    let transition = null;
    let renderMode = 0;
    let rotating = false, frame = 0, previousTime = 0;

    function invalidate() {
      if (!frame && !gl.isContextLost()) frame = requestAnimationFrame(tick);
    }

    function render() {
      renderer.draw(camera, renderMode);
    }

    function tick(now) {
      frame = 0;
      if (gl.isContextLost()) return;
      const dt = previousTime ? clamp(now - previousTime, 0, 70) : 0;
      previousTime = now;
      if (transition) {
        const {from, to, start} = transition;
        const t = clamp((now - start) / 500, 0, 1);
        const ease = t * t * (3 - 2 * t);
        camera.yaw = from.yaw + wrap(to.yaw - from.yaw) * ease;
        camera.roll = from.roll + wrap(to.roll - from.roll) * ease;
        camera.lens = from.lens.map((x, i) => x + (to.lens[i] - x) * ease);
        camera.pitch = from.pitch + (to.pitch - from.pitch) * ease;
        camera.dist = from.dist * (to.dist / from.dist) ** ease;
        camera.target = from.target.map((x, i) => x + (to.target[i] - x) * ease);
        if (t === 1) {
          Object.assign(camera, to);
          transition = null;
        }
      } else if (rotating && !pointers.size) {
        camera.yaw = wrap(camera.yaw + dt * 0.00026);
      }
      render();
      onChange(active, poses[active].dist / camera.dist);
      if (transition || (rotating && !pointers.size)) invalidate();
    }

    function preset(index) {
      active = (index + poses.length) % poses.length;
      const to = copyPose(active);
      if (reduced.matches) {
        transition = null;
        Object.assign(camera, to);
      } else {
        transition = {from: {...camera}, to, start: performance.now()};
      }
      invalidate();
    }

    function zoom(factor) {
      if (!Number.isFinite(factor) || factor <= 0) return;
      transition = null;
      camera.dist = clamp(camera.dist / factor, poses[active].dist / 12, poses[active].dist * 5);
      invalidate();
    }

    function pan(dx, dy) {
      const {right, up} = axes(camera);
      const scale = lensScale(camera, canvas.clientWidth, canvas.clientHeight);
      const {dist, lens, target} = camera;
      if (scale <= 0) return;
      for (let i = 0; i < 3; i++) {
        target[i] += (dy * up[i] / lens[3] - dx * right[i] / lens[2]) * dist / scale;
      }
    }

    canvas.addEventListener('contextmenu', e => e.preventDefault());
    canvas.addEventListener('dblclick', () => preset(SCENE_META.active));
    canvas.addEventListener('pointerdown', e => {
      if (pointers.size >= 2) return;
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, e);
      transition = null;
    });
    canvas.addEventListener('pointermove', e => {
      const prev = pointers.get(e.pointerId);
      if (!prev) return;
      transition = null;
      const dx = e.clientX - prev.clientX;
      const dy = e.clientY - prev.clientY;
      if (pointers.size === 2) {
        const other = [...pointers.values()].find(p => p.pointerId !== e.pointerId);
        const gap = p => Math.hypot(p.clientX - other.clientX, p.clientY - other.clientY);
        if (gap(prev) > 3 && gap(e) > 3) zoom(gap(e) / gap(prev));
        pan(dx / 2, dy / 2);
      } else if (e.buttons & 6 || e.shiftKey) {
        pan(dx, dy);
      } else {
        const speed = Math.PI / clamp(canvas.clientWidth * 0.66, 300, 650);
        camera.yaw = wrap(camera.yaw - dx * speed);
        camera.pitch = clamp(camera.pitch + dy * speed, -Math.PI / 2, Math.PI / 2);
      }
      pointers.set(e.pointerId, e);
      invalidate();
    });
    function release(e) {
      if (pointers.delete(e.pointerId) && rotating) invalidate();
    }
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
      canvas.addEventListener(type, release);
    }
    canvas.addEventListener('wheel', e => {
      e.preventDefault();
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? canvas.clientHeight : 1;
      zoom(Math.exp(clamp(-e.deltaY * unit * 0.0014, -0.65, 0.65)));
    }, {passive: false});
    const observer = new ResizeObserver(invalidate);
    observer.observe(canvas);
    window.addEventListener('resize', invalidate);
    canvas.addEventListener('webglcontextlost', e => e.preventDefault());
    canvas.addEventListener('webglcontextrestored', () => {
      renderer = prepareRenderer(gl, canvas);
      invalidate();
    });
    invalidate();

    return {
      preset,
      step: delta => preset(active + delta),
      zoom,
      points(enabled) {
        renderMode = enabled ? 1 : 0;
        invalidate();
      },

      rotate(enabled) {
        rotating = Boolean(enabled);
        previousTime = 0;
        invalidate();
      },
    };
  }

  const el = id => document.getElementById(id);
  const home = SCENE_META.active;
  const total = SCENE_META.cameras.length;
  const number = new Intl.NumberFormat('vi-VN');
  const canvas = el('view');
  const status = el('status');
  el('stats').textContent = number.format(SCENE_META.splatCount) + ' Gaussian';
  const fail = message => {
    status.textContent = message;
    status.hidden = false;
  };

  try {
    const viewer = createViewer(canvas, (index, zoom) => {
      if (!status.hidden) status.hidden = true;
      const angle = 'Góc ' + (index + 1) + ' / ' + total;
      if (el('angle').textContent !== angle) el('angle').textContent = angle;
      const label = Math.round(zoom * 100) + '%';
      if (el('zoom').textContent !== label) el('zoom').textContent = label;
    });
    const spin = el('spin');
    function rotate(enabled) {
      spin.setAttribute('aria-pressed', String(enabled));
      viewer.rotate(enabled);
    }
    function reset() {
      rotate(false);
      viewer.preset(home);
    }
    function step(n) {
      rotate(false);
      viewer.step(n);
    }
    spin.onclick = () => rotate(spin.getAttribute('aria-pressed') !== 'true');
    el('reset').onclick = reset;
    el('next').onclick = () => step(1);
    el('prev').onclick = () => step(-1);
    el('in').onclick = () => viewer.zoom(1.2);
    el('out').onclick = () => viewer.zoom(1 / 1.2);
    el('points').onclick = e => {
      const selected = e.currentTarget.getAttribute('aria-pressed') !== 'true';
      e.currentTarget.setAttribute('aria-pressed', String(selected));
      viewer.points(selected);
    };
    el('paper').onclick = e => {
      const dark = document.body.classList.toggle('dark');
      e.currentTarget.setAttribute('aria-pressed', String(dark));
    };
    canvas.addEventListener('pointerdown', () => rotate(false));
    canvas.addEventListener('keydown', e => {
      const keys = { ArrowLeft: () => step(-1), ArrowRight: () => step(1),
        '+': () => viewer.zoom(1.2), '=': () => viewer.zoom(1.2),
        '-': () => viewer.zoom(1 / 1.2), Home: reset, r: reset, R: reset,
        ' ': () => spin.click() };
      if (e.altKey || e.ctrlKey || e.metaKey || !Object.hasOwn(keys, e.key)) return;
      e.preventDefault();
      keys[e.key]();
    });
    canvas.addEventListener('webglcontextlost', () => fail('Đang khôi phục đồ họa…'));
  } catch (err) {
    document.querySelectorAll('button').forEach(button => {button.disabled = true;});
    fail('Không thể hiển thị mô hình. Hãy bật WebGL 2 và tính năng tăng tốc đồ họa trong trình duyệt.');
    console.error(err);
  }
})();
