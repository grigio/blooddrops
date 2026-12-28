/* ------------------------------------------------------------------
   Crimson Rain: browser host
   ------------------------------------------------------------------
   The physics (falling drops, splash droplets, 128x128 damped wave field
   and impact glow) is a Blood program compiled to WebAssembly. This file
   feeds input into it, draws its buffers with WebGL 2 (instanced drops,
   displaced liquid, bloom, filmic grading) and runs the HUD.
   ------------------------------------------------------------------ */

const TAU = Math.PI * 2;
const POOL_R = 3.25;
const LIQUID_R = 3.278;
const GRID = 128;
const GRID_CELLS = GRID * GRID;
const MAX_DROPS = 1024;
const MAX_SPLASH = 3072;
const MAX_CROWNS = 256;
const MAX_JETS = 128;
const FLOOR_Y = -1.86;
const WAVE_HEIGHT = 0.48;

const RATES = [
  { dpm: 1000, label: "1,000", perSec: "17" },
  { dpm: 10000, label: "10,000", perSec: "167" },
  { dpm: 25000, label: "25,000", perSec: "417" },
];

const $ = (id) => document.getElementById(id);
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const lerp = (a, b, t) => a + (b - a) * t;
const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const fmtInt = new Intl.NumberFormat("en-US");
const fmtCompact = new Intl.NumberFormat("en-US", {
  notation: "compact",
  maximumFractionDigits: 1,
});

/* ------------------------------------------------------------------
   Small vector / matrix library (column-major, WebGL clip space)
   ------------------------------------------------------------------ */

function vecSub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function vecAdd(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function vecScale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function vecDot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function vecCross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function vecNormalize(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}

// Matrix helpers write into preallocated arrays: the frame loop runs these
// thousands of times a second in uncapped mode, so it must not allocate.
const VIEW_SCRATCH = {
  proj: new Float32Array(16),
  view: new Float32Array(16),
  vp: new Float32Array(16),
  eye: [0, 0, 0],
  out: null,
};
VIEW_SCRATCH.out = { vp: VIEW_SCRATCH.vp, eye: VIEW_SCRATCH.eye };

function mat4Perspective(out, fovY, aspect, near, far, shiftX = 0, shiftY = 0) {
  const f = 1 / Math.tan(fovY / 2);
  const nf = 1 / (near - far);
  out[0] = f / aspect; out[1] = 0; out[2] = 0; out[3] = 0;
  out[4] = 0; out[5] = f; out[6] = 0; out[7] = 0;
  out[8] = -shiftX; out[9] = -shiftY; out[10] = (far + near) * nf; out[11] = -1;
  out[12] = 0; out[13] = 0; out[14] = 2 * far * near * nf; out[15] = 0;
  return out;
}

// Look-at for a Y-up camera, written without temporary vectors.
function mat4LookAt(out, ex, ey, ez, tx, ty, tz) {
  let zx = ex - tx, zy = ey - ty, zz = ez - tz;
  let l = Math.hypot(zx, zy, zz) || 1;
  zx /= l; zy /= l; zz /= l;
  // x = normalize(up * z) with up = (0, 1, 0)
  let xx = zz, xy = 0, xz = -zx;
  l = Math.hypot(xx, xy, xz) || 1;
  xx /= l; xy /= l; xz /= l;
  // y = z * x
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * ex + xy * ey + xz * ez);
  out[13] = -(yx * ex + yy * ey + yz * ez);
  out[14] = -(zx * ex + zy * ey + zz * ez);
  out[15] = 1;
  return out;
}

function mat4Multiply(out, a, b) {
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[r] * b[c * 4] +
        a[4 + r] * b[c * 4 + 1] +
        a[8 + r] * b[c * 4 + 2] +
        a[12 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function mat4Invert(m) {
  const out = new Float32Array(16);
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;
  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) return null;
  det = 1 / det;
  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

function unproject(invVP, x, y, z) {
  const w = invVP[3] * x + invVP[7] * y + invVP[11] * z + invVP[15];
  const iw = w ? 1 / w : 1;
  return [
    (invVP[0] * x + invVP[4] * y + invVP[8] * z + invVP[12]) * iw,
    (invVP[1] * x + invVP[5] * y + invVP[9] * z + invVP[13]) * iw,
    (invVP[2] * x + invVP[6] * y + invVP[10] * z + invVP[14]) * iw,
  ];
}

/* ------------------------------------------------------------------
   WebGL helpers
   ------------------------------------------------------------------ */

class ShaderProgram {
  constructor(gl, vsSource, fsSource, label) {
    this.gl = gl;
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSource, label + ".vert");
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSource, label + ".frag");
    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(program);
      throw new Error(label + " link failed: " + log);
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    this.program = program;
    this.uniforms = new Map();
  }
  use() {
    this.gl.useProgram(this.program);
    return this;
  }
  loc(name) {
    let l = this.uniforms.get(name);
    if (l === undefined) {
      l = this.gl.getUniformLocation(this.program, name);
      this.uniforms.set(name, l);
    }
    return l;
  }
  int(name, v) { this.gl.uniform1i(this.loc(name), v); return this; }
  float(name, v) { this.gl.uniform1f(this.loc(name), v); return this; }
  vec2(name, x, y) { this.gl.uniform2f(this.loc(name), x, y); return this; }
  vec3(name, x, y, z) { this.gl.uniform3f(this.loc(name), x, y, z); return this; }
  mat4(name, m) { this.gl.uniformMatrix4fv(this.loc(name), false, m); return this; }
}

function compileShader(gl, type, source, label) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(label + " compile failed: " + log);
  }
  return shader;
}

function createBuffer(gl, data, target = gl.ARRAY_BUFFER, usage = gl.STATIC_DRAW) {
  const buf = gl.createBuffer();
  gl.bindBuffer(target, buf);
  gl.bufferData(target, data, usage);
  return buf;
}

function bindAttrib(gl, location, size, stride = 0, offset = 0, divisor = 0) {
  gl.enableVertexAttribArray(location);
  gl.vertexAttribPointer(location, size, gl.FLOAT, false, stride, offset);
  gl.vertexAttribDivisor(location, divisor);
}

/* ------------------------------------------------------------------
   GLSL: shared studio environment + fullscreen vertex shader
   ------------------------------------------------------------------ */

const GLSL_HEAD = `#version 300 es
precision highp float;
precision highp int;
`;

const GLSL_FULLSCREEN_VS = `${GLSL_HEAD}
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
`;

// Procedural reflection environment: an overhead softbox, a secondary pink
// strip light and a low ring of lights around the horizon.
const GLSL_ENV = `
vec3 envColor(vec3 R) {
  vec3 col = mix(vec3(0.010, 0.003, 0.006), vec3(0.070, 0.014, 0.022), smoothstep(-0.30, 0.70, R.y));
  vec3 L1 = normalize(vec3(-0.32, 0.88, -0.34));
  float box = smoothstep(0.72, 0.94, max(dot(R, L1), 0.0));
  col += vec3(1.00, 0.86, 0.82) * box * 2.9;
  vec3 L2 = normalize(vec3(0.70, 0.52, 0.36));
  float strip = smoothstep(0.82, 0.985, max(dot(R, L2), 0.0));
  col += vec3(1.00, 0.58, 0.54) * strip * 1.6;
  float ring = exp(-pow((R.y - 0.16) * 7.0, 2.0));
  float ang = atan(R.z, R.x);
  float seg = smoothstep(0.1, 0.9, sin(ang * 3.0 + 0.6) * 0.5 + 0.5);
  col += vec3(1.0, 0.30, 0.28) * ring * (0.10 + 0.55 * seg);
  col += vec3(0.42, 0.035, 0.05) * smoothstep(0.30, -0.55, R.y) * 0.55;
  return col;
}
`;

/* ------------------------------------------------------------------
   GLSL: studio backdrop (screen space)
   ------------------------------------------------------------------ */

const BACKDROP_FS = `${GLSL_HEAD}
in vec2 vUv;
uniform vec2 uRes;
uniform float uTime;
out vec4 fragColor;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

void main() {
  vec2 uv = vUv;
  float aspect = uRes.x / uRes.y;
  vec2 c = (uv - vec2(0.5, 0.50)) * vec2(aspect, 1.0);
  float r = length(c);

  vec3 top = vec3(0.0030, 0.0014, 0.0024);
  vec3 low = vec3(0.0085, 0.0022, 0.0040);
  vec3 col = mix(low, top, smoothstep(0.05, 0.9, uv.y));

  // warm crimson halo behind the pool
  col += vec3(0.040, 0.0050, 0.0095) * exp(-r * r * 3.4);
  col += vec3(0.030, 0.0035, 0.0070) * exp(-r * r * 11.0);

  // volumetric shaft falling from above, centre-right
  float sx = uv.x - 0.53;
  float beam = exp(-sx * sx * 26.0) * smoothstep(0.02, 0.62, uv.y) * (1.0 - smoothstep(0.72, 1.02, uv.y));
  col += vec3(0.028, 0.0065, 0.0090) * beam * 0.62;

  // slow drifting haze bands
  float haze = sin(uv.x * 2.6 + sin(uv.y * 3.1 + uTime * 0.05) * 0.9 + uTime * 0.03) * 0.5 + 0.5;
  col += vec3(0.0080, 0.0020, 0.0035) * haze * smoothstep(0.0, 0.85, uv.y) * (1.0 - smoothstep(0.55, 1.0, uv.y)) * 0.9;

  // fine dithering to stop banding in the dark gradient
  float n = hash21(gl_FragCoord.xy + fract(uTime) * 31.0) - 0.5;
  col += n * (1.6 / 255.0);
  fragColor = vec4(max(col, 0.0), 1.0);
}
`;

/* ------------------------------------------------------------------
   GLSL: floor disc
   ------------------------------------------------------------------ */

const FLOOR_VS = `${GLSL_HEAD}
layout(location = 0) in vec2 aXZ;
uniform mat4 uVP;
uniform float uFloorY;
out vec3 vWorld;
void main() {
  vWorld = vec3(aXZ.x, uFloorY, aXZ.y);
  gl_Position = uVP * vec4(vWorld, 1.0);
}
`;

const FLOOR_FS = `${GLSL_HEAD}
in vec3 vWorld;
uniform vec3 uCam;
uniform float uTime;
out vec4 fragColor;

void main() {
  vec2 p = vWorld.xz;
  float r = length(p);

  // brushed dark stone
  vec3 col = vec3(0.0042, 0.0021, 0.0032);
  float grain = sin(r * 37.0 + sin(atan(p.y, p.x) * 5.0) * 1.4) * 0.5 + 0.5;
  col *= 0.86 + 0.28 * grain;

  // crimson light spilling from the basin foot onto the polished floor
  float foot = smoothstep(4.12, 4.42, r);
  float spill = exp(-max(r - 4.32, 0.0) * 1.08);
  col += vec3(0.150, 0.010, 0.014) * spill * foot * (0.72 + 0.28 * sin(r * 1.6 - uTime * 0.6));

  // tight pool of red under the foot, like a soft bounce from the rings above
  float bounce = exp(-pow((r - 4.72) * 1.25, 2.0));
  col += vec3(0.036, 0.0032, 0.0048) * bounce;

  // faint concentric lathe rings catching the glow
  float rings = sin(r * 8.0 - uTime * 0.2) * 0.5 + 0.5;
  col += vec3(0.0085, 0.0026, 0.0036) * smoothstep(0.88, 1.0, rings) * exp(-max(r - 4.3, 0.0) * 0.55) * foot;

  // contact shadow hugging the foot
  col *= mix(0.35, 1.0, smoothstep(4.26, 4.62, r));

  // melt into the studio darkness
  float far = exp(-r * r * 0.0062);
  col = mix(vec3(0.0024, 0.0011, 0.0020), col, far);
  fragColor = vec4(col, 1.0);
}
`;

/* ------------------------------------------------------------------
   GLSL: basin + pedestal (lathe geometry)
   ------------------------------------------------------------------ */

const BASIN_VS = `${GLSL_HEAD}
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
uniform mat4 uVP;
out vec3 vWorld;
out vec3 vNormal;
out float vRadius;
out float vY;
void main() {
  vWorld = aPos;
  vNormal = aNormal;
  vRadius = length(aPos.xz);
  vY = aPos.y;
  gl_Position = uVP * vec4(aPos, 1.0);
}
`;

const BASIN_FS = `${GLSL_HEAD}
in vec3 vWorld;
in vec3 vNormal;
in float vRadius;
in float vY;
uniform vec3 uCam;
uniform vec3 uLightDir;
uniform float uTime;
out vec4 fragColor;
${GLSL_ENV}

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCam - vWorld);
  float ndv = max(dot(N, V), 0.0);
  float fres = pow(1.0 - ndv, 4.0);
  vec3 R = reflect(-V, N);
  float key = max(dot(N, uLightDir), 0.0);

  // hand-polished obsidian body with a faint warm undertone
  vec3 col = vec3(0.0105, 0.0058, 0.0072) * (0.55 + 0.55 * key);
  col += envColor(R) * vec3(1.0, 0.86, 0.86) * (0.012 + 0.20 * fres + 0.07 * pow(max(dot(R, uLightDir), 0.0), 26.0));

  // restrained studio glints along the curved lip
  vec3 H = normalize(uLightDir + V);
  col += vec3(1.0, 0.86, 0.82) * pow(max(dot(N, H), 0.0), 120.0) * 0.42;
  vec3 H2 = normalize(normalize(vec3(0.72, 0.45, 0.38)) + V);
  col += vec3(1.0, 0.52, 0.46) * pow(max(dot(N, H2), 0.0), 64.0) * 0.26;
  vec3 H3 = normalize(normalize(vec3(-0.35, 0.85, -0.32)) + V);
  col += vec3(1.0, 0.82, 0.78) * pow(max(dot(N, H3), 0.0), 160.0) * 0.62;

  float topFacing = smoothstep(0.30, 0.90, N.y);

  // red bounce from the glowing liquid onto the inner lip
  float inner = (1.0 - smoothstep(3.25, 3.31, vRadius)) * smoothstep(-0.25, 0.10, vY) * (1.0 - smoothstep(0.10, 0.16, vY));
  col += vec3(0.36, 0.034, 0.030) * inner * (0.55 + 0.35 * key);

  // thin recessed track holding the crimson inlay
  float groove = smoothstep(3.498, 3.512, vRadius) * (1.0 - smoothstep(3.694, 3.708, vRadius));
  float band = smoothstep(3.534, 3.546, vRadius) * (1.0 - smoothstep(3.664, 3.676, vRadius));
  float inlay = band * topFacing;
  float pulse = 0.90 + 0.10 * sin(uTime * 1.5 + vRadius * 4.0);
  col *= 1.0 - 0.55 * groove * (1.0 - band) * topFacing;
  col *= 1.0 - 0.82 * inlay;
  col += vec3(1.34, 0.070, 0.060) * inlay * pulse;

  // hairline of hotter light at the centre of the inlay
  float core = (1.0 - smoothstep(0.004, 0.012, abs(vRadius - 3.605))) * topFacing;
  col += vec3(1.15, 0.36, 0.20) * core * 0.30;

  // secondary hairline ring tracing the outer shoulder of the lip
  float shoulder = smoothstep(3.806, 3.818, vRadius) * (1.0 - smoothstep(3.834, 3.846, vRadius))
    * smoothstep(0.02, 0.07, vY) * (1.0 - smoothstep(0.10, 0.13, vY));
  col += vec3(0.85, 0.06, 0.055) * shoulder * 0.55;

  // faint accent line around the foot
  float footBand = smoothstep(-1.625, -1.61, vY) * (1.0 - smoothstep(-1.59, -1.575, vY)) * smoothstep(3.50, 3.62, vRadius);
  col += vec3(0.42, 0.026, 0.026) * footBand * 0.42;

  // grounding occlusion near the floor
  float ao = smoothstep(-1.88, -1.62, vY);
  col *= mix(0.45, 1.0, ao);

  fragColor = vec4(col, 1.0);
}
`;

/* ------------------------------------------------------------------
   GLSL: liquid surface
   ------------------------------------------------------------------ */

const LIQUID_VS = `${GLSL_HEAD}
layout(location = 0) in vec2 aXZ;
uniform mat4 uVP;
uniform sampler2D uWave;
uniform float uPoolR;
out vec3 vWorld;
out vec2 vUv;
out float vWave;
void main() {
  vec2 uv = aXZ / uPoolR * 0.5 + 0.5;
  vec2 we = texture(uWave, uv).rg;
  float h = we.r * ${WAVE_HEIGHT.toFixed(3)};
  vWorld = vec3(aXZ.x, h, aXZ.y);
  vUv = uv;
  vWave = we.r;
  gl_Position = uVP * vec4(vWorld, 1.0);
}
`;

const LIQUID_FS = `${GLSL_HEAD}
in vec3 vWorld;
in vec2 vUv;
in float vWave;
uniform sampler2D uWave;
uniform vec3 uCam;
uniform vec3 uLightDir;
uniform float uTime;
uniform float uPoolR;
uniform vec3 uHover; // x, z, strength
out vec4 fragColor;
${GLSL_ENV}

float waveAt(vec2 uv) { return texture(uWave, uv).r; }

float microH(vec2 p, float t) {
  float a = sin(p.x * 3.6 + t * 0.85) * cos(p.y * 3.1 - t * 0.66);
  float b = sin((p.x * 0.7 + p.y) * 5.9 - t * 1.25);
  float c = sin((p.y * 0.8 - p.x) * 8.3 + t * 1.65);
  return a * 0.55 + b * 0.30 + c * 0.12;
}

void main() {
  vec2 p = vWorld.xz;
  float rr = length(p) / uPoolR;

  // ---- surface normal from the simulated height field ----
  // Differences span 1.6 cells so the normal reads as smooth liquid rather
  // than as the texel grid of the 128x128 wave simulation.
  float span = 1.5;
  float px = span / ${GRID}.0;
  float hl = waveAt(vUv - vec2(px, 0.0));
  float hr = waveAt(vUv + vec2(px, 0.0));
  float hd = waveAt(vUv - vec2(0.0, px));
  float hu = waveAt(vUv + vec2(0.0, px));
  float cellW = 2.0 * uPoolR / ${GRID}.0;
  float slopeDen = 2.0 * span * cellW;
  float slopeX = (hr - hl) * ${WAVE_HEIGHT.toFixed(3)} / slopeDen;
  float slopeZ = (hu - hd) * ${WAVE_HEIGHT.toFixed(3)} / slopeDen;
  vec3 N = normalize(vec3(-slopeX, 1.0, -slopeZ));

  // fine animated capillary ripples for shimmering reflections
  float m0 = microH(p, uTime);
  float mx = microH(p + vec2(0.07, 0.0), uTime);
  float mz = microH(p + vec2(0.0, 0.07), uTime);
  float mAmt = 0.0032;
  N = normalize(N + vec3(-(mx - m0) * mAmt / 0.07, 0.0, -(mz - m0) * mAmt / 0.07));

  vec3 V = normalize(uCam - vWorld);
  float ndv = max(dot(N, V), 0.0);
  float fres = 0.030 + 0.970 * pow(1.0 - ndv, 5.0);
  vec3 R = reflect(-V, N);

  // ---- deep, dense liquid body ----
  vec3 deepCol = vec3(0.0062, 0.0006, 0.0018);
  vec3 wineCol = vec3(0.0680, 0.0044, 0.0108);
  float bodyMix = smoothstep(0.08, 0.90, ndv);
  vec3 body = mix(wineCol, deepCol, bodyMix);
  body *= 0.64 + 0.54 * max(dot(N, uLightDir), 0.0);
  // warm scatter from the pool's glow seen through the liquid
  float energy = texture(uWave, vUv).g;
  body += vec3(0.062, 0.0048, 0.0072) * energy;

  vec3 col = body;

  // ---- studio reflections, warmed by the wine-dark surface ----
  vec3 refl = envColor(R) * vec3(1.0, 0.40, 0.36);
  col += refl * (0.018 + 0.62 * fres);
  col += vec3(0.120, 0.0085, 0.012) * fres;

  // ---- tight key and rim speculars ----
  vec3 H = normalize(uLightDir + V);
  float ndh = max(dot(N, H), 0.0);
  col += vec3(1.0, 0.86, 0.82) * (pow(ndh, 240.0) * 2.0 + pow(ndh, 64.0) * 0.09);
  vec3 L2 = normalize(vec3(0.70, 0.52, 0.36));
  vec3 H2 = normalize(L2 + V);
  col += vec3(1.0, 0.42, 0.36) * pow(max(dot(N, H2), 0.0), 110.0) * 0.42;

  // ---- luminous wake where drops have struck ----
  vec3 glow = vec3(1.55, 0.110, 0.066) * energy + vec3(1.42, 0.34, 0.15) * energy * energy * 0.55;
  col += glow * (0.40 + 0.60 * fres);

  // wave crests catch a thin crimson sheen
  float crest = smoothstep(0.016, 0.10, abs(vWave));
  col += vec3(0.16, 0.016, 0.018) * crest * (0.25 + 0.60 * fres);

  // settle into the rim
  float edge = 1.0 - smoothstep(0.86, 1.0, rr);
  col *= mix(0.30, 1.0, edge);

  // ---- hover reticle drawn on the liquid itself ----
  if (uHover.z > 0.001) {
    float hd2 = distance(p, uHover.xy);
    float pulse = 1.0 + 0.055 * sin(uTime * 5.2);
    float r0 = 0.235 * pulse;
    float ring = 1.0 - smoothstep(0.003, 0.030, abs(hd2 - r0));
    float ringOuter = (1.0 - smoothstep(0.0, 0.013, abs(hd2 - 0.345 * pulse))) * 0.38;
    float dotC = 1.0 - smoothstep(0.018, 0.050, hd2);
    float fill = (1.0 - smoothstep(r0 - 0.15, r0, hd2)) * 0.10;
    float reticle = (ring + ringOuter + dotC * 0.70 + fill) * uHover.z;
    col += vec3(1.45, 0.68, 0.60) * reticle;
  }

  fragColor = vec4(col, 1.0);
}
`;

/* ------------------------------------------------------------------
   GLSL: falling drops (instanced, teardrop-stretched spheres)
   ------------------------------------------------------------------ */

const DROP_VS = `${GLSL_HEAD}
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aInst0; // x, y, z, radius
layout(location = 2) in vec4 aInst1; // stretch, seed, mode, vy
uniform mat4 uVP;
uniform float uTime;
out vec3 vNormal;
out vec3 vWorld;
out float vSeed;
out float vMode;
void main() {
  float radius = aInst0.w;
  float stretch = clamp(aInst1.x, 1.0, 3.4);
  float seed = aInst1.y;
  float mode = aInst1.z;

  float inv = inversesqrt(stretch);
  float up = clamp(aPos.y, 0.0, 1.0);
  // narrow the upper half of the bead into a tail, keep the belly round
  float taper = 1.0 - (1.0 - inv) * (0.30 + 0.70 * up);
  float wobble = 1.0 + 0.045 * sin(uTime * 7.0 + seed * 6.2831 + aPos.y * 4.5 + mode * 1.7);
  vec3 p = aPos;
  p.xz *= taper * wobble * (1.0 + mode * 0.05);
  p.y *= stretch * wobble;

  vec3 world = aInst0.xyz + p * radius;
  vNormal = normalize(vec3(aPos.x / taper, aPos.y / stretch, aPos.z / taper));
  vWorld = world;
  vSeed = seed;
  vMode = mode;
  gl_Position = uVP * vec4(world, 1.0);
}
`;

const DROP_FS = `${GLSL_HEAD}
in vec3 vNormal;
in vec3 vWorld;
in float vSeed;
in float vMode;
uniform vec3 uCam;
uniform vec3 uLightDir;
uniform vec3 uLightDir2;
uniform float uTime;
out vec4 fragColor;
${GLSL_ENV}

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCam - vWorld);
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float fres = pow(1.0 - ndv, 3.0);
  vec3 R = reflect(-V, N);
  float key = max(dot(N, uLightDir), 0.0);

  // glassy crimson bead: dense core, luminous rim
  vec3 core = vec3(0.150, 0.0045, 0.011);
  vec3 mid = vec3(0.600, 0.016, 0.028);
  vec3 hot = vec3(1.05, 0.082, 0.048);
  vec3 col = mix(mid, core, smoothstep(0.05, 0.92, ndv));

  // light scattering through the far side of the drop
  float through = clamp(0.55 - 0.55 * dot(N, uLightDir) + 0.22 * key, 0.0, 1.0);
  float flutter = 0.82 + 0.18 * sin(vSeed * 37.0 + uTime * 2.2);
  col += hot * through * (0.26 + 0.24 * vMode) * flutter;

  // glossy studio reflections and sharp speculars
  col += envColor(R) * (0.060 + 0.38 * fres);
  vec3 H = normalize(uLightDir + V);
  col += vec3(1.0, 0.88, 0.84) * pow(max(dot(N, H), 0.0), 150.0) * 2.4;
  vec3 H2 = normalize(uLightDir2 + V);
  col += vec3(1.0, 0.40, 0.34) * pow(max(dot(N, H2), 0.0), 46.0) * (0.55 + 0.80 * vMode);
  col += vec3(1.30, 0.15, 0.10) * fres * (0.50 + 0.60 * vMode);

  // manual drops carry an extra ember so they read as special
  col += vec3(0.38, 0.032, 0.016) * vMode * (0.45 + 0.55 * (1.0 - ndv));
  fragColor = vec4(col, 1.0);
}
`;

/* ------------------------------------------------------------------
   GLSL: splash droplets (instanced, stretched along velocity)
   ------------------------------------------------------------------ */

const SPLASH_VS = `${GLSL_HEAD}
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aInst0; // x, y, z, size
layout(location = 2) in vec4 aInst1; // age, vx, vy, vz
uniform mat4 uVP;
out vec3 vNormal;
out vec3 vWorld;
out float vAge;
void main() {
  float size = aInst0.w;
  float age = aInst1.x;
  vec3 vel = aInst1.yzw;
  float speed = length(vel);
  vec3 axis = speed > 0.0001 ? vel / speed : vec3(0.0, 1.0, 0.0);
  // fast droplets stretch along their flight path, then round up near the apex
  float st = clamp(1.0 + speed * 0.46, 1.0, 3.2);
  float inv = inversesqrt(st);
  float along = dot(aPos, axis);
  vec3 perp = aPos - axis * along;
  vec3 p = axis * (along * st) + perp * (inv * 1.04);

  float growIn = smoothstep(0.0, 0.06, age);
  float shrinkOut = 1.0 - smoothstep(0.78, 1.0, age) * 0.72;
  float scale = size * mix(0.5, 1.0, growIn) * shrinkOut;
  vec3 world = aInst0.xyz + p * scale;
  vNormal = normalize(p);
  vWorld = world;
  vAge = age;
  gl_Position = uVP * vec4(world, 1.0);
}
`;

const SPLASH_FS = `${GLSL_HEAD}
in vec3 vNormal;
in vec3 vWorld;
in float vAge;
uniform vec3 uCam;
uniform vec3 uLightDir;
out vec4 fragColor;
${GLSL_ENV}

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCam - vWorld);
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float fres = pow(1.0 - ndv, 2.5);
  vec3 R = reflect(-V, N);
  float key = max(dot(N, uLightDir), 0.0);

  // hot translucent droplets, bright enough to catch a little bloom
  vec3 col = mix(vec3(0.86, 0.078, 0.052), vec3(0.40, 0.011, 0.025), smoothstep(0.10, 0.95, ndv));
  col += vec3(0.95, 0.13, 0.065) * (1.0 - ndv) * 0.40;
  col *= 0.85 + 0.35 * key;
  col += envColor(R) * (0.04 + 0.22 * fres);
  vec3 H = normalize(uLightDir + V);
  col += vec3(1.0, 0.90, 0.84) * pow(max(dot(N, H), 0.0), 90.0) * 1.35;
  float fade = 1.0 - smoothstep(0.84, 1.0, vAge) * 0.45;
  fragColor = vec4(col * fade, 1.0);
}
`;

/* ------------------------------------------------------------------
   GLSL: splash sheets (crown film + Worthington jet)
   ------------------------------------------------------------------
   Both are unit parameter grids (u around the circle, v up the sheet).
   The simulation only stores position, normalised age and size; the vertex
   shader turns those into an expanding crown with fingers, or a rebound
   column with a swelling head that sinks back into the pool.
   ------------------------------------------------------------------ */

const CROWN_SHAPE = `
vec3 crownPoint(float u, float v, vec4 i0, vec4 i1) {
  float t = clamp(i0.z, 0.0, 1.0);
  float R = i0.w;
  float H = i1.x;
  float seed = i1.y;
  float ang = u * 6.283185307;
  float growth = 1.0 - pow(1.0 - t, 2.3);
  // the foot ring spreads over the pool while the top flares a little wider
  float footprint = R * (0.16 + 0.84 * growth);
  float crownTop = footprint * (1.18 + 0.42 * t);
  float env = smoothstep(0.0, 0.14, t) * (1.0 - smoothstep(0.44, 1.0, t));
  // fingers around the rim: 5 to 9 pointed lobes that grow as the film rises
  float fingersN = 5.0 + floor(fract(seed * 7.31) * 5.0);
  float lobe = 0.5 + 0.5 * cos(ang * fingersN + seed * 29.0 + sin(ang * 2.0 + seed * 11.0) * 0.9 + t * 1.6);
  lobe = pow(lobe, 2.6);
  float fin = smoothstep(0.16, 0.66, t) * (1.0 - smoothstep(0.84, 1.0, t) * 0.6);
  // wall is vertical at the foot and leans outward toward the rim
  float r = mix(footprint, crownTop, pow(v, 1.5));
  r += fin * lobe * R * 0.14 * v * v;
  // a bead of liquid swells at the tip of every finger
  float bead = exp(-pow((v - 0.86) / 0.105, 2.0)) * fin * lobe;
  r += R * 0.22 * bead;
  float wall = H * env * pow(v, 0.82);
  float spike = H * 0.36 * env * fin * lobe * pow(v, 2.4);
  float y = -0.055 + wall + spike;
  return vec3(i0.x + cos(ang) * r, y, i0.y + sin(ang) * r);
}
`;

const CROWN_VS = `${GLSL_HEAD}
layout(location = 0) in vec3 aParam; // u around, v up
layout(location = 1) in vec4 aInst0; // x, z, age01, radius
layout(location = 2) in vec4 aInst1; // height, seed, mode, unused
uniform mat4 uVP;
out vec3 vWorld;
out vec3 vNormal;
out vec2 vUv;
out float vT;
out float vSeed;
out float vMode;
${CROWN_SHAPE}
void main() {
  vec3 p = crownPoint(aParam.x, aParam.y, aInst0, aInst1);
  float e = 0.012;
  vec3 pu = crownPoint(aParam.x + e, aParam.y, aInst0, aInst1) - p;
  vec3 pv = crownPoint(aParam.x, aParam.y + e, aInst0, aInst1) - p;
  vNormal = normalize(cross(pu, pv));
  vWorld = p;
  vUv = aParam.xy;
  vT = aInst0.z;
  vSeed = aInst1.y;
  vMode = aInst1.z;
  gl_Position = uVP * vec4(p, 1.0);
}
`;

const CROWN_FS = `${GLSL_HEAD}
in vec3 vWorld;
in vec3 vNormal;
in vec2 vUv;
in float vT;
in float vSeed;
in float vMode;
uniform vec3 uCam;
uniform vec3 uLightDir;
uniform float uTime;
out vec4 fragColor;
${GLSL_ENV}

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCam - vWorld);
  if (dot(N, V) < 0.0) N = -N;
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float fres = pow(1.0 - ndv, 2.4);
  vec3 R = reflect(-V, N);
  float key = max(dot(N, uLightDir), 0.0);

  float t = clamp(vT, 0.0, 1.0);
  float u = vUv.x;
  float v = vUv.y;
  float fade = smoothstep(0.0, 0.06, t) * (1.0 - smoothstep(0.64, 1.0, t));
  float rim = smoothstep(0.74, 1.0, v);

  // flowing veins in the film
  float veins = 0.5 + 0.5 * sin(u * 37.699 + v * 5.0 + vSeed * 31.0 + sin(u * 75.398 + vSeed * 7.0) * 1.3);
  float streak = 0.84 + 0.16 * veins;

  // thin translucent crimson film: dark where it faces the camera, hot at the rim
  vec3 film = vec3(0.21, 0.008, 0.016) * (0.55 + 0.65 * key);
  film += vec3(0.52, 0.022, 0.026) * (1.0 - ndv) * 0.42;
  film += vec3(0.90, 0.120, 0.062) * rim * 0.44;
  film += vec3(0.50, 0.016, 0.026) * vMode * (0.25 + 0.50 * rim);
  film *= streak;

  vec3 refl = envColor(R) * vec3(1.0, 0.42, 0.38);
  vec3 col = film + refl * (0.036 + 0.46 * fres);

  vec3 H = normalize(uLightDir + V);
  col += vec3(1.0, 0.88, 0.82) * pow(max(dot(N, H), 0.0), 72.0) * 0.85;
  vec3 L2 = normalize(vec3(0.70, 0.52, 0.36));
  vec3 H2 = normalize(L2 + V);
  col += vec3(1.0, 0.42, 0.36) * pow(max(dot(N, H2), 0.0), 42.0) * 0.36;

  float alpha = clamp(0.11 + 0.38 * fres + 0.48 * rim, 0.0, 0.92) * fade;
  if (alpha < 0.004) discard;
  fragColor = vec4(col, alpha);
}
`;

const JET_SHAPE = `
vec3 jetPoint(float u, float v, vec4 i0, vec4 i1) {
  float t = clamp(i0.z, 0.0, 1.0);
  float R = i0.w;
  float H = i1.x;
  float seed = i1.y;
  float ang = u * 6.283185307;
  float hEnv = smoothstep(0.0, 0.16, t) * (1.0 - smoothstep(0.46, 1.0, t));
  float rise = smoothstep(0.0, 0.30, t);
  // the column pulls in from its base as it climbs, with a swollen head
  float base = 1.12 - 0.42 * rise;
  float taper = mix(base, 0.42, pow(v, 1.2));
  float head = exp(-pow((v - 0.82) / 0.13, 2.0));
  float neck = exp(-pow((v - 0.58) / 0.11, 2.0)) * smoothstep(0.30, 0.80, t);
  float r = R * (taper + 0.95 * head - 0.28 * neck);
  float pinch = smoothstep(0.62, 0.86, t) * smoothstep(0.90, 1.0, t);
  r *= 1.0 - 0.7 * pinch;
  r = max(r, 0.0005);
  float sway = sin(t * 5.0 + seed * 9.0) * 0.035 * v * v * H;
  float y = -0.055 + v * H * hEnv;
  return vec3(i0.x + cos(ang) * r + sway, y, i0.y + sin(ang) * r);
}
`;

const JET_VS = `${GLSL_HEAD}
layout(location = 0) in vec3 aParam; // u around, v up
layout(location = 1) in vec4 aInst0; // x, z, age01, radius
layout(location = 2) in vec4 aInst1; // height, seed, mode, unused
uniform mat4 uVP;
out vec3 vWorld;
out vec3 vNormal;
out vec2 vUv;
out float vT;
out float vSeed;
out float vMode;
${JET_SHAPE}
void main() {
  vec3 p = jetPoint(aParam.x, aParam.y, aInst0, aInst1);
  float e = 0.012;
  vec3 pu = jetPoint(aParam.x + e, aParam.y, aInst0, aInst1) - p;
  vec3 pv = jetPoint(aParam.x, aParam.y + e, aInst0, aInst1) - p;
  vNormal = normalize(cross(pu, pv));
  vWorld = p;
  vUv = aParam.xy;
  vT = aInst0.z;
  vSeed = aInst1.y;
  vMode = aInst1.z;
  gl_Position = uVP * vec4(p, 1.0);
}
`;

const JET_FS = `${GLSL_HEAD}
in vec3 vWorld;
in vec3 vNormal;
in vec2 vUv;
in float vT;
in float vSeed;
in float vMode;
uniform vec3 uCam;
uniform vec3 uLightDir;
uniform float uTime;
out vec4 fragColor;
${GLSL_ENV}

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCam - vWorld);
  if (dot(N, V) < 0.0) N = -N;
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float fres = pow(1.0 - ndv, 2.8);
  vec3 R = reflect(-V, N);
  float key = max(dot(N, uLightDir), 0.0);

  float t = clamp(vT, 0.0, 1.0);
  float v = vUv.y;
  float fade = smoothstep(0.0, 0.05, t) * (1.0 - smoothstep(0.80, 1.0, t));

  // dense glossy column: opaque crimson core, glowing edges
  vec3 core = vec3(0.055, 0.003, 0.008);
  vec3 mid = vec3(0.36, 0.010, 0.022);
  vec3 col = mix(mid, core, smoothstep(0.06, 0.90, ndv));
  col *= 0.70 + 0.48 * key;
  col += vec3(0.86, 0.050, 0.034) * (1.0 - ndv) * 0.46;
  col += envColor(R) * vec3(1.0, 0.42, 0.38) * (0.045 + 0.50 * fres);
  vec3 H = normalize(uLightDir + V);
  col += vec3(1.0, 0.88, 0.84) * pow(max(dot(N, H), 0.0), 130.0) * 2.1;
  vec3 L2 = normalize(vec3(0.70, 0.52, 0.36));
  vec3 H2 = normalize(L2 + V);
  col += vec3(1.0, 0.42, 0.36) * pow(max(dot(N, H2), 0.0), 46.0) * 0.50;
  // the detaching head catches extra light
  col += vec3(0.95, 0.16, 0.085) * smoothstep(0.72, 0.97, v) * (1.0 - smoothstep(0.95, 1.0, v)) * 0.38;
  col += vec3(0.42, 0.030, 0.020) * vMode * (0.30 + 0.50 * fres);

  float alpha = clamp(0.60 + 0.36 * fres + 0.20 * smoothstep(0.78, 1.0, v), 0.0, 0.97) * fade;
  if (alpha < 0.004) discard;
  fragColor = vec4(col, alpha);
}
`;

/* ------------------------------------------------------------------
   GLSL: HDR bloom + filmic composite + FXAA
   ------------------------------------------------------------------ */

const BLOOM_PREFILTER_FS = `${GLSL_HEAD}
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform float uThreshold;
uniform float uKnee;
out vec4 fragColor;

vec3 pick(vec2 uv) {
  vec3 c = max(texture(uTex, uv).rgb, 0.0);
  float br = max(c.r, max(c.g, c.b));
  float soft = clamp(br - uThreshold + uKnee, 0.0, 2.0 * uKnee);
  soft = soft * soft / (4.0 * uKnee + 1e-4);
  float contrib = max(soft, br - uThreshold) / max(br, 1e-4);
  return c * contrib;
}

void main() {
  vec2 o = uTexel * 0.5;
  vec3 c = pick(vUv + vec2(-o.x, -o.y)) + pick(vUv + vec2(o.x, -o.y))
         + pick(vUv + vec2(-o.x, o.y)) + pick(vUv + vec2(o.x, o.y));
  fragColor = vec4(c * 0.25, 1.0);
}
`;

const BLOOM_BLUR_FS = `${GLSL_HEAD}
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uStep;
out vec4 fragColor;
void main() {
  vec3 c = texture(uTex, vUv).rgb * 0.227027;
  c += (texture(uTex, vUv + uStep * 1.3846153846).rgb + texture(uTex, vUv - uStep * 1.3846153846).rgb) * 0.3162162162;
  c += (texture(uTex, vUv + uStep * 3.2307692308).rgb + texture(uTex, vUv - uStep * 3.2307692308).rgb) * 0.0702702703;
  fragColor = vec4(c, 1.0);
}
`;

const COMPOSITE_FS = `${GLSL_HEAD}
in vec2 vUv;
uniform sampler2D uScene;
uniform sampler2D uBloom0;
uniform sampler2D uBloom1;
uniform sampler2D uBloom2;
uniform vec2 uRes;
uniform float uExposure;
uniform float uBloom;
uniform float uTime;
out vec4 fragColor;

vec3 aces(vec3 x) {
  const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

void main() {
  vec3 scene = max(texture(uScene, vUv).rgb, 0.0);
  vec3 bloom = texture(uBloom0, vUv).rgb * 0.42
             + texture(uBloom1, vUv).rgb * 0.62
             + texture(uBloom2, vUv).rgb * 0.74;
  vec3 col = scene + bloom * uBloom;
  col *= uExposure;
  col = aces(col);

  // gentle grade: richer reds, slightly cool shadows
  float l = dot(col, vec3(0.2126, 0.7152, 0.0722));
  col = mix(vec3(l), col, 1.10);
  col *= mix(vec3(0.97, 0.975, 1.05), vec3(1.02, 1.0, 0.985), smoothstep(0.02, 0.72, l));

  // vignette
  vec2 q = vUv - 0.5;
  q.x *= uRes.x / uRes.y * 0.82;
  float vig = smoothstep(0.96, 0.32, length(q));
  col *= mix(0.42, 1.0, vig);

  col = pow(max(col, 0.0), vec3(1.0 / 2.2));
  col += (hash21(gl_FragCoord.xy + fract(uTime)) - 0.5) * (1.4 / 255.0);
  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

const FXAA_FS = `${GLSL_HEAD}
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uTexel;
out vec4 fragColor;

float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

void main() {
  vec3 rgbM = texture(uTex, vUv).rgb;
  float lM = luma(rgbM);
  float lNW = luma(texture(uTex, vUv + vec2(-1.0, -1.0) * uTexel).rgb);
  float lNE = luma(texture(uTex, vUv + vec2( 1.0, -1.0) * uTexel).rgb);
  float lSW = luma(texture(uTex, vUv + vec2(-1.0,  1.0) * uTexel).rgb);
  float lSE = luma(texture(uTex, vUv + vec2( 1.0,  1.0) * uTexel).rgb);
  float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
  float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));

  vec3 col = rgbM;
  if (lMax - lMin > max(0.0312, lMax * 0.125)) {
    vec2 dir = vec2(-((lNW + lNE) - (lSW + lSE)), (lNW + lSW) - (lNE + lSE));
    float reduce = max((lNW + lNE + lSW + lSE) * 0.03125, 0.0078125);
    float rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
    dir = clamp(dir * rcp, vec2(-8.0), vec2(8.0)) * uTexel;
    vec3 rgbA = 0.5 * (texture(uTex, vUv + dir * (1.0 / 3.0 - 0.5)).rgb
                     + texture(uTex, vUv + dir * (2.0 / 3.0 - 0.5)).rgb);
    vec3 rgbB = rgbA * 0.5 + 0.25 * (texture(uTex, vUv + dir * -0.5).rgb
                                   + texture(uTex, vUv + dir * 0.5).rgb);
    float lB = luma(rgbB);
    col = (lB < lMin || lB > lMax) ? rgbA : rgbB;
  }
  fragColor = vec4(col, 1.0);
}
`;

/* ------------------------------------------------------------------
   Geometry builders
   ------------------------------------------------------------------ */

function buildSphere(rings, segments) {
  const verts = [];
  for (let r = 0; r <= rings; r++) {
    const theta = (r / rings) * Math.PI;
    const st = Math.sin(theta);
    const ct = Math.cos(theta);
    for (let s = 0; s < segments; s++) {
      const phi = (s / segments) * TAU;
      verts.push(st * Math.cos(phi), ct, st * Math.sin(phi));
    }
  }
  const idx = [];
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segments; s++) {
      const a = r * segments + s;
      const b = r * segments + ((s + 1) % segments);
      const c = (r + 1) * segments + s;
      const d = (r + 1) * segments + ((s + 1) % segments);
      idx.push(a, b, c, b, d, c);
    }
  }
  return { positions: new Float32Array(verts), indices: new Uint16Array(idx) };
}

// Unit (u, v) parameter grid for splash sheets: u runs around the circle with
// a duplicated seam column, v runs up the sheet. Real shape comes from the VS.
function buildParamGrid(nu, nv) {
  const cols = nu + 1;
  const pos = new Float32Array(cols * (nv + 1) * 3);
  for (let j = 0; j <= nv; j++) {
    for (let i = 0; i <= nu; i++) {
      const o = (j * cols + i) * 3;
      pos[o] = i / nu;
      pos[o + 1] = j / nv;
      pos[o + 2] = 0;
    }
  }
  const idx = [];
  for (let j = 0; j < nv; j++) {
    for (let i = 0; i < nu; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      idx.push(a, b, c, b, d, c);
    }
  }
  return { positions: pos, indices: new Uint16Array(idx) };
}

function buildLiquidGrid(rings, sectors, radius) {
  const positions = new Float32Array(2 + rings * sectors * 2);
  positions[0] = 0;
  positions[1] = 0;
  for (let r = 1; r <= rings; r++) {
    const rad = radius * Math.pow(r / rings, 0.92);
    for (let s = 0; s < sectors; s++) {
      const a = (s / sectors) * TAU;
      const i = (1 + (r - 1) * sectors + s) * 2;
      positions[i] = Math.cos(a) * rad;
      positions[i + 1] = Math.sin(a) * rad;
    }
  }
  const at = (r, s) => 1 + (r - 1) * sectors + ((s + sectors) % sectors);
  const idx = [];
  for (let s = 0; s < sectors; s++) idx.push(0, at(1, s + 1), at(1, s));
  for (let r = 2; r <= rings; r++) {
    for (let s = 0; s < sectors; s++) {
      const a = at(r - 1, s), b = at(r - 1, s + 1);
      const c = at(r, s), d = at(r, s + 1);
      idx.push(a, b, c, b, d, c);
    }
  }
  return { positions, indices: new Uint32Array(idx) };
}

function buildFloor(size) {
  const s = size;
  return new Float32Array([
    -s, -s, s, -s, s, s,
    -s, -s, s, s, -s, s,
  ]);
}

const BASIN_PROFILE = [
  [3.25, -0.34],
  [3.25, 0.02],
  [3.258, 0.082],
  [3.288, 0.125],
  [3.35, 0.152],
  [3.45, 0.165],
  [3.58, 0.168],
  [3.70, 0.16],
  [3.785, 0.136],
  [3.835, 0.092],
  [3.852, 0.03],
  [3.842, -0.052],
  [3.795, -0.155],
  [3.7, -0.265],
  [3.56, -0.36],
  [3.38, -0.44],
  [3.18, -0.505],
  [3.03, -0.575],
  [2.955, -0.67],
  [2.95, -0.78],
  [2.995, -0.9],
  [3.08, -1.05],
  [3.16, -1.22],
  [3.2, -1.36],
  [3.26, -1.47],
  [3.4, -1.56],
  [3.66, -1.66],
  [3.98, -1.76],
  [4.22, -1.825],
  [4.3, -1.855],
  [4.3, -2.0],
];

// Revolves a (radius, height) profile around Y, interleaving position + normal.
function buildLathe(profile, segments) {
  const n = profile.length;
  const data = new Float32Array(n * segments * 6);
  const idx = [];
  for (let j = 0; j < n; j++) {
    const prev = profile[Math.max(0, j - 1)];
    const next = profile[Math.min(n - 1, j + 1)];
    let tr = next[0] - prev[0];
    let ty = next[1] - prev[1];
    const tl = Math.hypot(tr, ty) || 1;
    tr /= tl;
    ty /= tl;
    const nr = -ty;
    const ny = tr;
    const [r, y] = profile[j];
    for (let s = 0; s < segments; s++) {
      const a = (s / segments) * TAU;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      const o = (j * segments + s) * 6;
      data[o] = r * ca;
      data[o + 1] = y;
      data[o + 2] = r * sa;
      data[o + 3] = nr * ca;
      data[o + 4] = ny;
      data[o + 5] = nr * sa;
    }
  }
  for (let j = 0; j < n - 1; j++) {
    for (let s = 0; s < segments; s++) {
      const s2 = (s + 1) % segments;
      const a = j * segments + s;
      const b = j * segments + s2;
      const c = (j + 1) * segments + s;
      const d = (j + 1) * segments + s2;
      idx.push(a, b, c, b, d, c);
    }
  }
  return { data, indices: new Uint32Array(idx) };
}

/* ------------------------------------------------------------------
   WebAssembly simulation bridge (Blood compiled to wasm32)
   ------------------------------------------------------------------ */

async function loadSim() {
  const response = await fetch("sim.wasm", { cache: "no-cache" });
  if (!response.ok) throw new Error("sim.wasm failed to load (HTTP " + response.status + ")");
  const bytes = await response.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const exports = instance.exports;
  if (typeof exports.__wasm_call_ctors === "function") exports.__wasm_call_ctors();
  return exports;
}

class Simulation {
  constructor(exports) {
    this.ex = exports;
    this.memory = exports.memory;
    this.simMs = 0;
    this.statsOut = { drops: 0, splash: 0, spawned: 0, impacts: 0, manual: 0, dpm: 0, time: 0, crowns: 0, jets: 0 };
    const alloc = (bytes) => {
      const ptr = exports.blood_alloc(bytes, 16) >>> 0;
      if (!ptr) throw new Error("simulation out of memory");
      return ptr;
    };
    this.stateSize = exports.sim_state_size() >>> 0;
    this.texLen = GRID_CELLS * 2;
    this.dropsLen = MAX_DROPS * 8;
    this.splashLen = MAX_SPLASH * 8;
    this.crownsLen = MAX_CROWNS * 8;
    this.jetsLen = MAX_JETS * 8;
    this.teleLen = 10;
    this.statePtr = alloc(this.stateSize);
    this.texPtr = alloc(this.texLen * 4);
    this.dropsPtr = alloc(this.dropsLen * 4);
    this.splashPtr = alloc(this.splashLen * 4);
    this.crownsPtr = alloc(this.crownsLen * 4);
    this.jetsPtr = alloc(this.jetsLen * 4);
    this.telePtr = alloc(this.teleLen * 4);
    this.refresh();

    exports.sim_init(this.statePtr, (Math.random() * 0xffffffff) >>> 0 || 1);
    exports.sim_set_rate(this.statePtr, 1);

    // Warm the pool for ~2.5 seconds so the first painted frame is already alive.
    // Three heavy drops are seeded mid-flight so the opening view has glowing
    // ripples and a crown splash instead of an empty surface.
    for (let i = 0; i < 150; i++) {
      if (i === 95) exports.sim_spawn(this.statePtr, -1.05, 0.5, 1.0);
      if (i === 118) exports.sim_spawn(this.statePtr, 0.9, -0.3, 1.0);
      if (i === 136) exports.sim_spawn(this.statePtr, 0.1, 1.2, 1.0);
      this.stepRaw(1 / 60);
    }
  }

  refresh() {
    const buf = this.memory.buffer;
    if (this.buffer === buf) return;
    this.buffer = buf;
    this.texF32 = new Float32Array(buf, this.texPtr, this.texLen);
    this.dropsF32 = new Float32Array(buf, this.dropsPtr, this.dropsLen);
    this.splashF32 = new Float32Array(buf, this.splashPtr, this.splashLen);
    this.crownsF32 = new Float32Array(buf, this.crownsPtr, this.crownsLen);
    this.jetsF32 = new Float32Array(buf, this.jetsPtr, this.jetsLen);
    this.teleF32 = new Float32Array(buf, this.telePtr, this.teleLen);
    // byte views for gl.bufferSubData uploads (kept alive across frames)
    this.dropsU8 = new Uint8Array(buf, this.dropsPtr, this.dropsLen * 4);
    this.splashU8 = new Uint8Array(buf, this.splashPtr, this.splashLen * 4);
    this.crownsU8 = new Uint8Array(buf, this.crownsPtr, this.crownsLen * 4);
    this.jetsU8 = new Uint8Array(buf, this.jetsPtr, this.jetsLen * 4);
  }

  stepRaw(dt) {
    this.ex.sim_step(
      this.statePtr, dt,
      this.texPtr, this.texLen,
      this.dropsPtr, this.dropsLen,
      this.splashPtr, this.splashLen,
      this.crownsPtr, this.crownsLen,
      this.jetsPtr, this.jetsLen,
      this.telePtr, this.teleLen,
    );
  }

  step(dt) {
    this.refresh();
    const t0 = performance.now();
    this.stepRaw(dt);
    const ms = performance.now() - t0;
    this.simMs = ms;
    const t = this.teleF32;
    const o = this.statsOut;
    o.drops = Math.min(MAX_DROPS, t[0] | 0);
    o.splash = Math.min(MAX_SPLASH, t[1] | 0);
    o.spawned = t[2];
    o.impacts = t[3];
    o.manual = t[4];
    o.dpm = t[5];
    o.time = t[6];
    o.crowns = Math.min(MAX_CROWNS, t[8] | 0);
    o.jets = Math.min(MAX_JETS, t[9] | 0);
    return o;
  }

  setRate(index) { this.ex.sim_set_rate(this.statePtr, index); }
  spawn(x, z, power) { this.ex.sim_spawn(this.statePtr, x, z, power); }
}

/* ------------------------------------------------------------------
   WebGL 2 renderer
   ------------------------------------------------------------------ */

const LIGHT_DIR = (() => { const l = Math.hypot(-0.35, 0.80, 0.48); return [-0.35 / l, 0.80 / l, 0.48 / l]; })();
const LIGHT2_DIR = (() => { const l = Math.hypot(0.72, 0.45, 0.35); return [0.72 / l, 0.45 / l, 0.35 / l]; })();

class Renderer {
  constructor(canvas, sim) {
    this.canvas = canvas;
    this.sim = sim;
    const gl = canvas.getContext("webgl2", {
      antialias: false,
      alpha: false,
      depth: false,
      stencil: false,
      powerPreference: "high-performance",
      preserveDrawingBuffer: false,
    });
    if (!gl) throw new Error("WebGL 2 is not available in this browser.");
    this.gl = gl;

    const hdr = !!gl.getExtension("EXT_color_buffer_float") || !!gl.getExtension("EXT_color_buffer_half_float");
    this.hdrInternal = hdr ? gl.RGBA16F : gl.RGBA8;
    this.hdrType = hdr ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;

    this.programs = {
      backdrop: new ShaderProgram(gl, GLSL_FULLSCREEN_VS, BACKDROP_FS, "backdrop"),
      floor: new ShaderProgram(gl, FLOOR_VS, FLOOR_FS, "floor"),
      basin: new ShaderProgram(gl, BASIN_VS, BASIN_FS, "basin"),
      liquid: new ShaderProgram(gl, LIQUID_VS, LIQUID_FS, "liquid"),
      drop: new ShaderProgram(gl, DROP_VS, DROP_FS, "drop"),
      splash: new ShaderProgram(gl, SPLASH_VS, SPLASH_FS, "splash"),
      crown: new ShaderProgram(gl, CROWN_VS, CROWN_FS, "crown"),
      jet: new ShaderProgram(gl, JET_VS, JET_FS, "jet"),
      prefilter: new ShaderProgram(gl, GLSL_FULLSCREEN_VS, BLOOM_PREFILTER_FS, "prefilter"),
      blur: new ShaderProgram(gl, GLSL_FULLSCREEN_VS, BLOOM_BLUR_FS, "blur"),
      composite: new ShaderProgram(gl, GLSL_FULLSCREEN_VS, COMPOSITE_FS, "composite"),
      fxaa: new ShaderProgram(gl, GLSL_FULLSCREEN_VS, FXAA_FS, "fxaa"),
    };
    this.emptyVAO = gl.createVertexArray();

    // wave + impact-glow texture (RG16F is filterable in core WebGL 2)
    this.waveTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.waveTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG16F, GRID, GRID, 0, gl.RG, gl.FLOAT, null);

    this.buildGeometry();
    this.targets = [];
    this.width = 0;
    this.height = 0;
  }

  buildGeometry() {
    const gl = this.gl;

    // liquid disc (polar grid displaced by the wave texture)
    const liquid = buildLiquidGrid(80, 160, LIQUID_R);
    this.liquidCount = liquid.indices.length;
    this.liquidVAO = gl.createVertexArray();
    gl.bindVertexArray(this.liquidVAO);
    this.liquidVBO = createBuffer(gl, liquid.positions);
    bindAttrib(gl, 0, 2);
    this.liquidEBO = createBuffer(gl, liquid.indices, gl.ELEMENT_ARRAY_BUFFER);

    // floor quad
    this.floorVAO = gl.createVertexArray();
    gl.bindVertexArray(this.floorVAO);
    this.floorVBO = createBuffer(gl, buildFloor(90));
    bindAttrib(gl, 0, 2);

    // basin + pedestal lathe
    const lathe = buildLathe(BASIN_PROFILE, 192);
    this.basinCount = lathe.indices.length;
    this.basinVAO = gl.createVertexArray();
    gl.bindVertexArray(this.basinVAO);
    this.basinVBO = createBuffer(gl, lathe.data);
    bindAttrib(gl, 0, 3, 24, 0);
    bindAttrib(gl, 1, 3, 24, 12);
    this.basinEBO = createBuffer(gl, lathe.indices, gl.ELEMENT_ARRAY_BUFFER);

    // shared unit sphere for drops and splash droplets
    gl.bindVertexArray(null);
    const sphere = buildSphere(18, 26);
    this.sphereCount = sphere.indices.length;
    this.sphereVBO = createBuffer(gl, sphere.positions);
    this.sphereEBO = createBuffer(gl, sphere.indices, gl.ELEMENT_ARRAY_BUFFER);

    // falling drops: 8 floats per instance (pos, radius, stretch, seed, mode, vy)
    this.dropVAO = gl.createVertexArray();
    gl.bindVertexArray(this.dropVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.sphereVBO);
    bindAttrib(gl, 0, 3);
    this.dropInstVBO = createBuffer(gl, MAX_DROPS * 32, gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW);
    bindAttrib(gl, 1, 4, 32, 0, 1);
    bindAttrib(gl, 2, 4, 32, 16, 1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.sphereEBO);

    // splash droplets: 8 floats per instance (pos, size, age, velocity)
    this.splashVAO = gl.createVertexArray();
    gl.bindVertexArray(this.splashVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.sphereVBO);
    bindAttrib(gl, 0, 3);
    this.splashInstVBO = createBuffer(gl, MAX_SPLASH * 32, gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW);
    bindAttrib(gl, 1, 4, 32, 0, 1);
    bindAttrib(gl, 2, 4, 32, 16, 1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.sphereEBO);

    // splash crown sheets: (u, v) grid + 8 floats per instance (x, z, age01, radius, height, seed, mode, 0)
    const crown = buildParamGrid(48, 5);
    this.crownIndexCount = crown.indices.length;
    this.crownVAO = gl.createVertexArray();
    gl.bindVertexArray(this.crownVAO);
    this.crownVBO = createBuffer(gl, crown.positions);
    bindAttrib(gl, 0, 3);
    this.crownInstVBO = createBuffer(gl, MAX_CROWNS * 32, gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW);
    bindAttrib(gl, 1, 4, 32, 0, 1);
    bindAttrib(gl, 2, 4, 32, 16, 1);
    this.crownEBO = createBuffer(gl, crown.indices, gl.ELEMENT_ARRAY_BUFFER);

    // rebound jets: finer (u, v) grid around the column
    const jet = buildParamGrid(24, 12);
    this.jetIndexCount = jet.indices.length;
    this.jetVAO = gl.createVertexArray();
    gl.bindVertexArray(this.jetVAO);
    this.jetVBO = createBuffer(gl, jet.positions);
    bindAttrib(gl, 0, 3);
    this.jetInstVBO = createBuffer(gl, MAX_JETS * 32, gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW);
    bindAttrib(gl, 1, 4, 32, 0, 1);
    bindAttrib(gl, 2, 4, 32, 16, 1);
    this.jetEBO = createBuffer(gl, jet.indices, gl.ELEMENT_ARRAY_BUFFER);

    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  createTarget(w, h, internal, format, type) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, null);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error("framebuffer incomplete (0x" + status.toString(16) + ")");
    }
    const target = { tex, fbo, w, h };
    this.targets.push(target);
    return target;
  }

  disposeTargets() {
    const gl = this.gl;
    for (const t of this.targets) {
      gl.deleteFramebuffer(t.fbo);
      gl.deleteTexture(t.tex);
    }
    this.targets = [];
    if (this.sceneDepth) {
      gl.deleteRenderbuffer(this.sceneDepth);
      this.sceneDepth = null;
    }
  }

  resize(width, height) {
    width = Math.max(2, width | 0);
    height = Math.max(2, height | 0);
    if (width === this.width && height === this.height) return;
    const gl = this.gl;
    this.disposeTargets();
    this.width = width;
    this.height = height;
    this.canvas.width = width;
    this.canvas.height = height;

    this.scene = this.createTarget(width, height, this.hdrInternal, gl.RGBA, this.hdrType);
    this.sceneDepth = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.sceneDepth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.scene.fbo);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.sceneDepth);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error("scene framebuffer incomplete");
    }

    this.ldr = this.createTarget(width, height, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
    this.bloomA = [];
    this.bloomB = [];
    let w = Math.max(2, width >> 1);
    let h = Math.max(2, height >> 1);
    for (let i = 0; i < 3; i++) {
      this.bloomA.push(this.createTarget(w, h, this.hdrInternal, gl.RGBA, this.hdrType));
      this.bloomB.push(this.createTarget(w, h, this.hdrInternal, gl.RGBA, this.hdrType));
      w = Math.max(2, w >> 1);
      h = Math.max(2, h >> 1);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  bindTex(unit, tex) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
  }

  fullscreen(target) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fbo : null);
    gl.viewport(0, 0, target ? target.w : this.width, target ? target.h : this.height);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  render(view) {
    const gl = this.gl;
    const sim = this.sim;
    const W = this.width;
    const H = this.height;
    const eye = view.eye;
    const hover = view.hover || [0, 0, 0];

    // ---- upload simulation outputs to the GPU ----
    this.bindTex(0, this.waveTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, GRID, GRID, gl.RG, gl.FLOAT, sim.texF32);
    if (sim.dropCount > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.dropInstVBO);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, sim.dropsU8, 0, sim.dropCount * 32);
    }
    if (sim.splashCount > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.splashInstVBO);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, sim.splashU8, 0, sim.splashCount * 32);
    }
    if (sim.crownCount > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.crownInstVBO);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, sim.crownsU8, 0, sim.crownCount * 32);
    }
    if (sim.jetCount > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.jetInstVBO);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, sim.jetsU8, 0, sim.jetCount * 32);
    }

    // ---- scene pass (HDR) ----
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.scene.fbo);
    gl.viewport(0, 0, W, H);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(true); // depth writes must be enabled for the clear to reach the depth buffer
    gl.clearColor(0.008, 0.004, 0.006, 1.0);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.depthMask(false);

    // studio backdrop
    gl.bindVertexArray(this.emptyVAO);
    let p = this.programs.backdrop.use();
    p.vec2("uRes", W, H).float("uTime", view.time);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);

    // floor
    p = this.programs.floor.use();
    p.mat4("uVP", view.vp)
      .vec3("uCam", eye[0], eye[1], eye[2])
      .float("uFloorY", FLOOR_Y)
      .float("uTime", view.time);
    gl.bindVertexArray(this.floorVAO);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    // basin + pedestal
    p = this.programs.basin.use();
    p.mat4("uVP", view.vp)
      .vec3("uCam", eye[0], eye[1], eye[2])
      .vec3("uLightDir", LIGHT_DIR[0], LIGHT_DIR[1], LIGHT_DIR[2])
      .float("uTime", view.time);
    gl.bindVertexArray(this.basinVAO);
    gl.drawElements(gl.TRIANGLES, this.basinCount, gl.UNSIGNED_INT, 0);

    // liquid surface
    p = this.programs.liquid.use();
    p.mat4("uVP", view.vp)
      .vec3("uCam", eye[0], eye[1], eye[2])
      .vec3("uLightDir", LIGHT_DIR[0], LIGHT_DIR[1], LIGHT_DIR[2])
      .float("uTime", view.time)
      .float("uPoolR", POOL_R)
      .vec3("uHover", hover[0], hover[1], hover[2])
      .int("uWave", 0);
    gl.bindVertexArray(this.liquidVAO);
    gl.drawElements(gl.TRIANGLES, this.liquidCount, gl.UNSIGNED_INT, 0);

    // falling drops
    if (sim.dropCount > 0) {
      p = this.programs.drop.use();
      p.mat4("uVP", view.vp)
        .vec3("uCam", eye[0], eye[1], eye[2])
        .vec3("uLightDir", LIGHT_DIR[0], LIGHT_DIR[1], LIGHT_DIR[2])
        .vec3("uLightDir2", LIGHT2_DIR[0], LIGHT2_DIR[1], LIGHT2_DIR[2])
        .float("uTime", view.time);
      gl.bindVertexArray(this.dropVAO);
      gl.drawElementsInstanced(gl.TRIANGLES, this.sphereCount, gl.UNSIGNED_SHORT, 0, sim.dropCount);
    }

    // splash droplets
    if (sim.splashCount > 0) {
      p = this.programs.splash.use();
      p.mat4("uVP", view.vp)
        .vec3("uCam", eye[0], eye[1], eye[2])
        .vec3("uLightDir", LIGHT_DIR[0], LIGHT_DIR[1], LIGHT_DIR[2]);
      gl.bindVertexArray(this.splashVAO);
      gl.drawElementsInstanced(gl.TRIANGLES, this.sphereCount, gl.UNSIGNED_SHORT, 0, sim.splashCount);
    }

    // splash sheets: crown films + rebound jets, blended so the liquid shows through
    if (sim.crownCount > 0 || sim.jetCount > 0) {
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      if (sim.crownCount > 0) {
        p = this.programs.crown.use();
        p.mat4("uVP", view.vp)
          .vec3("uCam", eye[0], eye[1], eye[2])
          .vec3("uLightDir", LIGHT_DIR[0], LIGHT_DIR[1], LIGHT_DIR[2])
          .float("uTime", view.time);
        gl.bindVertexArray(this.crownVAO);
        gl.drawElementsInstanced(gl.TRIANGLES, this.crownIndexCount, gl.UNSIGNED_SHORT, 0, sim.crownCount);
      }
      if (sim.jetCount > 0) {
        p = this.programs.jet.use();
        p.mat4("uVP", view.vp)
          .vec3("uCam", eye[0], eye[1], eye[2])
          .vec3("uLightDir", LIGHT_DIR[0], LIGHT_DIR[1], LIGHT_DIR[2])
          .float("uTime", view.time);
        gl.bindVertexArray(this.jetVAO);
        gl.drawElementsInstanced(gl.TRIANGLES, this.jetIndexCount, gl.UNSIGNED_SHORT, 0, sim.jetCount);
      }
      gl.disable(gl.BLEND);
    }

    // ---- bloom ----
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.bindVertexArray(this.emptyVAO);

    p = this.programs.prefilter.use();
    p.int("uTex", 0)
      .vec2("uTexel", 1 / W, 1 / H)
      .float("uThreshold", 0.82)
      .float("uKnee", 0.30);
    this.bindTex(0, this.scene.tex);
    this.fullscreen(this.bloomA[0]);

    for (let i = 0; i < 3; i++) {
      if (i > 0) {
        const src = this.bloomA[i - 1];
        p = this.programs.prefilter.use();
        p.int("uTex", 0)
          .vec2("uTexel", 1 / src.w, 1 / src.h)
          .float("uThreshold", 0.0)
          .float("uKnee", 0.0);
        this.bindTex(0, src.tex);
        this.fullscreen(this.bloomA[i]);
      }
      const a = this.bloomA[i];
      const b = this.bloomB[i];
      p = this.programs.blur.use();
      p.int("uTex", 0).vec2("uStep", 1 / a.w, 0);
      this.bindTex(0, a.tex);
      this.fullscreen(b);
      p.vec2("uStep", 0, 1 / a.h);
      this.bindTex(0, b.tex);
      this.fullscreen(a);
    }

    // ---- composite + grade (scene -> LDR) ----
    p = this.programs.composite.use();
    p.int("uScene", 0).int("uBloom0", 1).int("uBloom1", 2).int("uBloom2", 3)
      .vec2("uRes", W, H)
      .float("uExposure", view.exposure)
      .float("uBloom", view.bloom)
      .float("uTime", view.time);
    this.bindTex(0, this.scene.tex);
    this.bindTex(1, this.bloomA[0].tex);
    this.bindTex(2, this.bloomA[1].tex);
    this.bindTex(3, this.bloomA[2].tex);
    this.fullscreen(this.ldr);

    // ---- FXAA to the canvas ----
    p = this.programs.fxaa.use();
    p.int("uTex", 0).vec2("uTexel", 1 / W, 1 / H);
    this.bindTex(0, this.ldr.tex);
    this.fullscreen(null);
    gl.bindVertexArray(null);
  }
}

/* ------------------------------------------------------------------
   HUD state, telemetry and chart
   ------------------------------------------------------------------ */

const dom = {
  stage: $("stage"),
  canvas: $("scene"),
  loader: $("loader"),
  fpsValue: $("fps-value"),
  frameMs: $("frame-ms"),
  lowFps: $("low-fps"),
  simMs: $("sim-ms"),
  chart: $("fps-chart"),
  statFalling: $("stat-falling"),
  statSplash: $("stat-splash"),
  statImpacts: $("stat-impacts"),
  rateNumber: $("rate-number"),
  ratePerSec: $("rate-per-sec"),
  toast: $("toast"),
  toastText: $("toast").lastElementChild,
  fatal: $("fatal"),
  fatalMessage: $("fatal-message"),
  rateButtons: Array.from(document.querySelectorAll(".rate-btn")),
  modeButtons: Array.from(document.querySelectorAll(".mode-btn")),
};
const chartCtx = dom.chart.getContext("2d");
let chartSize = null;

const cam = {
  yaw: 0.62,
  pitch: 0.44,
  dist: 20.2,
  target: [0.0, 0.16, 0.0],
  fov: (31 * Math.PI) / 180,
  shiftX: 0.048,
  shiftY: 0.066,
  yawVel: 0,
  pitchVel: 0,
};

const pointer = {
  inside: false,
  ndc: [0, 0],
  down: false,
  dragging: false,
  id: -1,
  startX: 0,
  startY: 0,
  lastX: 0,
  lastY: 0,
  lastT: 0,
  yawVel: 0,
  pitchVel: 0,
};

const state = {
  rateIndex: 1,
  hoverX: 0,
  hoverZ: 0,
  hover: 0,
  lastInteraction: -1e9,
  lastStatsPaint: -1e9,
  lastChartPaint: -1e9,
  // "max" renders in a MessageChannel loop with gl.finish() so the FPS readout
  // shows real throughput instead of the display refresh cap. "vsync" keeps
  // requestAnimationFrame and locks frames to the monitor.
  fpsMode: "max",
  forcePaint: true,
  ready: false,
  vp: null,
  toastTimer: 0,
};

class Telemetry {
  constructor() {
    this.samples = []; // { t: frame timestamp (ms), ms: frame duration }
    this.simEma = 0.03;
    this.fps = 60;
    this.lowFps = 60;
    this.frameMs = 1000 / 60;
    this.lastT = 0;
    this.lastLowT = -1e9;
    this.simInitialised = false;
  }

  reset() {
    // Starting a new frame mode: drop the old cadence so the chart and the
    // 1% low are not polluted by frames from the other mode.
    this.samples.length = 0;
    this.lastT = 0;
    this.lastLowT = -1e9;
    this.fps = 0;
    this.lowFps = 0;
    this.frameMs = 0;
    this.simInitialised = false;
  }

  frame(now, simMs) {
    let ms = 0;
    if (this.lastT > 0) {
      ms = now - this.lastT;
      // Keep ms === 0 samples too: performance.now() is coarsened to 0.1 ms,
      // so at 1000+ fps several real frames can share a timestamp. Dropping
      // them would undercount the true frame rate.
      if (ms >= 0 && ms < 1000) this.samples.push({ t: now, ms: Math.max(ms, 0) });
    }
    this.lastT = now;
    if (!this.simInitialised) {
      this.simEma = simMs;
      this.simInitialised = true;
    } else {
      const ks = 1 - Math.exp(-Math.max(ms, 1) / 240);
      this.simEma += (simMs - this.simEma) * ks;
    }

    const s = this.samples;
    const cutoff = now - 4000;
    while (s.length && s[0].t < cutoff) s.shift();

    // current FPS averaged over the last half second
    if (s.length >= 2) {
      let i = s.length - 1;
      while (i > 0 && now - s[i].t < 500) i--;
      const span = s[s.length - 1].t - s[i].t;
      if (span > 40) this.fps = ((s.length - 1 - i) * 1000) / span;
    }
    this.frameMs = this.fps > 0 ? 1000 / this.fps : 0;

    // 1% low over the visible 4 second window. Sorting thousands of samples
    // every frame would itself cost frames in uncapped mode, so refresh it
    // four times a second.
    if (now - this.lastLowT > 250) {
      this.lastLowT = now;
      if (s.length >= 8) {
        const sorted = s.map((x) => x.ms).sort((a, b) => b - a);
        const k = Math.max(1, Math.ceil(sorted.length * 0.01));
        let sum = 0;
        for (let j = 0; j < k; j++) sum += sorted[j];
        this.lowFps = 1000 / (sum / k);
      } else if (s.length >= 1 && this.fps > 0) {
        this.lowFps = this.fps;
      }
    }
  }
}

const telemetry = new Telemetry();

function resizeChart() {
  const c = dom.chart;
  const w = Math.max(40, c.clientWidth);
  const h = Math.max(30, c.clientHeight);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  c.width = Math.round(w * dpr);
  c.height = Math.round(h * dpr);
  chartSize = { w, h, dpr };
}

function drawChart(now, fpsNow) {
  if (!chartSize) return;
  const { w, h, dpr } = chartSize;
  const ctx = chartCtx;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const padL = 1;
  const padR = 25;
  const padT = 6;
  const padB = 5;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  if (pw < 10 || ph < 10) return;

  // Aggregate frame samples into ~60 ms buckets so the trace shows sustained
  // throughput. In uncapped mode a single 2 ms hitch would otherwise plot as
  // a 500 fps spike and turn the chart into a comb.
  const samples = telemetry.samples;
  const tStart = now - 4000;
  const bucketMs = 60;
  const buckets = [];
  let bStart = 0;
  let bFirst = 0;
  let bLast = 0;
  let bCount = 0;
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    if (s.t < tStart) continue;
    if (bCount === 0) {
      bStart = bFirst = bLast = s.t;
      bCount = 1;
    } else if (s.t - bStart >= bucketMs) {
      if (bLast > bFirst) buckets.push({ t: bLast, fps: ((bCount - 1) * 1000) / (bLast - bFirst) });
      bStart = bFirst = bLast = s.t;
      bCount = 1;
    } else {
      bLast = s.t;
      bCount += 1;
    }
  }
  let maxFps = fpsNow;
  for (let i = 0; i < buckets.length; i++) {
    if (buckets[i].fps > maxFps) maxFps = buckets[i].fps;
  }
  const yMax = Math.max(75, Math.ceil((maxFps * 1.1) / 15) * 15);
  const yOf = (fps) => padT + ph * (1 - clamp(fps / yMax, 0, 1.02));
  const xOf = (t) => padL + pw * (1 - clamp((now - t) / 4000, 0, 1));

  ctx.lineWidth = 1;
  ctx.font = '500 8px "JetBrains Mono", ui-monospace, monospace';
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";

  // vertical grid (one second apart)
  ctx.strokeStyle = "rgba(255, 255, 255, 0.045)";
  for (let s = 1; s <= 3; s++) {
    const gx = Math.round(padL + pw * (s / 4)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(gx, padT);
    ctx.lineTo(gx, padT + ph);
    ctx.stroke();
  }

  // horizontal grid + scale labels
  const rows = [
    { v: yMax, label: String(yMax) },
    { v: yMax / 2, label: String(Math.round(yMax / 2)) },
    { v: 0, label: "0" },
  ];
  for (const g of rows) {
    const gy = Math.round(yOf(g.v)) + 0.5;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.07)";
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + pw, gy);
    ctx.stroke();
    ctx.fillStyle = "rgba(244, 236, 232, 0.34)";
    ctx.fillText(g.label, padL + pw + 6, clamp(gy, padT + 3, padT + ph - 2));
  }

  if (buckets.length === 0) return;

  const pts = [];
  for (let i = 0; i < buckets.length; i++) {
    pts.push([xOf(buckets[i].t), yOf(buckets[i].fps)]);
  }
  pts.push([xOf(now), yOf(fpsNow)]);
  if (pts.length < 2) return;

  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, padT - 3, pw + 2, ph + 6);
  ctx.clip();

  // area gradient
  const grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
  grad.addColorStop(0, "rgba(255, 62, 78, 0.36)");
  grad.addColorStop(0.55, "rgba(255, 62, 78, 0.11)");
  grad.addColorStop(1, "rgba(255, 62, 78, 0.0)");
  ctx.beginPath();
  ctx.moveTo(pts[0][0], padT + ph);
  for (const p of pts) ctx.lineTo(p[0], p[1]);
  ctx.lineTo(pts[pts.length - 1][0], padT + ph);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  const trace = () => {
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  };
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.strokeStyle = "rgba(255, 70, 86, 0.38)";
  ctx.lineWidth = 4.5;
  trace();
  ctx.stroke();
  ctx.strokeStyle = "#ff5d69";
  ctx.lineWidth = 1.6;
  trace();
  ctx.stroke();
  ctx.restore();

  // live head marker
  const head = pts[pts.length - 1];
  ctx.beginPath();
  ctx.arc(head[0], head[1], 4.8, 0, TAU);
  ctx.fillStyle = "rgba(255, 93, 105, 0.22)";
  ctx.fill();
  ctx.beginPath();
  ctx.arc(head[0], head[1], 2.1, 0, TAU);
  ctx.fillStyle = "#ffe1dc";
  ctx.fill();
}

/* ------------------------------------------------------------------
   Camera, picking and pointer input
   ------------------------------------------------------------------ */

function computeView() {
  const aspect = renderer.width / renderer.height;

  // Desktop framing is tuned for a wide stage. On narrow / portrait screens
  // pull the camera back so the whole basin fits between the HUD panels.
  let dist = cam.dist;
  let shiftX = cam.shiftX;
  let shiftY = cam.shiftY;
  if (aspect < 1.45) dist *= Math.pow(1.45 / aspect, 0.55);
  if (aspect < 1.15) {
    const narrow = clamp((1.15 - aspect) / 0.68, 0, 1);
    shiftX = lerp(shiftX * 0.6, 0.007, narrow);
    shiftY -= 0.080 * narrow;
  } else if (aspect > 1.5 && window.innerHeight < 560) {
    // short landscape (phones on their side): tuck the basin between the two cards
    dist *= 1.10;
    shiftX = -0.14;
    shiftY = 0.036;
  }

  const cp = Math.cos(cam.pitch);
  const sp = Math.sin(cam.pitch);
  const S = VIEW_SCRATCH;
  const eye = S.eye;
  eye[0] = cam.target[0] + dist * cp * Math.sin(cam.yaw);
  eye[1] = cam.target[1] + dist * sp;
  eye[2] = cam.target[2] + dist * cp * Math.cos(cam.yaw);
  mat4Perspective(S.proj, cam.fov, aspect, 0.5, 220, shiftX, shiftY);
  mat4LookAt(S.view, eye[0], eye[1], eye[2], cam.target[0], cam.target[1], cam.target[2]);
  mat4Multiply(S.vp, S.proj, S.view);
  return S.out;
}

function poolHitNdc(nx, ny, vp) {
  if (!vp) return null;
  const inv = mat4Invert(vp);
  if (!inv) return null;
  const near = unproject(inv, nx, ny, -1);
  const far = unproject(inv, nx, ny, 1);
  const dir = vecSub(far, near);
  if (Math.abs(dir[1]) < 1e-6) return null;
  const t = (0.04 - near[1]) / dir[1];
  if (t <= 0) return null;
  const x = near[0] + dir[0] * t;
  const z = near[2] + dir[2] * t;
  const limit = POOL_R * 0.985;
  if (x * x + z * z > limit * limit) return null;
  return [x, z];
}

function applyRate(index, sim, animate) {
  const idx = clamp(index | 0, 0, RATES.length - 1);
  sim.setRate(idx);
  state.rateIndex = idx;
  state.forcePaint = true;
  const rate = RATES[idx];
  dom.rateNumber.textContent = rate.label;
  dom.ratePerSec.textContent = rate.perSec;
  dom.rateButtons.forEach((btn, i) => {
    const active = i === idx;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
    if (active && animate) {
      btn.classList.remove("just-changed");
      void btn.offsetWidth;
      btn.classList.add("just-changed");
    }
  });
}

function showToast(clientX, clientY) {
  const rect = dom.stage.getBoundingClientRect();
  dom.toast.style.left = clientX - rect.left + "px";
  dom.toast.style.top = clientY - rect.top + "px";
  dom.toast.classList.remove("is-visible");
  void dom.toast.offsetWidth;
  dom.toast.classList.add("is-visible");
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => dom.toast.classList.remove("is-visible"), 1100);
}

function spawnFromPointer(sim, clientX, clientY, now) {
  const rect = dom.canvas.getBoundingClientRect();
  const nx = ((clientX - rect.left) / rect.width) * 2 - 1;
  const ny = 1 - ((clientY - rect.top) / rect.height) * 2;
  const hit = poolHitNdc(nx, ny, state.vp);
  if (!hit) return false;
  sim.spawn(hit[0], hit[1], 1.0);
  state.lastInteraction = now;
  state.hoverX = hit[0];
  state.hoverZ = hit[1];
  showToast(clientX, clientY);
  return true;
}

function setupInput(sim) {
  const canvas = dom.canvas;

  const updateNdc = (clientX, clientY) => {
    const rect = canvas.getBoundingClientRect();
    pointer.ndc[0] = ((clientX - rect.left) / rect.width) * 2 - 1;
    pointer.ndc[1] = 1 - ((clientY - rect.top) / rect.height) * 2;
  };

  canvas.addEventListener("pointerenter", (e) => {
    pointer.inside = true;
    updateNdc(e.clientX, e.clientY);
  });

  canvas.addEventListener("pointerleave", () => {
    pointer.inside = false;
  });

  canvas.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    e.preventDefault();
    updateNdc(e.clientX, e.clientY);
    pointer.inside = true;
    pointer.down = true;
    pointer.dragging = false;
    pointer.id = e.pointerId;
    pointer.startX = e.clientX;
    pointer.startY = e.clientY;
    pointer.lastX = e.clientX;
    pointer.lastY = e.clientY;
    pointer.lastT = performance.now();
    pointer.yawVel = 0;
    pointer.pitchVel = 0;
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch (_) { /* pointer capture is best effort */ }
  });

  canvas.addEventListener("pointermove", (e) => {
    updateNdc(e.clientX, e.clientY);
    pointer.inside = true;
    if (!pointer.down || e.pointerId !== pointer.id) return;
    const now = performance.now();
    const dx = e.clientX - pointer.lastX;
    const dy = e.clientY - pointer.lastY;
    const dt = Math.max(1, now - pointer.lastT) / 1000;
    const travelled = Math.hypot(e.clientX - pointer.startX, e.clientY - pointer.startY);
    if (!pointer.dragging && travelled > 5) {
      pointer.dragging = true;
      pointer.yawVel = 0;
      pointer.pitchVel = 0;
      canvas.classList.add("is-dragging");
    }
    if (pointer.dragging) {
      cam.yaw -= dx * 0.0056;
      cam.pitch = clamp(cam.pitch + dy * 0.0036, 0.11, 1.03);
      pointer.yawVel = lerp(pointer.yawVel, (-dx * 0.0056) / dt, 0.5);
      pointer.pitchVel = lerp(pointer.pitchVel, (dy * 0.0036) / dt, 0.5);
      state.lastInteraction = now;
    }
    pointer.lastX = e.clientX;
    pointer.lastY = e.clientY;
    pointer.lastT = now;
  });

  const endPointer = (e, cancelled) => {
    if (!pointer.down || e.pointerId !== pointer.id) return;
    const wasDragging = pointer.dragging;
    const now = performance.now();
    pointer.down = false;
    pointer.dragging = false;
    canvas.classList.remove("is-dragging");
    try {
      canvas.releasePointerCapture(e.pointerId);
    } catch (_) { /* already released */ }
    if (wasDragging) {
      const stale = now - pointer.lastT > 90;
      cam.yawVel = stale ? 0 : clamp(pointer.yawVel, -4.2, 4.2);
      cam.pitchVel = stale ? 0 : clamp(pointer.pitchVel, -1.4, 1.4);
      state.lastInteraction = now;
    } else if (!cancelled) {
      spawnFromPointer(sim, e.clientX, e.clientY, now);
    }
  };

  canvas.addEventListener("pointerup", (e) => endPointer(e, false));
  canvas.addEventListener("pointercancel", (e) => endPointer(e, true));
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  dom.rateButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      applyRate(Number(btn.dataset.rate), sim, true);
      state.lastInteraction = performance.now();
    });
  });

  dom.modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => setFpsMode(btn.dataset.mode));
  });

  window.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
    if (e.key === "1" || e.key === "2" || e.key === "3") {
      applyRate(Number(e.key) - 1, sim, true);
      state.lastInteraction = performance.now();
    } else if (e.key === "v" || e.key === "V") {
      setFpsMode(state.fpsMode === "max" ? "vsync" : "max");
    }
  });
}

/* ------------------------------------------------------------------
   Frame loop
   ------------------------------------------------------------------ */

let sim = null;
let renderer = null;
let lastFrame = 0;
let simAcc = 0;
let frameGen = 0;
let rafId = 0;
const hoverVec = [0, 0, 0];
const renderOpts = {
  vp: null,
  eye: null,
  time: 0,
  hover: hoverVec,
  exposure: 1.02,
  bloom: 0.56,
};

// Uncapped mode runs on a MessageChannel task instead of requestAnimationFrame:
// rAF is always locked to the display refresh, MessageChannel is not.
const frameChannel = typeof MessageChannel === "function" ? new MessageChannel() : null;
if (frameChannel) {
  frameChannel.port1.onmessage = (e) => {
    if (e.data !== frameGen || state.fpsMode !== "max") return;
    frame(performance.now(), frameGen);
  };
}

function scheduleFrame(gen) {
  if (gen !== frameGen) return;
  if (state.fpsMode === "max" && frameChannel) {
    frameChannel.port2.postMessage(gen);
  } else {
    rafId = requestAnimationFrame((t) => {
      rafId = 0;
      if (gen === frameGen) frame(t, gen);
    });
  }
}

function setFpsMode(mode) {
  const next = mode === "vsync" ? "vsync" : "max";
  if (next === state.fpsMode) return;
  state.fpsMode = next;
  dom.modeButtons.forEach((btn) => {
    const on = btn.dataset.mode === next;
    btn.classList.toggle("is-active", on);
    btn.setAttribute("aria-pressed", on ? "true" : "false");
  });
  telemetry.reset();
  lastFrame = 0;
  simAcc = 0;
  frameGen += 1;
  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = 0;
  }
  if (state.ready) scheduleFrame(frameGen);
}

function resize() {
  if (!renderer) return;
  const rect = dom.stage.getBoundingClientRect();
  const cssW = Math.max(1, rect.width);
  const cssH = Math.max(1, rect.height);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let pw = cssW * dpr;
  let ph = cssH * dpr;
  // Cap the backing store so high-DPI screens stay smooth.
  const maxPixels = 1920 * 1080 * 1.7;
  if (pw * ph > maxPixels) {
    const s = Math.sqrt(maxPixels / (pw * ph));
    pw *= s;
    ph *= s;
  }
  renderer.resize(Math.round(pw), Math.round(ph));
  resizeChart();
  state.vp = computeView().vp;
}

function updateCamera(dt, now) {
  if (pointer.down) return;
  cam.yaw += cam.yawVel * dt;
  cam.pitch = clamp(cam.pitch + cam.pitchVel * dt, 0.11, 1.03);
  const damp = Math.exp(-dt * 4.4);
  cam.yawVel *= damp;
  cam.pitchVel *= damp;
  // once the pointer rests for a while, the pool drifts into a slow orbit
  const idle = smoothstep(2200, 5600, now - state.lastInteraction);
  if (idle > 0.001) cam.yaw += 0.06 * idle * dt;
}

function updateHud(now, stats) {
  telemetry.frame(now, sim.simMs);
  const force = state.forcePaint;
  if (force || now - state.lastStatsPaint > 110) {
    state.lastStatsPaint = now;
    state.forcePaint = false;
    const t = telemetry;
    const fpsShown = Math.max(0, Math.round(t.fps));
    dom.fpsValue.textContent = String(fpsShown);
    dom.fpsValue.parentElement.classList.toggle("is-wide", fpsShown >= 1000);
    dom.frameMs.textContent = t.frameMs.toFixed(1);
    dom.lowFps.textContent = String(Math.max(0, Math.round(t.lowFps)));
    dom.simMs.textContent = Math.max(0.01, t.simEma).toFixed(2);
    dom.statFalling.textContent = fmtInt.format(stats.drops);
    dom.statSplash.textContent = fmtInt.format(stats.splash);
    dom.statImpacts.textContent = fmtCompact.format(Math.round(stats.impacts));
  }
  // The chart is repainted ~20 times a second: enough to look live, cheap
  // enough that the HUD never eats into uncapped frame throughput.
  if (force || now - state.lastChartPaint > 50) {
    state.lastChartPaint = now;
    drawChart(now, telemetry.fps);
  }
}

function frame(now, gen) {
  const realDt = lastFrame ? (now - lastFrame) / 1000 : 1 / 60;
  lastFrame = now;
  const dt = clamp(realDt, 0.00005, 0.05);

  // Feed the simulation real elapsed time. Steps shorter than its 0.5 ms
  // stability floor are banked instead of rounded up, so uncapped frame rates
  // never make the pool run faster than the wall clock.
  simAcc = Math.min(simAcc + (realDt > 0 ? realDt : 0), 0.05);
  let stats;
  if (simAcc >= 0.0005) {
    stats = sim.step(simAcc);
    simAcc = 0;
  } else {
    stats = sim.statsOut;
  }
  sim.dropCount = stats.drops;
  sim.splashCount = stats.splash;
  sim.crownCount = stats.crowns;
  sim.jetCount = stats.jets;

  updateCamera(dt, now);
  const view = computeView();
  state.vp = view.vp;

  let hoverTarget = 0;
  let hx = state.hoverX;
  let hz = state.hoverZ;
  if (pointer.inside && !pointer.down) {
    const hit = poolHitNdc(pointer.ndc[0], pointer.ndc[1], view.vp);
    if (hit) {
      hx = hit[0];
      hz = hit[1];
      hoverTarget = 1;
    }
  }
  state.hoverX = hx;
  state.hoverZ = hz;
  state.hover += (hoverTarget - state.hover) * (1 - Math.exp(-dt * 16));
  if (hoverTarget === 0 && state.hover < 0.002) state.hover = 0;
  dom.canvas.classList.toggle("can-drop", hoverTarget > 0.5 && state.hover > 0.3);

  hoverVec[0] = hx;
  hoverVec[1] = hz;
  hoverVec[2] = state.hover;
  renderOpts.vp = view.vp;
  renderOpts.eye = view.eye;
  renderOpts.time = stats.time;
  renderer.render(renderOpts);

  // Uncapped: block until the GPU has finished this frame so the next
  // timestamp reflects the real cost of the work, not queue depth.
  if (state.fpsMode === "max" && frameChannel) {
    renderer.gl.finish();
  }

  updateHud(now, stats);

  if (!state.ready) {
    state.ready = true;
    dom.loader.classList.add("is-done");
    document.body.classList.add("is-ready");
  }
  scheduleFrame(gen);
}

function fail(err) {
  console.error(err);
  dom.loader.classList.add("is-done");
  dom.fatal.hidden = false;
  dom.fatalMessage.textContent = err && err.message ? err.message : String(err);
}

async function boot() {
  try {
    if (!window.WebAssembly) throw new Error("This browser does not support WebAssembly.");
    const exports = await loadSim();
    if (document.fonts && document.fonts.ready) {
      await Promise.race([document.fonts.ready, new Promise((r) => setTimeout(r, 1500))]);
    }
    sim = new Simulation(exports);
    renderer = new Renderer(dom.canvas, sim);

    // Small debug / test hook; harmless in production.
    window.__crimson = {
      get sim() { return sim; },
      get renderer() { return renderer; },
      state, cam, pointer, telemetry, computeView, poolHitNdc, applyRate, spawnFromPointer, setFpsMode,
    };

    resize();
    window.addEventListener("resize", resize);
    if (window.ResizeObserver) new ResizeObserver(() => resize()).observe(dom.stage);

    setupInput(sim);
    applyRate(1, sim, false);
    telemetry.reset();
    lastFrame = 0;
    simAcc = 0;
    frameGen += 1;
    scheduleFrame(frameGen);
  } catch (err) {
    fail(err);
  }
}

boot();









