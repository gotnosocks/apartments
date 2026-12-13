// GLSL shader library for the NYC Causal Rent Atlas terrain.
//
// Two families of surface shaders live here:
//
//  * the unified "holographic rent premium" terrain, which maps a normalized
//    value attribute to a cyber-cyan / violet / amber height-field palette with
//    topographic contour isolines, a sweeping radar scan, a coastline rim glow,
//    an uncertainty hatch and an optional wireframe lattice;
//
//  * the stratified split-surface shader, which renders one translucent glass
//    sheet per unit-type stratum so four stacked surfaces remain legible.
//
// Plus the small support shaders used by TerrainMesh (bathymetric ocean grid,
// vertical tether beams) and ShockWaves (concentric pulse rings, energy beams).
//
// All fragment shaders finish with three's `tonemapping_fragment` and
// `colorspace_fragment` chunks: ShaderMaterial programs receive the required
// `linearToOutputTexel` / `toneMapping` definitions from three's program prefix,
// so the output matches the renderer's configured tone mapping and colour space.

import { AdditiveBlending, Color, DoubleSide, FrontSide, NormalBlending, ShaderMaterial, Vector2 } from 'three';

const TAU = 6.283185307179586;

/** Shared, hand-tuned palette constants (linear-light space). */
export const TERRAIN_PALETTE = {
  abyss: '#02040b',
  deep: '#040a1d',
  tide: '#04203d',
  cyanShadow: '#0077b8',
  cyan: '#00f0ff',
  violet: '#5522ff',
  magenta: '#f012d4',
  amber: '#ff7a0a',
  white: '#fff4e0',
} as const;

// ---------------------------------------------------------------------------
// Unified holographic terrain
// ---------------------------------------------------------------------------

export const TERRAIN_VERTEX_SHADER = /* glsl */ `
  attribute float aValue;      // normalized palette coordinate in [0, 1]
  attribute float aPpos;       // posterior P(beta > 0); 1.0 when not applicable
  attribute float aEdgeGlow;   // 1.0 on the coast, 0.5 one cell inland, 0 elsewhere
  attribute float aBoro;       // borough code 1..3 (used as a phase seed)
  attribute float aMask;       // 1.0 land, 0.0 water
  attribute float aYFrom;      // raw height (before elevationScale) of previous metric
  attribute float aYTo;        // raw height (before elevationScale) of target metric
  attribute vec2 aGradFrom;    // analytic dY/dX, dY/dZ of the previous metric
  attribute vec2 aGradTo;      // analytic dY/dX, dY/dZ of the target metric

  uniform float uTime;
  uniform float uMorph;        // 0 -> 1 transition between aYFrom and aYTo
  uniform float uElevationScale;
  uniform vec2 uHoverCenter;   // world XZ of the inspected cell
  uniform float uHoverLift;    // glow-lift height of the inspected cell

  varying float vValue;
  varying float vPpos;
  varying float vEdgeGlow;
  varying float vBoro;
  varying float vMask;
  varying float vElev;
  varying vec3 vWorldPos;
  varying vec3 vNormalW;

  void main() {
    // eased metric morph so changing SVC surfaces never snaps
    float m = smoothstep(0.0, 1.0, clamp(uMorph, 0.0, 1.0));
    float baseY = mix(aYFrom, aYTo, m) * uElevationScale;

    // living hologram: three slow, out-of-phase breathing swells. ridges move a
    // touch more than valleys so the city appears to breathe from its peaks.
    float w1 = sin(uTime * 0.82 + position.x * 0.17 + position.z * 0.11);
    float w2 = sin(uTime * 0.51 - position.x * 0.06 + position.z * 0.21 + aBoro * 1.9);
    float w3 = sin(uTime * 1.31 + (position.x + position.z) * 0.055);
    float breath = w1 * 0.075 + w2 * 0.050 + w3 * 0.030;
    float ridgeGain = 0.30 + 0.70 * smoothstep(-0.6, 4.2, baseY);
    float y = baseY + breath * ridgeGain;

    // soft magnetic lift under the inspected cell
    float hd = length(position.xz - uHoverCenter);
    y += exp(-hd * hd / 42.0) * uHoverLift;

    // morphing analytic normals (no CPU normal rebuild during the tween)
    vec2 grad = mix(aGradFrom, aGradTo, m) * uElevationScale;
    vec3 nrm = normalize(vec3(-grad.x, 1.0, -grad.y));

    vec4 world = modelMatrix * vec4(position.x, y, position.z, 1.0);
    vWorldPos = world.xyz;
    vNormalW = normalize(mat3(modelMatrix) * nrm);
    vElev = y;
    vValue = aValue;
    vPpos = aPpos;
    vEdgeGlow = aEdgeGlow;
    vBoro = aBoro;
    vMask = aMask;

    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

export const TERRAIN_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uShowUncertainty;
  uniform float uWireframe;
  uniform float uDim;           // dim the base terrain while strata float above it
  uniform float uContourFreq;
  uniform vec2 uScanCenter;
  uniform vec2 uGridMin;
  uniform float uCellSize;
  uniform vec3 uFogColor;
  uniform float uFogNear;
  uniform float uFogFar;

  varying float vValue;
  varying float vPpos;
  varying float vEdgeGlow;
  varying float vBoro;
  varying float vMask;
  varying float vElev;
  varying vec3 vWorldPos;
  varying vec3 vNormalW;

  #define TAU 6.28318530718

  vec3 rentPalette(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.006, 0.010, 0.042); // abyssal obsidian indigo
    vec3 c1 = vec3(0.012, 0.070, 0.160); // deep tidal indigo
    vec3 c2 = vec3(0.010, 0.520, 0.780); // cyber cyan shadow
    vec3 c3 = vec3(0.000, 0.940, 1.000); // electric cyan baseline
    vec3 c4 = vec3(0.330, 0.170, 1.000); // ultraviolet
    vec3 c5 = vec3(0.940, 0.070, 0.860); // neon magenta
    vec3 c6 = vec3(1.000, 0.400, 0.050); // solar amber
    vec3 c7 = vec3(1.000, 0.960, 0.870); // molten white

    if (t < 0.16) return mix(c0, c1, smoothstep(0.0, 0.16, t));
    if (t < 0.36) return mix(c1, c2, smoothstep(0.16, 0.36, t));
    if (t < 0.52) return mix(c2, c3, smoothstep(0.36, 0.52, t));
    if (t < 0.66) return mix(c3, c4, smoothstep(0.52, 0.66, t));
    if (t < 0.80) return mix(c4, c5, smoothstep(0.66, 0.80, t));
    if (t < 0.92) return mix(c5, c6, smoothstep(0.80, 0.92, t));
    return mix(c6, c7, smoothstep(0.92, 1.0, t));
  }

  // anti-aliased isoline at the integer bands of `coord`
  float isoLine(float coord, float width) {
    float fw = max(fwidth(coord), 0.0008);
    float fr = fract(coord);
    float d = min(fr, 1.0 - fr);
    return 1.0 - smoothstep(0.0, fw * width, d);
  }

  void main() {
    if (vMask < 0.5) discard;

    vec3 N = normalize(vNormalW);
    vec3 V = normalize(cameraPosition - vWorldPos);
    float fres = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.0);
    float diff = clamp(dot(N, normalize(vec3(-0.45, 0.78, 0.42))), 0.0, 1.0);
    float slope = clamp(1.0 - N.y, 0.0, 1.0);

    vec3 base = rentPalette(vValue);

    // holographic lighting: a single key light, a fresnel sheen and a cyan
    // slope bloom that traces the steep walls of the surface.
    vec3 col = base * (0.40 + 0.85 * diff);
    col += base * fres * 0.55;
    col += vec3(0.05, 0.62, 0.85) * slope * 0.18 * (0.35 + smoothstep(0.40, 1.0, vValue));
    col += base * smoothstep(0.62, 1.0, vValue) * 0.20;

    // topographic contour isolines, with every fifth band as a major filament
    float coord = vElev * uContourFreq;
    float minor = isoLine(coord, 1.35);
    float major = isoLine(coord / 5.0, 1.60);
    vec3 contourCol = mix(vec3(0.10, 0.85, 1.0), vec3(1.0, 0.92, 1.0), vValue);
    col += contourCol * (minor * 0.16 + major * 0.30);

    // micro tactical grid, revealed by the sweeping radar pulse
    vec2 gridP = (vWorldPos.xz - uGridMin) / max(uCellSize, 0.0001);
    vec2 gf = abs(fract(gridP) - 0.5);
    float gEdge = max(gf.x, gf.y);
    float gfW = max(fwidth(gEdge), 0.002);
    float gridLine = smoothstep(0.5 - gfW * 2.0, 0.5, gEdge);

    vec2 rel = vWorldPos.xz - uScanCenter;
    float r = length(rel);
    float ang = atan(rel.y, rel.x);
    float sweepAng = mod(uTime * 0.72, TAU);
    float dAng = mod(ang - sweepAng + TAU, TAU);
    float sweep = exp(-dAng * 4.2);
    float ringPhase = mod(uTime * 15.0, 128.0);
    float ring = exp(-pow((r - ringPhase) / 5.5, 2.0));
    float scan = clamp(sweep * 0.85 + ring * 0.85, 0.0, 1.0);

    col += vec3(0.12, 0.78, 1.0) * gridLine * (0.10 + scan * 0.65);
    col += vec3(0.35, 0.95, 1.0) * sweep * 0.22 * smoothstep(0.05, 0.35, vValue);

    // coastline rim: the outline of Manhattan, Brooklyn and Queens glows
    float coast = smoothstep(0.20, 0.85, vEdgeGlow);
    float coastPulse = 0.70 + 0.30 * sin(uTime * 2.1 + vWorldPos.x * 0.35 + vWorldPos.z * 0.30);
    col += vec3(0.20, 1.0, 1.0) * coast * coastPulse * 1.05;
    col += vec3(1.0, 0.25, 0.85) * smoothstep(0.60, 0.98, vEdgeGlow) * coastPulse * 0.18;

    // uncertainty halo: P(beta > 0) near 0.5 shimmers and dims, > 0.95 is razor sharp
    if (uShowUncertainty > 0.001) {
      float cert = clamp(abs(vPpos - 0.5) * 2.0, 0.0, 1.0);
      float uncertain = 1.0 - cert;
      float hatchCoord = (vWorldPos.x + vWorldPos.z) * 3.2 + uTime * 0.6;
      float hfr = fract(hatchCoord);
      float hatch = smoothstep(0.55, 0.62, hfr) * (1.0 - smoothstep(0.72, 0.80, hfr));
      float shimmer = 0.5 + 0.5 * sin((vWorldPos.x * 1.7 - vWorldPos.z * 1.3) * 2.2 - uTime * 3.0);
      vec3 dimCol = vec3(0.035, 0.075, 0.135);
      col = mix(col, dimCol, uncertain * uShowUncertainty * 0.58);
      col += vec3(0.10, 0.42, 0.62) * uncertain * (hatch * 0.50 + shimmer * 0.18) * uShowUncertainty;
      float sharp = smoothstep(0.90, 0.985, cert);
      col += vec3(0.62, 1.0, 1.0) * sharp * 0.24 * uShowUncertainty;
      col += vec3(1.0, 0.55, 1.0) * smoothstep(0.975, 1.0, cert) * 0.10 * uShowUncertainty;
    }

    // crisp optional wireframe lattice
    if (uWireframe > 0.001) {
      float wf = smoothstep(0.482, 0.5, gEdge);
      col = mix(col, vec3(0.55, 0.95, 1.0), wf * 0.34 * uWireframe);
      col += vec3(0.25, 0.80, 1.0) * wf * 0.15 * uWireframe;
    }

    // recede when split strata are on top
    col *= mix(1.0, 0.52, clamp(uDim, 0.0, 1.0));

    // atmospheric fog so the far edges of the city dissolve into the void
    float dist = length(cameraPosition - vWorldPos);
    float fog = smoothstep(uFogNear, uFogFar, dist);
    col = mix(col, uFogColor, fog);

    col *= 0.97 + 0.03 * sin(uTime * 0.8 + vWorldPos.y * 2.0);

    gl_FragColor = vec4(max(col, vec3(0.0)), 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

// ---------------------------------------------------------------------------
// Stratified split surfaces (one translucent glass sheet per stratum)
// ---------------------------------------------------------------------------

export const STRATA_VERTEX_SHADER = /* glsl */ `
  attribute float aRaw;        // raw stratum value (premium %), before scaling
  attribute float aPpos;
  attribute float aEdgeGlow;
  attribute float aMask;
  attribute vec2 aGrad;        // analytic dZ/dX, dZ/dZ (premium % per world unit)

  uniform float uTime;
  uniform float uElevationScale;
  uniform float uSplitSep;     // 0 merged, 1 fully separated
  uniform float uLayerIndex;
  uniform float uLayerCount;

  varying float vRaw;
  varying float vPpos;
  varying float vEdgeGlow;
  varying float vMask;
  varying float vElevLocal;
  varying vec3 vWorldPos;
  varying vec3 vNormalW;

  void main() {
    // vertical peel: layer i of K floats around the mean, +/- 9 world units at 1.0
    float layerY = (uLayerIndex - (uLayerCount - 1.0) * 0.5) * uSplitSep * 9.0;
    float elev = aRaw / 10.0 * uElevationScale * 0.65;

    float breath = sin(uTime * 0.90 + position.x * 0.20 + position.z * 0.14 + uLayerIndex * 1.3) * 0.10
                 + sin(uTime * 0.47 - position.x * 0.08 + position.z * 0.19) * 0.06;
    float y = layerY + elev + breath;

    vec2 grad = aGrad * uElevationScale * 0.65;
    vec3 nrm = normalize(vec3(-grad.x, 1.0, -grad.y));

    vec4 world = modelMatrix * vec4(position.x, y, position.z, 1.0);
    vWorldPos = world.xyz;
    vNormalW = normalize(mat3(modelMatrix) * nrm);
    vElevLocal = elev;
    vRaw = aRaw;
    vPpos = aPpos;
    vEdgeGlow = aEdgeGlow;
    vMask = aMask;

    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

export const STRATA_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uLayerColor;
  uniform vec3 uLayerEmissive;
  uniform vec3 uFogColor;
  uniform float uTime;
  uniform float uPresence;
  uniform float uOpacity;
  uniform float uContourFreq;
  uniform vec2 uGridMin;
  uniform float uCellSize;
  uniform float uFogNear;
  uniform float uFogFar;

  varying float vRaw;
  varying float vPpos;
  varying float vEdgeGlow;
  varying float vMask;
  varying float vElevLocal;
  varying vec3 vWorldPos;
  varying vec3 vNormalW;

  float isoLine(float coord, float width) {
    float fw = max(fwidth(coord), 0.0008);
    float fr = fract(coord);
    float d = min(fr, 1.0 - fr);
    return 1.0 - smoothstep(0.0, fw * width, d);
  }

  void main() {
    if (vMask < 0.5) discard;

    vec3 N = normalize(vNormalW);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(cameraPosition - vWorldPos);
    float ndv = clamp(dot(N, V), 0.0, 1.0);
    float fres = pow(1.0 - ndv, 2.4);
    float diff = clamp(dot(N, normalize(vec3(-0.40, 0.85, 0.30))), 0.0, 1.0);

    // luminous holographic glass: tinted body + fresnel rim
    vec3 col = uLayerColor * (0.20 + 0.55 * diff);
    col += uLayerEmissive * (0.16 + fres * 0.90);

    // brighter topographic filaments so stacked sheets stay readable
    float coord = vElevLocal * uContourFreq;
    float minor = isoLine(coord, 1.45);
    float major = isoLine(coord / 8.0, 1.70);
    col += mix(uLayerColor, vec3(1.0), 0.55) * (minor * 0.35 + major * 0.55);

    // micro lattice + slow diagonal shimmer
    vec2 gridP = (vWorldPos.xz - uGridMin) / max(uCellSize, 0.0001);
    vec2 gf = abs(fract(gridP * 2.0) - 0.5);
    float gEdge = max(gf.x, gf.y);
    float gridLine = smoothstep(0.46, 0.5, gEdge);
    col += uLayerColor * gridLine * 0.20;

    float diagCoord = (vWorldPos.x + vWorldPos.z) * 0.35 - uTime * 0.05;
    float diag = abs(fract(diagCoord) - 0.5);
    col += uLayerColor * smoothstep(0.46, 0.5, diag) * 0.07;

    // vertical scan band travelling through the sheet
    float bandPhase = fract(vElevLocal * 0.40 - uTime * 0.12);
    float band = exp(-pow((bandPhase - 0.5) * 4.0, 2.0));
    col += uLayerEmissive * band * 0.35;

    // glowing stratum edge, matching the coastline language of the base terrain
    col += uLayerColor * smoothstep(0.25, 0.90, vEdgeGlow) * 0.85;

    // ridgelines of the stratum burn slightly brighter
    col += uLayerEmissive * smoothstep(0.55, 1.0, clamp(vRaw / 45.0 + 0.5, 0.0, 1.0)) * 0.12;

    float dist = length(cameraPosition - vWorldPos);
    float fog = smoothstep(uFogNear, uFogFar, dist);
    col = mix(col, uFogColor, fog * 0.70);

    float alpha = uOpacity * uPresence * (0.32 + 0.55 * fres + 0.25 * minor);
    alpha *= smoothstep(0.0, 0.04, uPresence);

    gl_FragColor = vec4(max(col, vec3(0.0)), clamp(alpha, 0.0, 1.0));
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

// ---------------------------------------------------------------------------
// Bathymetric ocean / tactical sea grid
// ---------------------------------------------------------------------------

export const OCEAN_VERTEX_SHADER = /* glsl */ `
  varying vec3 vWorldPos;
  varying vec2 vLocalUv;

  void main() {
    vec4 world = modelMatrix * vec4(position, 1.0);
    vWorldPos = world.xyz;
    vLocalUv = uv;
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

export const OCEAN_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform vec2 uGridMin;
  uniform vec2 uCenter;
  uniform float uExtent;
  uniform float uCellSize;
  uniform vec3 uFogColor;

  varying vec3 vWorldPos;
  varying vec2 vLocalUv;

  float gridLineAt(vec2 p, float cell) {
    vec2 g = abs(fract(p / cell) - 0.5);
    float edge = max(g.x, g.y);
    float fw = max(fwidth(edge), 0.002);
    return smoothstep(0.5 - fw * 1.8, 0.5, edge);
  }

  void main() {
    vec2 p = vWorldPos.xz;
    vec2 rel = p - uCenter;
    float r = length(rel) / max(uExtent, 0.001);

    vec3 col = mix(vec3(0.003, 0.008, 0.024), vec3(0.010, 0.030, 0.070), smoothstep(0.0, 0.85, r));

    // slow deep-water interference swell
    float swell = sin(r * 46.0 - uTime * 1.15) * 0.5 + 0.5;
    col += vec3(0.010, 0.048, 0.095) * swell * 0.30 * (1.0 - r);

    float minor = gridLineAt(p - uGridMin, max(uCellSize * 2.0, 0.5));
    float major = gridLineAt(p - uGridMin, max(uCellSize * 12.0, 1.0));
    float scan = exp(-pow((r - mod(uTime * 0.11, 1.30)) / 0.035, 2.0));

    col += vec3(0.04, 0.42, 0.62) * minor * 0.30;
    col += vec3(0.08, 0.72, 0.95) * major * 0.45;
    col += vec3(0.10, 0.85, 1.00) * scan * 0.22;

    // concentric telemetry rings around the city centroid
    float rings = sin(log(max(r, 0.04)) * 24.0 - uTime * 0.6) * 0.5 + 0.5;
    col += vec3(0.02, 0.22, 0.36) * rings * 0.10 * (1.0 - r);

    float dist = length(cameraPosition - vWorldPos);
    col = mix(col, uFogColor, smoothstep(220.0, 520.0, dist));

    float alpha = smoothstep(1.02, 0.42, r) * 0.92;
    gl_FragColor = vec4(max(col, vec3(0.0)), alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

// ---------------------------------------------------------------------------
// Tether beams (vertical lines connecting split strata)
// ---------------------------------------------------------------------------

export const TETHER_VERTEX_SHADER = /* glsl */ `
  attribute float aT;        // 0 at the bottom stratum, 1 at the top
  attribute vec3 aColor;

  varying float vT;
  varying vec3 vColor;

  void main() {
    vT = aT;
    vColor = aColor;
    gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0);
  }
`;

export const TETHER_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uOpacity;

  varying float vT;
  varying vec3 vColor;

  void main() {
    float ends = smoothstep(0.0, 0.10, vT) * (1.0 - smoothstep(0.90, 1.0, vT));
    float pulse = 0.55 + 0.45 * sin(vT * 26.0 - uTime * 6.0);
    float dashes = 0.55 + 0.45 * step(0.35, fract(vT * 18.0 + uTime * 0.9));
    float alpha = ends * uOpacity * (0.38 + 0.52 * pulse) * dashes;
    vec3 col = vColor * (1.15 + 0.85 * pulse);
    gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

// ---------------------------------------------------------------------------
// Shockwave rings & vertical energy beams
// ---------------------------------------------------------------------------

export const SHOCK_RING_VERTEX_SHADER = /* glsl */ `
  varying vec2 vRingUv;

  void main() {
    vRingUv = uv;
    gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0);
  }
`;

export const SHOCK_RING_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uSeed;
  uniform float uSpeed;
  uniform float uIntensity;
  uniform vec3 uColor;

  varying vec2 vRingUv;

  #define TAU 6.28318530718

  void main() {
    vec2 q = vRingUv * 2.0 - 1.0;
    float r = length(q);
    if (r > 1.0) discard;

    float rings = 0.0;
    for (int i = 0; i < 3; i++) {
      float phase = fract(uTime * uSpeed + uSeed + float(i) * 0.3333);
      float rad = phase * 0.94;
      float width = 0.018 + 0.040 * (1.0 - phase);
      rings += exp(-pow((r - rad) / width, 2.0)) * (1.0 - phase) * (1.0 - phase);
    }

    // rotating radar arc
    float ang = atan(q.y, q.x);
    float arc = smoothstep(0.72, 1.0, sin(ang * 1.0 - uTime * 1.6 + uSeed * TAU));
    rings += arc * smoothstep(0.30, 0.95, r) * 0.20;

    float core = exp(-r * 5.0) * 0.55;
    float rim = smoothstep(1.0, 0.86, r);
    float alpha = clamp((rings * 0.95 + core) * rim * uIntensity, 0.0, 1.0);

    vec3 col = uColor * (1.25 + rings * 2.0) + vec3(1.0) * rings * 0.22;
    gl_FragColor = vec4(col * alpha, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

export const SHOCK_BEAM_VERTEX_SHADER = /* glsl */ `
  varying vec2 vBeamUv;
  varying vec3 vBeamNormalW;
  varying vec3 vBeamWorldPos;

  void main() {
    vBeamUv = uv;
    vBeamNormalW = normalize(mat3(modelMatrix) * normal);
    vec4 world = modelMatrix * vec4(position, 1.0);
    vBeamWorldPos = world.xyz;
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

export const SHOCK_BEAM_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uIntensity;
  uniform vec3 uColor;

  varying vec2 vBeamUv;
  varying vec3 vBeamNormalW;
  varying vec3 vBeamWorldPos;

  void main() {
    float v = vBeamUv.y;
    float fade = smoothstep(0.0, 0.10, v) * (1.0 - smoothstep(0.70, 1.0, v));
    float bands = 0.55 + 0.45 * sin(v * 46.0 - uTime * 7.0);
    float dash = step(0.25, fract(v * 12.0 + uTime * 1.2));
    vec3 V = normalize(cameraPosition - vBeamWorldPos);
    float fres = 1.0 - abs(dot(normalize(vBeamNormalW), V));
    float body = 0.16 + 0.84 * pow(fres, 1.6);

    float alpha = fade * (0.20 + 0.80 * body) * bands * (0.55 + 0.45 * dash) * uIntensity;
    vec3 col = uColor * (1.15 + 0.75 * bands + 0.9 * body);
    gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

// ---------------------------------------------------------------------------
// Material factories
// ---------------------------------------------------------------------------

export interface TerrainMaterialOptions {
  /** World-space far fog colour (matches the scene background). */
  fogColor?: string;
  fogNear?: number;
  fogFar?: number;
  /** Initial contour frequency (isolines per world unit of elevation). */
  contourFreq?: number;
}

/**
 * Unified holographic rent-premium terrain material.
 * Expects geometry attributes: aValue, aPpos, aEdgeGlow, aBoro, aMask,
 * aYFrom, aYTo, aGradFrom, aGradTo.
 */
export function createTerrainMaterial(options: TerrainMaterialOptions = {}): ShaderMaterial {
  return new ShaderMaterial({
    name: 'TerrainHolographicMaterial',
    uniforms: {
      uTime: { value: 0 },
      uMorph: { value: 1 },
      uElevationScale: { value: 1 },
      uHoverCenter: { value: new Vector2(0, 0) },
      uHoverLift: { value: 0 },
      uShowUncertainty: { value: 0 },
      uWireframe: { value: 0 },
      uDim: { value: 0 },
      uContourFreq: { value: options.contourFreq ?? 2.4 },
      uScanCenter: { value: new Vector2(0, 0) },
      uGridMin: { value: new Vector2(-60, -60) },
      uCellSize: { value: 1 },
      uFogColor: { value: new Color(options.fogColor ?? '#050812') },
      uFogNear: { value: options.fogNear ?? 110 },
      uFogFar: { value: options.fogFar ?? 320 },
    },
    vertexShader: TERRAIN_VERTEX_SHADER,
    fragmentShader: TERRAIN_FRAGMENT_SHADER,
    transparent: false,
    depthTest: true,
    depthWrite: true,
    blending: NormalBlending,
    side: FrontSide,
  });
}

export interface StrataMaterialOptions {
  layerColor: string;
  layerEmissive: string;
  layerIndex: number;
  layerCount: number;
  fogColor?: string;
  fogNear?: number;
  fogFar?: number;
  contourFreq?: number;
  opacity?: number;
}

/**
 * Translucent holographic glass sheet material for one split stratum.
 * Expects geometry attributes: aRaw, aPpos, aEdgeGlow, aMask, aGrad.
 */
export function createStrataMaterial(options: StrataMaterialOptions): ShaderMaterial {
  const material = new ShaderMaterial({
    name: `StrataHolographicMaterial_${options.layerIndex}`,
    uniforms: {
      uTime: { value: 0 },
      uLayerColor: { value: new Color(options.layerColor) },
      uLayerEmissive: { value: new Color(options.layerEmissive || options.layerColor) },
      uLayerIndex: { value: options.layerIndex },
      uLayerCount: { value: Math.max(1, options.layerCount) },
      uSplitSep: { value: 0 },
      uElevationScale: { value: 1 },
      uPresence: { value: 0 },
      uOpacity: { value: options.opacity ?? 0.62 },
      uContourFreq: { value: options.contourFreq ?? 2.8 },
      uGridMin: { value: new Vector2(0, 0) },
      uCellSize: { value: 1 },
      uFogColor: { value: new Color(options.fogColor ?? '#050812') },
      uFogNear: { value: options.fogNear ?? 110 },
      uFogFar: { value: options.fogFar ?? 320 },
    },
    vertexShader: STRATA_VERTEX_SHADER,
    fragmentShader: STRATA_FRAGMENT_SHADER,
    transparent: true,
    depthTest: true,
    depthWrite: false,
    blending: NormalBlending,
    side: DoubleSide,
  });
  material.extensions.derivatives = true;
  return material;
}

export interface OceanMaterialOptions {
  gridMin: [number, number];
  center: [number, number];
  extent: number;
  cellSize: number;
  fogColor?: string;
}

/** Dark reflective bathymetric plane with a faint tactical coordinate grid. */
export function createOceanMaterial(options: OceanMaterialOptions): ShaderMaterial {
  return new ShaderMaterial({
    name: 'BathymetricOceanMaterial',
    uniforms: {
      uTime: { value: 0 },
      uGridMin: { value: new Vector2(options.gridMin[0], options.gridMin[1]) },
      uCenter: { value: new Vector2(options.center[0], options.center[1]) },
      uExtent: { value: options.extent },
      uCellSize: { value: options.cellSize },
      uFogColor: { value: new Color(options.fogColor ?? '#050812') },
    },
    vertexShader: OCEAN_VERTEX_SHADER,
    fragmentShader: OCEAN_FRAGMENT_SHADER,
    transparent: true,
    depthTest: true,
    depthWrite: false,
    blending: NormalBlending,
    side: DoubleSide,
  });
}

/** Vertical telemetry tether beam material (LineSegments). */
export function createTetherMaterial(fogColor = '#050812'): ShaderMaterial {
  const material = new ShaderMaterial({
    name: 'TetherBeamMaterial',
    uniforms: {
      uTime: { value: 0 },
      uOpacity: { value: 0 },
      uFogColor: { value: new Color(fogColor) },
    },
    vertexShader: TETHER_VERTEX_SHADER,
    fragmentShader: TETHER_FRAGMENT_SHADER,
    transparent: true,
    depthTest: true,
    depthWrite: false,
    blending: AdditiveBlending,
  });
  return material;
}

/** Expanding concentric shockwave ring disc. */
export function createShockRingMaterial(color: string, seed = 0): ShaderMaterial {
  return new ShaderMaterial({
    name: 'ShockwaveRingMaterial',
    uniforms: {
      uTime: { value: 0 },
      uSeed: { value: seed % 1 },
      uSpeed: { value: 0.42 },
      uIntensity: { value: 0 },
      uColor: { value: new Color(color) },
    },
    vertexShader: SHOCK_RING_VERTEX_SHADER,
    fragmentShader: SHOCK_RING_FRAGMENT_SHADER,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    blending: AdditiveBlending,
    side: DoubleSide,
  });
}

/** Vertical holographic energy beacon. */
export function createShockBeamMaterial(color: string): ShaderMaterial {
  return new ShaderMaterial({
    name: 'ShockwaveBeamMaterial',
    uniforms: {
      uTime: { value: 0 },
      uIntensity: { value: 0 },
      uColor: { value: new Color(color) },
    },
    vertexShader: SHOCK_BEAM_VERTEX_SHADER,
    fragmentShader: SHOCK_BEAM_FRAGMENT_SHADER,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    blending: AdditiveBlending,
    side: DoubleSide,
  });
}

/** Constant exported for callers that want the radar sweep period. */
export const RADAR_SWEEP_PERIOD = TAU;
