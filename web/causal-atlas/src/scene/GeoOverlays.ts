// Geospatial 3D overlays for the NYC Causal Rent Atlas.
//
// Three pieces live here, all parented to one group:
//
//  1. Glowing reference lines from MacroSurfaceData.overlays (Central Park and
//     Prospect Park holographic emerald borders, the Second Avenue Subway in
//     amber, the L-Train in neon purple, the 60th St congestion-pricing laser
//     boundary, school district borders) drawn as additive tubes that hover
//     just above the terrain surface.
//  2. An atmospheric data-particle starfield (cyan / magenta additive drift)
//     giving the hologram depth.
//  3. A floating orbital compass / telemetry ring around the city.
//
// The tube control points are sampled through sampleTerrainY, using the same
// elevation convention as TerrainMesh:
//   y = (premiumPct / 10) * elevationScale
// Because elevationScale changes what that callback returns, the geometries are
// rebuilt lazily (throttled) whenever the scale moves.

import * as THREE from 'three';

import type { GeoPolyline } from '../types/atlas';

const KIND_FALLBACK_COLOR: Record<GeoPolyline['kind'], string> = {
  subway: '#ffb648',
  boundary: '#ff2a6d',
  park: '#10ff9c',
  waterway: '#28c5ff',
  corridor: '#a855f7',
};

const PARTICLE_PALETTE = ['#22d3ff', '#00f0ff', '#ff2a85', '#8b5cf6', '#9bf6ff'];

const PARTICLE_COUNT = 900;
const PARTICLE_TOP = 27;
const PARTICLE_BOTTOM = 0.7;
const COMPASS_Y = 7.1;

const clamp = (value: number, min: number, max: number): number =>
  value < min ? min : value > max ? max : value;

const isHexColor = (value: unknown): value is string =>
  typeof value === 'string' && /^#([0-9a-f]{6}|[0-9a-f]{3})$/i.test(value);

const visibilityGlow = (opacity: number): boolean => opacity > 0.006;


/** Deterministic PRNG so the starfield is identical on every reload. */
const mulberry32 = (seed: number): (() => number) => {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), 1 | t);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};

/** Shock ids used by the UI map onto one or more overlay id fragments. */
const SHOCK_ALIASES: Record<string, string[]> = {
  sas_subway: ['sas', 'second_ave', '2nd_ave', 'secondave'],
  l_train: ['l_train', 'ltrain', 'l-train'],
  congestion_60th: ['congestion', '60th', '60_st', '60st', 'cbd'],
  school_borders: ['school', 'district'],
  fare_act: ['fare'],
  wfh_shift: ['wfh', 'work_from_home'],
  none: [],
};

const resolveOverlayColor = (polyline: GeoPolyline): THREE.Color => {
  const id = `${polyline.id ?? ''} ${polyline.name ?? ''}`.toLowerCase();

  if (id.includes('central_park') || id.includes('prospect_park') || polyline.kind === 'park') {
    return new THREE.Color('#10ff9c');
  }
  if (id.includes('sas') || id.includes('second_ave') || id.includes('2nd_ave')) {
    return new THREE.Color('#ffb648');
  }
  if (id.includes('l_train') || id.includes('ltrain') || id.includes('l-train')) {
    return new THREE.Color('#b45bff');
  }
  if (id.includes('congestion') || id.includes('60th')) {
    return new THREE.Color('#ff2a5f');
  }
  if (id.includes('school')) {
    return new THREE.Color('#ffc857');
  }
  if (isHexColor(polyline.color)) {
    return new THREE.Color(polyline.color);
  }
  return new THREE.Color(KIND_FALLBACK_COLOR[polyline.kind] ?? '#22d3ff');
};

const radiusForKind = (kind: GeoPolyline['kind']): number => {
  switch (kind) {
    case 'subway':
      return 0.17;
    case 'corridor':
      return 0.16;
    case 'boundary':
      return 0.14;
    case 'park':
      return 0.13;
    case 'waterway':
      return 0.11;
    default:
      return 0.13;
  }
};

const hoverForKind = (kind: GeoPolyline['kind']): number => {
  switch (kind) {
    case 'boundary':
      return 0.14;
    case 'subway':
    case 'corridor':
      return 0.12;
    case 'park':
      return 0.1;
    default:
      return 0.08;
  }
};

interface OverlayEntry {
  meta: GeoPolyline;
  baseColor: THREE.Color;
  radius: number;
  hover: number;
  closed: boolean;
  root: THREE.Group;
  core: THREE.Mesh<TubeGeometryType, THREE.MeshBasicMaterial>;
  glow: THREE.Mesh<TubeGeometryType, THREE.MeshBasicMaterial>;
  coreOpacity: number;
  glowOpacity: number;
}

type TubeGeometryType = THREE.TubeGeometry;

export class GeoOverlays {
  readonly group: THREE.Group;

  private readonly sampleTerrainY: (wx: number, wz: number) => number;
  private readonly entries: OverlayEntry[] = [];

  private highlightKey = 'all';

  private readonly particleGeometry: THREE.BufferGeometry;
  private readonly particleMaterial: THREE.PointsMaterial;
  private readonly particles: THREE.Points;
  private readonly particlePosition: THREE.BufferAttribute;
  private readonly particleBaseX: Float32Array;
  private readonly particleBaseY: Float32Array;
  private readonly particleBaseZ: Float32Array;
  private readonly particleSpeed: Float32Array;
  private readonly particlePhase: Float32Array;

  private readonly compass: THREE.Group;
  private readonly compassSpin: THREE.Group;
  private readonly compassCounterSpin: THREE.Group;
  private readonly compassGeometries: THREE.BufferGeometry[] = [];
  private readonly compassMaterials: THREE.Material[] = [];

  private builtScale = Number.NaN;
  private lastRebuildAt = -Infinity;
  private disposed = false;

  constructor(overlays: GeoPolyline[], sampleTerrainY: (wx: number, wz: number) => number) {
    this.sampleTerrainY = sampleTerrainY;
    this.group = new THREE.Group();
    this.group.name = 'geo-overlays';

    const list = Array.isArray(overlays) ? overlays : [];
    for (let i = 0; i < list.length; i += 1) {
      const entry = this.createOverlayEntry(list[i]);
      if (entry) {
        this.entries.push(entry);
        this.group.add(entry.root);
      }
    }

    // --- atmospheric particle starfield --------------------------------
    const rng = mulberry32(0x5eed1a3);
    const positions = new Float32Array(PARTICLE_COUNT * 3);
    const colors = new Float32Array(PARTICLE_COUNT * 3);
    this.particleBaseX = new Float32Array(PARTICLE_COUNT);
    this.particleBaseY = new Float32Array(PARTICLE_COUNT);
    this.particleBaseZ = new Float32Array(PARTICLE_COUNT);
    this.particleSpeed = new Float32Array(PARTICLE_COUNT);
    this.particlePhase = new Float32Array(PARTICLE_COUNT);

    const palette = PARTICLE_PALETTE.map((hex) => new THREE.Color(hex));
    const tint = new THREE.Color();

    for (let i = 0; i < PARTICLE_COUNT; i += 1) {
      const angle = rng() * Math.PI * 2;
      const radius = Math.sqrt(rng()) * 60;
      const x = Math.cos(angle) * radius;
      const z = Math.sin(angle) * radius;
      const y = PARTICLE_BOTTOM + rng() * (PARTICLE_TOP - PARTICLE_BOTTOM);

      this.particleBaseX[i] = x;
      this.particleBaseY[i] = y;
      this.particleBaseZ[i] = z;
      this.particleSpeed[i] = 0.35 + rng() * 1.1;
      this.particlePhase[i] = rng() * Math.PI * 2;

      positions[i * 3] = x;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = z;

      tint.copy(palette[Math.floor(rng() * palette.length) % palette.length]);
      tint.multiplyScalar(0.75 + rng() * 0.5);
      colors[i * 3] = tint.r;
      colors[i * 3 + 1] = tint.g;
      colors[i * 3 + 2] = tint.b;
    }

    this.particleGeometry = new THREE.BufferGeometry();
    this.particlePosition = new THREE.BufferAttribute(positions, 3);
    this.particlePosition.setUsage(THREE.DynamicDrawUsage);
    this.particleGeometry.setAttribute('position', this.particlePosition);
    this.particleGeometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    this.particleMaterial = new THREE.PointsMaterial({
      size: 0.28,
      sizeAttenuation: true,
      vertexColors: true,
      transparent: true,
      opacity: 0.62,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    this.particles = new THREE.Points(this.particleGeometry, this.particleMaterial);
    this.particles.frustumCulled = false;
    this.particles.name = 'geo-particle-field';
    this.group.add(this.particles);

    // --- orbital compass / telemetry ring ------------------------------
    this.compass = new THREE.Group();
    this.compass.name = 'geo-compass';
    this.compassSpin = new THREE.Group();
    this.compassCounterSpin = new THREE.Group();
    this.compass.add(this.compassSpin, this.compassCounterSpin);
    this.buildCompass(this.compassSpin, this.compassCounterSpin);
    this.compass.position.y = COMPASS_Y;
    this.group.add(this.compass);
  }

  // ---------------------------------------------------------------------
  // Public API
  // ---------------------------------------------------------------------

  /** Pass a ShockOverlayId ('sas_subway', 'l_train', ...) or 'all' / 'none'. */
  setHighlightKind(shockOrAll: string): void {
    const key = typeof shockOrAll === 'string' ? shockOrAll.trim().toLowerCase() : 'all';
    this.highlightKey = key === '' || key === 'none' || key === 'all' ? 'all' : key;
  }

  tick(dt: number, elapsed: number, elevationScale: number): void {
    if (this.disposed) {
      return;
    }

    const step = clamp(dt, 0, 0.1);
    const safeScale = Number.isFinite(elevationScale) ? elevationScale : 1;

    if (!Number.isFinite(this.builtScale)) {
      this.builtScale = safeScale;
    } else if (
      Math.abs(safeScale - this.builtScale) > 0.05 &&
      elapsed - this.lastRebuildAt > 0.1
    ) {
      this.rebuildTubeGeometries();
      this.builtScale = safeScale;
      this.lastRebuildAt = elapsed;
    }

    this.updateHighlights(step, elapsed);
    this.updateParticles(elapsed);
    this.updateCompass(elapsed);
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;

    for (const entry of this.entries) {
      entry.core.geometry.dispose();
      entry.glow.geometry.dispose();
      entry.core.material.dispose();
      entry.glow.material.dispose();
      entry.root.clear();
    }
    this.entries.length = 0;

    this.particleGeometry.dispose();
    this.particleMaterial.dispose();

    for (const geometry of this.compassGeometries) {
      geometry.dispose();
    }
    this.compassGeometries.length = 0;
    for (const material of this.compassMaterials) {
      material.dispose();
    }
    this.compassMaterials.length = 0;

    this.compass.clear();
    this.group.clear();
  }

  // ---------------------------------------------------------------------
  // Overlay construction
  // ---------------------------------------------------------------------

  private createOverlayEntry(polyline: GeoPolyline): OverlayEntry | null {
    if (!polyline || !Array.isArray(polyline.points)) {
      return null;
    }

    const cleanPoints = this.cleanPoints(polyline.points, hoverForKind(polyline.kind));
    if (cleanPoints.length < 2) {
      return null;
    }

    const closed = this.isClosed(polyline, cleanPoints);
    const curve = this.buildCurve(cleanPoints, closed);
    if (!curve) {
      return null;
    }

    const baseColor = resolveOverlayColor(polyline);
    const radius = radiusForKind(polyline.kind);
    const segments = clamp(cleanPoints.length * 10, 40, 420);

    const coreMaterial = new THREE.MeshBasicMaterial({
      color: baseColor.clone(),
      transparent: true,
      opacity: 0.78,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const glowMaterial = new THREE.MeshBasicMaterial({
      color: baseColor.clone(),
      transparent: true,
      opacity: 0.16,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    const coreGeometry = new THREE.TubeGeometry(curve, segments, radius, 6, closed);
    const glowGeometry = new THREE.TubeGeometry(
      curve,
      Math.max(32, Math.floor(segments / 2)),
      radius * 3.4,
      6,
      closed,
    );

    const core = new THREE.Mesh(coreGeometry, coreMaterial);
    const glow = new THREE.Mesh(glowGeometry, glowMaterial);
    core.renderOrder = 4;
    glow.renderOrder = 3;
    core.name = `overlay-${polyline.id}`;
    glow.name = `overlay-glow-${polyline.id}`;

    const root = new THREE.Group();
    root.name = `overlay-group-${polyline.id}`;
    root.add(glow, core);

    return {
      meta: polyline,
      baseColor,
      radius,
      hover: hoverForKind(polyline.kind),
      closed,
      root,
      core,
      glow,
      coreOpacity: 0.78,
      glowOpacity: 0.16,
    };
  }

  private cleanPoints(points: [number, number][], hover: number): THREE.Vector3[] {
    const result: THREE.Vector3[] = [];
    const offset = Number.isFinite(hover) ? hover : 0.1;

    for (let i = 0; i < points.length; i += 1) {
      const pair = points[i];
      if (!pair || !Number.isFinite(pair[0]) || !Number.isFinite(pair[1])) {
        continue;
      }
      const x = pair[0];
      const z = pair[1];
      const terrain = this.sampleTerrainY(x, z);
      const y = (Number.isFinite(terrain) ? terrain : 0) + offset;

      if (result.length > 0) {
        const last = result[result.length - 1];
        if (Math.abs(last.x - x) < 1e-3 && Math.abs(last.z - z) < 1e-3) {
          continue;
        }
      }
      result.push(new THREE.Vector3(x, y, z));
    }

    return result;
  }

  private isClosed(polyline: GeoPolyline, points: THREE.Vector3[]): boolean {
    if (polyline.kind !== 'park') {
      return false;
    }
    const first = points[0];
    const last = points[points.length - 1];
    return first.distanceTo(last) < 1.5;
  }

  private buildCurve(
    points: THREE.Vector3[],
    closed: boolean,
  ): THREE.CatmullRomCurve3 | null {
    const control = closed ? points.slice(0, -1) : points;
    if (control.length < 2) {
      return null;
    }
    return new THREE.CatmullRomCurve3(control, closed, 'catmullrom', 0.3);
  }

  private rebuildTubeGeometries(): void {
    for (const entry of this.entries) {
      const points = this.cleanPoints(entry.meta.points, entry.hover);
      if (points.length < 2) {
        continue;
      }

      const closed = this.isClosed(entry.meta, points);
      if (closed !== entry.closed) {
        entry.closed = closed;
      }

      const curve = this.buildCurve(points, entry.closed);
      if (!curve) {
        continue;
      }

      const segments = clamp(points.length * 10, 40, 420);

      entry.core.geometry.dispose();
      entry.core.geometry = new THREE.TubeGeometry(curve, segments, entry.radius, 6, entry.closed);

      entry.glow.geometry.dispose();
      entry.glow.geometry = new THREE.TubeGeometry(
        curve,
        Math.max(32, Math.floor(segments / 2)),
        entry.radius * 3.4,
        6,
        entry.closed,
      );
    }
  }

  // ---------------------------------------------------------------------
  // Per-frame updates
  // ---------------------------------------------------------------------

  private matchesHighlight(entry: OverlayEntry): boolean {
    if (this.highlightKey === 'all') {
      return true;
    }

    const id = `${entry.meta.id ?? ''} ${entry.meta.name ?? ''}`.toLowerCase();
    const fragments = SHOCK_ALIASES[this.highlightKey] ?? [this.highlightKey.replace(/[-\s]/g, '_')];

    if (id.includes(this.highlightKey)) {
      return true;
    }
    for (const fragment of fragments) {
      if (fragment.length > 1 && id.includes(fragment)) {
        return true;
      }
    }
    return false;
  }

  private updateHighlights(dt: number, elapsed: number): void {
    const highlightAll = this.highlightKey === 'all';
    const pulse = 0.5 + 0.5 * Math.sin(elapsed * 2.2);
    const blend = 1 - Math.exp(-5 * dt);

    for (const entry of this.entries) {
      const matched = highlightAll ? false : this.matchesHighlight(entry);

      const targetCore = highlightAll ? 0.76 : matched ? 0.92 + 0.22 * pulse : 0.1;
      const targetGlow = highlightAll ? 0.15 : matched ? 0.28 + 0.2 * pulse : 0.015;

      entry.coreOpacity += (targetCore - entry.coreOpacity) * blend;
      entry.glowOpacity += (targetGlow - entry.glowOpacity) * blend;

      entry.core.material.opacity = entry.coreOpacity;
      entry.glow.material.opacity = entry.glowOpacity;

      const brightness = highlightAll ? 1 : matched ? 1.05 + 0.35 * pulse : 0.9;
      entry.core.material.color.copy(entry.baseColor).multiplyScalar(brightness);
      entry.glow.material.color.copy(entry.baseColor).multiplyScalar(brightness);

      const visible = entry.coreOpacity > 0.012;
      entry.core.visible = visible;
      entry.glow.visible = visibilityGlow(entry.glowOpacity);
    }
  }

  private updateParticles(elapsed: number): void {
    const position = this.particlePosition;

    for (let i = 0; i < PARTICLE_COUNT; i += 1) {
      const phase = this.particlePhase[i];
      const drift = this.particleBaseY[i] + elapsed * this.particleSpeed[i];
      const span = PARTICLE_TOP - PARTICLE_BOTTOM;
      const y = PARTICLE_BOTTOM + (drift % span);

      position.setXYZ(
        i,
        this.particleBaseX[i] + Math.sin(elapsed * 0.09 + phase) * 1.7,
        y,
        this.particleBaseZ[i] + Math.cos(elapsed * 0.07 + phase * 1.37) * 1.7,
      );
    }

    position.needsUpdate = true;
  }

  private updateCompass(elapsed: number): void {
    this.compassSpin.rotation.y = elapsed * 0.035;
    this.compassCounterSpin.rotation.y = -elapsed * 0.055;
    this.compass.position.y = COMPASS_Y + Math.sin(elapsed * 0.38) * 0.16;
  }

  // ---------------------------------------------------------------------
  // Compass geometry
  // ---------------------------------------------------------------------

  private buildCompass(spin: THREE.Group, counterSpin: THREE.Group): void {
    const y = 0;

    const ringMaterial = new THREE.MeshBasicMaterial({
      color: '#20d7ff',
      transparent: true,
      opacity: 0.16,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const outerRingGeometry = new THREE.RingGeometry(50.1, 50.75, 192);
    outerRingGeometry.rotateX(-Math.PI / 2);
    const outerRing = new THREE.Mesh(outerRingGeometry, ringMaterial);
    outerRing.position.y = y;
    outerRing.renderOrder = 2;
    spin.add(outerRing);
    this.compassGeometries.push(outerRingGeometry);
    this.compassMaterials.push(ringMaterial);

    // Tick marks: long every 30 degrees, short every 5 degrees.
    const tickPositions: number[] = [];
    for (let deg = 0; deg < 360; deg += 5) {
      const major = deg % 30 === 0;
      const inner = 50.75;
      const outer = major ? 52.5 : 51.25;
      const angle = (deg * Math.PI) / 180;
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);
      tickPositions.push(cos * inner, y, sin * inner, cos * outer, y, sin * outer);
    }
    const tickGeometry = new THREE.BufferGeometry();
    tickGeometry.setAttribute('position', new THREE.Float32BufferAttribute(tickPositions, 3));
    const tickMaterial = new THREE.LineBasicMaterial({
      color: '#3fe4ff',
      transparent: true,
      opacity: 0.3,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const ticks = new THREE.LineSegments(tickGeometry, tickMaterial);
    ticks.renderOrder = 2;
    spin.add(ticks);
    this.compassGeometries.push(tickGeometry);
    this.compassMaterials.push(tickMaterial);

    // Counter-rotating dashed telemetry track.
    const dashPositions: number[] = [];
    const dashRadius = 44;
    const dashCount = 84;
    for (let i = 0; i < dashCount; i += 1) {
      const start = (i / dashCount) * Math.PI * 2;
      const end = start + (Math.PI * 2) / dashCount / 2.2;
      dashPositions.push(
        Math.cos(start) * dashRadius,
        y,
        Math.sin(start) * dashRadius,
        Math.cos(end) * dashRadius,
        y,
        Math.sin(end) * dashRadius,
      );
    }
    const dashGeometry = new THREE.BufferGeometry();
    dashGeometry.setAttribute('position', new THREE.Float32BufferAttribute(dashPositions, 3));
    const dashMaterial = new THREE.LineBasicMaterial({
      color: '#ff5cae',
      transparent: true,
      opacity: 0.22,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const dashes = new THREE.LineSegments(dashGeometry, dashMaterial);
    dashes.renderOrder = 2;
    counterSpin.add(dashes);
    this.compassGeometries.push(dashGeometry);
    this.compassMaterials.push(dashMaterial);

    // Four cardinal anchor dots.
    const cardinalPositions: number[] = [];
    const cardinals: [number, number][] = [
      [0, -1],
      [1, 0],
      [0, 1],
      [-1, 0],
    ];
    for (const [cx, cz] of cardinals) {
      const r = 52.9;
      const angle = Math.atan2(cz, cx);
      cardinalPositions.push(
        Math.cos(angle) * r - 0.35,
        y,
        Math.sin(angle) * r,
        Math.cos(angle) * r + 0.35,
        y,
        Math.sin(angle) * r,
      );
    }
    const cardinalGeometry = new THREE.BufferGeometry();
    cardinalGeometry.setAttribute('position', new THREE.Float32BufferAttribute(cardinalPositions, 3));
    const cardinalMaterial = new THREE.LineBasicMaterial({
      color: '#9bf6ff',
      transparent: true,
      opacity: 0.5,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const cardinalMarks = new THREE.LineSegments(cardinalGeometry, cardinalMaterial);
    cardinalMarks.renderOrder = 2;
    counterSpin.add(cardinalMarks);
    this.compassGeometries.push(cardinalGeometry);
    this.compassMaterials.push(cardinalMaterial);
  }
}
