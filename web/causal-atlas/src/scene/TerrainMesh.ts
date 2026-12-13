// TerrainMesh.ts — the unified holographic rent-premium surface, the
// bathymetric tactical sea grid, the stratified split-surface pool and the
// vertical telemetry tether beams that tie the strata together.
//
// Everything here is driven from the shared MacroSurfaceData contract:
//   * gridRows x gridCols height fields, row-major, row 0 at minWz,
//   * boroMask > 0 means land,
//   * basePremiumGrid / baseRentGrid / svcGrids for the unified surface,
//   * splits[mode].layers[*].zValues for the stratified surfaces.
//
// The vertex shader owns the height morph (aYFrom -> aYTo with uMorph) so
// switching SVC metrics or elevation scale never rebuilds a buffer. CPU-side
// heights (sampleTerrainY / raycastPoint) apply the same morph and elevation
// scale, so buildings, overlays and picking stay glued to the surface.

import {
  AdditiveBlending,
  BufferAttribute,
  BufferGeometry,
  DynamicDrawUsage,
  Group,
  LineSegments,
  Mesh,
  PlaneGeometry,
  ShaderMaterial,
  Sphere,
  Vector2,
  Vector3,
  type Raycaster,
} from 'three';
import type {
  MacroSurfaceData,
  SplitLayerMeta,
  SplitMode,
  SvcMetricKey,
} from '../types/atlas';
import {
  createOceanMaterial,
  createStrataMaterial,
  createTetherMaterial,
  createTerrainMaterial,
} from './terrainShaders';

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/** The slice of SceneControlState that the terrain actually reacts to. */
export interface TerrainUpdateState {
  splitMode: SplitMode;
  splitSeparation: number;
  visibleSplitLayers: Record<string, boolean>;
  svcMetric: SvcMetricKey;
  showUncertainty: boolean;
  elevationScale: number;
  wireframeOverlay: boolean;
  hoveredWorldPos: [number, number] | null;
}

/** Result of a pointer-to-terrain query. */
export interface TerrainRaycastHit {
  wx: number;
  wz: number;
  hood: string;
  premiumPct: number;
  rentUsd: number;
}

// ---------------------------------------------------------------------------
// Constants / small helpers
// ---------------------------------------------------------------------------

export const OCEAN_LEVEL = -4.8;
const MAX_STRATA = 4;
const MORPH_SPEED = 3.4; // uMorph units per second
const TAU = Math.PI * 2;

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);
const smooth01 = (t: number): number => {
  const c = clamp01(t);
  return c * c * (3 - 2 * c);
};
const approach = (cur: number, target: number, rate: number, dt: number): number =>
  cur + (target - cur) * (1 - Math.exp(-rate * dt));

interface Stratum {
  layer: SplitLayerMeta;
  mesh: Mesh<BufferGeometry, ShaderMaterial>;
  material: ShaderMaterial;
  geometry: BufferGeometry;
}

interface Hub {
  x: number;
  z: number;
  count: number;
}

interface Vec2 {
  x: number;
  z: number;
}

interface SurfaceBuild {
  geometry: BufferGeometry;
  triGrid: Uint32Array;
  vertexCount: number;
}

// ---------------------------------------------------------------------------
// TerrainSystem
// ---------------------------------------------------------------------------

export class TerrainSystem {
  /** Scene graph root; add this to the renderer scene. */
  readonly group: Group = new Group();

  private readonly data: MacroSurfaceData;
  private readonly rows: number;
  private readonly cols: number;
  private readonly cellCount: number;

  private readonly minWx: number;
  private readonly maxWx: number;
  private readonly minWz: number;
  private readonly maxWz: number;
  private readonly spanX: number;
  private readonly spanZ: number;
  private readonly dx: number;
  private readonly dz: number;
  private readonly centerX: number;
  private readonly centerZ: number;
  private readonly cellSize: number;

  private readonly landValid: Uint8Array;
  private readonly boroGrid: Float32Array;

  // unified surface
  private readonly unifiedGeometry: BufferGeometry;
  private readonly unifiedMesh: Mesh<BufferGeometry, ShaderMaterial>;
  private readonly terrainMaterial: ShaderMaterial;
  private readonly triGrid: Uint32Array;

  private rawFrom: Float32Array;
  private rawTo: Float32Array;
  private gradFrom: Float32Array;
  private gradTo: Float32Array;
  private valueGrid: Float32Array;
  private pposGrid: Float32Array;
  private edgeGlow: Float32Array;
  private metric: SvcMetricKey = 'base_premium';

  private attrFrom!: Float32Array;
  private attrTo!: Float32Array;
  private attrGradFrom!: Float32Array;
  private attrGradTo!: Float32Array;
  private attrValue!: Float32Array;
  private attrPpos!: Float32Array;
  private attrEdge!: Float32Array;
  private attrBoro!: Float32Array;

  // animated state
  private morph = 1;
  private currentElevationScale = 1;
  private targetElevationScale = 1;
  private hoverLift = 0;
  private hoverLiftTarget = 0;
  private readonly hoverCenter = new Vector2(99999, 99999);
  private hoverWorld: [number, number] | null = null;
  private dimCurrent = 0;
  private elapsed = 0;

  // ocean
  private readonly oceanMesh: Mesh<PlaneGeometry, ShaderMaterial>;
  private readonly oceanMaterial: ShaderMaterial;

  // strata
  private strata: Stratum[] = [];
  private currentSplitMode: SplitMode = 'unified';
  private splitSep = 0;
  private targetSplitSep = 0;
  private strataPresence = 0;
  private strataPresenceTarget = 0;
  private layerVisibility: Record<string, boolean> = {};

  // tether beams
  private readonly beamMesh: LineSegments<BufferGeometry, ShaderMaterial>;
  private readonly beamMaterial: ShaderMaterial;
  private readonly beamGeometry: BufferGeometry;
  private readonly beamPositions: Float32Array;
  private readonly beamT: Float32Array;
  private readonly beamColors: Float32Array;
  private readonly hubs: Hub[];
  private beamOpacity = 0;

  private disposed = false;

  constructor(data: MacroSurfaceData) {
    this.data = data;
    this.rows = Math.max(2, Math.floor(data.meta.gridRows));
    this.cols = Math.max(2, Math.floor(data.meta.gridCols));
    this.cellCount = this.rows * this.cols;

    this.minWx = data.meta.minWx;
    this.maxWx = data.meta.maxWx;
    this.minWz = data.meta.minWz;
    this.maxWz = data.meta.maxWz;
    this.spanX = Math.max(1e-3, this.maxWx - this.minWx);
    this.spanZ = Math.max(1e-3, this.maxWz - this.minWz);
    this.dx = this.spanX / (this.cols - 1);
    this.dz = this.spanZ / (this.rows - 1);
    this.centerX = (this.minWx + this.maxWx) * 0.5;
    this.centerZ = (this.minWz + this.maxWz) * 0.5;
    this.cellSize = Math.max(0.25, (this.dx + this.dz) * 0.5);

    this.group.name = 'TerrainSystem';

    // land mask ------------------------------------------------------------
    this.landValid = new Uint8Array(this.cellCount);
    this.boroGrid = new Float32Array(this.cellCount);
    for (let i = 0; i < this.cellCount; i++) {
      const boro = data.boroMask[i] ?? 0;
      this.landValid[i] = boro > 0 ? 1 : 0;
      this.boroGrid[i] = boro;
    }

    // unified geometry -----------------------------------------------------
    const build = this.buildSurface((i) => this.landValid[i] === 1);
    this.unifiedGeometry = build.geometry;
    this.triGrid = build.triGrid;

    this.terrainMaterial = createTerrainMaterial({
      fogColor: '#050812',
      fogNear: Math.max(90, Math.max(this.spanX, this.spanZ) * 0.85),
      fogFar: Math.max(260, Math.max(this.spanX, this.spanZ) * 2.6),
    });
    this.terrainMaterial.uniforms.uGridMin.value = new Vector2(this.minWx, this.minWz);
    this.terrainMaterial.uniforms.uCellSize.value = this.cellSize;
    this.terrainMaterial.uniforms.uScanCenter.value = new Vector2(this.centerX, this.centerZ);

    this.unifiedMesh = new Mesh(this.unifiedGeometry, this.terrainMaterial);
    this.unifiedMesh.name = 'UnifiedRentPremiumSurface';
    this.unifiedMesh.renderOrder = 1;
    this.unifiedMesh.frustumCulled = false;
    this.group.add(this.unifiedMesh);

    // initial metric -------------------------------------------------------
    const init = this.computeMetric('base_premium');
    this.rawTo = init.raw;
    this.rawFrom = init.raw.slice();
    this.valueGrid = init.value;
    this.pposGrid = init.ppos;
    this.gradTo = this.computeGradients(this.rawTo, this.landValid);
    this.gradFrom = this.gradTo.slice();
    this.edgeGlow = this.computeEdgeGlow(this.landValid);
    this.createUnifiedAttributes();
    this.refreshUnifiedAttributes();

    // ocean ---------------------------------------------------------------
    const oceanExtent = Math.max(this.spanX, this.spanZ) * 1.9;
    const oceanGeo = new PlaneGeometry(oceanExtent, oceanExtent, 1, 1);
    oceanGeo.rotateX(-Math.PI / 2);
    this.oceanMaterial = createOceanMaterial({
      gridMin: [this.minWx, this.minWz],
      center: [this.centerX, this.centerZ],
      extent: oceanExtent * 0.5,
      cellSize: Math.max(1.5, this.cellSize * 2.0),
      fogColor: '#050812',
    });
    this.oceanMesh = new Mesh(oceanGeo, this.oceanMaterial);
    this.oceanMesh.name = 'BathymetricOceanGrid';
    this.oceanMesh.position.set(this.centerX, OCEAN_LEVEL, this.centerZ);
    this.oceanMesh.renderOrder = 0;
    this.oceanMesh.frustumCulled = false;
    this.group.add(this.oceanMesh);

    // tether beams --------------------------------------------------------
    this.hubs = this.findNeighborhoodHubs(10);
    const maxSegments = this.hubs.length + 1;
    this.beamPositions = new Float32Array(maxSegments * 2 * 3);
    this.beamT = new Float32Array(maxSegments * 2);
    this.beamColors = new Float32Array(maxSegments * 2 * 3);
    this.beamGeometry = new BufferGeometry();
    const posAttr = new BufferAttribute(this.beamPositions, 3);
    posAttr.setUsage(DynamicDrawUsage);
    const tAttr = new BufferAttribute(this.beamT, 1);
    tAttr.setUsage(DynamicDrawUsage);
    const cAttr = new BufferAttribute(this.beamColors, 3);
    cAttr.setUsage(DynamicDrawUsage);
    this.beamGeometry.setAttribute('position', posAttr);
    this.beamGeometry.setAttribute('aT', tAttr);
    this.beamGeometry.setAttribute('aColor', cAttr);
    this.beamGeometry.setDrawRange(0, 0);

    this.beamMaterial = createTetherMaterial('#050812');
    this.beamMesh = new LineSegments(this.beamGeometry, this.beamMaterial);
    this.beamMesh.name = 'StrataTetherBeams';
    this.beamMesh.renderOrder = 20;
    this.beamMesh.frustumCulled = false;
    this.beamMesh.visible = false;
    this.group.add(this.beamMesh);
  }

  // =========================================================================
  // Public API
  // =========================================================================

  /**
   * Bilinear height of the *currently displayed* unified surface at a world
   * XZ position, including the metric morph, elevation scale and hover lift.
   * Returns 0 over open water.
   */
  sampleTerrainY(wx: number, wz: number): number {
    const gx = clamp(((wx - this.minWx) / this.spanX) * (this.cols - 1), 0, this.cols - 1);
    const gz = clamp(((wz - this.minWz) / this.spanZ) * (this.rows - 1), 0, this.rows - 1);
    const c0 = Math.min(this.cols - 2, Math.floor(gx));
    const r0 = Math.min(this.rows - 2, Math.floor(gz));
    const c1 = c0 + 1;
    const r1 = r0 + 1;
    const fx = gx - c0;
    const fz = gz - r0;

    const m = smooth01(this.morph);
    const h00 = this.heightAt(r0 * this.cols + c0, m);
    const h10 = this.heightAt(r0 * this.cols + c1, m);
    const h01 = this.heightAt(r1 * this.cols + c0, m);
    const h11 = this.heightAt(r1 * this.cols + c1, m);

    const i00 = r0 * this.cols + c0;
    const i10 = r0 * this.cols + c1;
    const i01 = r1 * this.cols + c0;
    const i11 = r1 * this.cols + c1;

    const w00 = (1 - fx) * (1 - fz) * this.landValid[i00];
    const w10 = fx * (1 - fz) * this.landValid[i10];
    const w01 = (1 - fx) * fz * this.landValid[i01];
    const w11 = fx * fz * this.landValid[i11];
    const wSum = w00 + w10 + w01 + w11;
    if (wSum <= 1e-5) return 0;

    const raw = (h00 * w00 + h10 * w10 + h01 * w01 + h11 * w11) / wSum;
    let y = raw * this.currentElevationScale;

    if (this.hoverLift > 1e-4) {
      const hx = wx - this.hoverCenter.x;
      const hz = wz - this.hoverCenter.y;
      y += Math.exp(-(hx * hx + hz * hz) / 42) * this.hoverLift;
    }
    return y;
  }

  /** React to the global SceneControlState. Cheap unless a split mode changes. */
  updateState(params: TerrainUpdateState): void {
    if (this.disposed) return;

    // ---- split mode ------------------------------------------------------
    const nextMode = params.splitMode;
    if (nextMode !== this.currentSplitMode) {
      this.currentSplitMode = nextMode;
      this.rebuildStrata();
      this.strataPresence = 0;
      this.strataPresenceTarget = nextMode === 'unified' ? 0 : 1;
    }
    if (nextMode === 'unified') this.strataPresenceTarget = 0;

    this.targetSplitSep = clamp01(params.splitSeparation);
    this.layerVisibility = params.visibleSplitLayers ?? {};

    // ---- unified metric -------------------------------------------------
    if (params.svcMetric !== this.metric) {
      this.applyMetric(params.svcMetric);
    }

    // ---- scalar controls ------------------------------------------------
    this.targetElevationScale = clamp(params.elevationScale, 0.5, 2.5);
    this.terrainMaterial.uniforms.uShowUncertainty.value = params.showUncertainty ? 1 : 0;
    this.terrainMaterial.uniforms.uWireframe.value = params.wireframeOverlay ? 1 : 0;

    // ---- hover ----------------------------------------------------------
    if (params.hoveredWorldPos) {
      this.hoverWorld = [params.hoveredWorldPos[0], params.hoveredWorldPos[1]];
      this.hoverCenter.set(params.hoveredWorldPos[0], params.hoveredWorldPos[1]);
      this.hoverLiftTarget = 1.15;
    } else {
      this.hoverWorld = null;
      this.hoverLiftTarget = 0;
    }

    // apply visibility right away so a toggle feels instant
    this.syncStrataVisibility();
  }

  /** Advance every animation. Call once per frame. */
  tick(dt: number, elapsed: number): void {
    if (this.disposed) return;
    const step = clamp(dt, 0, 0.1);
    this.elapsed = elapsed;

    this.morph = Math.min(1, this.morph + step * MORPH_SPEED);
    this.currentElevationScale = approach(
      this.currentElevationScale,
      this.targetElevationScale,
      6.5,
      step,
    );
    this.splitSep = approach(this.splitSep, this.targetSplitSep, 5.0, step);
    this.strataPresence = approach(this.strataPresence, this.strataPresenceTarget, 4.2, step);
    this.hoverLift = approach(this.hoverLift, this.hoverLiftTarget, 9.0, step);
    const dimTarget = this.currentSplitMode === 'unified' ? 0 : 1;
    this.dimCurrent = approach(this.dimCurrent, dimTarget, 4.0, step);

    const tu = this.terrainMaterial.uniforms;
    tu.uTime.value = elapsed;
    tu.uMorph.value = this.morph;
    tu.uElevationScale.value = this.currentElevationScale;
    tu.uHoverCenter.value = this.hoverCenter;
    tu.uHoverLift.value = this.hoverLift;
    tu.uDim.value = this.dimCurrent;

    this.oceanMaterial.uniforms.uTime.value = elapsed;

    // strata live uniforms
    for (const stratum of this.strata) {
      const u = stratum.material.uniforms;
      u.uTime.value = elapsed;
      u.uSplitSep.value = this.splitSep;
      u.uElevationScale.value = this.currentElevationScale;
      u.uPresence.value = this.strataPresence;
    }
    this.syncStrataVisibility();

    // tether beams: only meaningful once the sheets actually separate
    const layerCount = this.strata.length;
    const beamsActive =
      this.currentSplitMode !== 'unified' &&
      layerCount >= 2 &&
      this.strataPresence > 0.02 &&
      this.splitSep > 0.02;

    this.beamOpacity = approach(this.beamOpacity, beamsActive ? 1 : 0, 6.0, step);
    this.beamMaterial.uniforms.uTime.value = elapsed;
    this.beamMaterial.uniforms.uOpacity.value = this.beamOpacity;

    if (this.beamOpacity < 0.005) {
      this.beamMesh.visible = false;
    } else {
      this.updateBeamSegments(layerCount);
      this.beamMesh.visible = true;
    }
  }

  /**
   * Analytic ray march against the displayed height field (the GPU displaces
   * vertices, so a mesh raycast would be wrong). Returns the first land hit.
   */
  raycastPoint(raycaster: Raycaster): TerrainRaycastHit | null {
    if (this.disposed) return null;
    const ray = raycaster.ray;
    const bounds = this.rayBoxRange(ray.origin, ray.direction);
    if (!bounds) return null;

    const [t0, t1] = bounds;
    const span = t1 - t0;
    if (span <= 0) return null;

    const steps = clamp(Math.ceil(span / 0.32), 64, 1600);
    const dt = span / steps;
    let prevT = t0;
    let prevX = ray.origin.x + ray.direction.x * t0;
    let prevZ = ray.origin.z + ray.direction.z * t0;
    let prevY = ray.origin.y + ray.direction.y * t0;
    let prevDiff = prevY - this.sampleTerrainY(prevX, prevZ);

    for (let i = 1; i <= steps; i++) {
      const t = t0 + dt * i;
      const x = ray.origin.x + ray.direction.x * t;
      const z = ray.origin.z + ray.direction.z * t;
      const y = ray.origin.y + ray.direction.y * t;
      const diff = y - this.sampleTerrainY(x, z);

      if (prevDiff > 0 && diff <= 0 && this.insideBounds(x, z)) {
        // refine the crossing
        let lo = prevT;
        let hi = t;
        let hitX = x;
        let hitZ = z;
        for (let k = 0; k < 16; k++) {
          const mid = (lo + hi) * 0.5;
          const mx = ray.origin.x + ray.direction.x * mid;
          const mz = ray.origin.z + ray.direction.z * mid;
          const my = ray.origin.y + ray.direction.y * mid;
          const md = my - this.sampleTerrainY(mx, mz);
          hitX = mx;
          hitZ = mz;
          if (md > 0) {
            lo = mid;
          } else {
            hi = mid;
          }
        }
        const cell = this.nearestCell(hitX, hitZ);
        if (cell >= 0 && this.landValid[cell] === 1) {
          const premium = this.data.basePremiumGrid[cell];
          const rent = this.data.baseRentGrid[cell];
          return {
            wx: hitX,
            wz: hitZ,
            hood: this.data.hoodGrid[cell] ?? '',
            premiumPct: premium == null ? 0 : premium,
            rentUsd: rent == null ? 0 : rent,
          };
        }
        // water crossing: keep marching toward land
      }

      prevT = t;
      prevDiff = diff;
      prevX = x;
      prevZ = z;
      prevY = y;
    }

    void prevX;
    void prevZ;
    void prevY;
    return null;
  }

  /** Release every GPU resource owned by the system. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    for (const stratum of this.strata) {
      this.group.remove(stratum.mesh);
      stratum.geometry.dispose();
      stratum.material.dispose();
    }
    this.strata = [];

    this.group.remove(this.unifiedMesh);
    this.unifiedGeometry.dispose();
    this.terrainMaterial.dispose();

    this.group.remove(this.oceanMesh);
    this.oceanMesh.geometry.dispose();
    this.oceanMaterial.dispose();

    this.group.remove(this.beamMesh);
    this.beamGeometry.dispose();
    this.beamMaterial.dispose();

    this.group.clear();
  }

  // =========================================================================
  // Surface construction
  // =========================================================================

  private xOf(c: number): number {
    return this.minWx + (c / (this.cols - 1)) * this.spanX;
  }

  private zOf(r: number): number {
    return this.minWz + (r / (this.rows - 1)) * this.spanZ;
  }

  private buildSurface(valid: (index: number) => boolean): SurfaceBuild {
    const { rows, cols } = this;
    let cellQuads = 0;
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const i00 = r * cols + c;
        if (
          valid(i00) &&
          valid(i00 + 1) &&
          valid(i00 + cols) &&
          valid(i00 + cols + 1)
        ) {
          cellQuads++;
        }
      }
    }

    const triGrid = new Uint32Array(cellQuads * 6);
    const vertexCount = cellQuads * 6;
    let w = 0;
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const i00 = r * cols + c;
        const i10 = i00 + cols;
        const i01 = i00 + 1;
        const i11 = i00 + cols + 1;
        if (!(valid(i00) && valid(i01) && valid(i10) && valid(i11))) continue;
        // CCW viewed from above: (a, c, b)
        triGrid[w++] = i00;
        triGrid[w++] = i10;
        triGrid[w++] = i01;
        // CCW viewed from above: (b, d, c)
        triGrid[w++] = i01;
        triGrid[w++] = i11;
        triGrid[w++] = i10;
      }
    }

    const positions = new Float32Array(vertexCount * 3);
    for (let k = 0; k < vertexCount; k++) {
      const gi = triGrid[k];
      const r = Math.floor(gi / cols);
      const c = gi - r * cols;
      positions[k * 3] = this.xOf(c);
      positions[k * 3 + 1] = 0;
      positions[k * 3 + 2] = this.zOf(r);
    }

    const geometry = new BufferGeometry();
    const posAttr = new BufferAttribute(positions, 3);
    posAttr.setUsage(DynamicDrawUsage);
    geometry.setAttribute('position', posAttr);
    geometry.boundingSphere = new Sphere(
      new Vector3(this.centerX, 0, this.centerZ),
      Math.hypot(this.spanX, this.spanZ) * 0.5 + 40,
    );
    geometry.boundingBox = null;

    return { geometry, triGrid, vertexCount };
  }

  private createUnifiedAttributes(): void {
    const n = this.triGrid.length;
    this.attrFrom = new Float32Array(n);
    this.attrTo = new Float32Array(n);
    this.attrGradFrom = new Float32Array(n * 2);
    this.attrGradTo = new Float32Array(n * 2);
    this.attrValue = new Float32Array(n);
    this.attrPpos = new Float32Array(n);
    this.attrEdge = new Float32Array(n);
    this.attrBoro = new Float32Array(n);
    const mask = new Float32Array(n);
    mask.fill(1);

    const add = (name: string, arr: Float32Array, size: number): void => {
      const attr = new BufferAttribute(arr, size);
      attr.setUsage(DynamicDrawUsage);
      this.unifiedGeometry.setAttribute(name, attr);
    };
    add('aFrom', this.attrFrom, 1);
    add('aTo', this.attrTo, 1);
    add('aGradFrom', this.attrGradFrom, 2);
    add('aGradTo', this.attrGradTo, 2);
    add('aValue', this.attrValue, 1);
    add('aPpos', this.attrPpos, 1);
    add('aEdgeGlow', this.attrEdge, 1);
    add('aBoro', this.attrBoro, 1);
    this.unifiedGeometry.setAttribute('aMask', new BufferAttribute(mask, 1));
  }

  private refreshUnifiedAttributes(): void {
    const n = this.triGrid.length;
    for (let k = 0; k < n; k++) {
      const gi = this.triGrid[k];
      this.attrFrom[k] = this.rawFrom[gi];
      this.attrTo[k] = this.rawTo[gi];
      this.attrGradFrom[k * 2] = this.gradFrom[gi * 2];
      this.attrGradFrom[k * 2 + 1] = this.gradFrom[gi * 2 + 1];
      this.attrGradTo[k * 2] = this.gradTo[gi * 2];
      this.attrGradTo[k * 2 + 1] = this.gradTo[gi * 2 + 1];
      this.attrValue[k] = this.valueGrid[gi];
      this.attrPpos[k] = this.pposGrid[gi];
      this.attrEdge[k] = this.edgeGlow[gi];
      this.attrBoro[k] = this.boroGrid[gi];
    }
    this.markAttribute('aFrom');
    this.markAttribute('aTo');
    this.markAttribute('aGradFrom');
    this.markAttribute('aGradTo');
    this.markAttribute('aValue');
    this.markAttribute('aPpos');
    this.markAttribute('aEdgeGlow');
    this.markAttribute('aBoro');
  }

  private markAttribute(name: string): void {
    const attr = this.unifiedGeometry.getAttribute(name);
    if (attr instanceof BufferAttribute) attr.needsUpdate = true;
  }

  // =========================================================================
  // Metric state
  // =========================================================================

  private computeMetric(metric: SvcMetricKey): {
    raw: Float32Array;
    value: Float32Array;
    ppos: Float32Array;
  } {
    const n = this.cellCount;
    const raw = new Float32Array(n);
    const value = new Float32Array(n);
    const ppos = new Float32Array(n);
    ppos.fill(1);

    if (metric === 'base_premium') {
      const premiums = this.data.basePremiumGrid;
      for (let i = 0; i < n; i++) {
        if (this.landValid[i] === 0) continue;
        const p = premiums[i];
        if (p == null || !Number.isFinite(p)) continue;
        raw[i] = p / 10;
        value[i] = clamp01((p + 40) / 110);
        ppos[i] = 1;
      }
      return { raw, value, ppos };
    }

    const grid = this.data.svcGrids[metric];
    if (!grid) return { raw, value, ppos };
    const minVal = Number.isFinite(grid.minVal) ? grid.minVal : 0;
    const maxVal = Number.isFinite(grid.maxVal) ? grid.maxVal : 1;
    const span = Math.abs(maxVal - minVal) < 1e-9 ? 1 : maxVal - minVal;
    for (let i = 0; i < n; i++) {
      if (this.landValid[i] === 0) continue;
      const v = grid.values[i];
      if (v == null || !Number.isFinite(v)) continue;
      const norm = clamp01((v - minVal) / span);
      // normalize every SVC surface into a shared [-3, +7] elevation band
      raw[i] = -3 + norm * 10;
      value[i] = norm;
      const pp = grid.ppos[i];
      ppos[i] = pp == null || !Number.isFinite(pp) ? 1 : clamp01(pp);
    }
    return { raw, value, ppos };
  }

  private applyMetric(metric: SvcMetricKey): void {
    // Bake the currently displayed (possibly mid-morph) surface into `from`
    // so a metric switch launched during another tween is seamless.
    const m = smooth01(this.morph);
    for (let i = 0; i < this.cellCount; i++) {
      this.rawFrom[i] = this.rawFrom[i] + (this.rawTo[i] - this.rawFrom[i]) * m;
      this.gradFrom[i * 2] =
        this.gradFrom[i * 2] + (this.gradTo[i * 2] - this.gradFrom[i * 2]) * m;
      this.gradFrom[i * 2 + 1] =
        this.gradFrom[i * 2 + 1] + (this.gradTo[i * 2 + 1] - this.gradFrom[i * 2 + 1]) * m;
    }

    const next = this.computeMetric(metric);
    this.rawTo = next.raw;
    this.valueGrid = next.value;
    this.pposGrid = next.ppos;
    this.gradTo = this.computeGradients(this.rawTo, this.landValid);
    this.metric = metric;
    this.morph = 0;
    this.terrainMaterial.uniforms.uMorph.value = 0;
    this.refreshUnifiedAttributes();
  }

  private computeGradients(raw: Float32Array, valid: Uint8Array): Float32Array {
    const grad = new Float32Array(this.cellCount * 2);
    const inv2dx = 1 / (2 * Math.max(this.dx, 1e-6));
    const inv2dz = 1 / (2 * Math.max(this.dz, 1e-6));
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const i = r * this.cols + c;
        if (valid[i] === 0) continue;
        const left = c > 0 && valid[i - 1] === 1 ? raw[i - 1] : raw[i];
        const right = c < this.cols - 1 && valid[i + 1] === 1 ? raw[i + 1] : raw[i];
        const up = r > 0 && valid[i - this.cols] === 1 ? raw[i - this.cols] : raw[i];
        const down =
          r < this.rows - 1 && valid[i + this.cols] === 1 ? raw[i + this.cols] : raw[i];
        grad[i * 2] = clamp((right - left) * inv2dx, -4.5, 4.5);
        grad[i * 2 + 1] = clamp((down - up) * inv2dz, -4.5, 4.5);
      }
    }
    return grad;
  }

  private computeEdgeGlow(valid: Uint8Array): Float32Array {
    const glow = new Float32Array(this.cellCount);
    const { rows, cols } = this;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        if (valid[i] === 0) continue;
        let found = 0;
        for (let d = 1; d <= 2 && found === 0; d++) {
          let water = false;
          for (let dr = -d; dr <= d && !water; dr++) {
            for (let dc = -d; dc <= d && !water; dc++) {
              if (Math.max(Math.abs(dr), Math.abs(dc)) !== d) continue;
              const nr = r + dr;
              const nc = c + dc;
              if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                water = true;
                break;
              }
              if (valid[nr * cols + nc] === 0) water = true;
            }
          }
          if (water) found = d;
        }
        glow[i] = found === 1 ? 1 : found === 2 ? 0.5 : 0;
      }
    }
    return glow;
  }

  private heightAt(index: number, morph: number): number {
    return this.rawFrom[index] + (this.rawTo[index] - this.rawFrom[index]) * morph;
  }

  private insideBounds(x: number, z: number): boolean {
    return x >= this.minWx && x <= this.maxWx && z >= this.minWz && z <= this.maxWz;
  }

  private nearestCell(x: number, z: number): number {
    const c = Math.round(((x - this.minWx) / this.spanX) * (this.cols - 1));
    const r = Math.round(((z - this.minWz) / this.spanZ) * (this.rows - 1));
    if (c < 0 || c >= this.cols || r < 0 || r >= this.rows) return -1;
    return r * this.cols + c;
  }

  private rayBoxRange(
    origin: Vector3,
    dir: Vector3,
  ): [number, number] | null {
    const min: [number, number, number] = [this.minWx, -12, this.minWz];
    const max: [number, number, number] = [this.maxWx, 26, this.maxWz];
    const o = [origin.x, origin.y, origin.z];
    const d = [dir.x, dir.y, dir.z];
    let tMin = 0;
    let tMax = 900;
    for (let a = 0; a < 3; a++) {
      const da = d[a] as number;
      const oa = o[a] as number;
      if (Math.abs(da) < 1e-8) {
        if (oa < (min[a] as number) || oa > (max[a] as number)) return null;
        continue;
      }
      let t1 = ((min[a] as number) - oa) / da;
      let t2 = ((max[a] as number) - oa) / da;
      if (t1 > t2) {
        const tmp = t1;
        t1 = t2;
        t2 = tmp;
      }
      tMin = Math.max(tMin, t1);
      tMax = Math.min(tMax, t2);
      if (tMin > tMax) return null;
    }
    return [tMin, tMax];
  }

  // =========================================================================
  // Strata
  // =========================================================================

  private rebuildStrata(): void {
    for (const stratum of this.strata) {
      this.group.remove(stratum.mesh);
      stratum.geometry.dispose();
      stratum.material.dispose();
    }
    this.strata = [];

    if (this.currentSplitMode === 'unified') return;
    const split = this.data.splits[this.currentSplitMode];
    if (!split || !Array.isArray(split.layers)) return;

    const layerCount = Math.min(MAX_STRATA, split.layers.length);
    for (let i = 0; i < layerCount; i++) {
      const layer = split.layers[i];
      if (!layer) continue;

      const valid = new Uint8Array(this.cellCount);
      const raw = new Float32Array(this.cellCount);
      for (let j = 0; j < this.cellCount; j++) {
        const z = layer.zValues[j];
        if (this.landValid[j] === 1 && z != null && Number.isFinite(z)) {
          valid[j] = 1;
          raw[j] = z;
        }
      }

      const build = this.buildSurface((idx) => valid[idx] === 1);
      if (build.vertexCount === 0) {
        build.geometry.dispose();
        continue;
      }

      const grad = this.computeGradients(raw, valid);
      const edge = this.computeEdgeGlow(valid);

      const n = build.vertexCount;
      const aRaw = new Float32Array(n);
      const aGrad = new Float32Array(n * 2);
      const aEdge = new Float32Array(n);
      const aPpos = new Float32Array(n);
      aPpos.fill(1);
      for (let k = 0; k < n; k++) {
        const gi = build.triGrid[k];
        aRaw[k] = raw[gi];
        aGrad[k * 2] = grad[gi * 2];
        aGrad[k * 2 + 1] = grad[gi * 2 + 1];
        aEdge[k] = edge[gi];
      }

      build.geometry.setAttribute('aRaw', new BufferAttribute(aRaw, 1));
      build.geometry.setAttribute('aGrad', new BufferAttribute(aGrad, 2));
      build.geometry.setAttribute('aEdgeGlow', new BufferAttribute(aEdge, 1));
      build.geometry.setAttribute('aPpos', new BufferAttribute(aPpos, 1));
      const mask = new Float32Array(n);
      mask.fill(1);
      build.geometry.setAttribute('aMask', new BufferAttribute(mask, 1));

      const material = createStrataMaterial({
        layerColor: layer.color,
        layerEmissive: layer.emissive || layer.color,
        layerIndex: i,
        layerCount,
        fogColor: '#050812',
        fogNear: Math.max(90, Math.max(this.spanX, this.spanZ) * 0.85),
        fogFar: Math.max(280, Math.max(this.spanX, this.spanZ) * 2.9),
      });
      material.uniforms.uGridMin.value = new Vector2(this.minWx, this.minWz);
      material.uniforms.uCellSize.value = this.cellSize;
      material.uniforms.uPresence.value = 0;

      const mesh = new Mesh(build.geometry, material);
      mesh.name = `SplitStratum_${i}_${layer.id}`;
      mesh.renderOrder = 10 + i;
      mesh.frustumCulled = false;
      mesh.visible = false;
      this.group.add(mesh);

      this.strata.push({ layer, mesh, material, geometry: build.geometry });
    }
  }

  private syncStrataVisibility(): void {
    const show = this.strataPresence > 0.004 && this.currentSplitMode !== 'unified';
    for (const stratum of this.strata) {
      const flag = this.layerVisibility[stratum.layer.id];
      stratum.mesh.visible = show && flag !== false;
    }
  }

  // =========================================================================
  // Tether beams
  // =========================================================================

  private findNeighborhoodHubs(limit: number): Hub[] {
    const accumulator = new Map<string, { x: number; z: number; n: number }>();
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const i = r * this.cols + c;
        if (this.landValid[i] === 0) continue;
        const hood = this.data.hoodGrid[i];
        if (!hood) continue;
        const entry = accumulator.get(hood);
        if (entry) {
          entry.x += this.xOf(c);
          entry.z += this.zOf(r);
          entry.n += 1;
        } else {
          accumulator.set(hood, { x: this.xOf(c), z: this.zOf(r), n: 1 });
        }
      }
    }

    const hubs: Hub[] = [];
    accumulator.forEach((value, name) => {
      if (value.n < 2) return;
      hubs.push({ x: value.x / value.n, z: value.z / value.n, count: value.n });
      void name;
    });
    hubs.sort((a, b) => b.count - a.count);
    return hubs.slice(0, limit);
  }

  private updateBeamSegments(layerCount: number): void {
    const span = Math.max(0, layerCount - 1) * this.splitSep * 9.0;
    const bottom = -span * 0.5;
    const top = span * 0.5 + 1.5;
    const includeHover = this.hoverWorld != null && this.splitSep > 0.06;

    let seg = 0;
    const write = (segIndex: number, x: number, z: number, kind: 'hub' | 'hover'): void => {
      const p = segIndex * 6;
      this.beamPositions[p] = x;
      this.beamPositions[p + 1] = bottom;
      this.beamPositions[p + 2] = z;
      this.beamPositions[p + 3] = x;
      this.beamPositions[p + 4] = top;
      this.beamPositions[p + 5] = z;

      const t = segIndex * 2;
      this.beamT[t] = 0;
      this.beamT[t + 1] = 1;

      const cr = kind === 'hover' ? 1.0 : 0.12;
      const cg = kind === 'hover' ? 0.24 : 0.86;
      const cb = kind === 'hover' ? 0.86 : 1.0;
      const c = segIndex * 6;
      this.beamColors[c] = cr;
      this.beamColors[c + 1] = cg;
      this.beamColors[c + 2] = cb;
      this.beamColors[c + 3] = cr;
      this.beamColors[c + 4] = cg;
      this.beamColors[c + 5] = cb;
    };

    for (const hub of this.hubs) {
      // skip beams sitting outside the grid to avoid clutter at the frame edge
      if (!this.insideBounds(hub.x, hub.z)) continue;
      write(seg++, hub.x, hub.z, 'hub');
    }
    if (includeHover && this.hoverWorld) {
      write(seg++, this.hoverWorld[0], this.hoverWorld[1], 'hover');
    }

    this.beamGeometry.setDrawRange(0, seg * 2);
    const pos = this.beamGeometry.getAttribute('position');
    const tAttr = this.beamGeometry.getAttribute('aT');
    const cAttr = this.beamGeometry.getAttribute('aColor');
    if (pos instanceof BufferAttribute) pos.needsUpdate = true;
    if (tAttr instanceof BufferAttribute) tAttr.needsUpdate = true;
    if (cAttr instanceof BufferAttribute) cAttr.needsUpdate = true;
  }
}

/** Re-export the sweep period so scene code can sync its own accents. */
export { TAU as TERRAIN_SCAN_TAU };
