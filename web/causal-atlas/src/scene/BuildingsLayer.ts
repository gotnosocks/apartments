// 3D building layer for the NYC Causal Rent Atlas.
//
// Renders every sampled Manhattan / Brooklyn / Queens building as a single
// instanced prism (one draw call for 4,500+ towers). The prism height comes from
// the real height (ft) or floor count, the footprint from the building's scale,
// and the colour encodes the building's causal residual vs its neighborhood:
//
//   expensive_outlier  (>= +22%)  hyper-magenta
//   above_market       (+8..22%)  amber-gold
//   market             (-8..+8%)  cool steel
//   value              (-22..-8%) electric cyan
//   deep_value         (<= -22%)  bio-emerald
//
// Expensive outliers and deep value buildings additionally grow a glowing
// beacon spire and a top-cap so the tails of the residual distribution stand
// out from the skyline at a glance.
//
// Buildings sit exactly on the terrain surface through the sampleTerrainY
// callback using the same convention as TerrainMesh:
//   y = (premiumPct / 10) * elevationScale
//
// Semantic zoom: far away the layer is a quiet skyline; as the camera drops
// under ~32 world units the towers rise, sharpen and start to glow. When the
// split surfaces are peeled apart the skyline tucks down (unless the camera is
// close enough that buildings are the subject) so the strata stay readable.

import * as THREE from 'three';

import type {
  BuildingPoint,
  BuildingsDetailData,
  BuildingTierFilter,
} from '../types/atlas';

/** Residual tier -> base colour, matching the atlas palette. */
const TIER_COLORS: Record<BuildingPoint['tier'], string> = {
  expensive_outlier: '#ff2a85',
  above_market: '#fbbf24',
  market: '#3b6988',
  value: '#00f0ff',
  deep_value: '#10ff9c',
};

const HOVER_COLOR = '#00f0ff';
const SELECTED_COLOR = '#ff2a85';

const clamp01 = (value: number): number => (value < 0 ? 0 : value > 1 ? 1 : value);

/** Hermite smoothstep that also works with reversed edges (e.g. 50 -> 12). */
const smoothstep = (edge0: number, edge1: number, value: number): number => {
  if (edge0 === edge1) {
    return value < edge0 ? 0 : 1;
  }
  const t = clamp01((value - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
};

const IDENTITY_QUATERNION = new THREE.Quaternion();
const HIDDEN_MATRIX = new THREE.Matrix4().makeScale(0, 0, 0);

/** Scratch objects reused inside the render loop (never allocate per frame). */
const scratchPosition = new THREE.Vector3();
const scratchScale = new THREE.Vector3();
const scratchMatrix = new THREE.Matrix4();

interface BuildingRuntime {
  point: BuildingPoint;
  /** Terrain-anchored world position. */
  x: number;
  y: number;
  z: number;
  /** World-space prism footprint (0.18 .. 0.42). */
  footprint: number;
  /** Full-height world-space prism height. */
  height: number;
  /** Beacon spire height above the roof for tail-tier buildings (0 otherwise). */
  beaconHeight: number;
  /** Tier accent colour used by the body, cap and spire. */
  color: THREE.Color;
  /** Damped 0..1 reveal/zoom multiplier applied to the prism. */
  level: number;
  extreme: boolean;
}

const tierMatchesFilter = (point: BuildingPoint, filter: BuildingTierFilter): boolean => {
  switch (filter) {
    case 'expensive':
      return point.tier === 'expensive_outlier' || point.tier === 'above_market';
    case 'cheap':
      return point.tier === 'deep_value' || point.tier === 'value';
    case 'stabilized':
      return point.stabilized;
    case 'luxury':
      return point.doorman || (point.elevator && point.floors >= 6);
    case 'all':
    default:
      return true;
  }
};

const prismHeight = (point: BuildingPoint): number => {
  const floors = Number.isFinite(point.floors) && point.floors > 0 ? point.floors : 4;
  const heightFt =
    Number.isFinite(point.heightFt) && point.heightFt > 0
      ? point.heightFt
      : Math.max(12, floors * 10.4);
  return Math.max(0.32, Math.pow(heightFt / 30, 0.76) * 0.65);
};

const prismFootprint = (point: BuildingPoint): number => {
  const floors = Number.isFinite(point.floors) ? point.floors : 0;
  const listings = Number.isFinite(point.nListings) ? point.nListings : 0;
  const floorT = clamp01((floors - 3) / 32);
  const listingT = clamp01(listings / 10);
  return 0.18 + 0.16 * floorT + 0.08 * listingT;
};

/**
 * Animated holographic targeting ring + vertical light column used for the
 * hovered and selected building.
 */
class HaloIndicator {
  readonly group = new THREE.Group();

  private readonly ringGeometry: THREE.RingGeometry;
  private readonly outerRingGeometry: THREE.RingGeometry;
  private readonly columnGeometry: THREE.CylinderGeometry;
  private readonly ringMaterial: THREE.MeshBasicMaterial;
  private readonly outerRingMaterial: THREE.MeshBasicMaterial;
  private readonly columnMaterial: THREE.MeshBasicMaterial;
  private readonly ring: THREE.Mesh;
  private readonly outerRing: THREE.Mesh;
  private readonly column: THREE.Mesh;

  private strength = 0;

  constructor() {
    this.ringGeometry = new THREE.RingGeometry(0.74, 1, 64);
    this.ringGeometry.rotateX(-Math.PI / 2);
    this.outerRingGeometry = new THREE.RingGeometry(1.18, 1.24, 64);
    this.outerRingGeometry.rotateX(-Math.PI / 2);

    this.columnGeometry = new THREE.CylinderGeometry(1, 1, 1, 24, 1, true);
    this.columnGeometry.translate(0, 0.5, 0);

    this.ringMaterial = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.outerRingMaterial = this.ringMaterial.clone();
    this.columnMaterial = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    this.ring = new THREE.Mesh(this.ringGeometry, this.ringMaterial);
    this.ring.position.y = 0.035;
    this.outerRing = new THREE.Mesh(this.outerRingGeometry, this.outerRingMaterial);
    this.outerRing.position.y = 0.04;
    this.column = new THREE.Mesh(this.columnGeometry, this.columnMaterial);
    this.column.position.y = 0.01;

    this.group.add(this.ring, this.outerRing, this.column);
    this.group.visible = false;
    this.group.renderOrder = 8;
    this.group.name = 'building-halo';
  }

  update(
    dt: number,
    elapsed: number,
    active: boolean,
    x: number,
    y: number,
    z: number,
    radius: number,
    height: number,
    color: string,
  ): void {
    const target = active ? 1 : 0;
    const blend = 1 - Math.exp(-9 * Math.max(0, dt));
    this.strength += (target - this.strength) * blend;

    if (this.strength < 0.01) {
      this.group.visible = false;
      return;
    }

    this.group.visible = true;
    this.group.position.set(x, y, z);

    this.ringMaterial.color.set(color);
    this.outerRingMaterial.color.set(color);
    this.columnMaterial.color.set(color);

    const pulse = 0.5 + 0.5 * Math.sin(elapsed * 3.1);
    const spin = elapsed * 0.9;

    this.ring.rotation.y = spin;
    this.outerRing.rotation.y = -spin * 0.6;

    const ringScale = Math.max(0.12, radius) * (1 + 0.07 * pulse);
    this.ring.scale.setScalar(ringScale);
    this.outerRing.scale.setScalar(ringScale * (0.92 + 0.18 * pulse));

    const columnHeight = Math.max(0.12, height);
    this.column.scale.set(Math.max(0.12, radius) * 1.15, columnHeight, Math.max(0.12, radius) * 1.15);
    this.column.position.y = 0.01;

    this.ringMaterial.opacity = this.strength * (0.65 + 0.25 * pulse);
    this.outerRingMaterial.opacity = this.strength * (0.28 + 0.22 * (1 - pulse));
    this.columnMaterial.opacity = this.strength * (0.1 + 0.05 * pulse);
  }

  dispose(): void {
    this.ringGeometry.dispose();
    this.outerRingGeometry.dispose();
    this.columnGeometry.dispose();
    this.ringMaterial.dispose();
    this.outerRingMaterial.dispose();
    this.columnMaterial.dispose();
    this.group.clear();
  }
}

export class BuildingsLayer {
  /** Root group. Add this to the atlas scene once and never reparent. */
  readonly group: THREE.Group;

  private readonly sampleTerrainY: (wx: number, wz: number) => number;

  private readonly mesh: THREE.InstancedMesh;
  private readonly beaconMesh: THREE.InstancedMesh;
  private readonly capMesh: THREE.InstancedMesh;
  private readonly material: THREE.MeshStandardMaterial;
  private readonly beaconMaterial: THREE.MeshBasicMaterial;
  private readonly capMaterial: THREE.MeshBasicMaterial;

  private readonly runtime: BuildingRuntime[] = [];
  private readonly byId = new Map<string, BuildingRuntime>();
  private readonly extremeRuntime: BuildingRuntime[] = [];

  private readonly selectedHalo = new HaloIndicator();
  private readonly hoveredHalo = new HaloIndicator();

  private readonly geometry: THREE.BoxGeometry;
  private readonly beaconGeometry: THREE.CylinderGeometry;
  private readonly capGeometry: THREE.BoxGeometry;

  private visible = true;
  private filter: BuildingTierFilter = 'all';
  private splitActive = false;
  private selectedId: string | null = null;
  private hoveredId: string | null = null;
  private elevationScale = 1;
  private zoomRise = 0;
  private disposed = false;

  constructor(data: BuildingsDetailData, sampleTerrainY: (wx: number, wz: number) => number) {
    this.sampleTerrainY = sampleTerrainY;
    this.group = new THREE.Group();
    this.group.name = 'buildings-layer';

    const buildings = Array.isArray(data.buildings) ? data.buildings : [];

    // --- materialise the primitives -------------------------------------
    this.geometry = new THREE.BoxGeometry(1, 1, 1);
    // Bottom sits at y = 0, so scaling Y lifts the roof upward from the terrain.
    this.geometry.translate(0, 0.5, 0);

    this.material = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      metalness: 0.72,
      roughness: 0.3,
      emissive: new THREE.Color('#07131d'),
      emissiveIntensity: 0.16,
    });

    this.beaconGeometry = new THREE.CylinderGeometry(0.032, 0.075, 1, 4, 1, true);
    this.beaconGeometry.translate(0, 0.5, 0);
    this.beaconMaterial = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.85,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    this.capGeometry = new THREE.BoxGeometry(1, 0.055, 1);
    this.capGeometry.translate(0, 0.0275, 0);
    this.capMaterial = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    // --- build per-building runtime state -------------------------------
    for (let i = 0; i < buildings.length; i += 1) {
      const point = buildings[i];
      const sampledY = this.sampleTerrainY(point.wx, point.wz);
      const baseColor = new THREE.Color(TIER_COLORS[point.tier] ?? TIER_COLORS.market);

      const extreme = point.tier === 'expensive_outlier' || point.tier === 'deep_value';
      const runtime: BuildingRuntime = {
        point,
        x: Number.isFinite(point.wx) ? point.wx : 0,
        y: Number.isFinite(sampledY) ? sampledY : 0,
        z: Number.isFinite(point.wz) ? point.wz : 0,
        footprint: prismFootprint(point),
        height: prismHeight(point),
        beaconHeight: extreme
          ? 0.42 + 0.5 * clamp01(Math.abs(point.residualPct || 0) / 50)
          : 0,
        color: baseColor,
        level: 1,
        extreme,
      };

      this.runtime.push(runtime);
      if (point.id) {
        this.byId.set(point.id, runtime);
      }
      if (extreme) {
        this.extremeRuntime.push(runtime);
      }
    }

    // --- instanced meshes -----------------------------------------------
    this.mesh = new THREE.InstancedMesh(this.geometry, this.material, Math.max(1, this.runtime.length));
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.mesh.frustumCulled = false;
    this.mesh.name = 'buildings-prisms';

    for (let i = 0; i < this.runtime.length; i += 1) {
      this.mesh.setColorAt(i, this.runtime[i].color);
    }
    if (this.mesh.instanceColor) {
      this.mesh.instanceColor.needsUpdate = true;
    }

    this.beaconMesh = new THREE.InstancedMesh(
      this.beaconGeometry,
      this.beaconMaterial,
      Math.max(1, this.extremeRuntime.length),
    );
    this.beaconMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.beaconMesh.frustumCulled = false;
    this.beaconMesh.name = 'buildings-beacons';

    this.capMesh = new THREE.InstancedMesh(
      this.capGeometry,
      this.capMaterial,
      Math.max(1, this.extremeRuntime.length),
    );
    this.capMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.capMesh.frustumCulled = false;
    this.capMesh.name = 'buildings-beacon-caps';

    for (let i = 0; i < this.extremeRuntime.length; i += 1) {
      const color = this.extremeRuntime[i].color;
      this.beaconMesh.setColorAt(i, color);
      this.capMesh.setColorAt(i, color);
    }
    if (this.beaconMesh.instanceColor) {
      this.beaconMesh.instanceColor.needsUpdate = true;
    }
    if (this.capMesh.instanceColor) {
      this.capMesh.instanceColor.needsUpdate = true;
    }

    // Guard the 0-building / 0-tail edge case: hide the placeholder instance.
    if (this.runtime.length === 0) {
      this.mesh.setMatrixAt(0, HIDDEN_MATRIX);
      this.mesh.instanceMatrix.needsUpdate = true;
    }
    if (this.extremeRuntime.length === 0) {
      this.beaconMesh.setMatrixAt(0, HIDDEN_MATRIX);
      this.beaconMesh.instanceMatrix.needsUpdate = true;
      this.capMesh.setMatrixAt(0, HIDDEN_MATRIX);
      this.capMesh.instanceMatrix.needsUpdate = true;
    }

    this.writeMatrices();

    this.group.add(this.mesh, this.beaconMesh, this.capMesh, this.selectedHalo.group, this.hoveredHalo.group);
  }

  // ---------------------------------------------------------------------
  // Public API
  // ---------------------------------------------------------------------

  updateState(params: {
    visible: boolean;
    filter: BuildingTierFilter;
    elevationScale: number;
    splitActive: boolean;
    selectedId: string | null;
    hoveredId: string | null;
  }): void {
    if (this.disposed) {
      return;
    }

    const elevationChanged =
      Number.isFinite(params.elevationScale) && Math.abs(params.elevationScale - this.elevationScale) > 1e-4;

    this.visible = params.visible;
    this.filter = params.filter;
    this.splitActive = params.splitActive;
    this.selectedId = params.selectedId;
    this.hoveredId = params.hoveredId;

    if (elevationChanged) {
      this.elevationScale = params.elevationScale;
      this.reattachToTerrain();
    }

    // Force the next tick to re-evaluate every prism.
    this.group.visible = true;
  }

  tick(dt: number, elapsed: number, cameraDistance: number): void {
    if (this.disposed) {
      return;
    }

    const step = Math.min(Math.max(dt, 0), 0.1);

    // Zoom response: quiet skyline far away, dramatic rise up close.
    const zoomTarget = smoothstep(50, 12, cameraDistance);
    this.zoomRise += (zoomTarget - this.zoomRise) * (1 - Math.exp(-4 * step));

    // Split sheets are peeled apart: tuck the skyline down unless we are close.
    const splitFactor = this.splitActive
      ? 0.32 + 0.68 * smoothstep(46, 16, cameraDistance)
      : 1;
    const riseFactor = 0.7 + 0.62 * this.zoomRise;
    const globalScale = (this.visible ? 1 : 0) * riseFactor * splitFactor;

    const blend = 1 - Math.exp(-6.5 * step);
    const refreshTerrain = this.visible;
    let dirty = false;

    for (let i = 0; i < this.runtime.length; i += 1) {
      const building = this.runtime[i];

      // TerrainSystem eases its elevation scale on its own tick, so re-sample
      // the live surface every frame instead of only on updateState: towers
      // stay welded to the ground through elevation morphs and hover lifts.
      if (refreshTerrain) {
        const sampled = this.sampleTerrainY(building.x, building.z);
        const nextY = Number.isFinite(sampled) ? sampled : 0;
        if (Math.abs(nextY - building.y) > 1e-4) {
          building.y = nextY;
          dirty = true;
        }
      }

      const wanted =
        this.visible && tierMatchesFilter(building.point, this.filter) ? globalScale : 0;
      const previous = building.level;

      if (Math.abs(wanted - previous) < 1e-4) {
        building.level = wanted;
      } else {
        building.level = previous + (wanted - previous) * blend;
        if (Math.abs(building.level - wanted) < 0.002) {
          building.level = wanted;
        }
      }

      if (Math.abs(building.level - previous) > 1e-5) {
        dirty = true;
      }
    }

    if (dirty) {
      this.writeMatrices();
    }

    this.material.emissiveIntensity = 0.13 + 0.55 * this.zoomRise;

    // Beacon spires breathe so the tails of the distribution feel alive.
    const pulse = 0.5 + 0.5 * Math.sin(elapsed * 2.4);
    this.beaconMaterial.opacity = 0.42 + 0.38 * pulse;
    this.capMaterial.opacity = 0.5 + 0.3 * pulse;

    const selected = this.resolveHaloTarget(this.selectedId);
    const hovered = this.resolveHaloTarget(this.hoveredId);

    this.updateHalo(this.selectedHalo, selected, SELECTED_COLOR, step, elapsed);
    this.updateHalo(this.hoveredHalo, hovered && hovered !== selected ? hovered : null, HOVER_COLOR, step, elapsed);
  }

  raycast(raycaster: THREE.Raycaster): BuildingPoint | null {
    if (this.disposed || !this.visible || this.runtime.length === 0) {
      return null;
    }

    const hits = raycaster.intersectObject(this.mesh, false);
    for (let i = 0; i < hits.length; i += 1) {
      const instanceId = hits[i].instanceId;
      if (instanceId === undefined) {
        continue;
      }
      const building = this.runtime[instanceId];
      if (!building) {
        continue;
      }
      if (building.level < 0.08) {
        continue;
      }
      if (!tierMatchesFilter(building.point, this.filter)) {
        continue;
      }
      return building.point;
    }

    return null;
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;

    this.group.remove(this.mesh, this.beaconMesh, this.capMesh, this.selectedHalo.group, this.hoveredHalo.group);

    this.geometry.dispose();
    this.beaconGeometry.dispose();
    this.capGeometry.dispose();
    this.material.dispose();
    this.beaconMaterial.dispose();
    this.capMaterial.dispose();

    this.mesh.dispose();
    this.beaconMesh.dispose();
    this.capMesh.dispose();

    this.selectedHalo.dispose();
    this.hoveredHalo.dispose();

    this.runtime.length = 0;
    this.extremeRuntime.length = 0;
    this.byId.clear();
    this.group.clear();
  }

  // ---------------------------------------------------------------------
  // Internals
  // ---------------------------------------------------------------------

  private reattachToTerrain(): void {
    for (let i = 0; i < this.runtime.length; i += 1) {
      const building = this.runtime[i];
      const sampled = this.sampleTerrainY(building.x, building.z);
      building.y = Number.isFinite(sampled) ? sampled : 0;
    }
    this.writeMatrices();
  }

  private writeMatrices(): void {
    for (let i = 0; i < this.runtime.length; i += 1) {
      const building = this.runtime[i];
      const level = building.level;

      if (level <= 0.002) {
        this.mesh.setMatrixAt(i, HIDDEN_MATRIX);
        continue;
      }

      scratchPosition.set(building.x, building.y, building.z);
      scratchScale.set(
        building.footprint * level,
        building.height * level,
        building.footprint * level,
      );
      scratchMatrix.compose(scratchPosition, IDENTITY_QUATERNION, scratchScale);
      this.mesh.setMatrixAt(i, scratchMatrix);
    }

    this.mesh.instanceMatrix.needsUpdate = true;

    for (let k = 0; k < this.extremeRuntime.length; k += 1) {
      const building = this.extremeRuntime[k];
      const level = building.level;

      if (level <= 0.06) {
        this.beaconMesh.setMatrixAt(k, HIDDEN_MATRIX);
        this.capMesh.setMatrixAt(k, HIDDEN_MATRIX);
        continue;
      }

      const roofY = building.y + building.height * level;

      scratchPosition.set(building.x, roofY, building.z);
      scratchScale.set(1, building.beaconHeight * level, 1);
      scratchMatrix.compose(scratchPosition, IDENTITY_QUATERNION, scratchScale);
      this.beaconMesh.setMatrixAt(k, scratchMatrix);

      scratchPosition.set(building.x, roofY + 0.012, building.z);
      const capWidth = building.footprint * 1.4 * level;
      scratchScale.set(capWidth, 1, capWidth);
      scratchMatrix.compose(scratchPosition, IDENTITY_QUATERNION, scratchScale);
      this.capMesh.setMatrixAt(k, scratchMatrix);
    }

    this.beaconMesh.instanceMatrix.needsUpdate = true;
    this.capMesh.instanceMatrix.needsUpdate = true;
  }

  private resolveHaloTarget(id: string | null): BuildingRuntime | null {
    if (!id) {
      return null;
    }
    return this.byId.get(id) ?? null;
  }

  private updateHalo(
    halo: HaloIndicator,
    building: BuildingRuntime | null,
    color: string,
    dt: number,
    elapsed: number,
  ): void {
    if (!building || !this.visible) {
      halo.update(dt, elapsed, false, 0, 0, 0, 0, 0, color);
      return;
    }

    const radius = Math.max(0.16, building.footprint * 2.35);
    const height = Math.max(0.24, building.height * building.level + 0.22);
    halo.update(dt, elapsed, true, building.x, building.y, building.z, radius, height, color);
  }
}
