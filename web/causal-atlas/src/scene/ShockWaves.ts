// ShockWaves.ts — animated holographic shockwave epi centres for the causal
// overlays (Fare Act, SAS subway, L-train, 60th St congestion pricing, school
// borders, WFH shift).
//
// Each ShockMarker becomes a small scene group:
//   * two concentric ring discs whose GLSL shader emits three expanding pulses
//     plus a rotating radar arc,
//   * a vertical energy beacon whose shader streams dashes upward,
//   * a soft epicentre core.
//
// Only the markers belonging to the active ShockOverlayId are shown, and their
// visibility/intensity is eased so switching overlays dissolves instead of
// popping. Everything is additive and depth-test-free: the overlay reads as a
// hologram projected over the terrain rather than a solid prop.

import {
  CylinderGeometry,
  Group,
  Mesh,
  PlaneGeometry,
  ShaderMaterial,
} from 'three';
import type { ShockMarker, ShockOverlayId } from '../types/atlas';
import { createShockBeamMaterial, createShockRingMaterial } from './terrainShaders';

interface MarkerVisual {
  marker: ShockMarker;
  root: Group;
  discs: Mesh<PlaneGeometry, ShaderMaterial>[];
  beam: Mesh<CylinderGeometry, ShaderMaterial>;
  beamMaterial: ShaderMaterial;
  discMaterials: ShaderMaterial[];
  /** Beam height in world units (also used to place the shaft). */
  beamHeight: number;
  intensity: number;
  target: number;
  phase: number;
}

const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);
const approach = (cur: number, target: number, rate: number, dt: number): number =>
  cur + (target - cur) * (1 - Math.exp(-rate * dt));

export class ShockWaveSystem {
  /** Scene graph root; add this to the renderer scene. */
  readonly group: Group = new Group();

  private readonly visuals: MarkerVisual[] = [];
  private readonly ringGeometry: PlaneGeometry;
  private readonly beamGeometry: CylinderGeometry;
  private activeShock: ShockOverlayId = 'none';
  private surfaceHeight: ((wx: number, wz: number) => number) | null = null;
  private disposed = false;

  constructor(markers: ShockMarker[]) {
    this.group.name = 'ShockWaveSystem';

    // Shared unit geometries: discs are 2x2 planes (radius 1 in the shader),
    // beams are unit-height open cylinders scaled per marker.
    this.ringGeometry = new PlaneGeometry(2, 2, 1, 1);
    this.ringGeometry.rotateX(-Math.PI / 2);
    this.beamGeometry = new CylinderGeometry(0.34, 0.86, 1, 12, 1, true);
    this.beamGeometry.translate(0, 0.5, 0);

    markers.forEach((marker, index) => this.buildMarker(marker, index));
    this.setActiveShock('none');
  }

  /**
   * Optional: give the system the terrain sampler so rings and beacons sit on
   * the displayed surface instead of the world origin. Typically:
   *   shock.setSurfaceHeightResolver((wx, wz) => terrain.sampleTerrainY(wx, wz));
   */
  setSurfaceHeightResolver(resolver: ((wx: number, wz: number) => number) | null): void {
    this.surfaceHeight = resolver;
  }

  /** Currently selected overlay id. */
  get activeShockId(): ShockOverlayId {
    return this.activeShock;
  }

  /** Show the markers belonging to `shock`; pass 'none' to hide everything. */
  setActiveShock(shock: ShockOverlayId): void {
    this.activeShock = shock;
    for (const visual of this.visuals) {
      visual.target = shock !== 'none' && visual.marker.id === shock ? 1 : 0;
    }
  }

  /** Advance every pulse. Call once per frame with elapsed seconds. */
  tick(dt: number, elapsed: number): void {
    if (this.disposed) return;
    const step = clamp(dt, 0, 0.1);

    for (const visual of this.visuals) {
      const rate = visual.target > visual.intensity ? 6.0 : 3.4;
      visual.intensity = approach(visual.intensity, visual.target, rate, step);
      const visible = visual.intensity > 0.004;
      visual.root.visible = visible;
      if (!visible) continue;

      const baseY = this.surfaceHeight
        ? this.surfaceHeight(visual.marker.wx, visual.marker.wz)
        : 0;
      visual.root.position.set(visual.marker.wx, baseY + 0.45, visual.marker.wz);

      const breath = 1 + 0.025 * Math.sin(elapsed * 1.7 + visual.phase * 6.283);
      const radius = Math.max(1.5, visual.marker.radiusWorld);

      const [primary, halo] = visual.discs;
      if (primary) {
        primary.scale.setScalar(radius * breath);
        const u = primary.material.uniforms;
        u.uTime.value = elapsed;
        u.uIntensity.value = visual.intensity;
      }
      if (halo) {
        halo.scale.setScalar(radius * 1.45 * (2 - breath));
        const u = halo.material.uniforms;
        u.uTime.value = elapsed;
        // the halo breathes more slowly and stays dimmer than the primary
        u.uIntensity.value = visual.intensity * (0.55 + 0.15 * Math.sin(elapsed * 0.9 + visual.phase));
      }

      visual.beam.scale.y = visual.beamHeight;
      const bu = visual.beamMaterial.uniforms;
      bu.uTime.value = elapsed;
      bu.uIntensity.value = visual.intensity * 0.9;
    }
  }

  /** Release every GPU resource owned by the system. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    for (const visual of this.visuals) {
      this.group.remove(visual.root);
      for (const material of visual.discMaterials) material.dispose();
      visual.beamMaterial.dispose();
      visual.root.clear();
    }
    this.visuals.length = 0;

    this.ringGeometry.dispose();
    this.beamGeometry.dispose();
    this.group.clear();
  }

  // -------------------------------------------------------------------------

  private buildMarker(marker: ShockMarker, index: number): void {
    const root = new Group();
    root.name = `ShockEpicenter_${marker.id}`;
    root.position.set(marker.wx, 0, marker.wz);
    root.visible = false;

    const phase = ((index * 0.61803398875) % 1 + 1) % 1;

    // primary pulse disc
    const primaryMat = createShockRingMaterial(marker.color, phase);
    primaryMat.uniforms.uSpeed.value = 0.40 + (index % 3) * 0.05;
    primaryMat.uniforms.uIntensity.value = 0;
    const primary = new Mesh(this.ringGeometry, primaryMat);
    primary.name = `ShockRings_${marker.id}`;
    primary.position.y = 0.02;
    primary.frustumCulled = false;
    primary.renderOrder = 30;
    root.add(primary);

    // wide outer halo with a slower, out-of-phase pulse
    const haloMat = createShockRingMaterial(marker.color, (phase + 0.37) % 1);
    haloMat.uniforms.uSpeed.value = 0.26 + (index % 2) * 0.04;
    haloMat.uniforms.uIntensity.value = 0;
    const halo = new Mesh(this.ringGeometry, haloMat);
    halo.name = `ShockHalo_${marker.id}`;
    halo.position.y = 0.06;
    halo.frustumCulled = false;
    halo.renderOrder = 31;
    root.add(halo);

    // vertical energy beacon
    const beamHeight = Math.max(9, marker.radiusWorld * 1.55);
    const beamMaterial = createShockBeamMaterial(marker.color);
    beamMaterial.uniforms.uIntensity.value = 0;
    const beam = new Mesh(this.beamGeometry, beamMaterial);
    beam.name = `ShockBeacon_${marker.id}`;
    beam.scale.y = beamHeight;
    beam.frustumCulled = false;
    beam.renderOrder = 32;
    root.add(beam);

    this.group.add(root);
    this.visuals.push({
      marker,
      root,
      discs: [primary, halo],
      beam,
      beamMaterial,
      discMaterials: [primaryMat, haloMat],
      beamHeight,
      intensity: 0,
      target: 0,
      phase,
    });
  }
}
