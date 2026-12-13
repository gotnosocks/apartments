// Camera rig for the NYC Causal Rent Atlas.
//
// One PerspectiveCamera, one OrbitControls instance, two moods:
//
//  - scroll  : the camera glides to the active chapter / spotlight keyframe with
//              silky damped interpolation and a whisper of cinematic drift. A
//              drag or wheel gesture hands control to the viewer; the next
//              keyframe (flyTo) gracefully takes it back.
//  - explore : full OrbitControls (left-drag orbit, right- or shift-drag pan,
//              wheel dolly) down to street level. flyTo still works for
//              neighborhood buttons and cancels the instant the viewer touches
//              the canvas.
//
// All motion is frame-rate independent (exponential damping keyed off dt) and
// clamps dt so a backgrounded tab cannot teleport the camera.

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

import type { CameraKeyframe, InteractionMode } from '../types/atlas';

const MIN_DISTANCE = 4.5;
const MAX_DISTANCE = 125;
const MAX_POLAR_ANGLE = Math.PI * 0.47;
const MIN_POLAR_ANGLE = Math.PI * 0.06;

const DEFAULT_FLY_DURATION = 1.7;
const SCROLL_DAMPING = 3.1;

const clamp = (value: number, min: number, max: number): number =>
  value < min ? min : value > max ? max : value;

const clamp01 = (value: number): number => clamp(value, 0, 1);

const isFiniteTuple = (value: unknown): value is [number, number, number] =>
  Array.isArray(value) &&
  value.length >= 3 &&
  Number.isFinite(value[0]) &&
  Number.isFinite(value[1]) &&
  Number.isFinite(value[2]);

export class CameraRig {
  private readonly camera: THREE.PerspectiveCamera;
  private readonly domElement: HTMLElement;
  private readonly controls: OrbitControls;

  private mode: InteractionMode = 'scroll';

  /** Where scroll mode wants the camera to end up. */
  private readonly desiredPosition = new THREE.Vector3();
  private readonly desiredTarget = new THREE.Vector3();
  private desiredFov = 50;

  /** Un-drifted, damped camera state that scroll mode steers. */
  private readonly basePosition = new THREE.Vector3();
  private readonly baseTarget = new THREE.Vector3();
  private baseFov = 50;
  private readonly defaultFov: number;

  private readonly driftOffset = new THREE.Vector3();
  private driftWeight = 0;

  private flyActive = false;
  private flyElapsed = 0;
  private flyDuration = DEFAULT_FLY_DURATION;
  private readonly flyFromPosition = new THREE.Vector3();
  private readonly flyFromTarget = new THREE.Vector3();
  private readonly flyToPosition = new THREE.Vector3();
  private readonly flyToTarget = new THREE.Vector3();
  private flyFromFov = 50;
  private flyToFov = 50;

  private userDragging = false;
  private userOverride = false;
  private disposed = false;

  constructor(camera: THREE.PerspectiveCamera, domElement: HTMLElement) {
    this.camera = camera;
    this.domElement = domElement;
    this.defaultFov = camera.fov > 1 ? camera.fov : 52;

    this.controls = new OrbitControls(camera, domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.065;
    this.controls.minDistance = MIN_DISTANCE;
    this.controls.maxDistance = MAX_DISTANCE;
    this.controls.minPolarAngle = MIN_POLAR_ANGLE;
    this.controls.maxPolarAngle = MAX_POLAR_ANGLE;
    this.controls.screenSpacePanning = false;
    this.controls.enablePan = true;
    this.controls.enableZoom = true;
    this.controls.enableRotate = true;
    this.controls.rotateSpeed = 0.62;
    this.controls.zoomSpeed = 0.85;
    this.controls.panSpeed = 0.8;
    this.controls.mouseButtons = {
      LEFT: THREE.MOUSE.ROTATE,
      MIDDLE: THREE.MOUSE.DOLLY,
      RIGHT: THREE.MOUSE.PAN,
    };
    this.controls.touches = {
      ONE: THREE.TOUCH.ROTATE,
      TWO: THREE.TOUCH.DOLLY_PAN,
    };

    // The camera is authored around an explicit target; seed the rig from it.
    this.basePosition.copy(camera.position);
    this.baseTarget.copy(this.controls.target);
    this.desiredPosition.copy(camera.position);
    this.desiredTarget.copy(this.controls.target);
    this.baseFov = this.defaultFov;
    this.desiredFov = this.defaultFov;
    this.flyFromFov = this.defaultFov;
    this.flyToFov = this.defaultFov;

    this.controls.addEventListener('start', this.onControlsStart);
    this.controls.addEventListener('end', this.onControlsEnd);

    domElement.addEventListener('pointerdown', this.onPointerDown, true);
    domElement.addEventListener('wheel', this.onWheel, { passive: true });
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
  }

  // ---------------------------------------------------------------------
  // Public API
  // ---------------------------------------------------------------------

  setMode(mode: InteractionMode): void {
    if (this.disposed) {
      return;
    }

    this.mode = mode;
    this.flyActive = false;
    this.userOverride = false;
    this.userDragging = false;
    this.driftWeight = 0;

    this.basePosition.copy(this.camera.position);
    this.baseTarget.copy(this.controls.target);
    this.desiredPosition.copy(this.camera.position);
    this.desiredTarget.copy(this.controls.target);
    this.baseFov = this.camera.fov;
    this.desiredFov = this.camera.fov;
    this.flyFromFov = this.camera.fov;
    this.flyToFov = this.camera.fov;

    const exploring = mode === 'explore';
    this.controls.rotateSpeed = exploring ? 0.85 : 0.42;
    this.controls.zoomSpeed = exploring ? 0.95 : 0.7;
    this.controls.panSpeed = exploring ? 0.85 : 0.55;
    this.controls.enablePan = true;
    this.controls.enabled = true;
  }

  flyTo(keyframe: CameraKeyframe, durationSec = DEFAULT_FLY_DURATION): void {
    if (this.disposed || !keyframe) {
      return;
    }

    const duration = Number.isFinite(durationSec) ? Math.max(0, durationSec) : DEFAULT_FLY_DURATION;
    const targetPosition = isFiniteTuple(keyframe.position)
      ? keyframe.position
      : ([this.camera.position.x, this.camera.position.y, this.camera.position.z] as [
          number,
          number,
          number,
        ]);
    const targetLook = isFiniteTuple(keyframe.target)
      ? keyframe.target
      : ([this.controls.target.x, this.controls.target.y, this.controls.target.z] as [
          number,
          number,
          number,
        ]);

    this.flyFromPosition.copy(this.camera.position);
    this.flyFromTarget.copy(this.controls.target);
    this.flyToPosition.set(targetPosition[0], targetPosition[1], targetPosition[2]);
    this.flyToTarget.set(targetLook[0], targetLook[1], targetLook[2]);

    this.flyFromFov = this.camera.fov;
    const fov = keyframe.fov;
    this.flyToFov = typeof fov === 'number' && Number.isFinite(fov) && fov > 1 ? fov : this.defaultFov;

    this.desiredPosition.copy(this.flyToPosition);
    this.desiredTarget.copy(this.flyToTarget);
    this.desiredFov = this.flyToFov;

    this.userOverride = false;
    this.driftWeight = 0;

    if (duration <= 0.001) {
      this.camera.position.copy(this.flyToPosition);
      this.controls.target.copy(this.flyToTarget);
      this.applyFov(this.flyToFov);
      this.flyActive = false;
      this.syncBaseFromCamera();
      return;
    }

    this.flyActive = true;
    this.flyElapsed = 0;
    this.flyDuration = duration;
  }

  getDistance(): number {
    return this.camera.position.distanceTo(this.controls.target);
  }

  tick(dt: number, elapsed: number): void {
    if (this.disposed) {
      return;
    }

    const step = clamp(dt, 0, 0.1);

    if (this.flyActive) {
      this.advanceFly(step);
    } else if (this.mode === 'scroll' && !this.userOverride && !this.userDragging) {
      this.advanceScroll(step);
    }

    this.applyAmbientDrift(step, elapsed);

    // OrbitControls owns the camera in explore mode, and in scroll mode once the
    // viewer has grabbed it. During a scripted flight we keep it out of the way.
    if (!this.flyActive) {
      if (this.mode === 'explore') {
        this.controls.update();
        if (!this.userDragging) {
          this.syncDesiredFromCamera();
        }
      } else if (this.userDragging || this.userOverride) {
        this.controls.update();
        if (!this.userDragging) {
          this.basePosition.copy(this.camera.position);
          this.baseTarget.copy(this.controls.target);
          this.driftWeight = 0;
        }
      }
    }
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;

    this.controls.removeEventListener('start', this.onControlsStart);
    this.controls.removeEventListener('end', this.onControlsEnd);
    this.controls.dispose();

    this.domElement.removeEventListener('pointerdown', this.onPointerDown, true);
    this.domElement.removeEventListener('wheel', this.onWheel);
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
  }

  // ---------------------------------------------------------------------
  // Internals
  // ---------------------------------------------------------------------

  private advanceFly(step: number): void {
    this.flyElapsed += step;
    const t = clamp01(this.flyElapsed / Math.max(this.flyDuration, 1e-3));
    // Smootherstep: zero velocity at both ends, no visible kick.
    const eased = t * t * t * (t * (t * 6 - 15) + 10);

    this.camera.position.lerpVectors(this.flyFromPosition, this.flyToPosition, eased);
    this.controls.target.lerpVectors(this.flyFromTarget, this.flyToTarget, eased);
    this.applyFov(THREE.MathUtils.lerp(this.flyFromFov, this.flyToFov, eased));

    if (t >= 1) {
      this.flyActive = false;
      this.camera.position.copy(this.flyToPosition);
      this.controls.target.copy(this.flyToTarget);
      this.applyFov(this.flyToFov);
      this.syncBaseFromCamera();
    }
  }

  private advanceScroll(step: number): void {
    const blend = 1 - Math.exp(-SCROLL_DAMPING * step);

    this.basePosition.lerp(this.desiredPosition, blend);
    this.baseTarget.lerp(this.desiredTarget, blend);
    this.baseFov += (this.desiredFov - this.baseFov) * blend;

    this.camera.position.copy(this.basePosition);
    this.controls.target.copy(this.baseTarget);
    this.applyFov(this.baseFov);
  }

  private applyAmbientDrift(step: number, elapsed: number): void {
    const wantDrift =
      this.mode === 'scroll' && !this.flyActive && !this.userDragging && !this.userOverride
        ? 1
        : 0;
    this.driftWeight += (wantDrift - this.driftWeight) * (1 - Math.exp(-2.4 * step));

    if (this.driftWeight < 0.003) {
      return;
    }

    const amplitude = 0.16 * this.driftWeight;
    this.driftOffset.set(
      Math.sin(elapsed * 0.23) * amplitude,
      Math.sin(elapsed * 0.31 + 1.7) * amplitude * 0.55,
      Math.cos(elapsed * 0.19 + 0.6) * amplitude,
    );
    this.camera.position.add(this.driftOffset);
  }

  private applyFov(fov: number): void {
    if (!Number.isFinite(fov)) {
      return;
    }
    if (Math.abs(this.camera.fov - fov) > 1e-3) {
      this.camera.fov = fov;
      this.camera.updateProjectionMatrix();
    }
  }

  private syncBaseFromCamera(): void {
    this.basePosition.copy(this.camera.position);
    this.baseTarget.copy(this.controls.target);
    this.baseFov = this.camera.fov;
  }

  private syncDesiredFromCamera(): void {
    this.desiredPosition.copy(this.camera.position);
    this.desiredTarget.copy(this.controls.target);
    this.desiredFov = this.camera.fov;
  }

  private cancelFlyForUser(): void {
    if (this.flyActive) {
      this.flyActive = false;
    }
    if (this.mode === 'scroll') {
      this.userOverride = true;
    }
    this.basePosition.copy(this.camera.position);
    this.baseTarget.copy(this.controls.target);
    this.baseFov = this.camera.fov;
    this.driftWeight = 0;
  }

  private readonly onControlsStart = (): void => {
    this.userDragging = true;
    this.cancelFlyForUser();
  };

  private readonly onControlsEnd = (): void => {
    this.userDragging = false;
    this.basePosition.copy(this.camera.position);
    this.baseTarget.copy(this.controls.target);
    this.baseFov = this.camera.fov;
    if (this.mode === 'scroll') {
      this.userOverride = true;
    }
  };

  private readonly onPointerDown = (event: PointerEvent): void => {
    if (this.disposed) {
      return;
    }
    this.cancelFlyForUser();
    this.controls.mouseButtons.LEFT = event.shiftKey ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE;
  };

  private readonly onWheel = (): void => {
    if (this.disposed) {
      return;
    }
    this.cancelFlyForUser();
  };

  private readonly onKeyDown = (event: KeyboardEvent): void => {
    if (this.disposed || event.key !== 'Shift') {
      return;
    }
    this.controls.mouseButtons.LEFT = THREE.MOUSE.PAN;
  };

  private readonly onKeyUp = (event: KeyboardEvent): void => {
    if (this.disposed || event.key !== 'Shift') {
      return;
    }
    this.controls.mouseButtons.LEFT = THREE.MOUSE.ROTATE;
  };
}
