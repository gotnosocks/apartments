// Shared TypeScript contract for NYC Causal Rent Atlas
// All data extractors (Python -> public/data/*.json), WebGL 3D layers, and UI HUDs adhere strictly to these types.

export type BoroughCode = 'MN' | 'BK' | 'QN';

export type SplitMode =
  | 'unified'
  | 'bedrooms'
  | 'building_class'
  | 'within_building'
  | 'era_shift';

export type SvcMetricKey =
  | 'base_premium'
  | 'svc_laundry_wb_pct'
  | 'svc_bed2_pct'
  | 'svc_doorman_pct'
  | 'svc_newdev_vs_prewar_pct'
  | 'svc_high_floor_pct'
  | 'svc_sqft_elast';

export type ShockOverlayId =
  | 'none'
  | 'fare_act'
  | 'sas_subway'
  | 'l_train'
  | 'congestion_60th'
  | 'school_borders'
  | 'wfh_shift';

export type BuildingTierFilter =
  | 'all'
  | 'expensive'
  | 'cheap'
  | 'stabilized'
  | 'luxury';

export type InteractionMode = 'scroll' | 'explore';

export interface SplitLayerMeta {
  id: string;
  label: string;
  shortLabel: string;
  color: string; // Hex e.g. '#00f0ff'
  emissive: string;
  description: string;
  baseOffsetPct: number; // Average % offset vs city baseline
  meanRentUsd: number;
  /** Row-major Float array of length gridRows * gridCols; NaN/null represented as null for water */
  zValues: (number | null)[];
}

export interface SvcCell {
  lat: number;
  lon: number;
  wx: number; // Normalized 3D world X (centered near Midtown, ~[-45, 45])
  wz: number; // Normalized 3D world Z (north = negative Z in Three.js)
  n_bldgs: number;
  boro: BoroughCode;
  hood: string;
  base_premium_pct: number;
  median_rent_usd: number;
  svc_doorman_pct: number;
  svc_doorman_sd: number;
  svc_doorman_ppos: number;
  svc_bed2_pct: number;
  svc_bed2_sd: number;
  svc_bed2_ppos: number;
  svc_sqft_elast: number;
  svc_sqft_sd: number;
  svc_sqft_ppos: number;
  svc_newdev_vs_prewar_pct: number;
  svc_newdev_vs_prewar_sd: number;
  svc_newdev_vs_prewar_ppos: number;
  svc_laundry_wb_pct: number;
  svc_laundry_wb_sd: number;
  svc_laundry_wb_ppos: number;
  svc_high_floor_pct: number;
  svc_high_floor_sd: number;
  svc_high_floor_ppos: number;
}

export interface GeoPolyline {
  id: string;
  name: string;
  kind: 'subway' | 'boundary' | 'park' | 'waterway' | 'corridor';
  color: string;
  /** Array of [wx, wz] points in 3D world coordinates */
  points: [number, number][];
}

export interface ShockMarker {
  id: ShockOverlayId;
  label: string;
  subtitle: string;
  wx: number;
  wz: number;
  radiusWorld: number;
  color: string;
  effectPct: string;
}

export interface MacroSurfaceData {
  meta: {
    originLat: number;
    originLon: number;
    scalePerKm: number; // World units per km
    gridRows: number;
    gridCols: number;
    minWx: number;
    maxWx: number;
    minWz: number;
    maxWz: number;
    cityBaselineRentUsd: number;
    generatedAt: string;
  };
  /** Mask (0 = water/outside, 1 = MN, 2 = BK, 3 = QN) length = gridRows * gridCols */
  boroMask: number[];
  /** Unified net rent premium surface (% vs city baseline), length = gridRows * gridCols, null on water */
  basePremiumGrid: (number | null)[];
  /** Unified median rent USD grid, length = gridRows * gridCols */
  baseRentGrid: (number | null)[];
  /** Neighborhood name per valid cell (empty string on water) */
  hoodGrid: string[];
  /** Spatially-varying coefficient grids (length = gridRows * gridCols) */
  svcGrids: Record<
    Exclude<SvcMetricKey, 'base_premium'>,
    {
      label: string;
      unit: string;
      minVal: number;
      maxVal: number;
      values: (number | null)[];
      ppos: (number | null)[]; // Posterior P(beta > 0) for uncertainty halo
    }
  >;
  /** Stratified split-surface modes */
  splits: Record<Exclude<SplitMode, 'unified'>, {
    title: string;
    subtitle: string;
    layers: SplitLayerMeta[];
  }>;
  /** Raw 1,805 M5a SVC spatial cells */
  cells: SvcCell[];
  /** 3D reference lines (Subways, 60th St Congestion line, Central/Prospect Park, L-train, SAS) */
  overlays: GeoPolyline[];
  /** Animated shockwave epicenters */
  shockMarkers: ShockMarker[];
}

export interface BuildingPoint {
  id: string;
  name: string; // Cleaned address/building slug
  hood: string;
  boro: BoroughCode;
  lat: number;
  lon: number;
  wx: number;
  wz: number;
  floors: number;
  heightFt: number;
  yearBuilt: number;
  medianRent: number;
  hoodMedianRent: number;
  /** Empirical building premium/residual vs neighborhood baseline in % (e.g. +34.2 or -22.5) */
  residualPct: number;
  tier: 'expensive_outlier' | 'above_market' | 'market' | 'value' | 'deep_value';
  elevator: boolean;
  doorman: boolean;
  stabilized: boolean;
  landmark: boolean;
  inUnitLaundryShare: number;
  nListings: number;
  avgSqft: number | null;
  subwayMin: number | null;
  parkKm: number | null;
  unitRents: {
    studio: number | null;
    br1: number | null;
    br2: number | null;
    br3: number | null;
  };
}

export interface BuildingsDetailData {
  totalBuildingsInPanel: number;
  sampledCount: number;
  buildings: BuildingPoint[];
}

export interface NeighborhoodProfile {
  id: string;
  name: string;
  boro: BoroughCode;
  isSpotlight: boolean;
  tagline: string;
  wx: number;
  wz: number;
  lat: number;
  lon: number;
  nBuildings: number;
  nListings: number;
  medianRent: number;
  premiumPct: number; // % vs city baseline
  p10Rent: number; // Cheap building benchmark
  p90Rent: number; // Expensive building benchmark
  buildingSpreadPct: number; // Within-neighborhood p90 vs p10 spread
  stabilizedShare: number;
  doormanShare: number;
  camera: {
    pos: [number, number, number];
    target: [number, number, number];
  };
  unitMeans: {
    studio: number | null;
    br1: number | null;
    br2: number | null;
    br3: number | null;
  };
  svcLocal: {
    laundryPct: number;
    bed2Pct: number;
    doormanPct: number;
    newdevPct: number;
    highFloorPct: number;
    sqftElast: number;
  };
  topExpensiveBuildings: { name: string; rent: number; residualPct: number; floors: number; yearBuilt: number }[];
  topCheapBuildings: { name: string; rent: number; residualPct: number; floors: number; yearBuilt: number }[];
}

export interface NeighborhoodsData {
  spotlights: NeighborhoodProfile[];
  all: NeighborhoodProfile[];
}

export interface CausalStudyItem {
  id: string;
  category: 'policy' | 'transit' | 'within_building' | 'market_mechanics' | 'selection';
  title: string;
  threadSource: 'Gemini SCM (scm_nyc)' | 'GPT SCM (rent_scm)' | 'Within-Building Causal Study' | 'Unified M8 Synthesis';
  headlineStat: string;
  effectPct: number | null;
  ciLow: number | null;
  ciHigh: number | null;
  nObs: string;
  summary: string;
  mechanism: string;
  shockId?: ShockOverlayId;
  series?: { label: string; value: number; ciLow?: number; ciHigh?: number; group?: string }[];
}

export interface ModelBenchmarkRow {
  model: string;
  family: string;
  oobRmse: number | null;
  oouRmse: number | null;
  withinUnitRmse: number | null;
  oot2026Rmse: number | null;
  spatialBlockRmse: number | null;
  mdapePct: number | null;
  cov95Pct: number | null;
}

export interface CounterfactualCoeffs {
  baseLogRent: number;
  inUnitLaundry: number;
  doormanFull: number;
  elevator: number;
  floorElevatorPerFloor: number;
  floorWalkupPerFloor: number;
  southExposure: number;
  frontUnitNoise: number;
  privateOutdoor: number;
  dishwasher: number;
  centralAc: number;
  gutRenovated: number;
  rentStabilized: number;
  fareActFeeExposed: number;
  bedroomEffects: Record<'0' | '1' | '2' | '3', number>;
  boroughEffects: Record<BoroughCode, number>;
  overpricingCurve: {
    markupPct: number;
    domDays: number;
    priceCutProb: number;
    delistProb: number;
    expectedAnnualRevIndex: number;
  }[];
}

export interface CausalFindingsData {
  heroStats: {
    episodes: number;
    buildings: number;
    archLines: number;
    units: number;
    hierarchicalParams: number;
    quasiExperiments: number;
    dateSpan: string;
  };
  varianceDecomposition: {
    layer: string;
    sharePct: number;
    sdLog: number;
    color: string;
    description: string;
  }[];
  leaderboard: ModelBenchmarkRow[];
  studies: CausalStudyItem[];
  gptFareSurvivorship: {
    conditionalFee: number;
    conditionalNoFee: number;
    unconditionalFee: number;
    unconditionalNoFee: number;
    june10_11PriceGapPct: number;
    june10_11WithdrawalGapPp: number;
    summer2026MatchedPct: number;
    summer2026Ci: [number, number];
    copyDiscountFixedGross: number;
    copyDiscountTotal: number;
    grossOffsetPct: number;
  };
  floorElevatorCurve: {
    floor: number;
    elevatorPct: number;
    walkupPct: number;
  }[];
  renovationDecay: {
    yearsElapsed: number;
    retentionPct: number;
    unitAcf: number;
  }[];
  counterfactualCoeffs: CounterfactualCoeffs;
  threads: {
    name: string;
    focus: string;
    keyFinding: string;
  }[];
}

export interface AtlasDataset {
  macro: MacroSurfaceData;
  buildings: BuildingsDetailData;
  neighborhoods: NeighborhoodsData;
  causal: CausalFindingsData;
}

export interface CameraKeyframe {
  position: [number, number, number];
  target: [number, number, number];
  fov?: number;
}

export interface SceneControlState {
  interactionMode: InteractionMode;
  activeChapterId: string;
  splitMode: SplitMode;
  splitSeparation: number; // 0 (collapsed) to 1 (fully stratified in 3D)
  visibleSplitLayers: Record<string, boolean>;
  svcMetric: SvcMetricKey;
  showUncertainty: boolean;
  showBuildings: boolean;
  buildingFilter: BuildingTierFilter;
  elevationScale: number; // 0.5 to 2.5
  shockOverlay: ShockOverlayId;
  wireframeOverlay: boolean;
  selectedNeighborhoodId: string | null;
  hoveredNeighborhood: string | null;
  selectedBuilding: BuildingPoint | null;
  hoveredBuilding: BuildingPoint | null;
}

export interface ChapterDefinition {
  id: string;
  index: number;
  kicker: string;
  title: string;
  subtitle: string;
  body: string[];
  calloutMetric: { value: string; label: string; accent: 'cyan' | 'magenta' | 'amber' | 'emerald' };
  secondaryMetric?: { value: string; label: string };
  camera: CameraKeyframe;
  scenePreset: {
    splitMode: SplitMode;
    splitSeparation: number;
    svcMetric: SvcMetricKey;
    showUncertainty: boolean;
    showBuildings: boolean;
    buildingFilter: BuildingTierFilter;
    shockOverlay: ShockOverlayId;
    spotlightNeighborhoodId?: string | null;
  };
  actions?: {
    label: string;
    type: 'fly' | 'split' | 'svc' | 'shock' | 'open_lab' | 'explore';
    payload: string;
  }[];
}
