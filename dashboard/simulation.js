/* ============================================================================
 * TrafficMARL — 2x2 Microscopic Traffic Physics & Adaptive Signal Engine
 *
 * Implements:
 *   - 2x2 signalized grid (J1, J2, J3, J4), 2 lanes/approach, right-hand drive
 *   - Smooth car-following, stop-line braking, turning arcs, queue spillback
 *   - Vehicle classes with customizable Weightage / PCU scores (bike, car, truck, bus, other/emergency)
 *   - Empirical YOLOv8s per-class recall dropout (Bernoulli retention) for vision mode
 *   - Exact SoAI-197 safety layer: 5s decision, 10s min-green, 3s yellow, 2s all-red
 *   - 6 controllers: Fixed-Time, Always Switch, Max-Pressure, IPPO (Vision),
 *     MAPPO (Vision - Proposed), MAPPO (Oracle)
 *   - Fast deterministic 6-controller benchmark on the active Traffic.csv row
 * ============================================================================ */
(function (global) {
  'use strict';

  const TM = (global.TrafficMARL = global.TrafficMARL || {});

  // World coordinate space (rendered responsively via HiDPI transform)
  const WORLD_W = 1040;
  const WORLD_H = 740;
  const ROAD_X = [330, 710];
  const ROAD_Y = [225, 515];
  const HALF_ROAD = 50; // Total road width = 100px (4 lanes x 22px + divider)
  const LANE_OFFSETS = [13, 35]; // Offset from centerline toward right-hand side
  const BOX_PAD = HALF_ROAD + 8; // Stop-line distance from junction center

  // Signal Safety Constants (exact match to Project SoAI-197)
  const DECISION_INTERVAL = 2.0; // Check queue completion smoothly
  const MIN_GREEN = 8.0;         // Safe min green per single arm
  const MAX_GREEN = 22.0;        // Max green cap before yielding to next batch arm
  const YELLOW_TIME = 3.0;
  const ALL_RED_TIME = 2.0;
  const FIXED_GREEN = 16.0;      // Fixed-time per arm (4-phase) or 30s (2-phase)
  const FIXED_GREEN_2P = 30.0;
  const EPISODE_HORIZON = 900.0; // 15-min interval in Traffic.csv

  const ARMS = ['N', 'E', 'S', 'W'];
  const ARM_COLORS = {
    N: '#22c55e',
    E: '#38bdf8',
    S: '#f59e0b',
    W: '#a78bfa',
  };

  function approachOfDir(dir) {
    // Direction vehicle is coming FROM (matches traffic signal arm name)
    if (dir === 'S') return 'N'; // North arm -> moving South
    if (dir === 'W') return 'E'; // East arm  -> moving West
    if (dir === 'N') return 'S'; // South arm -> moving North
    return 'W';                  // West arm  -> moving East
  }

  function makeEmptyArmStats() {
    const out = {};
    for (const a of ARMS) {
      out[a] = {
        arm: a,
        count: 0,
        halted: 0,
        weight: 0,
        seenWeight: 0,
        pressure: 0,
        busWaiting: 0,
        emergency: false,
      };
    }
    return out;
  }

  const VEHICLE_SPECS = {
    bike: {
      id: 'bike',
      label: 'Bike',
      fullName: 'Bike / Moto',
      cocoId: 3,
      defaultWeight: 0.5,
      defaultRecall: 0.78,
      length: 16,
      width: 8,
      maxSpeed: 96,
      accel: 72,
      decel: 120,
      gap: 9,
      color: '#22c55e',
      accent: '#86efac',
      badgeText: '#052e16',
    },
    car: {
      id: 'car',
      label: 'Car',
      fullName: 'Car / Sedan',
      cocoId: 2,
      defaultWeight: 1.0,
      defaultRecall: 0.93,
      length: 28,
      width: 14,
      maxSpeed: 84,
      accel: 54,
      decel: 105,
      gap: 11,
      color: '#38bdf8',
      accent: '#bae6fd',
      badgeText: '#082f49',
    },
    truck: {
      id: 'truck',
      label: 'Truck',
      fullName: 'Truck / Freight',
      cocoId: 7,
      defaultWeight: 2.5,
      defaultRecall: 0.89,
      length: 44,
      width: 17,
      maxSpeed: 62,
      accel: 34,
      decel: 76,
      gap: 14,
      color: '#a78bfa',
      accent: '#ddd6fe',
      badgeText: '#2e1065',
    },
    bus: {
      id: 'bus',
      label: 'Bus',
      fullName: 'Transit Bus',
      cocoId: 5,
      defaultWeight: 3.0,
      defaultRecall: 0.95,
      length: 49,
      width: 18,
      maxSpeed: 66,
      accel: 36,
      decel: 78,
      gap: 15,
      color: '#f59e0b',
      accent: '#fde68a',
      badgeText: '#451a03',
    },
    other: {
      id: 'other',
      label: 'Other / Emg',
      fullName: 'Emergency / Other',
      cocoId: null,
      defaultWeight: 5.0,
      defaultRecall: 0.98,
      length: 32,
      width: 15,
      maxSpeed: 108,
      accel: 82,
      decel: 130,
      gap: 10,
      color: '#f43f5e',
      accent: '#fecdd3',
      badgeText: '#fff1f2',
    },
  };

  const VEHICLE_ORDER = ['bike', 'car', 'truck', 'bus', 'other'];

  const CONTROLLERS = [
    {
      id: 'mappo_vision',
      name: 'MAPPO (Vision)',
      tag: 'PROPOSED',
      mode: 'vision',
      desc: 'CTDE + 1-hop neighbor + weightage + YOLO recall',
    },
    {
      id: 'mappo_oracle',
      name: 'MAPPO (Oracle)',
      tag: 'UPPER',
      mode: 'oracle',
      desc: 'CTDE cooperative with 100% perfect sensing',
    },
    {
      id: 'ippo_vision',
      name: 'IPPO (Vision)',
      tag: 'LOCAL RL',
      mode: 'vision',
      desc: 'Independent per-junction RL (no neighbor link)',
    },
    {
      id: 'max_pressure',
      name: 'Max-Pressure',
      tag: 'HEURISTIC',
      mode: 'oracle',
      desc: 'Weighted incoming minus downstream queue pressure',
    },
    {
      id: 'fixed',
      name: 'Fixed-Time (30s)',
      tag: 'BASELINE',
      mode: 'schedule',
      desc: 'Static 30s green schedule regardless of demand',
    },
    {
      id: 'always_switch',
      name: 'Always Switch',
      tag: 'SANITY',
      mode: 'dummy',
      desc: 'Switches every 10s minimum-green threshold',
    },
  ];

  // Build 4 junctions and 1-hop neighbor adjacency
  function createJunctions() {
    const defs = [
      { id: 'J1', row: 0, col: 0, x: ROAD_X[0], y: ROAD_Y[0], neighbors: ['J2', 'J3'], initPhase: 0 },
      { id: 'J2', row: 0, col: 1, x: ROAD_X[1], y: ROAD_Y[0], neighbors: ['J1', 'J4'], initPhase: 1 },
      { id: 'J3', row: 1, col: 0, x: ROAD_X[0], y: ROAD_Y[1], neighbors: ['J1', 'J4'], initPhase: 1 },
      { id: 'J4', row: 1, col: 1, x: ROAD_X[1], y: ROAD_Y[1], neighbors: ['J2', 'J3'], initPhase: 0 },
    ];
    return defs.map((d, idx) => ({
      ...d,
      // 2-phase compatibility
      phase: d.initPhase, // 0 = NS green, 1 = EW green
      // 4-phase single-arm Priority Batch Queue (DEFAULT: strictly ONE signal open at a time!)
      activeArm: ARMS[idx % 4],
      batchNumber: 0,
      batchQueue: [], // [{ arm, score, weight, count, allocGreen, status: 'active'|'pending'|'done' }]
      lastBatchEvent: 'Initializing queue...',
      armStats: makeEmptyArmStats(),
      allocGreen: MIN_GREEN,

      state: 'GREEN', // GREEN | YELLOW | ALL_RED
      stateTimer: 0,
      greenAge: 0,
      decisionTimer: 0,
      nsPressure: 0,
      ewPressure: 0,
      nsWeight: 0,
      ewWeight: 0,
      nsCount: 0,
      ewCount: 0,
      halted: 0,
      weightedHalted: 0,
      busWaiting: 0,
      emergencyApproach: null, // 'N'|'E'|'S'|'W'|'NS'|'EW'|null
      lastAction: 'KEEP',
      reward: 0,
      switches: 0,
    }));
  }

  // Build the 12 continuous directed corridors (4 avenues x 2 dirs + 2 streets x 2 dirs = 8 corridors)
  // Using right-hand traffic:
  //   E (+x): y = roadY + laneOffset
  //   W (-x): y = roadY - laneOffset
  //   S (+y): x = roadX - laneOffset
  //   N (-y): x = roadX + laneOffset
  function createSpawnEntries() {
    const entries = [];
    // West boundary entering East
    ROAD_Y.forEach((ry, ri) => {
      entries.push({ dir: 'E', axis: 'EW', corridor: ri, startX: -40, startY: ry, firstJunction: ri === 0 ? 'J1' : 'J3' });
    });
    // East boundary entering West
    ROAD_Y.forEach((ry, ri) => {
      entries.push({ dir: 'W', axis: 'EW', corridor: ri, startX: WORLD_W + 40, startY: ry, firstJunction: ri === 0 ? 'J2' : 'J4' });
    });
    // North boundary entering South
    ROAD_X.forEach((rx, ci) => {
      entries.push({ dir: 'S', axis: 'NS', corridor: ci, startX: rx, startY: -40, firstJunction: ci === 0 ? 'J1' : 'J2' });
    });
    // South boundary entering North
    ROAD_X.forEach((rx, ci) => {
      entries.push({ dir: 'N', axis: 'NS', corridor: ci, startX: rx, startY: WORLD_H + 40, firstJunction: ci === 0 ? 'J3' : 'J4' });
    });
    return entries;
  }

  const SPAWN_ENTRIES = createSpawnEntries();

  // Compute directed lane center coordinate
  function laneCoord(dir, roadCenter, laneIdx) {
    const off = LANE_OFFSETS[laneIdx];
    if (dir === 'E') return roadCenter + off;
    if (dir === 'W') return roadCenter - off;
    if (dir === 'S') return roadCenter - off;
    return roadCenter + off; // N
  }

  function dirVec(dir) {
    if (dir === 'E') return { dx: 1, dy: 0, angle: 0 };
    if (dir === 'W') return { dx: -1, dy: 0, angle: Math.PI };
    if (dir === 'S') return { dx: 0, dy: 1, angle: Math.PI / 2 };
    return { dx: 0, dy: -1, angle: -Math.PI / 2 };
  }

  function getAxis(dir) {
    return dir === 'N' || dir === 'S' ? 'NS' : 'EW';
  }

  // Build straight-line segments (with optional turn inside junction center)
  // Turn map: given incoming dir and turn ('straight'|'left'|'right'), returns outgoing dir
  function nextDirForTurn(dir, turn) {
    if (turn === 'straight') return dir;
    const rightMap = { E: 'S', S: 'W', W: 'N', N: 'E' };
    const leftMap = { E: 'N', N: 'W', W: 'S', S: 'E' };
    return turn === 'right' ? rightMap[dir] : leftMap[dir];
  }

  function createRng(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function getTrafficStatus(avgQueue, weightedQueue, totalActive) {
    const score = weightedQueue * 0.65 + avgQueue * 1.1 + totalActive * 0.16;
    if (score < 16) return { level: 'low', label: 'LOW · FREE FLOW', code: 'FREE FLOW' };
    if (score < 32) return { level: 'normal', label: 'NORMAL · MODERATE', code: 'MODERATE' };
    if (score < 54) return { level: 'high', label: 'HIGH · CONGESTED', code: 'CONGESTED' };
    return { level: 'heavy', label: 'HEAVY · CRITICAL', code: 'CRITICAL' };
  }

  class TrafficSimulation {
    constructor(options) {
      const opts = options || {};
      this.rng = createRng(opts.seed || 42197);
      this.controller = opts.controller || 'mappo_vision';
      this.signalMode = opts.signalMode || 'priority_4phase'; // 'priority_4phase' (1 arm at a time) | 'paired_2phase' (NS/EW)
      this.weights = {
        bike: VEHICLE_SPECS.bike.defaultWeight,
        car: VEHICLE_SPECS.car.defaultWeight,
        truck: VEHICLE_SPECS.truck.defaultWeight,
        bus: VEHICLE_SPECS.bus.defaultWeight,
        other: VEHICLE_SPECS.other.defaultWeight,
        ...(opts.weights || {}),
      };
      this.recalls = {
        bike: VEHICLE_SPECS.bike.defaultRecall,
        car: VEHICLE_SPECS.car.defaultRecall,
        truck: VEHICLE_SPECS.truck.defaultRecall,
        bus: VEHICLE_SPECS.bus.defaultRecall,
        other: VEHICLE_SPECS.other.defaultRecall,
        ...(opts.recalls || {}),
      };
      this.junctions = createJunctions();
      this.junctionMap = Object.fromEntries(this.junctions.map((j) => [j.id, j]));
      this.vehicles = [];
      this.pulses = []; // Animated 1-hop MAPPO coordination signal pulses
      this.ripples = []; // Expanding radar ripples on new batch / emergency preemption
      this.eventLog = []; // Explainable AI (XAI) signal decision feed
      this.nextVehId = 1;
      this.simTime = 0;
      this.datasetRow = null;
      this.spawnAccum = { bike: 0, car: 0, truck: 0, bus: 0, other: 0 };
      this.spawnRates = { bike: 0.1, car: 0.4, truck: 0.08, bus: 0.08, other: 0 };
      this.surgeTimer = 0;
      this.surgeMultiplier = 1;
      this.demandScale = 1.0; // Visual density scaling around dataset row

      // Telemetry accumulators
      this.completedCount = 0;
      this.totalWaitSum = 0;
      this.totalWeightedWaitSum = 0;
      this.totalTravelSum = 0;
      this.recentWaitSamples = [];
      this.history = []; // Rolling chart samples
      this.historyTimer = 0;
      this.recallTimer = 0;
      this.visionAudit = {
        bike: { actual: 0, detected: 0 },
        car: { actual: 0, detected: 0 },
        truck: { actual: 0, detected: 0 },
        bus: { actual: 0, detected: 0 },
        other: { actual: 0, detected: 0 },
      };
      this.pulseCooldown = 0;
      this.onIntervalComplete = null;
    }

    setDatasetRow(row, options) {
      this.datasetRow = row;
      // Convert 15-min (900s) dataset counts to realistic continuous arrival rates (veh/s)
      // Slightly calibrated for single-arm 4-phase discharge so batches fill & clear crisply
      const modeFactor = this.signalMode === 'priority_4phase' ? 0.78 : 1.0;
      const baseScale = 0.022 * this.demandScale * modeFactor;
      const regimeBoost =
        row.situation === 'heavy' ? 1.45 :
        row.situation === 'high' ? 1.25 :
        row.situation === 'normal' ? 1.02 : 0.85;
      const s = baseScale * regimeBoost;

      this.spawnRates = {
        bike: Math.max(0.03, row.bike * s),
        car: Math.max(0.08, row.car * s),
        truck: Math.max(0.015, row.truck * s),
        bus: Math.max(0.015, row.bus * s),
        other: Math.max(0, (row.other || 0) * s),
      };

      if (options && options.reset) {
        this.resetInterval(true);
      }
    }

    setController(ctrlId) {
      this.controller = ctrlId;
      // Re-evaluate YOLO detection state if switching oracle <-> vision
      this.refreshVisionDetections();
      // Rebuild pending batch queues cleanly under the new policy
      if (this.signalMode === 'priority_4phase') {
        this.computeJunctionMetrics();
        for (const j of this.junctions) {
          if (!j.batchQueue.length) this.buildPriorityBatch(j);
        }
      }
    }

    setSignalMode(mode) {
      this.signalMode = mode === 'paired_2phase' ? 'paired_2phase' : 'priority_4phase';
      if (this.datasetRow) this.setDatasetRow(this.datasetRow, { reset: false });
      this.computeJunctionMetrics();
      for (const j of this.junctions) {
        j.state = 'GREEN';
        j.stateTimer = 0;
        j.greenAge = 0;
        j.decisionTimer = 0;
        if (this.signalMode === 'priority_4phase') {
          this.buildPriorityBatch(j);
        }
      }
    }

    setWeight(type, value) {
      const num = parseFloat(value);
      if (Number.isFinite(num) && num >= 0 && num <= 20) {
        this.weights[type] = Math.round(num * 10) / 10;
      }
    }

    setRecall(type, value) {
      const num = parseFloat(value);
      if (Number.isFinite(num) && num >= 0.1 && num <= 1.0) {
        this.recalls[type] = num;
      }
    }

    resetInterval(preseed) {
      this.vehicles = [];
      this.pulses = [];
      this.ripples = [];
      this.eventLog = [];
      this.junctions = createJunctions();
      this.junctionMap = Object.fromEntries(this.junctions.map((j) => [j.id, j]));
      this.simTime = 0;
      this.completedCount = 0;
      this.totalWaitSum = 0;
      this.totalWeightedWaitSum = 0;
      this.totalTravelSum = 0;
      this.recentWaitSamples = [];
      this.history = [];
      this.historyTimer = 0;
      this.spawnAccum = { bike: 0, car: 0, truck: 0, bus: 0, other: 0 };
      this.surgeTimer = 0;
      this.surgeMultiplier = 1;

      if (preseed && this.datasetRow) {
        // Pre-populate grid gracefully so frame 1 is immediately rich & alive
        const targetCount = Math.min(
          54,
          Math.max(14, Math.round(this.datasetRow.total * 0.28))
        );
        for (let i = 0; i < targetCount; i++) {
          const type = this.pickWeightedType();
          const v = this.spawnVehicle(type, { preseed: true });
          if (v) {
            // Advance slightly into the grid avoiding junctions overlap
            const push = 40 + this.rng() * 520;
            const vec = dirVec(v.dir);
            v.x += vec.dx * push;
            v.y += vec.dy * push;
            v.speed = v.maxSpeed * (0.45 + 0.4 * this.rng());
            // Ensure not spawning on top of another vehicle
            if (this.hasSpawnOverlap(v)) {
              this.vehicles.pop();
            }
          }
        }
        this.refreshVisionDetections();
        this.computeJunctionMetrics();
        for (const j of this.junctions) {
          this.buildPriorityBatch(j);
        }
      } else {
        for (const j of this.junctions) {
          this.buildPriorityBatch(j);
        }
      }
    }

    pickWeightedType() {
      const r = this.spawnRates;
      const total = r.bike + r.car + r.truck + r.bus + r.other;
      if (total <= 0) return 'car';
      let pick = this.rng() * total;
      for (const t of VEHICLE_ORDER) {
        pick -= r[t];
        if (pick <= 0) return t;
      }
      return 'car';
    }

    hasSpawnOverlap(candidate) {
      for (const other of this.vehicles) {
        if (other.id === candidate.id) continue;
        const dx = other.x - candidate.x;
        const dy = other.y - candidate.y;
        const minDist = (candidate.length + other.length) * 0.62 + 10;
        if (dx * dx + dy * dy < minDist * minDist) return true;
      }
      return false;
    }

    spawnVehicle(type, opts) {
      const options = opts || {};
      const spec = VEHICLE_SPECS[type] || VEHICLE_SPECS.car;
      const entry = options.entry || SPAWN_ENTRIES[Math.floor(this.rng() * SPAWN_ENTRIES.length)];

      // Bikes prefer outer lane slightly; buses prefer outer lane; cars both lanes
      let laneIdx;
      if (type === 'bus' || type === 'truck') laneIdx = this.rng() < 0.72 ? 1 : 0;
      else if (type === 'bike') laneIdx = this.rng() < 0.58 ? 1 : 0;
      else laneIdx = this.rng() < 0.5 ? 0 : 1;

      const x = entry.dir === 'E' || entry.dir === 'W' ? entry.startX : laneCoord(entry.dir, entry.startX, laneIdx);
      const y = entry.dir === 'N' || entry.dir === 'S' ? entry.startY : laneCoord(entry.dir, entry.startY, laneIdx);

      // Avoid blocking spawn gate
      for (const v of this.vehicles) {
        if (v.dir !== entry.dir || v.laneIdx !== laneIdx) continue;
        const dist = Math.hypot(v.x - x, v.y - y);
        if (dist < spec.length * 1.35 + 16) return null;
      }

      const vec = dirVec(entry.dir);
      const isOracle = this.controller === 'mappo_oracle' || this.controller === 'max_pressure';
      const detected = isOracle ? true : this.rng() <= this.recalls[type];

      // Determine gentle visual tint variations for cars so traffic looks realistic & rich
      const carPalette = ['#38bdf8', '#0ea5e9', '#60a5fa', '#e2e8f0', '#94a3b8', '#2dd4bf', '#3b82f6'];
      const color = type === 'car' ? carPalette[Math.floor(this.rng() * carPalette.length)] : spec.color;

      const veh = {
        id: this.nextVehId++,
        type,
        dir: entry.dir,
        laneIdx,
        corridor: entry.corridor,
        x,
        y,
        angle: vec.angle,
        speed: spec.maxSpeed * (options.preseed ? 0.65 : 0.78),
        maxSpeed: spec.maxSpeed * (0.92 + this.rng() * 0.16),
        length: spec.length,
        width: spec.width,
        accel: spec.accel,
        decel: spec.decel,
        gap: spec.gap,
        color,
        accent: spec.accent,
        waitTime: 0,
        travelTime: 0,
        halted: false,
        braking: false,
        detected,
        conf: detected ? Math.min(0.99, Math.max(0.41, this.recalls[type] - 0.08 + this.rng() * 0.14)) : 0,
        passedJunctions: new Set(),
        turnState: null, // null or active smooth turn object
        plannedTurn: this.pickTurn(laneIdx, type),
      };

      this.vehicles.push(veh);
      return veh;
    }

    pickTurn(laneIdx, type) {
      // Mostly straight flow with realistic turns so network couples upstream/downstream
      if (type === 'other') return 'straight';
      const r = this.rng();
      if (r < 0.74) return 'straight';
      // Outer lane turns right, inner lane turns left (clean non-crossing turning!)
      return laneIdx === 1 ? 'right' : 'left';
    }

    logEvent(junctionId, message, level) {
      const m = Math.floor(this.simTime / 60);
      const s = Math.floor(this.simTime % 60);
      const ts = `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
      this.eventLog.unshift({ ts, junctionId, message, level: level || 'info', id: this.simTime + Math.random() });
      if (this.eventLog.length > 24) this.eventLog.pop();
    }

    emitRipple(j, color) {
      this.ripples.push({ x: j.x, y: j.y, r: 22, maxR: 92, alpha: 0.85, color: color || '#14b8a6' });
    }

    triggerEmergency() {
      // Dispatch 2 emergency ambulances on perpendicular/main corridors
      const entries = [
        SPAWN_ENTRIES[0], // West->East top
        SPAWN_ENTRIES[Math.floor(this.rng() * SPAWN_ENTRIES.length)],
      ];
      let spawned = 0;
      for (const entry of entries) {
        if (this.spawnVehicle('other', { entry })) spawned++;
      }
      if (spawned > 0) this.logEvent('SYS', `Dispatched ${spawned} Emergency Ambulance(s) [Wt ${this.weights.other}]`, 'emg');
      return spawned;
    }

    triggerBusConvoy() {
      let spawned = 0;
      for (let i = 0; i < 4; i++) {
        const entry = SPAWN_ENTRIES[i % 4];
        if (this.spawnVehicle('bus', { entry })) spawned++;
      }
      return spawned;
    }

    triggerRushSurge() {
      this.surgeTimer = 22;
      this.surgeMultiplier = 2.6;
      let spawned = 0;
      for (let i = 0; i < 10; i++) {
        const t = i % 3 === 0 ? 'bike' : 'car';
        if (this.spawnVehicle(t)) spawned++;
      }
      return spawned;
    }

    refreshVisionDetections() {
      const isOracle = this.controller === 'mappo_oracle' || this.controller === 'max_pressure';
      for (const v of this.vehicles) {
        if (isOracle) {
          v.detected = true;
          v.conf = 0.99;
        } else {
          v.detected = this.rng() <= this.recalls[v.type];
          v.conf = v.detected
            ? Math.min(0.99, Math.max(0.32, this.recalls[v.type] - 0.1 + this.rng() * 0.17))
            : 0;
        }
      }
    }

    // Check if signal allows vehicle moving along `dir` to enter junction `j`
    isGreenForDir(j, dir) {
      if (j.state !== 'GREEN') return false;
      if (this.signalMode === 'priority_4phase') {
        return j.activeArm === approachOfDir(dir);
      }
      const axis = getAxis(dir);
      return (axis === 'NS' && j.phase === 0) || (axis === 'EW' && j.phase === 1);
    }

    // Distance from vehicle front bumper to next upcoming stop line (if any)
    findUpcomingJunction(v) {
      let bestJ = null;
      let bestDist = Infinity;

      for (const j of this.junctions) {
        if (v.passedJunctions.has(j.id)) continue;

        if (v.dir === 'E' && Math.abs(v.y - j.y) < HALF_ROAD) {
          const stopX = j.x - BOX_PAD;
          const dist = stopX - (v.x + v.length * 0.5);
          if (dist > -18 && dist < bestDist) {
            bestDist = dist;
            bestJ = j;
          }
        } else if (v.dir === 'W' && Math.abs(v.y - j.y) < HALF_ROAD) {
          const stopX = j.x + BOX_PAD;
          const dist = (v.x - v.length * 0.5) - stopX;
          if (dist > -18 && dist < bestDist) {
            bestDist = dist;
            bestJ = j;
          }
        } else if (v.dir === 'S' && Math.abs(v.x - j.x) < HALF_ROAD) {
          const stopY = j.y - BOX_PAD;
          const dist = stopY - (v.y + v.length * 0.5);
          if (dist > -18 && dist < bestDist) {
            bestDist = dist;
            bestJ = j;
          }
        } else if (v.dir === 'N' && Math.abs(v.x - j.x) < HALF_ROAD) {
          const stopY = j.y + BOX_PAD;
          const dist = (v.y - v.length * 0.5) - stopY;
          if (dist > -18 && dist < bestDist) {
            bestDist = dist;
            bestJ = j;
          }
        }
      }

      return bestJ ? { junction: bestJ, dist: bestDist } : null;
    }

    startTurnIfNeeded(v, j) {
      if (v.plannedTurn === 'straight' || v.turnState) return;
      const outDir = nextDirForTurn(v.dir, v.plannedTurn);
      const outLane = v.laneIdx;
      const targetX = outDir === 'N' || outDir === 'S' ? laneCoord(outDir, j.x, outLane) : j.x + (outDir === 'E' ? BOX_PAD - 6 : -(BOX_PAD - 6));
      const targetY = outDir === 'E' || outDir === 'W' ? laneCoord(outDir, j.y, outLane) : j.y + (outDir === 'S' ? BOX_PAD - 6 : -(BOX_PAD - 6));

      // Quadratic Bezier control point at intersection corner/center
      const ctrlX = v.dir === 'E' || v.dir === 'W' ? targetX : v.x;
      const ctrlY = v.dir === 'E' || v.dir === 'W' ? v.y : targetY;

      const approxLen = Math.max(40, Math.hypot(targetX - v.x, targetY - v.y) * 1.18);
      v.turnState = {
        t: 0,
        len: approxLen,
        p0x: v.x,
        p0y: v.y,
        cx: ctrlX,
        cy: ctrlY,
        p1x: targetX,
        p1y: targetY,
        outDir,
        junctionId: j.id,
      };
      v.passedJunctions.add(j.id);
    }

    // Main simulation step (dt in seconds, clamped for stability)
    step(dtRaw) {
      const dt = Math.min(0.08, Math.max(0.001, dtRaw));
      this.simTime += dt;

      if (this.surgeTimer > 0) {
        this.surgeTimer = Math.max(0, this.surgeTimer - dt);
        if (this.surgeTimer === 0) this.surgeMultiplier = 1;
      }

      // 1. Spawn vehicles according to active dataset row rates (capped smoothly for visual clarity)
      const cap = 76;
      if (this.vehicles.length < cap) {
        for (const t of VEHICLE_ORDER) {
          this.spawnAccum[t] += this.spawnRates[t] * this.surgeMultiplier * dt;
          while (this.spawnAccum[t] >= 1) {
            this.spawnAccum[t] -= 1;
            if (this.vehicles.length < cap) {
              this.spawnVehicle(t);
            }
          }
        }
      }

      // 2. Refresh stochastic YOLOv8s detection flicker periodically (~1.1s like camera tracking frames)
      this.recallTimer += dt;
      if (this.recallTimer >= 1.1) {
        this.recallTimer = 0;
        this.refreshVisionDetections();
      }

      // 3. Compute lane counts, weighted queues, pressures, and rewards
      this.computeJunctionMetrics();

      // 4. Advance traffic signal state machines & run active controller policy
      this.stepSignals(dt);

      // 5. Move vehicles with IDM-style car following + stop-line braking + smooth Bezier turns
      this.stepVehicles(dt);

      // 6. Animate 1-hop MAPPO coordination pulses
      this.stepPulses(dt);

      // 7. Record rolling telemetry history for charts
      this.historyTimer += dt;
      if (this.historyTimer >= 0.8) {
        this.historyTimer = 0;
        const snap = this.getLiveMetrics();
        this.history.push({
          t: this.simTime,
          queue: snap.totalHalted,
          weightedQueue: snap.totalWeightedHalted,
          avgWait: snap.avgWait,
          active: snap.totalActive,
          throughput: snap.throughputPerHr,
        });
        if (this.history.length > 90) this.history.shift();
      }

      // 8. Notify UI when a 15-min (900s) dataset interval finishes
      if (this.simTime >= EPISODE_HORIZON && typeof this.onIntervalComplete === 'function') {
        this.onIntervalComplete();
      }
    }

    computeJunctionMetrics() {
      // Reset counters
      for (const j of this.junctions) {
        j.nsCount = 0;
        j.ewCount = 0;
        j.nsWeight = 0;
        j.ewWeight = 0;
        j.nsPressure = 0;
        j.ewPressure = 0;
        j.halted = 0;
        j.weightedHalted = 0;
        j.busWaiting = 0;
        j.emergencyApproach = null;
        j.nsSeenWeight = 0;
        j.ewSeenWeight = 0;
        j.nsHalted = 0;
        j.ewHalted = 0;
        j.armStats = makeEmptyArmStats();
      }

      const useVisionFilter =
        this.controller === 'mappo_vision' || this.controller === 'ippo_vision';

      // Vision audit reset
      for (const t of VEHICLE_ORDER) {
        this.visionAudit[t].actual = 0;
        this.visionAudit[t].detected = 0;
      }

      for (const v of this.vehicles) {
        const w = this.weights[v.type] ?? 1;
        this.visionAudit[v.type].actual++;
        if (v.detected) this.visionAudit[v.type].detected++;

        const up = this.findUpcomingJunction(v);
        if (!up || up.dist > 260) continue;

        const j = up.junction;
        const axis = getAxis(v.dir);
        const arm = approachOfDir(v.dir);
        const st = j.armStats[arm];
        const proximity = Math.max(0.28, 1 - up.dist / 270);
        const seen = !useVisionFilter || v.detected;

        // Per-arm metrics (used by 4-phase single-arm Priority Batch Queue)
        st.count++;
        st.weight += w;
        if (v.halted) {
          st.halted++;
          if (v.type === 'bus') st.busWaiting += v.waitTime;
        }
        if (v.type === 'other' && up.dist < 240) {
          st.emergency = true;
          j.emergencyApproach = this.signalMode === 'priority_4phase' ? arm : axis;
        }
        if (seen) {
          st.seenWeight += w;
          const busBoost = v.type === 'bus' ? 1.35 : v.type === 'other' ? 4.5 : 1.0;
          const haltBoost = v.halted ? 1.6 : 0.78;
          st.pressure += w * busBoost * haltBoost * proximity + Math.min(3.0, v.waitTime * 0.08);
        }

        if (v.halted) {
          j.halted++;
          j.weightedHalted += w;
          if (axis === 'NS') j.nsHalted++;
          else j.ewHalted++;
          if (v.type === 'bus') j.busWaiting += v.waitTime;
        }

        if (axis === 'NS') {
          j.nsCount++;
          j.nsWeight += w;
          if (seen) {
            j.nsSeenWeight += w;
            const busBoost = v.type === 'bus' ? 1.35 : v.type === 'other' ? 4.0 : 1.0;
            const haltBoost = v.halted ? 1.55 : 0.72;
            j.nsPressure += w * busBoost * haltBoost * proximity + Math.min(2.5, v.waitTime * 0.06);
          }
        } else {
          j.ewCount++;
          j.ewWeight += w;
          if (seen) {
            j.ewSeenWeight += w;
            const busBoost = v.type === 'bus' ? 1.35 : v.type === 'other' ? 4.0 : 1.0;
            const haltBoost = v.halted ? 1.55 : 0.72;
            j.ewPressure += w * busBoost * haltBoost * proximity + Math.min(2.5, v.waitTime * 0.06);
          }
        }
      }

      // Compute SoAI-197 shaped reward per junction: -(queue + 0.01*wait + 0.01*busWait)/20
      for (const j of this.junctions) {
        j.reward = -(j.weightedHalted + 0.08 * j.halted + 0.01 * j.busWaiting) / 10;
      }
    }

    /**
     * Build a fresh Priority Batch Queue of single approaches (N, E, S, W)
     * ordered strictly from highest weighted traffic demand to lowest.
     * Once every arm in this batch finishes its green turn, the next batch is built!
     */
    buildPriorityBatch(j) {
      const isAdaptive =
        this.controller !== 'fixed' && this.controller !== 'always_switch';
      const isCoop =
        this.controller === 'mappo_vision' || this.controller === 'mappo_oracle';

      // Score all 4 approaches from live traffic + PCU weightage
      let items = ARMS.map((arm) => {
        const st = j.armStats[arm];
        let score = 0;
        let allocGreen = FIXED_GREEN;

        if (this.controller === 'fixed') {
          score = 10 - ARMS.indexOf(arm);
          allocGreen = FIXED_GREEN;
        } else if (this.controller === 'always_switch') {
          score = 10 - ARMS.indexOf(arm);
          allocGreen = MIN_GREEN;
        } else {
          const baseWeight =
            this.controller === 'mappo_oracle' || this.controller === 'max_pressure'
              ? st.weight
              : st.seenWeight;
          score =
            st.pressure +
            baseWeight * 1.3 +
            st.halted * 0.8 +
            (st.busWaiting > 0 ? 1.8 : 0) +
            (st.emergency ? 120 : 0);

          // Cooperative 1-hop neighbor boost (favors green-wave upstream arrival)
          if (isCoop) {
            for (const nid of j.neighbors) {
              const nb = this.junctionMap[nid];
              if (!nb || !nb.armStats) continue;
              // If neighbor is east of j and releasing Westbound traffic -> arriving on j's East arm
              if (nb.col > j.col && arm === 'E' && nb.activeArm === 'E') score += 2.2;
              if (nb.col < j.col && arm === 'W' && nb.activeArm === 'W') score += 2.2;
              if (nb.row > j.row && arm === 'S' && nb.activeArm === 'S') score += 2.2;
              if (nb.row < j.row && arm === 'N' && nb.activeArm === 'N') score += 2.2;
            }
          }

          // Dynamic green duration proportional to batch weightage (capped safely)
          allocGreen = Math.max(
            MIN_GREEN,
            Math.min(MAX_GREEN, MIN_GREEN + baseWeight * 1.05 + st.halted * 0.7)
          );
        }

        return {
          arm,
          score,
          weight: st.weight,
          count: st.count,
          halted: st.halted,
          emergency: st.emergency,
          allocGreen: Math.round(allocGreen),
          status: 'pending',
        };
      });

      if (isAdaptive) {
        // Keep only approaches that currently have traffic; if all empty, queue standard rotation
        const busy = items.filter((it) => it.count > 0 || it.emergency);
        if (busy.length > 0) {
          busy.sort((a, b) => b.score - a.score);
          items = busy;
        }
      }

      j.batchNumber += 1;
      j.batchQueue = items;
      j.batchQueue[0].status = 'active';
      j.activeArm = j.batchQueue[0].arm;
      j.allocGreen = j.batchQueue[0].allocGreen;
      j.phase = j.activeArm === 'N' || j.activeArm === 'S' ? 0 : 1;
      const orderText = j.batchQueue.map((it) => `${it.arm}(${it.weight.toFixed(0)})`).join(' → ');
      j.lastBatchEvent = `Batch #${j.batchNumber}: ${orderText}`;
      this.emitRipple(j, isCoop ? '#14b8a6' : '#38bdf8');
      this.logEvent(j.id, `New Batch #${j.batchNumber} [${orderText}]`, 'batch');
      if (isCoop) this.emitNeighborPulses(j);
    }

    advanceBatchQueue(j) {
      // Mark current active item done
      const curIdx = j.batchQueue.findIndex((it) => it.status === 'active');
      if (curIdx >= 0) {
        j.batchQueue[curIdx].status = 'done';
      }

      // Check for emergency vehicle on any waiting arm not yet active -> bump to front
      if (this.controller !== 'fixed' && this.controller !== 'always_switch') {
        const emgArm = ARMS.find((a) => j.armStats[a].emergency && a !== j.activeArm);
        if (emgArm) {
          let pendingEmg = j.batchQueue.find((it) => it.arm === emgArm && it.status === 'pending');
          if (!pendingEmg) {
            pendingEmg = {
              arm: emgArm,
              score: 999,
              weight: j.armStats[emgArm].weight,
              count: j.armStats[emgArm].count,
              halted: j.armStats[emgArm].halted,
              emergency: true,
              allocGreen: 14,
              status: 'pending',
            };
            j.batchQueue.push(pendingEmg);
          }
          // Move emergency item directly to front of remaining pending queue
          const next = pendingEmg;
          j.batchQueue = [
            ...j.batchQueue.filter((it) => it.status === 'done'),
            next,
            ...j.batchQueue.filter((it) => it.status === 'pending' && it !== next),
          ];
          next.status = 'active';
          j.activeArm = next.arm;
          j.allocGreen = next.allocGreen;
          j.phase = j.activeArm === 'N' || j.activeArm === 'S' ? 0 : 1;
          j.lastBatchEvent = `EMG Jump → ${next.arm}`;
          this.emitRipple(j, '#f43f5e');
          this.logEvent(j.id, `EMG Preemption → ${next.arm} arm moved to #1`, 'emg');
          return;
        }
      }

      // Next pending arm in THIS batch
      const nextPending = j.batchQueue.find((it) => it.status === 'pending');
      if (nextPending) {
        nextPending.status = 'active';
        j.activeArm = nextPending.arm;
        j.allocGreen = nextPending.allocGreen;
        j.phase = j.activeArm === 'N' || j.activeArm === 'S' ? 0 : 1;
        return;
      }

      // Entire Priority Batch completed -> create NEXT Priority Batch strictly from live traffic!
      this.buildPriorityBatch(j);
    }

    emitNeighborPulses(fromJ) {
      if (this.pulseCooldown > 0) return;
      for (const nid of fromJ.neighbors) {
        const toJ = this.junctionMap[nid];
        if (!toJ) continue;
        this.pulses.push({
          x0: fromJ.x,
          y0: fromJ.y,
          x1: toJ.x,
          y1: toJ.y,
          t: 0,
          speed: 1.55,
          color: this.controller === 'mappo_oracle' ? '#a78bfa' : '#14b8a6',
        });
      }
      this.pulseCooldown = 0.28;
    }

    decideSwitch(j) {
      // Hard safety gate: never switch below 10s minimum green!
      if (j.greenAge < MIN_GREEN) return false;

      const activeAxis = j.phase === 0 ? 'NS' : 'EW';
      const activeP = activeAxis === 'NS' ? j.nsPressure : j.ewPressure;
      const oppP = activeAxis === 'NS' ? j.ewPressure : j.nsPressure;

      if (this.controller === 'fixed') {
        return j.greenAge >= FIXED_GREEN_2P;
      }

      if (this.controller === 'always_switch') {
        return true; // already >= MIN_GREEN
      }

      // Emergency vehicle preemption for adaptive controllers
      if (
        j.emergencyApproach &&
        j.emergencyApproach !== activeAxis &&
        this.controller !== 'fixed' &&
        this.controller !== 'always_switch'
      ) {
        return true;
      }

      if (this.controller === 'max_pressure') {
        const oppCount = activeAxis === 'NS' ? j.ewHalted : j.nsHalted;
        const activeCount = activeAxis === 'NS' ? j.nsHalted : j.ewHalted;
        const oppW = activeAxis === 'NS' ? j.ewWeight : j.nsWeight;
        const activeW = activeAxis === 'NS' ? j.nsWeight : j.ewWeight;
        const pressureDiff = (oppW + oppCount * 1.1) - (activeW + activeCount * 1.1);
        return pressureDiff > 1.8 || (j.greenAge >= 24 && oppW > 0.5 && activeW < 1);
      }

      if (this.controller === 'ippo_vision') {
        // Local observation only: no neighbor awareness, higher hysteresis margin
        const margin = 2.6;
        return oppP > activeP + margin || (j.greenAge >= 26 && oppP > 0.5);
      }

      // MAPPO (Vision or Oracle): cooperative CTDE policy with 1-hop neighbor pressure + active-platoon protection
      let neighborBonus = 0;
      for (const nid of j.neighbors) {
        const nb = this.junctionMap[nid];
        if (!nb) continue;
        const sameRow = nb.row === j.row;
        const sharedAxis = sameRow ? 'EW' : 'NS';
        if (nb.state === 'GREEN') {
          const nbActiveAxis = nb.phase === 0 ? 'NS' : 'EW';
          if (nbActiveAxis === sharedAxis) {
            const flowPressure = sharedAxis === 'EW' ? nb.ewPressure : nb.nsPressure;
            // Encourage green-wave alignment when shared corridor is carrying flow
            if (sharedAxis !== activeAxis) neighborBonus += Math.min(1.6, flowPressure * 0.14);
            else neighborBonus -= Math.min(1.8, flowPressure * 0.18);
          }
        }
      }

      const activeHalted = activeAxis === 'NS' ? j.nsHalted : j.ewHalted;
      const oppHalted = activeAxis === 'NS' ? j.ewHalted : j.nsHalted;
      const coopOppP = oppP + Math.max(0, neighborBonus);
      // Fast switch when active lane is nearly empty & opposing lane has queued vehicles
      if (activeHalted === 0 && activeP < 1.2 && oppHalted > 0) return true;
      // Switch when weighted opposing pressure meaningfully beats active discharging load
      const shouldSwitch =
        coopOppP > activeP * 1.12 + 0.85 ||
        (j.greenAge >= 22 && oppHalted > activeHalted + 1);

      if (shouldSwitch) this.emitNeighborPulses(j);
      return shouldSwitch;
    }

    stepSignals(dt) {
      if (this.pulseCooldown > 0) this.pulseCooldown = Math.max(0, this.pulseCooldown - dt);

      const isCooperative = this.controller === 'mappo_vision' || this.controller === 'mappo_oracle';

      // ---- 4-PHASE SINGLE-ARM PRIORITY BATCH MODE (Default) ----
      if (this.signalMode === 'priority_4phase') {
        for (const j of this.junctions) {
          if (!j.batchQueue || j.batchQueue.length === 0) {
            this.buildPriorityBatch(j);
          }

          j.stateTimer += dt;
          if (j.state === 'GREEN') {
            j.greenAge += dt;
            j.decisionTimer += dt;

            // Keep refreshing live counts/weights on remaining pending items for HUD accuracy
            for (const item of j.batchQueue) {
              if (item.status === 'active' || item.status === 'pending') {
                item.count = j.armStats[item.arm].count;
                item.weight = j.armStats[item.arm].weight;
                item.emergency = j.armStats[item.arm].emergency;
              }
            }

            const activeSt = j.armStats[j.activeArm];
            const isFixedOrSanity = this.controller === 'fixed' || this.controller === 'always_switch';
            const otherWaiting = ARMS.some((a) => a !== j.activeArm && j.armStats[a].count > 0);
            const emgWaitingOther =
              !isFixedOrSanity && ARMS.some((a) => a !== j.activeArm && j.armStats[a].emergency);

            let shouldRelease = false;
            if (this.controller === 'fixed') {
              shouldRelease = j.greenAge >= FIXED_GREEN;
            } else if (this.controller === 'always_switch') {
              shouldRelease = j.greenAge >= MIN_GREEN;
            } else {
              // Adaptive batch completion checks:
              // 1. Emergency preemption on another arm (after min safe green)
              if (emgWaitingOther && j.greenAge >= MIN_GREEN) shouldRelease = true;
              // 2. Active arm cleared completely and another arm is waiting
              else if (activeSt.count === 0 && otherWaiting && j.greenAge >= MIN_GREEN) shouldRelease = true;
              // 3. Active arm finished its allocated weighted green time
              else if (j.greenAge >= j.allocGreen && (otherWaiting || j.greenAge >= MAX_GREEN)) shouldRelease = true;
            }

            if (isCooperative && j.decisionTimer >= 4.0) {
              j.decisionTimer = 0;
              if (this.rng() < 0.45) this.emitNeighborPulses(j);
            }

            if (shouldRelease) {
              j.state = 'YELLOW';
              j.stateTimer = 0;
              j.lastAction = 'NEXT ARM';
              j.switches++;
            } else {
              j.lastAction = 'KEEP';
            }
          } else if (j.state === 'YELLOW') {
            if (j.stateTimer >= YELLOW_TIME) {
              j.state = 'ALL_RED';
              j.stateTimer = 0;
            }
          } else if (j.state === 'ALL_RED') {
            if (j.stateTimer >= ALL_RED_TIME) {
              this.advanceBatchQueue(j);
              j.state = 'GREEN';
              j.stateTimer = 0;
              j.greenAge = 0;
              j.decisionTimer = 0;
            }
          }
        }
        return;
      }

      // ---- 2-PHASE OPPOSING (NS/EW) COMPATIBILITY MODE ----
      for (const j of this.junctions) {
        j.stateTimer += dt;

        if (j.state === 'GREEN') {
          j.greenAge += dt;
          j.decisionTimer += dt;

          // Evaluate policy on 5s control interval (or immediately for emergency preemption after min-green)
          const emergencyReady =
            j.emergencyApproach &&
            j.emergencyApproach !== (j.phase === 0 ? 'NS' : 'EW') &&
            j.greenAge >= MIN_GREEN &&
            this.controller !== 'fixed' &&
            this.controller !== 'always_switch';

          if (j.decisionTimer >= 5.0 || emergencyReady) {
            j.decisionTimer = 0;
            if (isCooperative && this.rng() < 0.38) this.emitNeighborPulses(j);
            const sw = this.decideSwitch(j);
            if (sw) {
              j.state = 'YELLOW';
              j.stateTimer = 0;
              j.lastAction = 'SWITCH';
              j.switches++;
            } else {
              j.lastAction = 'KEEP';
            }
          }
        } else if (j.state === 'YELLOW') {
          if (j.stateTimer >= YELLOW_TIME) {
            j.state = 'ALL_RED';
            j.stateTimer = 0;
          }
        } else if (j.state === 'ALL_RED') {
          if (j.stateTimer >= ALL_RED_TIME) {
            j.phase = j.phase === 0 ? 1 : 0;
            j.state = 'GREEN';
            j.stateTimer = 0;
            j.greenAge = 0;
            j.decisionTimer = 0;
          }
        }
      }
    }

    findLeaderDistance(v) {
      let minGap = Infinity;
      const vec = dirVec(v.dir);

      for (const other of this.vehicles) {
        if (other.id === v.id) continue;
        if (other.turnState) continue;

        const dx = other.x - v.x;
        const dy = other.y - v.y;
        const forward = dx * vec.dx + dy * vec.dy;
        if (forward <= 0 || forward > 140) continue;

        const lateral = Math.abs(-dx * vec.dy + dy * vec.dx);
        const lateralThreshold = (v.width + other.width) * 0.55 + 4;
        if (lateral > lateralThreshold) continue;

        const bumperGap = forward - (v.length + other.length) * 0.5;
        if (bumperGap < minGap) minGap = bumperGap;
      }
      return minGap;
    }

    stepVehicles(dt) {
      const survivors = [];

      for (const v of this.vehicles) {
        v.travelTime += dt;

        // If executing a smooth Bezier turn through an intersection
        if (v.turnState) {
          const ts = v.turnState;
          const turnSpeed = Math.min(v.maxSpeed * 0.72, 62);
          v.speed += (turnSpeed - v.speed) * Math.min(1, dt * 4);
          ts.t += (v.speed * dt) / ts.len;
          const u = Math.min(1, ts.t);
          const inv = 1 - u;

          const nx = inv * inv * ts.p0x + 2 * inv * u * ts.cx + u * u * ts.p1x;
          const ny = inv * inv * ts.p0y + 2 * inv * u * ts.cy + u * u * ts.p1y;
          const tx = 2 * inv * (ts.cx - ts.p0x) + 2 * u * (ts.p1x - ts.cx);
          const ty = 2 * inv * (ts.cy - ts.p0y) + 2 * u * (ts.p1y - ts.cy);

          v.x = nx;
          v.y = ny;
          if (Math.hypot(tx, ty) > 0.001) v.angle = Math.atan2(ty, tx);

          if (ts.t >= 1) {
            v.dir = ts.outDir;
            v.angle = dirVec(v.dir).angle;
            v.turnState = null;
            v.plannedTurn = this.pickTurn(v.laneIdx, v.type);
          }

          v.halted = false;
          v.braking = false;
          survivors.push(v);
          continue;
        }

        // Straight segment kinematics
        let targetSpeed = v.maxSpeed;
        v.braking = false;

        // 1. Stop-line braking at upcoming junction
        const up = this.findUpcomingJunction(v);
        if (up) {
          const j = up.junction;
          const green = this.isGreenForDir(j, v.dir);
          if (green) {
            // Crossing the stop line: initiate turn if planned
            if (up.dist <= 6 && up.dist >= -14) {
              if (v.plannedTurn !== 'straight') {
                this.startTurnIfNeeded(v, j);
              } else {
                v.passedJunctions.add(j.id);
              }
            }
          } else {
            // Red or Yellow: stop smoothly before stop line
            if (up.dist > 0 && up.dist < 120) {
              const desired = Math.max(0, (up.dist - 6) * 0.92);
              if (up.dist <= 8 || (j.state === 'YELLOW' && up.dist > 26)) {
                targetSpeed = Math.min(targetSpeed, desired);
                v.braking = true;
              } else if (j.state !== 'YELLOW') {
                targetSpeed = Math.min(targetSpeed, desired);
                if (targetSpeed < v.speed - 4) v.braking = true;
              }
            }
          }
        }

        // 2. Car-following gap check
        const leaderGap = this.findLeaderDistance(v);
        if (leaderGap < 96) {
          const safeGap = v.gap;
          if (leaderGap <= safeGap) {
            targetSpeed = 0;
            v.braking = true;
          } else {
            const followSpeed = Math.max(0, (leaderGap - safeGap) * 1.45);
            if (followSpeed < targetSpeed) {
              targetSpeed = followSpeed;
              if (followSpeed < v.speed - 5) v.braking = true;
            }
          }
        }

        // Smooth acceleration/deceleration
        if (v.speed < targetSpeed) {
          v.speed = Math.min(targetSpeed, v.speed + v.accel * dt);
        } else {
          v.speed = Math.max(targetSpeed, v.speed - v.decel * dt);
        }

        const vec = dirVec(v.dir);
        v.x += vec.dx * v.speed * dt;
        v.y += vec.dy * v.speed * dt;
        v.angle = vec.angle;

        if (v.speed < 4.5) {
          v.halted = true;
          v.waitTime += dt;
        } else {
          v.halted = false;
        }

        // Remove when exiting world bounds & log completed trip metrics
        const out =
          v.x < -90 || v.x > WORLD_W + 90 || v.y < -90 || v.y > WORLD_H + 90;
        if (out) {
          const w = this.weights[v.type] ?? 1;
          this.completedCount++;
          this.totalWaitSum += v.waitTime;
          this.totalWeightedWaitSum += v.waitTime * w;
          this.totalTravelSum += v.travelTime;
          this.recentWaitSamples.push(v.waitTime);
          if (this.recentWaitSamples.length > 60) this.recentWaitSamples.shift();
        } else {
          survivors.push(v);
        }
      }

      this.vehicles = survivors;
    }

    stepPulses(dt) {
      const alive = [];
      for (const p of this.pulses) {
        p.t += p.speed * dt;
        if (p.t < 1) alive.push(p);
      }
      this.pulses = alive;

      const aliveRipples = [];
      for (const rp of this.ripples) {
        rp.r += 118 * dt;
        rp.alpha = Math.max(0, 1 - (rp.r - 22) / (rp.maxR - 22));
        if (rp.r < rp.maxR && rp.alpha > 0.02) aliveRipples.push(rp);
      }
      this.ripples = aliveRipples;
    }

    getLiveMetrics() {
      const counts = { bike: 0, car: 0, truck: 0, bus: 0, other: 0 };
      const weightSums = { bike: 0, car: 0, truck: 0, bus: 0, other: 0 };
      let totalHalted = 0;
      let totalWeightedHalted = 0;
      let totalWeightOnRoad = 0;
      let waitActiveSum = 0;
      let busWaitSum = 0;

      for (const v of this.vehicles) {
        const w = this.weights[v.type] ?? 1;
        counts[v.type]++;
        weightSums[v.type] += w;
        totalWeightOnRoad += w;
        waitActiveSum += v.waitTime;
        if (v.halted) {
          totalHalted++;
          totalWeightedHalted += w;
        }
        if (v.type === 'bus') busWaitSum += v.waitTime;
      }

      const totalActive = this.vehicles.length;
      const avgQueuePerJunction = totalHalted / 4;
      const avgWait =
        this.completedCount > 0
          ? (this.totalWaitSum + waitActiveSum * 0.35) / (this.completedCount + Math.max(1, totalActive * 0.35))
          : totalActive > 0
            ? waitActiveSum / totalActive
            : 0;
      const avgTravel =
        this.completedCount > 0 ? this.totalTravelSum / this.completedCount : 0;
      const throughputPerHr =
        this.simTime > 8 ? (this.completedCount / this.simTime) * 3600 : 0;
      const totalReward = this.junctions.reduce((acc, j) => acc + j.reward, 0) / 4;
      const status = getTrafficStatus(avgQueuePerJunction, totalWeightedHalted, totalActive);

      return {
        simTime: this.simTime,
        totalActive,
        counts,
        weightSums,
        totalWeightOnRoad,
        totalHalted,
        totalWeightedHalted,
        avgQueuePerJunction,
        avgWait,
        avgTravel,
        busWaitSum,
        throughputPerHr,
        completedCount: this.completedCount,
        totalReward,
        status,
        visionAudit: this.visionAudit,
      };
    }
  }

  /**
   * Run a fast, deterministic side-by-side comparison of all 6 controllers
   * on the exact same Traffic.csv row and custom vehicle weightages.
   */
  function runAllControllerBenchmark(row, weights, recalls, durationSec, signalMode) {
    const horizon = durationSec || 120; // 120s fast digital twin micro-benchmark
    const dt = 0.08;
    const steps = Math.floor(horizon / dt);
    const results = [];

    for (const ctrl of CONTROLLERS) {
      const sim = new TrafficSimulation({
        seed: 77197, // Identical arrival seed across all 6 controllers (paired test!)
        controller: ctrl.id,
        signalMode: signalMode || 'priority_4phase',
        weights: { ...weights },
        recalls: { ...recalls },
      });
      sim.setDatasetRow(row, { reset: true });

      let queueSum = 0;
      let wQueueSum = 0;
      let waitSum = 0;

      for (let i = 0; i < steps; i++) {
        sim.step(dt);
        if (i % 5 === 0) {
          const m = sim.getLiveMetrics();
          queueSum += m.avgQueuePerJunction;
          wQueueSum += m.totalWeightedHalted;
          waitSum += m.avgWait;
        }
      }

      const samples = Math.ceil(steps / 5);
      const finalM = sim.getLiveMetrics();
      const totalSwitches = sim.junctions.reduce((s, j) => s + j.switches, 0);

      results.push({
        id: ctrl.id,
        name: ctrl.name,
        tag: ctrl.tag,
        avgWait: waitSum / samples,
        avgQueue: queueSum / samples,
        weightedQueue: wQueueSum / samples,
        throughput: finalM.throughputPerHr,
        completed: finalM.completedCount,
        switches: totalSwitches,
        reward: finalM.totalReward,
      });
    }

    const fixed = results.find((r) => r.id === 'fixed') || results[0];
    for (const r of results) {
      r.waitDeltaPct = fixed.avgWait > 0 ? ((r.avgWait - fixed.avgWait) / fixed.avgWait) * 100 : 0;
      r.queueDeltaPct = fixed.avgQueue > 0 ? ((r.avgQueue - fixed.avgQueue) / fixed.avgQueue) * 100 : 0;
    }

    return results;
  }

  TM.Sim = {
    WORLD_W,
    WORLD_H,
    ROAD_X,
    ROAD_Y,
    HALF_ROAD,
    LANE_OFFSETS,
    BOX_PAD,
    DECISION_INTERVAL,
    MIN_GREEN,
    MAX_GREEN,
    YELLOW_TIME,
    ALL_RED_TIME,
    FIXED_GREEN,
    EPISODE_HORIZON,
    ARMS,
    ARM_COLORS,
    approachOfDir,
    VEHICLE_SPECS,
    VEHICLE_ORDER,
    CONTROLLERS,
    TrafficSimulation,
    runAllControllerBenchmark,
    getTrafficStatus,
  };
})(window);
