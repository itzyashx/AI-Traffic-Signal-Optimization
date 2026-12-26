/* ============================================================================
 * TrafficMARL — High-Level 60fps HiDPI Canvas 2D Digital Twin Renderer
 * Renders a realistic architectural 2x2 smart-city intersection network with:
 *   - Textured roads, zebra crosswalks, lane arrows, sidewalks & trees
 *   - Architectural rooftops with shadows, skylights, solar panels, HVAC units
 *   - Dynamic Day/Night lighting with streetlamps & vehicle headlight cones
 *   - Detailed vector vehicles (bike, car, truck, bus, emergency ambulance)
 *   - Upright high-contrast Weightage Number Badges on every vehicle
 *   - Live YOLOv8s corner-bracket bounding boxes + MISSED detection indicators
 *   - Realistic Red/Amber/Green signal heads, phase countdown rings & pressure pills
 *   - Animated 1-hop MAPPO coordination fiber pulses between J1-J2-J3-J4
 * ============================================================================ */
(function (global) {
  'use strict';

  const TM = (global.TrafficMARL = global.TrafficMARL || {});
  const { WORLD_W, WORLD_H, ROAD_X, ROAD_Y, HALF_ROAD, LANE_OFFSETS, BOX_PAD, MIN_GREEN, YELLOW_TIME, ALL_RED_TIME, VEHICLE_SPECS, ARMS, ARM_COLORS } = TM.Sim;

  function roundRectPath(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
  }

  function formatWeight(w) {
    return Number.isInteger(w) ? String(w) : w.toFixed(1);
  }

  class CityRenderer {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.scale = 1;
      this.offsetX = 0;
      this.offsetY = 0;
      this.viewW = WORLD_W;
      this.viewH = WORLD_H;

      this.layers = {
        weights: true,
        yolo: true,
        links: true,
        heatmap: true,
        buildings: true,
        autoDayNight: false,
      };
      this.theme = 'dark'; // 'dark' | 'day'
      this.hoveredJunctionId = null;
      this.selectedJunctionId = null;
      this.hoveredVehicleId = null;

      this.cityLayout = this.buildCityLayout();
      this.resize();
    }

    screenToWorld(clientX, clientY) {
      const rect = this.canvas.getBoundingClientRect();
      const sx = clientX - rect.left;
      const sy = clientY - rect.top;
      return {
        x: (sx - this.offsetX) / this.scale,
        y: (sy - this.offsetY) / this.scale,
        sx,
        sy,
      };
    }

    buildCityLayout() {
      // 9 city blocks defined by grid edges
      const xBounds = [
        [0, ROAD_X[0] - HALF_ROAD],
        [ROAD_X[0] + HALF_ROAD, ROAD_X[1] - HALF_ROAD],
        [ROAD_X[1] + HALF_ROAD, WORLD_W],
      ];
      const yBounds = [
        [0, ROAD_Y[0] - HALF_ROAD],
        [ROAD_Y[0] + HALF_ROAD, ROAD_Y[1] - HALF_ROAD],
        [ROAD_Y[1] + HALF_ROAD, WORLD_H],
      ];

      const blocks = [];
      const buildings = [];
      const trees = [];
      let seed = 1091;
      const rnd = () => {
        seed = (seed * 1664525 + 1013904223) >>> 0;
        return seed / 4294967296;
      };

      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          const [x0, x1] = xBounds[c];
          const [y0, y1] = yBounds[r];
          const pad = 12;
          const bx = x0 + (c === 0 ? 4 : pad);
          const by = y0 + (r === 0 ? 4 : pad);
          const bw = x1 - (c === 2 ? 4 : pad) - bx;
          const bh = y1 - (r === 2 ? 4 : pad) - by;

          blocks.push({ r, c, x: x0, y: y0, w: x1 - x0, h: y1 - y0, ix: bx, iy: by, iw: bw, ih: bh });

          // Add curated architectural buildings inside each block
          const isCenterPark = r === 1 && c === 1;
          if (isCenterPark) {
            // Central smart-city plaza with circular water feature & twin modern pavilions
            buildings.push({ x: bx + 18, y: by + 18, w: 72, h: bh - 36, hLvl: 2, style: 'solar', tint: '#1e293b' });
            buildings.push({ x: bx + bw - 90, y: by + 18, w: 72, h: bh - 36, hLvl: 3, style: 'glass', tint: '#1b2b3f' });
            // Plaza trees
            for (let t = 0; t < 8; t++) {
              const ang = (t / 8) * Math.PI * 2;
              trees.push({
                x: bx + bw / 2 + Math.cos(ang) * 44,
                y: by + bh / 2 + Math.sin(ang) * 44,
                rad: 9 + rnd() * 4,
              });
            }
          } else {
            // Split block into 2-3 clean buildings
            const horizontal = bw > bh * 1.25;
            if (horizontal) {
              const gap = 12;
              const w1 = (bw - gap - 18) * (0.44 + rnd() * 0.14);
              const w2 = bw - gap - 18 - w1;
              buildings.push({
                x: bx + 9,
                y: by + 10,
                w: w1,
                h: bh - 20,
                hLvl: 1 + Math.floor(rnd() * 3),
                style: rnd() < 0.35 ? 'solar' : rnd() < 0.65 ? 'glass' : 'hvac',
                tint: rnd() < 0.5 ? '#1e293b' : '#172336',
              });
              buildings.push({
                x: bx + 9 + w1 + gap,
                y: by + 10,
                w: w2,
                h: bh - 20,
                hLvl: 1 + Math.floor(rnd() * 3),
                style: rnd() < 0.4 ? 'hvac' : 'terrace',
                tint: rnd() < 0.5 ? '#1a2639' : '#213047',
              });
            } else {
              const gap = 12;
              const h1 = (bh - gap - 18) * (0.42 + rnd() * 0.16);
              const h2 = bh - gap - 18 - h1;
              buildings.push({
                x: bx + 10,
                y: by + 9,
                w: bw - 20,
                h: h1,
                hLvl: 2 + Math.floor(rnd() * 2),
                style: rnd() < 0.45 ? 'glass' : 'hvac',
                tint: '#1d2b40',
              });
              buildings.push({
                x: bx + 10,
                y: by + 9 + h1 + gap,
                w: bw - 20,
                h: h2,
                hLvl: 1 + Math.floor(rnd() * 2),
                style: rnd() < 0.5 ? 'solar' : 'terrace',
                tint: '#162133',
              });
            }

            // Perimeter boulevard trees
            const numTrees = 3 + Math.floor(rnd() * 3);
            for (let t = 0; t < numTrees; t++) {
              const side = t % 2;
              const tx = side === 0 ? bx + 12 + rnd() * (bw - 24) : bx + (rnd() < 0.5 ? 5 : bw - 5);
              const ty = side === 0 ? by + (rnd() < 0.5 ? 5 : bh - 5) : by + 12 + rnd() * (bh - 24);
              trees.push({ x: tx, y: ty, rad: 7 + rnd() * 4.5 });
            }
          }
        }
      }

      // Streetlamps near all 4 intersections
      const lamps = [];
      for (const rx of ROAD_X) {
        for (const ry of ROAD_Y) {
          const d = HALF_ROAD + 14;
          lamps.push({ x: rx - d, y: ry - d });
          lamps.push({ x: rx + d, y: ry - d });
          lamps.push({ x: rx - d, y: ry + d });
          lamps.push({ x: rx + d, y: ry + d });
        }
      }

      return { blocks, buildings, trees, lamps };
    }

    resize() {
      const parent = this.canvas.parentElement;
      if (!parent) return;
      const rect = parent.getBoundingClientRect();
      this.viewW = Math.max(320, rect.width);
      this.viewH = Math.max(240, rect.height);
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);

      this.canvas.width = Math.round(this.viewW * this.dpr);
      this.canvas.height = Math.round(this.viewH * this.dpr);
      this.canvas.style.width = `${this.viewW}px`;
      this.canvas.style.height = `${this.viewH}px`;

      // Fit cleanly with breathing room below top floating HUD strip
      const topReserve = 50;
      const bottomReserve = 34;
      const availH = Math.max(180, this.viewH - topReserve - bottomReserve);
      const sx = this.viewW / WORLD_W;
      const sy = availH / WORLD_H;
      this.scale = Math.min(sx, sy) * 0.99;
      this.offsetX = (this.viewW - WORLD_W * this.scale) * 0.5;
      this.offsetY = topReserve + (availH - WORLD_H * this.scale) * 0.5;
    }

    getPalette(sim) {
      let isDay = this.theme === 'day';
      if (this.layers.autoDayNight && sim.datasetRow) {
        const hr = sim.datasetRow.hour;
        isDay = hr >= 6.5 && hr <= 18.2;
      }

      if (isDay) {
        return {
          isDay: true,
          ground: '#d4dde7',
          sidewalk: '#e8edf4',
          curb: '#b8c4d4',
          asphalt: '#2f3744',
          asphaltEdge: '#232a35',
          junctionBox: '#29313d',
          lineWhite: 'rgba(255, 255, 255, 0.72)',
          lineYellow: '#eab308',
          treeOuter: '#2d6a4f',
          treeInner: '#52b788',
          grass: '#bcd8c1',
          bldgBase: '#cbd5e1',
          bldgTop: '#e2e8f0',
          bldgStroke: '#94a3b8',
          shadow: 'rgba(15, 23, 42, 0.18)',
          plazaWater: '#38bdf8',
          gridLine: 'rgba(15, 23, 42, 0.045)',
        };
      }

      return {
        isDay: false,
        ground: '#0c1322',
        sidewalk: '#152033',
        curb: '#23334d',
        asphalt: '#161e2c',
        asphaltEdge: '#0f1622',
        junctionBox: '#141c29',
        lineWhite: 'rgba(226, 232, 240, 0.42)',
        lineYellow: 'rgba(245, 158, 11, 0.78)',
        treeOuter: '#0d3b32',
        treeInner: '#156151',
        grass: '#0f2827',
        bldgBase: '#111b2e',
        bldgTop: '#1a2740',
        bldgStroke: 'rgba(148, 163, 184, 0.16)',
        shadow: 'rgba(0, 0, 0, 0.48)',
        plazaWater: '#0e4a69',
        gridLine: 'rgba(56, 189, 248, 0.035)',
      };
    }

    render(sim, nowMs) {
      const ctx = this.ctx;
      const pal = this.getPalette(sim);
      const tSec = nowMs * 0.001;

      ctx.save();
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

      // Full bleed backdrop
      ctx.fillStyle = pal.ground;
      ctx.fillRect(0, 0, this.viewW, this.viewH);

      // Enter world space
      ctx.translate(this.offsetX, this.offsetY);
      ctx.scale(this.scale, this.scale);

      // 1. Subtle urban ground grid
      this.drawGroundGrid(ctx, pal);

      // 2. Sidewalks & landscaped blocks
      this.drawBlocks(ctx, pal);

      // 3. Roads, dividers, crosswalks, arrows & stop bars
      this.drawRoads(ctx, pal, sim, tSec);

      // 4. Optional congestion heat strips on approaches
      if (this.layers.heatmap) {
        this.drawHeatStrips(ctx, sim);
      }

      // 5. Optional CCTV scan cones at intersection corners
      if (this.layers.yolo) {
        this.drawCctvCones(ctx, sim, tSec, pal);
      }

      // 6. 1-hop MAPPO coordination fiber links & animated pulses
      if (this.layers.links) {
        this.drawCoordinationLinks(ctx, sim, tSec);
      }

      // 7. Architectural buildings & trees (with soft drop shadows)
      if (this.layers.buildings) {
        this.drawBuildingsAndTrees(ctx, pal, tSec);
      }

      // 8. Vehicles (headlights at night, shadows, crisp vector bodies)
      this.drawVehicles(ctx, sim, pal, tSec);

      // 9. Streetlamps warm glow (night mode)
      if (!pal.isDay) {
        this.drawStreetlamps(ctx);
      }

      // 10. YOLOv8s detection bounding boxes (or missed dashed boxes)
      if (this.layers.yolo) {
        this.drawYoloOverlays(ctx, sim);
      }

      // 11. Upright Weightage Number Badges on every vehicle
      if (this.layers.weights) {
        this.drawWeightBadges(ctx, sim);
      }

      // 11.5 Expanding radar ripples for New Priority Batch / Emergency preemption
      this.drawRipples(ctx, sim);

      // 12. Traffic light signal heads, junction phase rings & pressure pills
      this.drawJunctionSignals(ctx, sim, pal, tSec);

      ctx.restore();
    }

    drawRipples(ctx, sim) {
      if (!sim.ripples || !sim.ripples.length) return;
      ctx.save();
      for (const rp of sim.ripples) {
        ctx.strokeStyle = rp.color;
        ctx.globalAlpha = rp.alpha;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.arc(rp.x, rp.y, rp.r, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      ctx.restore();
    }

    drawGroundGrid(ctx, pal) {
      ctx.strokeStyle = pal.gridLine;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = 0; x <= WORLD_W; x += 40) {
        ctx.moveTo(x, 0);
        ctx.lineTo(x, WORLD_H);
      }
      for (let y = 0; y <= WORLD_H; y += 40) {
        ctx.moveTo(0, y);
        ctx.lineTo(WORLD_W, y);
      }
      ctx.stroke();
    }

    drawBlocks(ctx, pal) {
      for (const b of this.cityLayout.blocks) {
        // Sidewalk apron
        ctx.fillStyle = pal.sidewalk;
        roundRectPath(ctx, b.x, b.y, b.w, b.h, 14);
        ctx.fill();
        ctx.strokeStyle = pal.curb;
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // Subtle green lawn border for pocket park / plaza
        const isCenter = b.r === 1 && b.c === 1;
        ctx.fillStyle = isCenter ? pal.grass : (pal.isDay ? '#cfd9e3' : '#101a2c');
        roundRectPath(ctx, b.ix, b.iy, b.iw, b.ih, 10);
        ctx.fill();

        if (isCenter) {
          // Central smart-city fountain / plaza ring
          const cx = b.ix + b.iw / 2;
          const cy = b.iy + b.ih / 2;
          ctx.beginPath();
          ctx.arc(cx, cy, 32, 0, Math.PI * 2);
          ctx.fillStyle = pal.sidewalk;
          ctx.fill();

          ctx.beginPath();
          ctx.arc(cx, cy, 24, 0, Math.PI * 2);
          ctx.fillStyle = pal.plazaWater;
          ctx.fill();

          ctx.beginPath();
          ctx.arc(cx, cy, 12, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(255,255,255,0.28)';
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      }
    }

    drawRoads(ctx, pal, sim, tSec) {
      // Road shoulders
      ctx.fillStyle = pal.asphaltEdge;
      for (const rx of ROAD_X) ctx.fillRect(rx - HALF_ROAD - 2, -60, HALF_ROAD * 2 + 4, WORLD_H + 120);
      for (const ry of ROAD_Y) ctx.fillRect(-60, ry - HALF_ROAD - 2, WORLD_W + 120, HALF_ROAD * 2 + 4);

      // Primary asphalt
      ctx.fillStyle = pal.asphalt;
      for (const rx of ROAD_X) ctx.fillRect(rx - HALF_ROAD, -60, HALF_ROAD * 2, WORLD_H + 120);
      for (const ry of ROAD_Y) ctx.fillRect(-60, ry - HALF_ROAD, WORLD_W + 120, HALF_ROAD * 2);

      // Double-yellow center medians (skip intersection boxes)
      ctx.strokeStyle = pal.lineYellow;
      ctx.lineWidth = 1.7;
      for (const rx of ROAD_X) {
        const segs = [
          [-50, ROAD_Y[0] - BOX_PAD - 14],
          [ROAD_Y[0] + BOX_PAD + 14, ROAD_Y[1] - BOX_PAD - 14],
          [ROAD_Y[1] + BOX_PAD + 14, WORLD_H + 50],
        ];
        for (const [y0, y1] of segs) {
          ctx.beginPath();
          ctx.moveTo(rx - 2.2, y0);
          ctx.lineTo(rx - 2.2, y1);
          ctx.moveTo(rx + 2.2, y0);
          ctx.lineTo(rx + 2.2, y1);
          ctx.stroke();
        }
      }
      for (const ry of ROAD_Y) {
        const segs = [
          [-50, ROAD_X[0] - BOX_PAD - 14],
          [ROAD_X[0] + BOX_PAD + 14, ROAD_X[1] - BOX_PAD - 14],
          [ROAD_X[1] + BOX_PAD + 14, WORLD_W + 50],
        ];
        for (const [x0, x1] of segs) {
          ctx.beginPath();
          ctx.moveTo(x0, ry - 2.2);
          ctx.lineTo(x1, ry - 2.2);
          ctx.moveTo(x0, ry + 2.2);
          ctx.lineTo(x1, ry + 2.2);
          ctx.stroke();
        }
      }

      // Dashed white lane dividers
      ctx.strokeStyle = pal.lineWhite;
      ctx.lineWidth = 1.3;
      ctx.setLineDash([12, 12]);
      const midLaneOff = (LANE_OFFSETS[0] + LANE_OFFSETS[1]) * 0.5;
      for (const rx of ROAD_X) {
        const segs = [
          [-50, ROAD_Y[0] - BOX_PAD - 16],
          [ROAD_Y[0] + BOX_PAD + 16, ROAD_Y[1] - BOX_PAD - 16],
          [ROAD_Y[1] + BOX_PAD + 16, WORLD_H + 50],
        ];
        for (const [y0, y1] of segs) {
          ctx.beginPath();
          ctx.moveTo(rx - midLaneOff, y0);
          ctx.lineTo(rx - midLaneOff, y1);
          ctx.moveTo(rx + midLaneOff, y0);
          ctx.lineTo(rx + midLaneOff, y1);
          ctx.stroke();
        }
      }
      for (const ry of ROAD_Y) {
        const segs = [
          [-50, ROAD_X[0] - BOX_PAD - 16],
          [ROAD_X[0] + BOX_PAD + 16, ROAD_X[1] - BOX_PAD - 16],
          [ROAD_X[1] + BOX_PAD + 16, WORLD_W + 50],
        ];
        for (const [x0, x1] of segs) {
          ctx.beginPath();
          ctx.moveTo(x0, ry - midLaneOff);
          ctx.lineTo(x1, ry - midLaneOff);
          ctx.moveTo(x0, ry + midLaneOff);
          ctx.lineTo(x1, ry + midLaneOff);
          ctx.stroke();
        }
      }
      ctx.setLineDash([]);

      // Junction boxes, zebra crosswalks, stop lines & active green-wave flow arrows
      for (const j of sim.junctions) {
        ctx.fillStyle = pal.junctionBox;
        ctx.fillRect(j.x - HALF_ROAD, j.y - HALF_ROAD, HALF_ROAD * 2, HALF_ROAD * 2);

        // Subtle intersection box diagonal hash
        ctx.strokeStyle = pal.isDay ? 'rgba(255,255,255,0.08)' : 'rgba(148,163,184,0.08)';
        ctx.lineWidth = 1;
        ctx.strokeRect(j.x - HALF_ROAD + 4, j.y - HALF_ROAD + 4, HALF_ROAD * 2 - 8, HALF_ROAD * 2 - 8);

        // Zebra crosswalks (4 sides)
        ctx.fillStyle = pal.isDay ? 'rgba(255,255,255,0.75)' : 'rgba(226,232,240,0.28)';
        for (let i = -38; i <= 32; i += 10) {
          // Top & Bottom
          ctx.fillRect(j.x + i, j.y - HALF_ROAD - 11, 5.5, 11);
          ctx.fillRect(j.x + i, j.y + HALF_ROAD, 5.5, 11);
          // Left & Right
          ctx.fillRect(j.x - HALF_ROAD - 11, j.y + i, 11, 5.5);
          ctx.fillRect(j.x + HALF_ROAD, j.y + i, 11, 5.5);
        }

        // Stop lines (tinted accurately by active signal — ONLY 1 GREEN in 4-phase Priority Batch mode!)
        const is4p = sim.signalMode === 'priority_4phase';
        const armLight = (arm) => {
          if (j.state === 'ALL_RED') return '#f43f5e';
          if (is4p) {
            if (j.activeArm !== arm) return '#f43f5e';
            return j.state === 'GREEN' ? '#22c55e' : '#f59e0b';
          }
          const activeAxis = j.phase === 0 ? 'NS' : 'EW';
          const armAxis = arm === 'N' || arm === 'S' ? 'NS' : 'EW';
          if (activeAxis !== armAxis) return '#f43f5e';
          return j.state === 'GREEN' ? '#22c55e' : '#f59e0b';
        };

        // North arm (entering Southbound, top-left half)
        ctx.fillStyle = armLight('N');
        ctx.fillRect(j.x - HALF_ROAD + 4, j.y - BOX_PAD - 3, HALF_ROAD - 7, 3.5);
        // South arm (entering Northbound, bottom-right half)
        ctx.fillStyle = armLight('S');
        ctx.fillRect(j.x + 3, j.y + BOX_PAD, HALF_ROAD - 7, 3.5);
        // West arm (entering Eastbound, left-bottom half)
        ctx.fillStyle = armLight('W');
        ctx.fillRect(j.x - BOX_PAD - 3, j.y + 3, 3.5, HALF_ROAD - 7);
        // East arm (entering Westbound, right-top half)
        ctx.fillStyle = armLight('E');
        ctx.fillRect(j.x + BOX_PAD, j.y - HALF_ROAD + 4, 3.5, HALF_ROAD - 7);

        // Animated green directional flow arrow inside junction box
        const pulse = 0.28 + 0.2 * Math.sin(tSec * 4.8);
        if (j.state === 'GREEN') {
          ctx.strokeStyle = `rgba(34, 197, 94, ${pulse})`;
          ctx.lineWidth = 2.8;
          if (is4p) {
            // Single unmistakable directional arrow for the ONE open approach!
            if (j.activeArm === 'N') this.drawFlowArrow(ctx, j.x - 24, j.y - 34, j.x - 24, j.y + 34);
            else if (j.activeArm === 'S') this.drawFlowArrow(ctx, j.x + 24, j.y + 34, j.x + 24, j.y - 34);
            else if (j.activeArm === 'W') this.drawFlowArrow(ctx, j.x - 34, j.y + 24, j.x + 34, j.y + 24);
            else if (j.activeArm === 'E') this.drawFlowArrow(ctx, j.x + 34, j.y - 24, j.x - 34, j.y - 24);
          } else if (j.phase === 0) {
            this.drawFlowArrow(ctx, j.x - 24, j.y - 26, j.x - 24, j.y + 26);
            this.drawFlowArrow(ctx, j.x + 24, j.y + 26, j.x + 24, j.y - 26);
          } else {
            this.drawFlowArrow(ctx, j.x - 26, j.y + 24, j.x + 26, j.y + 24);
            this.drawFlowArrow(ctx, j.x + 26, j.y - 24, j.x - 26, j.y - 24);
          }
        }
      }
    }

    drawFlowArrow(ctx, x0, y0, x1, y1) {
      const ang = Math.atan2(y1 - y0, x1 - x0);
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - Math.cos(ang - 0.6) * 8, y1 - Math.sin(ang - 0.6) * 8);
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - Math.cos(ang + 0.6) * 8, y1 - Math.sin(ang + 0.6) * 8);
      ctx.stroke();
    }

    drawHeatStrips(ctx, sim) {
      const heatColor = (w) => {
        if (w < 2.5) return 'rgba(34, 197, 94, 0.14)';
        if (w < 7) return 'rgba(245, 158, 11, 0.24)';
        return 'rgba(244, 63, 94, 0.34)';
      };

      for (const j of sim.junctions) {
        if (sim.signalMode === 'priority_4phase' && j.armStats) {
          const nw = j.armStats.N.weight;
          const sw = j.armStats.S.weight;
          const ww = j.armStats.W.weight;
          const ew = j.armStats.E.weight;
          if (nw > 0.4) {
            const h = Math.min(130, 26 + nw * 11);
            ctx.fillStyle = heatColor(nw * 1.15);
            ctx.fillRect(j.x - HALF_ROAD + 4, j.y - BOX_PAD - h, HALF_ROAD - 7, h);
          }
          if (sw > 0.4) {
            const h = Math.min(130, 26 + sw * 11);
            ctx.fillStyle = heatColor(sw * 1.15);
            ctx.fillRect(j.x + 3, j.y + BOX_PAD, HALF_ROAD - 7, h);
          }
          if (ww > 0.4) {
            const w = Math.min(130, 26 + ww * 11);
            ctx.fillStyle = heatColor(ww * 1.15);
            ctx.fillRect(j.x - BOX_PAD - w, j.y + 3, w, HALF_ROAD - 7);
          }
          if (ew > 0.4) {
            const w = Math.min(130, 26 + ew * 11);
            ctx.fillStyle = heatColor(ew * 1.15);
            ctx.fillRect(j.x + BOX_PAD, j.y - HALF_ROAD + 4, w, HALF_ROAD - 7);
          }
        } else {
          if (j.nsWeight > 0.5) {
            const h = Math.min(135, 28 + j.nsWeight * 8.5);
            ctx.fillStyle = heatColor(j.nsWeight);
            ctx.fillRect(j.x - HALF_ROAD + 4, j.y - BOX_PAD - h, HALF_ROAD - 7, h);
            ctx.fillRect(j.x + 3, j.y + BOX_PAD, HALF_ROAD - 7, h);
          }
          if (j.ewWeight > 0.5) {
            const w = Math.min(135, 28 + j.ewWeight * 8.5);
            ctx.fillStyle = heatColor(j.ewWeight);
            ctx.fillRect(j.x - BOX_PAD - w, j.y + 3, w, HALF_ROAD - 7);
            ctx.fillRect(j.x + BOX_PAD, j.y - HALF_ROAD + 4, w, HALF_ROAD - 7);
          }
        }
      }
    }

    drawCctvCones(ctx, sim, tSec, pal) {
      const baseAlpha = pal.isDay ? 0.06 : 0.075;
      for (const j of sim.junctions) {
        const sweep = Math.sin(tSec * 0.9 + j.row + j.col) * 0.12;
        const corners = [
          { x: j.x - HALF_ROAD - 12, y: j.y - HALF_ROAD - 12, a: Math.PI * 0.25 + sweep },
          { x: j.x + HALF_ROAD + 12, y: j.y + HALF_ROAD + 12, a: -Math.PI * 0.75 + sweep },
        ];
        for (const c of corners) {
          ctx.save();
          const grad = ctx.createRadialGradient(c.x, c.y, 4, c.x, c.y, 92);
          grad.addColorStop(0, `rgba(20, 184, 166, ${baseAlpha * 2.2})`);
          grad.addColorStop(1, 'rgba(20, 184, 166, 0)');
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.moveTo(c.x, c.y);
          ctx.arc(c.x, c.y, 92, c.a - 0.36, c.a + 0.36);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
      }
    }

    drawCoordinationLinks(ctx, sim, tSec) {
      const isCoop = sim.controller === 'mappo_vision' || sim.controller === 'mappo_oracle';
      const pairs = [
        ['J1', 'J2'],
        ['J3', 'J4'],
        ['J1', 'J3'],
        ['J2', 'J4'],
      ];

      ctx.save();
      ctx.setLineDash(isCoop ? [8, 8] : [3, 12]);
      ctx.lineDashOffset = isCoop ? -tSec * 24 : 0;
      ctx.strokeStyle = isCoop
        ? sim.controller === 'mappo_oracle'
          ? 'rgba(167, 139, 250, 0.42)'
          : 'rgba(20, 184, 166, 0.42)'
        : 'rgba(100, 116, 139, 0.16)';
      ctx.lineWidth = isCoop ? 2.1 : 1;

      for (const [aId, bId] of pairs) {
        const a = sim.junctionMap[aId];
        const b = sim.junctionMap[bId];
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      // Moving coordination telemetry packets
      for (const p of sim.pulses) {
        const px = p.x0 + (p.x1 - p.x0) * p.t;
        const py = p.y0 + (p.y1 - p.y0) * p.t;
        const glow = ctx.createRadialGradient(px, py, 1, px, py, 13);
        glow.addColorStop(0, p.color);
        glow.addColorStop(1, 'rgba(20, 184, 166, 0)');
        ctx.fillStyle = glow;
        ctx.beginPath();
        ctx.arc(px, py, 13, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.arc(px, py, 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    drawBuildingsAndTrees(ctx, pal) {
      // Buildings with subtle architectural rooftop details
      for (const b of this.cityLayout.buildings) {
        const sh = 6 + b.hLvl * 3;
        // Drop shadow
        ctx.fillStyle = pal.shadow;
        roundRectPath(ctx, b.x + sh, b.y + sh, b.w, b.h, 8);
        ctx.fill();

        // Main roof body
        ctx.fillStyle = pal.isDay ? pal.bldgTop : b.tint;
        roundRectPath(ctx, b.x, b.y, b.w, b.h, 8);
        ctx.fill();
        ctx.strokeStyle = pal.bldgStroke;
        ctx.lineWidth = 1.2;
        ctx.stroke();

        // Inner roof parapet tier
        ctx.fillStyle = pal.isDay ? '#f1f5f9' : 'rgba(255, 255, 255, 0.035)';
        roundRectPath(ctx, b.x + 8, b.y + 8, Math.max(8, b.w - 16), Math.max(8, b.h - 16), 5);
        ctx.fill();

        if (b.style === 'solar' && b.w > 54 && b.h > 44) {
          // Solar panel array
          ctx.fillStyle = pal.isDay ? '#1e3a5f' : 'rgba(56, 189, 248, 0.22)';
          const cols = Math.max(2, Math.floor((b.w - 28) / 22));
          for (let i = 0; i < cols; i++) {
            ctx.fillRect(b.x + 14 + i * 21, b.y + 16, 15, Math.min(28, b.h - 32));
          }
        } else if (b.style === 'glass' && b.w > 48 && b.h > 44) {
          // Skylight strip
          ctx.fillStyle = pal.isDay ? 'rgba(56, 189, 248, 0.35)' : 'rgba(20, 184, 166, 0.16)';
          roundRectPath(ctx, b.x + 14, b.y + b.h * 0.34, Math.max(12, b.w - 28), Math.max(10, b.h * 0.32), 4);
          ctx.fill();
        } else if (b.style === 'hvac' && b.w > 48 && b.h > 44) {
          // Rooftop HVAC units
          ctx.fillStyle = pal.isDay ? '#cbd5e1' : 'rgba(148, 163, 184, 0.14)';
          ctx.fillRect(b.x + 14, b.y + 14, 14, 14);
          ctx.fillRect(b.x + 34, b.y + 14, 14, 14);
        }
      }

      // Canopy Trees
      for (const tr of this.cityLayout.trees) {
        ctx.fillStyle = pal.shadow;
        ctx.beginPath();
        ctx.arc(tr.x + 3, tr.y + 3, tr.rad, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = pal.treeOuter;
        ctx.beginPath();
        ctx.arc(tr.x, tr.y, tr.rad, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = pal.treeInner;
        ctx.beginPath();
        ctx.arc(tr.x - tr.rad * 0.2, tr.y - tr.rad * 0.2, tr.rad * 0.62, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    drawStreetlamps(ctx) {
      for (const l of this.cityLayout.lamps) {
        const g = ctx.createRadialGradient(l.x, l.y, 1, l.x, l.y, 34);
        g.addColorStop(0, 'rgba(253, 224, 71, 0.22)');
        g.addColorStop(1, 'rgba(253, 224, 71, 0)');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(l.x, l.y, 34, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = '#fde68a';
        ctx.beginPath();
        ctx.arc(l.x, l.y, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    drawVehicles(ctx, sim, pal, tSec) {
      for (const v of sim.vehicles) {
        ctx.save();
        ctx.translate(v.x, v.y);
        ctx.rotate(v.angle);

        const hl = v.length * 0.5;
        const hw = v.width * 0.5;

        // Night headlight cones
        if (!pal.isDay) {
          const coneLen = v.type === 'bike' ? 24 : 38;
          const grad = ctx.createLinearGradient(hl, 0, hl + coneLen, 0);
          grad.addColorStop(0, 'rgba(254, 249, 195, 0.28)');
          grad.addColorStop(1, 'rgba(254, 249, 195, 0)');
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.moveTo(hl, -hw * 0.72);
          ctx.lineTo(hl + coneLen, -hw * 1.45);
          ctx.lineTo(hl + coneLen, hw * 1.45);
          ctx.lineTo(hl, hw * 0.72);
          ctx.closePath();
          ctx.fill();
        }

        // Soft drop shadow
        ctx.fillStyle = 'rgba(0, 0, 0, 0.42)';
        roundRectPath(ctx, -hl + 2, -hw + 2.5, v.length, v.width, v.type === 'bike' ? 4 : 4.5);
        ctx.fill();

        if (v.type === 'bike') {
          // Motorcycle chassis + wheels
          ctx.fillStyle = '#1e293b';
          roundRectPath(ctx, -hl, -hw * 0.55, v.length, v.width * 0.55, 3);
          ctx.fill();
          ctx.fillStyle = v.color;
          roundRectPath(ctx, -hl * 0.55, -hw * 0.85, v.length * 0.58, v.width * 0.85, 3);
          ctx.fill();
          // Rider helmet
          ctx.fillStyle = '#f8fafc';
          ctx.beginPath();
          ctx.arc(-1, 0, 3.3, 0, Math.PI * 2);
          ctx.fill();
        } else if (v.type === 'car') {
          // Car body
          ctx.fillStyle = v.color;
          roundRectPath(ctx, -hl, -hw, v.length, v.width, 4.5);
          ctx.fill();
          // Windshield + rear glass
          ctx.fillStyle = 'rgba(15, 23, 42, 0.78)';
          roundRectPath(ctx, -hl * 0.58, -hw + 2.1, v.length * 0.62, v.width - 4.2, 2.5);
          ctx.fill();
          // Roof panel highlight
          ctx.fillStyle = v.color;
          roundRectPath(ctx, -hl * 0.34, -hw + 2.6, v.length * 0.34, v.width - 5.2, 1.8);
          ctx.fill();
        } else if (v.type === 'truck') {
          // Freight trailer
          ctx.fillStyle = '#e2e8f0';
          roundRectPath(ctx, -hl, -hw, v.length * 0.72, v.width, 2.5);
          ctx.fill();
          ctx.strokeStyle = v.color;
          ctx.lineWidth = 1.6;
          ctx.stroke();
          // Ribbed trailer lines
          ctx.strokeStyle = 'rgba(15,23,42,0.2)';
          ctx.lineWidth = 0.8;
          ctx.beginPath();
          for (let rx = -hl + 7; rx < hl * 0.35; rx += 7) {
            ctx.moveTo(rx, -hw + 2);
            ctx.lineTo(rx, hw - 2);
          }
          ctx.stroke();
          // Tractor cab
          ctx.fillStyle = v.color;
          roundRectPath(ctx, hl * 0.45, -hw + 1, v.length * 0.27, v.width - 2, 3);
          ctx.fill();
          ctx.fillStyle = 'rgba(15, 23, 42, 0.76)';
          ctx.fillRect(hl * 0.72, -hw + 2.5, 4.5, v.width - 5);
        } else if (v.type === 'bus') {
          // Transit bus body
          ctx.fillStyle = v.color;
          roundRectPath(ctx, -hl, -hw, v.length, v.width, 4);
          ctx.fill();
          // Front windshield
          ctx.fillStyle = '#0f172a';
          ctx.fillRect(hl - 7, -hw + 2, 5.5, v.width - 4);
          // Roof AC pods
          ctx.fillStyle = '#fef3c7';
          roundRectPath(ctx, -hl + 9, -hw + 4, 11, v.width - 8, 2);
          ctx.fill();
          roundRectPath(ctx, 2, -hw + 4, 9, v.width - 8, 2);
          ctx.fill();
          // Subtle priority pulsing beacon
          const beacon = 0.45 + 0.55 * Math.sin(tSec * 8 + v.id);
          ctx.fillStyle = `rgba(255, 251, 235, ${beacon})`;
          ctx.beginPath();
          ctx.arc(hl - 10, 0, 2.2, 0, Math.PI * 2);
          ctx.fill();
        } else {
          // Emergency Ambulance ('other')
          ctx.fillStyle = '#ffffff';
          roundRectPath(ctx, -hl, -hw, v.length, v.width, 3.5);
          ctx.fill();
          ctx.strokeStyle = '#f43f5e';
          ctx.lineWidth = 1.6;
          ctx.stroke();
          // Medical cross
          ctx.fillStyle = '#e11d48';
          ctx.fillRect(-5, -1.6, 8, 3.2);
          ctx.fillRect(-2.6, -4, 3.2, 8);
          // Flashing red/blue siren halo
          const flash = Math.sin(tSec * 16 + v.id) > 0;
          ctx.fillStyle = flash ? 'rgba(244, 63, 94, 0.72)' : 'rgba(56, 189, 248, 0.72)';
          ctx.beginPath();
          ctx.arc(hl - 7, flash ? -4 : 4, 8, 0, Math.PI * 2);
          ctx.fill();
        }

        // Crisp brake lights when halted or braking
        if (v.braking || v.halted) {
          ctx.fillStyle = '#ff2d55';
          ctx.shadowColor = '#ff2d55';
          ctx.shadowBlur = 7;
          ctx.fillRect(-hl - 1, -hw + 1.5, 2.4, 3.2);
          ctx.fillRect(-hl - 1, hw - 4.7, 2.4, 3.2);
          ctx.shadowBlur = 0;
        }

        ctx.restore();
      }
    }

    drawYoloOverlays(ctx, sim) {
      ctx.save();
      ctx.font = '700 8px "JetBrains Mono", Consolas, monospace';
      ctx.textBaseline = 'bottom';

      for (const v of sim.vehicles) {
        const pad = 5;
        const bw = Math.max(20, Math.abs(Math.cos(v.angle)) * v.length + Math.abs(Math.sin(v.angle)) * v.width) + pad * 2;
        const bh = Math.max(16, Math.abs(Math.sin(v.angle)) * v.length + Math.abs(Math.cos(v.angle)) * v.width) + pad * 2;
        const x0 = v.x - bw * 0.5;
        const y0 = v.y - bh * 0.5;

        if (!v.detected) {
          // Missed detection due to YOLOv8s per-class recall dropout
          ctx.strokeStyle = 'rgba(244, 63, 94, 0.78)';
          ctx.lineWidth = 1.2;
          ctx.setLineDash([3, 3]);
          ctx.strokeRect(x0, y0, bw, bh);
          ctx.setLineDash([]);
          ctx.fillStyle = 'rgba(244, 63, 94, 0.9)';
          ctx.fillText('MISS', x0, y0 - 1.5);
          continue;
        }

        const col = (VEHICLE_SPECS[v.type] && VEHICLE_SPECS[v.type].color) || '#14b8a6';
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.35;
        const cl = 5;

        // Corner brackets (modern YOLOv8 inference visual)
        ctx.beginPath();
        // TL
        ctx.moveTo(x0, y0 + cl); ctx.lineTo(x0, y0); ctx.lineTo(x0 + cl, y0);
        // TR
        ctx.moveTo(x0 + bw - cl, y0); ctx.lineTo(x0 + bw, y0); ctx.lineTo(x0 + bw, y0 + cl);
        // BL
        ctx.moveTo(x0, y0 + bh - cl); ctx.lineTo(x0, y0 + bh); ctx.lineTo(x0 + cl, y0 + bh);
        // BR
        ctx.moveTo(x0 + bw - cl, y0 + bh); ctx.lineTo(x0 + bw, y0 + bh); ctx.lineTo(x0 + bw, y0 + bh - cl);
        ctx.stroke();

        // Tiny conf label on buses/trucks/emergencies or when zoomed nicely
        if (v.type === 'bus' || v.type === 'other' || v.type === 'truck' || v.halted) {
          const lbl = `${VEHICLE_SPECS[v.type].label} ${Math.round(v.conf * 100)}%`;
          ctx.fillStyle = 'rgba(7, 11, 20, 0.8)';
          const tw = ctx.measureText(lbl).width + 4;
          ctx.fillRect(x0, y0 - 10, tw, 9.5);
          ctx.fillStyle = col;
          ctx.fillText(lbl, x0 + 2, y0 - 1.5);
        }
      }
      ctx.restore();
    }

    drawWeightBadges(ctx, sim) {
      ctx.save();
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.font = '800 8.5px "JetBrains Mono", Consolas, monospace';

      for (const v of sim.vehicles) {
        const w = sim.weights[v.type] ?? 1;
        const spec = VEHICLE_SPECS[v.type] || VEHICLE_SPECS.car;
        const txt = formatWeight(w);
        const pillW = Math.max(15, txt.length * 6 + 6);
        const pillH = 12;

        // Crisp dark pill with color-coded border centered upright on vehicle
        const bx = v.x - pillW * 0.5;
        const by = v.y - pillH * 0.5;

        ctx.fillStyle = 'rgba(7, 11, 20, 0.90)';
        roundRectPath(ctx, bx, by, pillW, pillH, 6);
        ctx.fill();

        ctx.strokeStyle = v.detected ? spec.color : '#f43f5e';
        ctx.lineWidth = 1.3;
        ctx.stroke();

        ctx.fillStyle = v.detected ? '#f8fafc' : '#fda4af';
        ctx.fillText(txt, v.x, v.y + 0.5);
      }
      ctx.restore();
    }

    drawJunctionSignals(ctx, sim, pal, tSec) {
      const is4p = sim.signalMode === 'priority_4phase';

      for (const j of sim.junctions) {
        const getArmLight = (arm) => {
          if (j.state === 'ALL_RED') return 'red';
          if (is4p) {
            if (j.activeArm !== arm) return 'red';
            return j.state === 'GREEN' ? 'green' : 'yellow';
          }
          const axis = arm === 'N' || arm === 'S' ? 0 : 1;
          if (j.phase !== axis) return 'red';
          return j.state === 'GREEN' ? 'green' : 'yellow';
        };

        const nLight = getArmLight('N');
        const sLight = getArmLight('S');
        const wLight = getArmLight('W');
        const eLight = getArmLight('E');

        // 4 Physical Traffic Signal Heads mounted cleanly at approach corners
        this.drawSignalPod(ctx, j.x - HALF_ROAD - 16, j.y - BOX_PAD - 12, nLight, 'V'); // North arm
        this.drawSignalPod(ctx, j.x + HALF_ROAD + 4, j.y + BOX_PAD - 12, sLight, 'V');  // South arm
        this.drawSignalPod(ctx, j.x - BOX_PAD - 16, j.y + HALF_ROAD + 4, wLight, 'H');  // West arm
        this.drawSignalPod(ctx, j.x + BOX_PAD - 10, j.y - HALF_ROAD - 16, eLight, 'H'); // East arm

        // Central junction control hub & countdown progress ring
        const r = 22;
        const isSelected = this.selectedJunctionId === j.id;
        const isHovered = this.hoveredJunctionId === j.id;
        if (isSelected || isHovered) {
          ctx.save();
          ctx.strokeStyle = isSelected ? '#14b8a6' : 'rgba(56, 189, 248, 0.72)';
          ctx.lineWidth = isSelected ? 2.5 : 1.6;
          ctx.setLineDash(isSelected ? [] : [5, 5]);
          ctx.strokeRect(j.x - HALF_ROAD - 4, j.y - HALF_ROAD - 4, HALF_ROAD * 2 + 8, HALF_ROAD * 2 + 8);
          ctx.restore();
        }

        const phaseColor =
          j.state === 'ALL_RED' ? '#f43f5e' :
          j.state === 'YELLOW' ? '#f59e0b' :
          is4p ? '#22c55e' : (j.phase === 0 ? '#22c55e' : '#38bdf8');

        // Soft aura
        ctx.fillStyle = 'rgba(7, 11, 20, 0.92)';
        ctx.beginPath();
        ctx.arc(j.x, j.y, r, 0, Math.PI * 2);
        ctx.fill();

        // Progress arc
        let frac = 0;
        const targetGreen = is4p ? Math.max(1, j.allocGreen || 16) : 30;
        if (j.state === 'GREEN') frac = Math.min(1, j.greenAge / targetGreen);
        else if (j.state === 'YELLOW') frac = Math.min(1, j.stateTimer / YELLOW_TIME);
        else frac = Math.min(1, j.stateTimer / ALL_RED_TIME);

        ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.arc(j.x, j.y, r - 1.5, 0, Math.PI * 2);
        ctx.stroke();

        ctx.strokeStyle = phaseColor;
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.arc(j.x, j.y, r - 1.5, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * frac);
        ctx.stroke();

        // Junction ID + active single arm + countdown text
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = '#f8fafc';
        ctx.font = '800 9px "JetBrains Mono", Consolas, monospace';
        ctx.fillText(is4p ? `${j.id}·B${j.batchNumber}` : j.id, j.x, j.y - 6);

        ctx.fillStyle = phaseColor;
        ctx.font = '800 8.5px "JetBrains Mono", Consolas, monospace';
        const rem = is4p ? Math.max(0, Math.ceil((j.allocGreen || MIN_GREEN) - j.greenAge)) : Math.floor(j.greenAge);
        const sub =
          j.state === 'ALL_RED' ? 'RED' :
          j.state === 'YELLOW' ? 'YLW' :
          is4p ? `${j.activeArm} ${rem}s` : `${j.phase === 0 ? 'NS' : 'EW'} ${rem}s`;
        ctx.fillText(sub, j.x, j.y + 5.5);

        // Min-Green lock indicator tick
        if (j.state === 'GREEN' && j.greenAge < MIN_GREEN) {
          ctx.fillStyle = '#f59e0b';
          ctx.beginPath();
          ctx.arc(j.x + r - 3, j.y - r + 4, 3.2, 0, Math.PI * 2);
          ctx.fill();
        }

        // Batch progress dots (right beneath junction hub for 4-phase mode)
        if (is4p && j.batchQueue && j.batchQueue.length > 0) {
          const dots = j.batchQueue;
          const totalW = (dots.length - 1) * 7.5;
          dots.forEach((it, idx) => {
            const dx = j.x - totalW * 0.5 + idx * 7.5;
            const dy = j.y + r + 5;
            ctx.beginPath();
            ctx.arc(dx, dy, it.status === 'active' ? 3 : 2.3, 0, Math.PI * 2);
            if (it.status === 'active') {
              ctx.fillStyle = '#22c55e';
              ctx.fill();
            } else if (it.status === 'done') {
              ctx.fillStyle = '#14b8a6';
              ctx.fill();
            } else {
              ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
              ctx.fill();
              ctx.strokeStyle = it.emergency ? '#f43f5e' : 'rgba(148, 163, 184, 0.7)';
              ctx.lineWidth = 1;
              ctx.stroke();
            }
          });
        }

        // Approach Weightage + Priority Batch Rank Pills
        if (is4p && j.armStats) {
          const rankMap = {};
          (j.batchQueue || []).forEach((it, idx) => {
            rankMap[it.arm] = { rank: idx + 1, status: it.status, emg: it.emergency };
          });

          const armPillPositions = {
            N: { x: j.x - HALF_ROAD - 44, y: j.y - BOX_PAD - 26, light: nLight },
            S: { x: j.x + HALF_ROAD + 44, y: j.y + BOX_PAD + 26, light: sLight },
            W: { x: j.x - BOX_PAD - 44, y: j.y + HALF_ROAD + 22, light: wLight },
            E: { x: j.x + BOX_PAD + 44, y: j.y - HALF_ROAD - 22, light: eLight },
          };

          for (const arm of ARMS) {
            const st = j.armStats[arm];
            const rm = rankMap[arm];
            const pos = armPillPositions[arm];
            if (st.weight <= 0 && (!rm || rm.status === 'done')) continue;

            const isAct = rm && rm.status === 'active' && j.activeArm === arm;
            const prefix =
              isAct ? `▶#${rm.rank} ` :
              rm && rm.status === 'pending' ? `#${rm.rank} ` :
              rm && rm.status === 'done' ? `✓ ` : '';
            const label = `${prefix}${arm} ${formatWeight(st.weight)}`;
            const col =
              rm && rm.emg ? '#f43f5e' :
              isAct && j.state === 'GREEN' ? '#22c55e' :
              isAct && j.state === 'YELLOW' ? '#f59e0b' :
              rm && rm.status === 'done' ? '#64748b' : '#cbd5e1';

            this.drawApproachPill(ctx, pos.x, pos.y, label, col);
          }
        } else {
          if (j.nsWeight > 0) {
            this.drawApproachPill(
              ctx,
              j.x - HALF_ROAD - 42,
              j.y - BOX_PAD - 26,
              `NS W:${formatWeight(j.nsWeight)}`,
              nLight === 'green' ? '#22c55e' : '#94a3b8'
            );
          }
          if (j.ewWeight > 0) {
            this.drawApproachPill(
              ctx,
              j.x + BOX_PAD + 38,
              j.y - HALF_ROAD - 28,
              `EW W:${formatWeight(j.ewWeight)}`,
              eLight === 'green' ? '#38bdf8' : '#94a3b8'
            );
          }
        }
      }
    }

    drawApproachPill(ctx, x, y, text, color) {
      ctx.save();
      ctx.font = '700 8.5px "JetBrains Mono", Consolas, monospace';
      const tw = ctx.measureText(text).width + 10;
      const th = 15;
      ctx.fillStyle = 'rgba(7, 11, 20, 0.85)';
      roundRectPath(ctx, x - tw * 0.5, y - th * 0.5, tw, th, 7.5);
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = color === '#94a3b8' ? '#cbd5e1' : color;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, x, y + 0.5);
      ctx.restore();
    }

    drawSignalPod(ctx, x, y, state, orient) {
      const w = orient === 'V' ? 12 : 28;
      const h = orient === 'V' ? 28 : 12;

      ctx.save();
      ctx.fillStyle = '#070b14';
      roundRectPath(ctx, x, y, w, h, 4);
      ctx.fill();
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
      ctx.lineWidth = 0.9;
      ctx.stroke();

      const lamps = [
        { key: 'red', color: '#ff3b5c', off: '#3a1420' },
        { key: 'yellow', color: '#fbbf24', off: '#3a2c10' },
        { key: 'green', color: '#22c55e', off: '#10311f' },
      ];

      lamps.forEach((l, idx) => {
        const cx = orient === 'V' ? x + 6 : x + 5.5 + idx * 8.5;
        const cy = orient === 'V' ? y + 5.5 + idx * 8.5 : y + 6;
        const active = state === l.key;

        if (active) {
          const glow = ctx.createRadialGradient(cx, cy, 0.5, cx, cy, 9.5);
          glow.addColorStop(0, l.color);
          glow.addColorStop(1, 'rgba(0,0,0,0)');
          ctx.fillStyle = glow;
          ctx.beginPath();
          ctx.arc(cx, cy, 9.5, 0, Math.PI * 2);
          ctx.fill();
        }

        ctx.fillStyle = active ? l.color : l.off;
        ctx.beginPath();
        ctx.arc(cx, cy, 2.9, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.restore();
    }
  }

  TM.CityRenderer = CityRenderer;
})(window);
