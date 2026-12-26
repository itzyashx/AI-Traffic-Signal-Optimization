/* ============================================================================
 * TrafficMARL — Crisp HiDPI Canvas Telemetry Charts (Zero CDN dependencies)
 *   1. 24-Hour Dataset Demand Curve (stacked Car/Bike/Bus/Truck + playhead)
 *   2. Live Queue & Weighted Pressure Sparkline
 *   3. Weighted Approach Pressure Bar Chart (J1-J4: NS vs EW)
 * ============================================================================ */
(function (global) {
  'use strict';

  const TM = (global.TrafficMARL = global.TrafficMARL || {});

  function setupCanvas(canvas) {
    const parent = canvas.parentElement;
    if (!parent) return null;
    const rect = parent.getBoundingClientRect();
    const w = Math.max(80, rect.width);
    const h = Math.max(40, rect.height);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.round(w * dpr);
    const targetH = Math.round(h * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function drawDemandChart(canvas, dataset, activeIndex, isDay) {
    const s = setupCanvas(canvas);
    if (!s || !dataset || !dataset.rows.length) return;
    const { ctx, w, h } = s;

    const activeRow = dataset.rows[activeIndex] || dataset.rows[0];
    const dayRows = dataset.rows.filter((r) => r.day === activeRow.day);
    const series = dayRows.length >= 24 ? dayRows : dataset.rows.slice(0, 96);

    const maxTot = Math.max(120, ...series.map((r) => r.total));
    const padL = 24;
    const padR = 8;
    const padT = 6;
    const padB = 14;
    const cw = w - padL - padR;
    const ch = h - padT - padB;
    const barW = Math.max(1.5, cw / series.length - 0.6);

    // Subtle horizontal grid lines
    ctx.strokeStyle = isDay ? 'rgba(15,23,42,0.08)' : 'rgba(148,163,184,0.12)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT + ch * 0.5);
    ctx.lineTo(w - padR, padT + ch * 0.5);
    ctx.moveTo(padL, padT + ch);
    ctx.lineTo(w - padR, padT + ch);
    ctx.stroke();

    // Stacked bars: Car, Bike, Bus, Truck
    series.forEach((r, i) => {
      const x = padL + (i / series.length) * cw;
      const isActive = r.index === activeRow.index;
      let yBottom = padT + ch;

      const stacks = [
        { val: r.car, color: isActive ? '#7dd3fc' : 'rgba(56, 189, 248, 0.72)' },
        { val: r.bike, color: isActive ? '#86efac' : 'rgba(34, 197, 94, 0.72)' },
        { val: r.bus, color: isActive ? '#fde68a' : 'rgba(245, 158, 11, 0.80)' },
        { val: r.truck, color: isActive ? '#ddd6fe' : 'rgba(167, 139, 250, 0.74)' },
      ];

      for (const st of stacks) {
        const bh = (st.val / maxTot) * ch;
        if (bh < 0.4) continue;
        ctx.fillStyle = st.color;
        ctx.fillRect(x, yBottom - bh, barW, bh);
        yBottom -= bh;
      }

      if (isActive) {
        ctx.fillStyle = '#14b8a6';
        ctx.fillRect(x - 0.5, padT, barW + 1, ch);
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.2;
        ctx.strokeRect(x - 0.5, padT, barW + 1, ch);
      }
    });

    // Axis labels
    ctx.fillStyle = isDay ? '#475569' : '#64748b';
    ctx.font = '600 8.5px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(Math.round(maxTot)), padL - 4, padT + 4);
    ctx.fillText('0', padL - 4, padT + ch);

    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const ticks = ['00:00', '06:00', '12:00', '18:00', '23:45'];
    ticks.forEach((lbl, idx) => {
      const tx = padL + (idx / (ticks.length - 1)) * cw;
      ctx.fillText(lbl, Math.min(w - 14, Math.max(padL + 12, tx)), padT + ch + 2);
    });
  }

  function drawTelemetrySparkline(canvas, history, isDay) {
    const s = setupCanvas(canvas);
    if (!s) return;
    const { ctx, w, h } = s;

    const padL = 26;
    const padR = 8;
    const padT = 8;
    const padB = 6;
    const cw = w - padL - padR;
    const ch = h - padT - padB;

    if (!history || history.length < 2) {
      ctx.fillStyle = isDay ? '#64748b' : '#475569';
      ctx.font = '600 10px "Inter", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('Gathering live telemetry...', w / 2, h / 2);
      return;
    }

    const maxW = Math.max(15, ...history.map((d) => Math.max(d.weightedQueue, d.avgWait, d.queue)));

    // Grid
    ctx.strokeStyle = isDay ? 'rgba(15,23,42,0.08)' : 'rgba(148,163,184,0.12)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT + ch * 0.5);
    ctx.lineTo(w - padR, padT + ch * 0.5);
    ctx.moveTo(padL, padT + ch);
    ctx.lineTo(w - padR, padT + ch);
    ctx.stroke();

    const plotLine = (key, color, fillAlpha) => {
      ctx.beginPath();
      history.forEach((pt, idx) => {
        const x = padL + (idx / Math.max(1, history.length - 1)) * cw;
        const y = padT + ch - (Math.min(maxW, pt[key]) / maxW) * ch;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.9;
      ctx.stroke();

      if (fillAlpha > 0) {
        ctx.lineTo(padL + cw, padT + ch);
        ctx.lineTo(padL, padT + ch);
        ctx.closePath();
        ctx.fillStyle = color.replace('1)', `${fillAlpha})`);
        ctx.fill();
      }
    };

    plotLine('weightedQueue', 'rgba(20, 184, 166, 1)', 0.16);
    plotLine('avgWait', 'rgba(245, 158, 11, 1)', 0);
    plotLine('queue', 'rgba(56, 189, 248, 1)', 0);

    // Axis text
    ctx.fillStyle = isDay ? '#475569' : '#64748b';
    ctx.font = '600 8.5px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(Math.round(maxW)), padL - 4, padT + 4);
    ctx.fillText('0', padL - 4, padT + ch);
  }

  function drawPressureBars(canvas, junctions, isDay, signalMode) {
    const s = setupCanvas(canvas);
    if (!s || !junctions) return;
    const { ctx, w, h } = s;

    const is4p = signalMode === 'priority_4phase';
    const padL = 8;
    const padR = 8;
    const padT = 8;
    const padB = 18;
    const cw = w - padL - padR;
    const ch = h - padT - padB;

    if (is4p) {
      const arms = ['N', 'E', 'S', 'W'];
      const maxP = Math.max(8, ...junctions.flatMap((j) => arms.map((a) => (j.armStats && j.armStats[a] ? j.armStats[a].weight : 0))));
      const groupW = cw / junctions.length;
      const barW = Math.min(10, (groupW - 14) / 4);
      const colors = { N: '#22c55e', E: '#38bdf8', S: '#f59e0b', W: '#a78bfa' };

      junctions.forEach((j, idx) => {
        const gStart = padL + idx * groupW + (groupW - (barW * 4 + 6)) * 0.5;
        arms.forEach((a, ai) => {
          const wt = j.armStats && j.armStats[a] ? j.armStats[a].weight : 0;
          const bh = (wt / maxP) * ch;
          const x = gStart + ai * (barW + 2);
          const isOpen = j.state === 'GREEN' && j.activeArm === a;
          ctx.fillStyle = isOpen ? '#22c55e' : colors[a];
          ctx.globalAlpha = isOpen ? 1.0 : 0.48;
          ctx.fillRect(x, padT + ch - bh, barW, bh);
          ctx.globalAlpha = 1.0;

          if (isOpen) {
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1;
            ctx.strokeRect(x, padT + ch - Math.max(2, bh), barW, Math.max(2, bh));
          }
        });

        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillStyle = isDay ? '#334155' : '#94a3b8';
        ctx.font = '700 8.5px "JetBrains Mono", Consolas, monospace';
        ctx.fillText(`${j.id}·${j.activeArm}`, padL + idx * groupW + groupW * 0.5, padT + ch + 3);
      });
      return;
    }

    const maxP = Math.max(12, ...junctions.map((j) => Math.max(j.nsWeight, j.ewWeight)));
    const groupW = cw / junctions.length;
    const barW = Math.min(18, groupW * 0.28);

    junctions.forEach((j, idx) => {
      const gx = padL + idx * groupW + groupW * 0.5;
      const nsH = (j.nsWeight / maxP) * ch;
      const ewH = (j.ewWeight / maxP) * ch;

      ctx.fillStyle = j.state === 'GREEN' && j.phase === 0 ? '#22c55e' : 'rgba(34, 197, 94, 0.42)';
      ctx.fillRect(gx - barW - 2, padT + ch - nsH, barW, nsH);

      ctx.fillStyle = j.state === 'GREEN' && j.phase === 1 ? '#38bdf8' : 'rgba(56, 189, 248, 0.42)';
      ctx.fillRect(gx + 2, padT + ch - ewH, barW, ewH);

      ctx.font = '700 8px "JetBrains Mono", Consolas, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillStyle = isDay ? '#0f172a' : '#e2e8f0';
      if (j.nsWeight > 0) ctx.fillText(j.nsWeight.toFixed(0), gx - barW * 0.5 - 2, padT + ch - nsH - 1);
      if (j.ewWeight > 0) ctx.fillText(j.ewWeight.toFixed(0), gx + barW * 0.5 + 2, padT + ch - ewH - 1);

      ctx.textBaseline = 'top';
      ctx.fillStyle = isDay ? '#334155' : '#94a3b8';
      ctx.font = '700 9px "JetBrains Mono", Consolas, monospace';
      ctx.fillText(j.id, gx, padT + ch + 3);
    });
  }

  function drawBenchmarkChart(canvas, results, isDay) {
    const s = setupCanvas(canvas);
    if (!s || !results || !results.length) return;
    const { ctx, w, h } = s;

    const padL = 38;
    const padR = 16;
    const padT = 18;
    const padB = 34;
    const cw = w - padL - padR;
    const ch = h - padT - padB;
    const maxWait = Math.max(8, ...results.map((r) => r.avgWait)) * 1.12;
    const maxThru = Math.max(100, ...results.map((r) => r.throughput)) * 1.12;

    // Horizontal grid lines
    ctx.strokeStyle = isDay ? 'rgba(15,23,42,0.08)' : 'rgba(148,163,184,0.14)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padT + (i / 4) * ch;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
    }

    const groupW = cw / results.length;
    const barW = Math.min(26, groupW * 0.34);

    results.forEach((r, idx) => {
      const cx = padL + idx * groupW + groupW * 0.5;
      const waitH = (r.avgWait / maxWait) * ch;
      const thruH = (r.throughput / maxThru) * ch;
      const isMappo = r.id === 'mappo_vision';

      // Avg Wait bar (teal/amber)
      ctx.fillStyle = isMappo ? '#14b8a6' : '#38bdf8';
      ctx.fillRect(cx - barW - 2, padT + ch - waitH, barW, waitH);

      // Throughput bar (emerald normalized)
      ctx.fillStyle = isMappo ? '#22c55e' : 'rgba(34, 197, 94, 0.55)';
      ctx.fillRect(cx + 2, padT + ch - thruH, barW, thruH);

      // Labels above bars
      ctx.font = '700 9px "JetBrains Mono", Consolas, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillStyle = isDay ? '#0f172a' : '#f1f5f9';
      ctx.fillText(`${r.avgWait.toFixed(1)}s`, cx - barW * 0.5 - 2, padT + ch - waitH - 2);
      ctx.fillStyle = '#4ade80';
      ctx.fillText(`${Math.round(r.throughput / 100) / 10}k`, cx + barW * 0.5 + 2, padT + ch - thruH - 2);

      // X label
      ctx.textBaseline = 'top';
      ctx.fillStyle = isMappo ? '#14b8a6' : (isDay ? '#334155' : '#94a3b8');
      ctx.font = isMappo ? '800 9.5px "Inter", sans-serif' : '600 9px "Inter", sans-serif';
      const short = r.name.replace(' (30s)', '').replace(' (Vision)', ' (V)').replace(' (Oracle)', ' (O)');
      ctx.fillText(short, cx, padT + ch + 8);
    });

    // Legend top-right
    ctx.font = '700 9.5px "Inter", sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillStyle = '#38bdf8';
    ctx.fillText('■ Avg Wait (s, lower better)', w - padR - 140, 2);
    ctx.fillStyle = '#22c55e';
    ctx.fillText('■ Throughput (/h, higher better)', w - padR, 2);
  }

  function drawConfusionMatrix(canvas, matrix, labels, isDay) {
    const s = setupCanvas(canvas);
    if (!s || !matrix || !labels) return;
    const { ctx, w, h } = s;

    const n = labels.length;
    const padL = 78;
    const padT = 16;
    const padR = 14;
    const padB = 34;
    const cw = Math.max(80, w - padL - padR);
    const ch = Math.max(80, h - padT - padB);
    const cellW = cw / n;
    const cellH = ch / n;

    let maxVal = 1;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (matrix[i][j] > maxVal) maxVal = matrix[i][j];
      }
    }

    for (let i = 0; i < n; i++) {
      // Y label
      ctx.fillStyle = isDay ? '#334155' : '#cbd5e1';
      ctx.font = '700 9.5px "JetBrains Mono", Consolas, monospace';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(labels[i], padL - 8, padT + i * cellH + cellH * 0.5);

      for (let j = 0; j < n; j++) {
        const val = matrix[i][j];
        const ratio = maxVal > 0 ? val / maxVal : 0;
        const x = padL + j * cellW;
        const y = padT + i * cellH;

        // Slate -> Teal heatmap color
        const rCol = Math.round(19 + (20 - 19) * ratio + (ratio > 0.6 ? (ratio - 0.6) * 140 : 0));
        const gCol = Math.round((isDay ? 232 : 34) + (184 - (isDay ? 232 : 34)) * ratio);
        const bCol = Math.round((isDay ? 240 : 56) + (166 - (isDay ? 240 : 56)) * ratio);

        ctx.fillStyle = `rgb(${rCol},${gCol},${bCol})`;
        ctx.fillRect(x + 1.5, y + 1.5, cellW - 3, cellH - 3);
        ctx.strokeStyle = isDay ? 'rgba(15,23,42,0.1)' : 'rgba(148,163,184,0.16)';
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 1.5, y + 1.5, cellW - 3, cellH - 3);

        ctx.fillStyle = ratio > 0.52 ? '#042f2e' : (isDay ? '#0f172a' : '#f1f5f9');
        ctx.font = '800 10.5px "JetBrains Mono", Consolas, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(val), x + cellW * 0.5, y + cellH * 0.5);
      }
    }

    // X labels
    for (let j = 0; j < n; j++) {
      ctx.fillStyle = isDay ? '#334155' : '#cbd5e1';
      ctx.font = '700 9px "JetBrains Mono", Consolas, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(labels[j].slice(0, 6), padL + j * cellW + cellW * 0.5, padT + ch + 6);
    }
    ctx.fillStyle = '#14b8a6';
    ctx.font = '700 9px "Inter", sans-serif';
    ctx.fillText('Predicted Class', padL + cw * 0.5, h - 13);
  }

  TM.Charts = {
    drawDemandChart,
    drawTelemetrySparkline,
    drawPressureBars,
    drawBenchmarkChart,
    drawConfusionMatrix,
  };
})(window);
