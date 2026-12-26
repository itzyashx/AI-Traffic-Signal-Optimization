/* ============================================================================
 * TrafficMARL — Application Controller & Real-Time UI Binding
 * ============================================================================ */
(function () {
  'use strict';

  const TM = window.TrafficMARL;
  const { VEHICLE_SPECS, VEHICLE_ORDER, CONTROLLERS, TrafficSimulation, runAllControllerBenchmark, EPISODE_HORIZON } = TM.Sim;
  const { generateCalibratedDataset, parseCsvText } = TM.Dataset;
  const CityRenderer = TM.CityRenderer;
  const Charts = TM.Charts;

  // Application State
  let dataset = generateCalibratedDataset(19701);
  let activeRowIndex = dataset.evalSampleIndices[7] || 2242; // Start on a lively unseen EVAL high-traffic interval
  let playing = true;
  let simSpeed = 1.0;
  let lastFrameMs = performance.now();
  let uiTickAccum = 0;
  let toastTimer = null;

  // DOM References
  const $ = (id) => document.getElementById(id);
  const simCanvas = $('simCanvas');
  const demandCanvas = $('demandChart');
  const telemetryCanvas = $('telemetryChart');
  const pressureCanvas = $('pressureChart');

  // Initialize Simulation & HiDPI Renderer (Default: strictly 1-Arm Priority Batch Queue!)
  const sim = new TrafficSimulation({ controller: 'mappo_vision', signalMode: 'priority_4phase' });
  const renderer = new CityRenderer(simCanvas);

  // Move to next dataset row automatically when 900s interval completes
  sim.onIntervalComplete = () => {
    const nextIdx = (activeRowIndex + 1) % dataset.rows.length;
    loadRow(nextIdx, false);
    sim.simTime = 0;
    showToast(`Completed 15-min interval → advancing to ${dataset.rows[nextIdx].time}`);
  };

  function showToast(msg) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), 2800);
  }

  function formatMmSs(sec) {
    const s = Math.max(0, Math.floor(sec));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
  }

  // ---- Build Static Control Panels ----
  function buildWeightageUI() {
    const container = $('weightageList');
    container.innerHTML = '';

    for (const type of VEHICLE_ORDER) {
      const spec = VEHICLE_SPECS[type];
      const row = document.createElement('div');
      row.className = 'weight-row';
      row.innerHTML = `
        <div class="veh-swatch" style="background:${spec.color};color:${spec.badgeText};">${type === 'other' ? 'E' : spec.label[0]}</div>
        <div class="veh-meta">
          <div class="veh-name"><span>${spec.fullName}</span></div>
          <div class="veh-sub">${spec.cocoId !== null ? `COCO #${spec.cocoId}` : 'Priority'} · Wt</div>
        </div>
        <input type="number" class="weight-input" id="wt_${type}" min="0" max="20" step="0.5" value="${sim.weights[type]}" aria-label="${spec.fullName} weightage" />
        <div class="veh-count-badge">
          <strong id="cnt_${type}">0</strong>
          <span id="wsum_${type}">0.0 PCU</span>
        </div>
      `;
      container.appendChild(row);

      const input = row.querySelector(`#wt_${type}`);
      input.addEventListener('input', () => {
        sim.setWeight(type, input.value);
        updateUI();
      });
    }
  }

  function buildControllerUI() {
    const container = $('controllerList');
    container.innerHTML = '';

    for (const ctrl of CONTROLLERS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `ctrl-option ${sim.controller === ctrl.id ? 'active' : ''}`;
      btn.dataset.ctrl = ctrl.id;
      btn.innerHTML = `
        <div style="min-width:0;">
          <div class="ctrl-name">${ctrl.name}</div>
          <div class="ctrl-desc">${ctrl.desc}</div>
        </div>
        <span class="ctrl-tag">${ctrl.tag}</span>
      `;
      btn.addEventListener('click', () => {
        sim.setController(ctrl.id);
        container.querySelectorAll('.ctrl-option').forEach((el) => el.classList.toggle('active', el.dataset.ctrl === ctrl.id));
        $('activeControllerBadge').textContent = `● ${ctrl.name} · ${sim.signalMode === 'priority_4phase' ? '1-Arm Batch' : '2-Phase NS/EW'}`;
        showToast(`Switched controller to ${ctrl.name}`);
      });
      container.appendChild(btn);
    }
  }

  function buildRecallUI() {
    const container = $('recallList');
    container.innerHTML = '';
    for (const type of ['car', 'bike', 'bus', 'truck']) {
      const spec = VEHICLE_SPECS[type];
      const div = document.createElement('div');
      div.className = 'recall-row';
      div.innerHTML = `
        <span style="color:${spec.color};font-weight:700;">${spec.label}</span>
        <input type="range" id="rec_${type}" min="0.4" max="1.0" step="0.01" value="${sim.recalls[type]}" />
        <span class="recall-val" id="recval_${type}">${Math.round(sim.recalls[type] * 100)}%</span>
      `;
      container.appendChild(div);

      const slider = div.querySelector(`#rec_${type}`);
      slider.addEventListener('input', () => {
        sim.setRecall(type, slider.value);
        $(`recval_${type}`).textContent = `${Math.round(parseFloat(slider.value) * 100)}%`;
        sim.refreshVisionDetections();
      });
    }
  }

  function buildJunctionCards() {
    const grid = $('junctionGrid');
    grid.innerHTML = '';
    for (const j of sim.junctions) {
      const card = document.createElement('div');
      card.className = 'j-card';
      card.id = `jcard_${j.id}`;
      card.innerHTML = `
        <div class="j-card-head">
          <span class="j-id">${j.id}</span>
          <span id="jphase_${j.id}" class="j-phase-pill phase-ns">N · 0s</span>
        </div>
        <div class="j-metrics">
          <span>Q: <strong id="jq_${j.id}">0</strong></span>
          <span>Wt: <strong id="jwt_${j.id}">0.0</strong></span>
        </div>
        <div id="jbatch_meta_${j.id}" class="j-batch-meta">Batch #1</div>
        <div id="jbatch_${j.id}" class="j-batch-seq"></div>
      `;
      card.title = `Click to inspect ${j.id} Priority Queue & Force Next Arm`;
      card.addEventListener('click', () => selectJunction(j.id));
      grid.appendChild(card);
    }
  }

  function selectJunction(jId) {
    renderer.selectedJunctionId = renderer.selectedJunctionId === jId ? null : jId;
    document.querySelectorAll('.j-card').forEach((el) => {
      el.classList.toggle('selected', el.id === `jcard_${renderer.selectedJunctionId}`);
    });
    renderJunctionInspector();
  }

  function renderJunctionInspector() {
    const panel = $('junctionInspector');
    const jId = renderer.selectedJunctionId;
    if (!jId) {
      panel.hidden = true;
      return;
    }
    const j = sim.junctionMap[jId];
    if (!j) return;
    panel.hidden = false;

    const is4p = sim.signalMode === 'priority_4phase';
    $('jiTitle').textContent = `Junction ${j.id} · ${j.state}`;
    $('jiSub').textContent = is4p
      ? `Batch #${j.batchNumber} · Active Arm: ${j.activeArm} (${Math.floor(j.greenAge)}/${j.allocGreen || 16}s)`
      : `2-Phase · Active: ${j.phase === 0 ? 'NS' : 'EW'} (${Math.floor(j.greenAge)}s)`;

    if (is4p && j.armStats) {
      const rankMap = {};
      (j.batchQueue || []).forEach((it, idx) => { rankMap[it.arm] = { rank: idx + 1, status: it.status, score: it.score }; });
      const rows = ['N', 'E', 'S', 'W']
        .map((arm) => {
          const st = j.armStats[arm];
          const rm = rankMap[arm];
          const isAct = j.activeArm === arm && j.state === 'GREEN';
          const badge = rm ? (rm.status === 'active' ? '▶' : rm.status === 'done' ? '✓' : `#${rm.rank}`) : '—';
          return `
            <tr class="${isAct ? 'active-row' : ''}">
              <td>${badge} ${arm}${st.emergency ? ' 🚑' : ''}</td>
              <td>${st.count}</td>
              <td>${st.halted}</td>
              <td>${st.weight.toFixed(1)}</td>
              <td>${rm ? rm.score.toFixed(1) : '0.0'}</td>
            </tr>
          `;
        })
        .join('');
      $('jiBody').innerHTML = `
        <table class="ji-table">
          <thead><tr><th>Arm</th><th>Veh</th><th>Q</th><th>PCU</th><th>Score</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
        <div style="font-size:9.5px;color:var(--text-muted);line-height:1.35;">
          Neighbors: <code>${j.neighbors.join(', ')}</code> · Switches: <strong>${j.switches}</strong><br/>
          Last: ${j.lastBatchEvent}
        </div>
      `;
    } else {
      $('jiBody').innerHTML = `
        <table class="ji-table">
          <thead><tr><th>Axis</th><th>Veh</th><th>PCU</th><th>Pressure</th></tr></thead>
          <tbody>
            <tr class="${j.phase === 0 ? 'active-row' : ''}"><td>NS</td><td>${j.nsCount}</td><td>${j.nsWeight.toFixed(1)}</td><td>${j.nsPressure.toFixed(1)}</td></tr>
            <tr class="${j.phase === 1 ? 'active-row' : ''}"><td>EW</td><td>${j.ewCount}</td><td>${j.ewWeight.toFixed(1)}</td><td>${j.ewPressure.toFixed(1)}</td></tr>
          </tbody>
        </table>
      `;
    }
  }

  // ---- Dataset Switching ----
  function syncDatasetMeta() {
    $('datasetName').textContent = dataset.sourceName;
    $('datasetName').title = dataset.sourceName;
    $('datasetRowCount').textContent = `${dataset.rows.length.toLocaleString()} rows`;
    const scrub = $('datasetScrubber');
    scrub.max = Math.max(0, dataset.rows.length - 1);
    scrub.value = activeRowIndex;
  }

  function loadRow(idx, resetSim) {
    activeRowIndex = Math.max(0, Math.min(dataset.rows.length - 1, idx));
    const row = dataset.rows[activeRowIndex];
    sim.setDatasetRow(row, { reset: !!resetSim });
    $('datasetScrubber').value = activeRowIndex;

    $('datasetClock').textContent = `Day ${row.day} · ${row.time}`;
    const tag = $('datasetSplitTag');
    tag.textContent = row.split === 'eval' ? 'EVAL' : 'TRAIN';
    tag.className = `split-tag ${row.split === 'eval' ? 'split-eval' : 'split-train'}`;
    $('datasetRowTotal').textContent = `${row.total} veh`;
    $('rowRegimeBadge').textContent = row.situation.toUpperCase();

    $('datasetRowBreakdown').innerHTML = `
      <div>Car: <strong style="color:#38bdf8">${row.car}</strong></div>
      <div>Bike: <strong style="color:#22c55e">${row.bike}</strong></div>
      <div>Bus: <strong style="color:#f59e0b">${row.bus}</strong></div>
      <div>Truck: <strong style="color:#a78bfa">${row.truck}</strong></div>
    `;

    document.querySelectorAll('.regime-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.regime === row.situation);
    });

    const isDayTheme = renderer.theme === 'day' || (renderer.layers.autoDayNight && row.hour >= 6.5 && row.hour <= 18.2);
    Charts.drawDemandChart(demandCanvas, dataset, activeRowIndex, isDayTheme);
  }

  function jumpToRegime(regime) {
    // Prefer unseen eval intervals (Date >= 24)
    const evalMatches = dataset.rows.filter((r) => r.situation === regime && r.split === 'eval');
    const pool = evalMatches.length > 0 ? evalMatches : dataset.rows.filter((r) => r.situation === regime);
    if (!pool.length) {
      showToast(`No "${regime}" intervals found in loaded dataset`);
      return;
    }
    const pick = pool[Math.floor(Math.random() * pool.length)];
    loadRow(pick.index, true);
    showToast(`Loaded ${regime.toUpperCase()} interval — Day ${pick.day} ${pick.time} (${pick.total} veh)`);
  }

  // ---- Dynamic UI Telemetry Update (~6 Hz for smooth numbers & low CPU) ----
  function updateUI() {
    const m = sim.getLiveMetrics();

    // Topbar traffic status banner
    const banner = $('trafficStatusBanner');
    banner.className = `status-banner status-${m.status.level}`;
    $('trafficStatusText').textContent = m.status.label;

    // Floating Stage HUD
    $('hudActive').textContent = m.totalActive;
    $('hudQueue').textContent = m.totalHalted;
    $('hudWeightedQueue').textContent = m.totalWeightedHalted.toFixed(1);
    $('hudWait').textContent = `${m.avgWait.toFixed(1)}s`;
    $('hudThroughput').textContent = `${Math.round(m.throughputPerHr)}/h`;

    // Vehicle weightage breakdown
    for (const type of VEHICLE_ORDER) {
      const cntEl = $(`cnt_${type}`);
      const wsEl = $(`wsum_${type}`);
      if (cntEl) cntEl.textContent = m.counts[type];
      if (wsEl) wsEl.textContent = `${m.weightSums[type].toFixed(1)} PCU`;
    }
    $('totalRoadWeight').textContent = `${m.totalWeightOnRoad.toFixed(1)} PCU`;

    // Junction cards (shows LIVE Priority Batch Queue sequence!)
    let totalSwitches = 0;
    const is4p = sim.signalMode === 'priority_4phase';
    for (const j of sim.junctions) {
      totalSwitches += j.switches;
      const pEl = $(`jphase_${j.id}`);
      if (j.state === 'ALL_RED') {
        pEl.textContent = 'ALL RED';
        pEl.className = 'j-phase-pill phase-allred';
      } else if (j.state === 'YELLOW') {
        pEl.textContent = `YLW ${is4p ? j.activeArm : (j.phase === 0 ? 'NS' : 'EW')}`;
        pEl.className = 'j-phase-pill phase-yellow';
      } else if (is4p) {
        const rem = Math.max(0, Math.ceil((j.allocGreen || 10) - j.greenAge));
        pEl.textContent = `${j.activeArm} · ${rem}s`;
        pEl.className = 'j-phase-pill phase-ns';
      } else {
        pEl.textContent = `${j.phase === 0 ? 'NS' : 'EW'} · ${Math.floor(j.greenAge)}s`;
        pEl.className = `j-phase-pill ${j.phase === 0 ? 'phase-ns' : 'phase-ew'}`;
      }
      $(`jq_${j.id}`).textContent = j.halted;
      $(`jwt_${j.id}`).textContent = j.weightedHalted.toFixed(1);

      const metaEl = $(`jbatch_meta_${j.id}`);
      const seqEl = $(`jbatch_${j.id}`);
      if (is4p) {
        metaEl.textContent = `Batch #${j.batchNumber} · 1 arm open`;
        seqEl.innerHTML = (j.batchQueue || [])
          .map((it, idx) => {
            const cls = `b-chip ${it.status} ${it.emergency ? 'emg' : ''}`;
            const sym = it.status === 'active' ? '▶' : it.status === 'done' ? '✓' : `#${idx + 1}`;
            return `<span class="${cls}" title="${it.arm} arm: ${it.count} veh, ${it.weight.toFixed(1)} PCU">${sym}${it.arm}:${Math.round(it.weight)}</span>`;
          })
          .join('');
      } else {
        metaEl.textContent = '2-Phase (NS / EW paired)';
        seqEl.innerHTML = `<span class="b-chip ${j.phase === 0 ? 'active' : ''}">NS:${j.nsWeight.toFixed(1)}</span><span class="b-chip ${j.phase === 1 ? 'active' : ''}">EW:${j.ewWeight.toFixed(1)}</span>`;
      }
    }

    $('simClockBadge').textContent = `${formatMmSs(sim.simTime)} / ${formatMmSs(EPISODE_HORIZON)}`;
    $('rewardBadge').textContent = `R: ${m.totalReward.toFixed(2)}`;
    $('kpiTravel').textContent = `${m.avgTravel.toFixed(1)}s`;
    $('kpiCompleted').textContent = m.completedCount;
    $('kpiBusWait').textContent = `${Math.round(m.busWaitSum)}s`;
    $('kpiSwitches').textContent = totalSwitches;

    // Live YOLO recall overall readout
    let actSum = 0;
    let detSum = 0;
    for (const t of VEHICLE_ORDER) {
      actSum += m.visionAudit[t].actual;
      detSum += m.visionAudit[t].detected;
    }
    const pct = actSum > 0 ? Math.round((detSum / actSum) * 100) : 100;
    $('yoloOverallRecall').textContent = `Det: ${pct}% (${detSum}/${actSum})`;

    // Charts
    const isDayTheme = renderer.theme === 'day' || (renderer.layers.autoDayNight && sim.datasetRow && sim.datasetRow.hour >= 6.5 && sim.datasetRow.hour <= 18.2);
    Charts.drawTelemetrySparkline(telemetryCanvas, sim.history, isDayTheme);
    Charts.drawPressureBars(pressureCanvas, sim.junctions, isDayTheme, sim.signalMode);

    // Update live XAI Decision Log
    const logEl = $('decisionLog');
    if (logEl && sim.eventLog) {
      logEl.innerHTML = sim.eventLog
        .slice(0, 8)
        .map((ev) => `<div class="log-row ${ev.level === 'emg' ? 'emg' : ''}"><strong>[${ev.ts} ${ev.junctionId}]</strong> ${ev.message}</div>`)
        .join('');
    }

    // Refresh click-to-inspect junction drawer if open
    if (renderer.selectedJunctionId) renderJunctionInspector();
  }

  // ---- Main 60 FPS Animation Loop ----
  function loop(nowMs) {
    const rawDt = Math.min(0.05, Math.max(0.001, (nowMs - lastFrameMs) / 1000));
    lastFrameMs = nowMs;

    if (playing) {
      const scaled = rawDt * simSpeed;
      // Sub-step smoothly at high speeds so physics never tunnel through stop bars!
      const subSteps = Math.max(1, Math.ceil(scaled / 0.04));
      const subDt = scaled / subSteps;
      for (let i = 0; i < subSteps; i++) {
        sim.step(subDt);
      }
    }

    renderer.render(sim, nowMs);

    uiTickAccum += rawDt;
    if (uiTickAccum >= 0.14) {
      uiTickAccum = 0;
      updateUI();
    }

    requestAnimationFrame(loop);
  }

  // ---- CSV File Upload & Drag-and-Drop ----
  function handleCsvFile(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = parseCsvText(reader.result, file.name);
        dataset = parsed;
        activeRowIndex = parsed.evalSampleIndices[0] || 0;
        syncDatasetMeta();
        loadRow(activeRowIndex, true);
        showToast(`Loaded ${parsed.rows.length.toLocaleString()} rows from ${file.name}`);
      } catch (err) {
        showToast(`CSV error: ${err.message}`);
      }
    };
    reader.readAsText(file);
  }

  // ---- Paired 6-Controller Benchmark Modal ----
  function openBenchmark() {
    clearTimeout(toastTimer);
    $('toast').classList.remove('show');
    const modal = $('benchModal');
    const row = dataset.rows[activeRowIndex];
    $('benchSubtitle').textContent = `Day ${row.day} · ${row.time} (${row.situation.toUpperCase()} — ${row.total} veh/15min) · Same arrival seed across all 6 controllers · Current PCU weights applied`;
    $('benchContent').innerHTML = `<p style="color:var(--text-secondary);text-align:center;padding:24px 0;">Running paired 120s digital twin rollout for all 6 controllers...</p>`;
    modal.classList.add('open');

    setTimeout(() => {
      const results = runAllControllerBenchmark(row, sim.weights, sim.recalls, 120, sim.signalMode);
      const bestWait = Math.min(...results.map((r) => r.avgWait));

      const rowsHtml = results
        .map((r) => {
          const isMappo = r.id === 'mappo_vision';
          const isBest = Math.abs(r.avgWait - bestWait) < 0.001;
          const deltaStr =
            r.id === 'fixed'
              ? '—'
              : `<span style="color:${r.waitDeltaPct <= 0 ? '#4ade80' : '#fb7185'};font-weight:700;">${r.waitDeltaPct > 0 ? '+' : ''}${r.waitDeltaPct.toFixed(1)}%</span>`;
          return `
            <tr class="${isMappo ? 'highlight' : ''}">
              <td><strong>${r.name}</strong> ${isBest ? '<span class="project-chip" style="margin-left:4px;">BEST</span>' : ''}</td>
              <td><span class="ctrl-tag">${r.tag}</span></td>
              <td class="num">${r.avgWait.toFixed(2)}s</td>
              <td class="num">${deltaStr}</td>
              <td class="num">${r.avgQueue.toFixed(2)}</td>
              <td class="num">${r.weightedQueue.toFixed(2)}</td>
              <td class="num">${Math.round(r.throughput)}/h</td>
              <td class="num">${r.switches}</td>
            </tr>
          `;
        })
        .join('');

      const weightSummary = VEHICLE_ORDER.map(
        (t) => `<span style="margin-right:10px;font-family:var(--font-mono);font-size:11px;"><strong style="color:${VEHICLE_SPECS[t].color}">${VEHICLE_SPECS[t].label}:</strong> ${sim.weights[t]}</span>`
      ).join('');

      $('benchContent').innerHTML = `
        <div style="margin-bottom:10px;padding:8px 12px;border-radius:8px;background:rgba(20,184,166,0.08);border:1px solid rgba(20,184,166,0.2);">
          <strong style="font-size:11px;text-transform:uppercase;letter-spacing:0.6px;color:var(--accent-teal);">Active Weightages:</strong>&nbsp; ${weightSummary}
        </div>
        <div style="height:175px;margin-bottom:12px;border:1px solid var(--border);border-radius:10px;padding:6px;background:rgba(15,23,42,0.35);">
          <canvas id="benchChart"></canvas>
        </div>
        <table class="bench-table">
          <thead>
            <tr>
              <th>Controller</th>
              <th>Mode</th>
              <th class="num">Avg Wait</th>
              <th class="num">vs Fixed</th>
              <th class="num">Queue/J</th>
              <th class="num">Wt Queue</th>
              <th class="num">Throughput</th>
              <th class="num">Switches</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
        <p style="font-size:11px;color:var(--text-muted);margin-top:12px;">
          Note: Live browser micro-benchmark runs deterministic paired rollouts using the exact safety layer and your active <code>Traffic.csv</code> demand row + custom vehicle weightages. For thesis-grade COCO <code>val2017</code> / SUMO <code>libsumo</code> results, run <code>Traffic_MARL_Colab_dataset.ipynb</code>.
        </p>
      `;
      const benchCanvas = $('benchChart');
      if (benchCanvas && Charts.drawBenchmarkChart) {
        Charts.drawBenchmarkChart(benchCanvas, results, renderer.theme === 'day');
      }
    }, 30);
  }

  // ---- Project Architecture & Live Dataset Analytics Modal ----
  function openProjectModal() {
    clearTimeout(toastTimer);
    $('toast').classList.remove('show');
    const sum = dataset.summary;
    const regimeRows = ['low', 'normal', 'high', 'heavy']
      .map((rg) => {
        const b = sum.byRegime[rg];
        const share = sum.totalRows > 0 ? ((b.count / sum.totalRows) * 100).toFixed(1) : '0.0';
        return `
          <tr>
            <td><strong style="text-transform:uppercase;">${rg}</strong></td>
            <td class="num">${b.count.toLocaleString()}</td>
            <td class="num">${share}%</td>
            <td class="num">${b.meanCar.toFixed(1)}</td>
            <td class="num">${b.meanBike.toFixed(1)}</td>
            <td class="num">${b.meanBus.toFixed(1)}</td>
            <td class="num">${b.meanTruck.toFixed(1)}</td>
            <td class="num"><strong>${b.meanTotal.toFixed(1)}</strong></td>
          </tr>
        `;
      })
      .join('');

    const recallRows = ['car', 'bike', 'bus', 'truck']
      .map((t) => {
        const audit = sim.visionAudit[t];
        const spec = VEHICLE_SPECS[t];
        const liveRate = audit.actual > 0 ? `${Math.round((audit.detected / audit.actual) * 100)}%` : '—';
        return `
          <tr>
            <td><strong style="color:${spec.color};">${spec.fullName}</strong> (COCO #${spec.cocoId})</td>
            <td class="num">${sim.weights[t].toFixed(1)} PCU</td>
            <td class="num">${Math.round(sim.recalls[t] * 100)}%</td>
            <td class="num">${audit.detected} / ${audit.actual} (${liveRate})</td>
          </tr>
        `;
      })
      .join('');

    $('projectModalBody').innerHTML = `
      <h3 style="margin:0 0 6px 0;font-size:12.5px;text-transform:uppercase;letter-spacing:0.6px;color:var(--accent-teal);">End-to-End Adaptive Pipeline</h3>
      <div class="pipe-grid">
        <div class="pipe-step"><h4>1. Dataset Input</h4><p><strong>${sum.totalRows.toLocaleString()}</strong> 15-min intervals (<code>${dataset.sourceName}</code>)<br/>Train: ${sum.trainCount} · EVAL: ${sum.evalCount}</p></div>
        <div class="pipe-step"><h4>2. YOLOv8s Recall</h4><p>Class-asymmetric Bernoulli recall dropout simulating real camera misses (<code>MISS</code> boxes).</p></div>
        <div class="pipe-step"><h4>3. PCU Weightage</h4><p>Dynamic scores: Bike ${sim.weights.bike}, Car ${sim.weights.car}, Truck ${sim.weights.truck}, Bus ${sim.weights.bus}, Emg ${sim.weights.other}.</p></div>
        <div class="pipe-step"><h4>4. Priority Batch</h4><p>Scores all 4 arms (N/E/S/W), clears 1 green arm at a time, then builds Batch #(N+1).</p></div>
        <div class="pipe-step"><h4>5. Safety Layer</h4><p>Hard clearances: min green, 3 s yellow, 2 s all-red + emergency preemption.</p></div>
      </div>

      <h3 style="margin:12px 0 4px 0;font-size:12.5px;text-transform:uppercase;letter-spacing:0.6px;color:var(--accent-teal);">Loaded Dataset Regime Summary</h3>
      <table class="bench-table">
        <thead>
          <tr><th>Regime</th><th class="num">Intervals</th><th class="num">Share</th><th class="num">Mean Car</th><th class="num">Mean Bike</th><th class="num">Mean Bus</th><th class="num">Mean Truck</th><th class="num">Mean Total</th></tr>
        </thead>
        <tbody>${regimeRows}</tbody>
      </table>

      <h3 style="margin:16px 0 4px 0;font-size:12.5px;text-transform:uppercase;letter-spacing:0.6px;color:var(--accent-teal);">Live Vehicle Weightage &amp; YOLOv8s Audit</h3>
      <table class="bench-table">
        <thead>
          <tr><th>Vehicle Class</th><th class="num">Weightage</th><th class="num">Target Recall</th><th class="num">Live Detected / Actual</th></tr>
        </thead>
        <tbody>${recallRows}</tbody>
      </table>

      <h3 style="margin:16px 0 6px 0;font-size:12.5px;text-transform:uppercase;letter-spacing:0.6px;color:var(--accent-teal);">Live 5×5 Confusion Matrix (Simulated Recall Audit)</h3>
      <div id="liveCmSummary" style="font-family:var(--font-mono);font-size:11px;margin-bottom:8px;padding:7px 10px;border-radius:8px;background:rgba(20,184,166,0.08);border:1px solid rgba(20,184,166,0.22);"></div>
      <div style="height:210px;border:1px solid var(--border);border-radius:10px;padding:6px;background:rgba(15,23,42,0.35);">
        <canvas id="liveCmCanvas"></canvas>
      </div>
      <div style="font-size:10px;color:var(--text-muted);margin-top:4px;">
        Generated live from the active simulation's recall filter (NOT COCO val2017). Run <code>python evaluation/confusion_matrix.py</code> (or <code>--mode yolo</code> / <code>--mode traffic-csv</code>) for standalone reports.
      </div>

      <h3 style="margin:16px 0 6px 0;font-size:12.5px;text-transform:uppercase;letter-spacing:0.6px;color:var(--accent-teal);">Stage 1 Verified SUMO Graphs (<code>results/graphs/</code>)</h3>
      <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:10px;">
        <img src="../results/graphs/rule_vs_fixed_summary.svg" alt="Rule vs Fixed Summary" style="width:100%;border-radius:8px;border:1px solid var(--border);" onerror="this.style.display='none'"/>
        <img src="../results/graphs/cm_normalised.svg" alt="Confusion Matrix Normalised" style="width:100%;border-radius:8px;border:1px solid var(--border);" onerror="this.style.display='none'"/>
        <img src="../results/graphs/avg_waiting_time_s.png" alt="Avg Waiting Time" style="width:100%;border-radius:8px;border:1px solid var(--border);background:#fff;" onerror="this.style.display='none'"/>
        <img src="../results/graphs/avg_queue_veh.png" alt="Avg Queue Length" style="width:100%;border-radius:8px;border:1px solid var(--border);background:#fff;" onerror="this.style.display='none'"/>
      </div>
    `;
    $('projectModal').classList.add('open');

    // Compute & render live 5x5 confusion matrix from sim.visionAudit
    const cmLabels = ['car', 'bike', 'bus', 'truck', 'bg'];
    const mat = Array.from({ length: 5 }, () => [0, 0, 0, 0, 0]);
    let tot = 0, correct = 0;
    ['car', 'bike', 'bus', 'truck'].forEach((t, i) => {
      const aud = sim.visionAudit[t];
      const tp = aud.detected;
      const fn = Math.max(0, aud.actual - aud.detected);
      mat[i][i] = tp;
      mat[i][4] = fn;
      tot += tp + fn;
      correct += tp;
    });
    const acc = tot > 0 ? (correct / tot) * 100 : 100;
    $('liveCmSummary').innerHTML = `<strong>Live Frame Accuracy: ${acc.toFixed(1)}%</strong> &nbsp;·&nbsp; Detected (TP): <strong>${correct}</strong> &nbsp;·&nbsp; Missed (FN): <strong>${tot - correct}</strong> &nbsp;·&nbsp; Total Vehicles: <strong>${tot}</strong>`;
    if (Charts.drawConfusionMatrix) {
      Charts.drawConfusionMatrix($('liveCmCanvas'), mat, cmLabels, renderer.theme === 'day');
    }
  }

  // ---- Export Live Telemetry CSV ----
  function exportTelemetryCsv() {
    if (!sim.history.length) {
      showToast('No telemetry samples recorded yet.');
      return;
    }
    const header = 'sim_time_s,controller,dataset_row,situation,halted_queue,weighted_queue,avg_wait_s,active_vehicles,throughput_per_hr';
    const row = dataset.rows[activeRowIndex];
    const lines = sim.history.map((h) =>
      [h.t.toFixed(1), sim.controller, row.index, row.situation, h.queue, h.weightedQueue.toFixed(2), h.avgWait.toFixed(2), h.active, Math.round(h.throughput)].join(',')
    );
    const blob = new Blob([[header, ...lines].join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `traffic_marl_telemetry_${sim.controller}_${row.situation}.csv`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(`Exported ${lines.length} telemetry samples to CSV`);
  }

  // ---- Wire Events ----
  function bindEvents() {
    $('btnPlayPause').addEventListener('click', () => {
      playing = !playing;
      $('btnPlayPause').textContent = playing ? '⏸ Pause' : '▶ Play';
    });

    $('btnStep5s').addEventListener('click', () => {
      for (let i = 0; i < 125; i++) sim.step(0.04);
      updateUI();
      showToast('Stepped simulation forward +5.0 seconds');
    });

    $('btnResetSim').addEventListener('click', () => {
      sim.resetInterval(true);
      updateUI();
      showToast('Restarted current 15-min interval');
    });

    $('speedSelect').addEventListener('change', (e) => {
      simSpeed = parseFloat(e.target.value) || 1;
    });

    $('btnResetWeights').addEventListener('click', () => {
      for (const t of VEHICLE_ORDER) {
        const def = VEHICLE_SPECS[t].defaultWeight;
        sim.setWeight(t, def);
        $(`wt_${t}`).value = def;
      }
      updateUI();
      showToast('Restored default PCU vehicle weightages');
    });

    // Signal Phase Mode Toggle (1-Arm Priority Batch vs 2-Phase NS/EW)
    const setModeUI = (mode) => {
      sim.setSignalMode(mode);
      const is4p = mode === 'priority_4phase';
      $('btnMode4p').className = `btn btn-sm ${is4p ? 'btn-primary' : ''}`;
      $('btnMode2p').className = `btn btn-sm ${!is4p ? 'btn-primary' : ''}`;
      $('pressureChartTitle').textContent = is4p ? 'Weighted Load by Arm (N/E/S/W)' : 'Weighted Load (NS vs EW)';
      $('pressureChartLegend').innerHTML = is4p
        ? '<span style="color:#22c55e;">■N</span> <span style="color:#38bdf8;">■E</span> <span style="color:#f59e0b;">■S</span> <span style="color:#a78bfa;">■W</span>'
        : '<span style="color:#22c55e;">■ NS</span> &nbsp;<span style="color:#38bdf8;">■ EW</span>';
      const activeCtrl = CONTROLLERS.find((c) => c.id === sim.controller);
      $('activeControllerBadge').textContent = `● ${activeCtrl ? activeCtrl.name : sim.controller} · ${is4p ? '1-Arm Batch' : '2-Phase NS/EW'}`;
      updateUI();
      showToast(is4p ? 'Enabled 1-Arm Priority Batch Queue (only 1 signal GREEN at a time)' : 'Switched to 2-Phase Opposing (NS / EW)');
    };
    $('btnMode4p').addEventListener('click', () => setModeUI('priority_4phase'));
    $('btnMode2p').addEventListener('click', () => setModeUI('paired_2phase'));

    // Regime buttons
    document.querySelectorAll('.regime-btn').forEach((btn) => {
      btn.addEventListener('click', () => jumpToRegime(btn.dataset.regime));
    });

    // Layer toggles
    $('chkWeights').addEventListener('change', (e) => (renderer.layers.weights = e.target.checked));
    $('chkYolo').addEventListener('change', (e) => (renderer.layers.yolo = e.target.checked));
    $('chkLinks').addEventListener('change', (e) => (renderer.layers.links = e.target.checked));
    $('chkHeat').addEventListener('change', (e) => (renderer.layers.heatmap = e.target.checked));
    $('chkAutoDay').addEventListener('change', (e) => {
      renderer.layers.autoDayNight = e.target.checked;
      updateUI();
    });

    // Theme toggle
    $('btnTheme').addEventListener('click', () => {
      const next = renderer.theme === 'dark' ? 'day' : 'dark';
      renderer.theme = next;
      document.body.classList.toggle('theme-day', next === 'day');
      $('btnTheme').textContent = next === 'day' ? '🌙 Dark' : '☀ Day';
      Charts.drawDemandChart(demandCanvas, dataset, activeRowIndex, next === 'day');
      updateUI();
    });

    // Incident surge triggers
    $('btnEmergency').addEventListener('click', () => {
      const n = sim.triggerEmergency();
      showToast(`Dispatched ${n} Emergency Ambulance(s) [Wt ${sim.weights.other}] — preemption active!`);
    });
    $('btnBusConvoy').addEventListener('click', () => {
      const n = sim.triggerBusConvoy();
      showToast(`Dispatched ${n} Priority Transit Buses [Wt ${sim.weights.bus}]`);
    });
    $('btnSurge').addEventListener('click', () => {
      sim.triggerRushSurge();
      showToast('Triggered sudden rush-hour surge (2.6× arrivals for 22s)');
    });

    // Dataset Upload
    $('btnUploadCsv').addEventListener('click', () => $('csvFileInput').click());
    $('csvFileInput').addEventListener('change', (e) => {
      if (e.target.files && e.target.files[0]) handleCsvFile(e.target.files[0]);
      e.target.value = '';
    });
    $('btnResetDataset').addEventListener('click', () => {
      dataset = generateCalibratedDataset(19701);
      activeRowIndex = dataset.evalSampleIndices[5] || 2242;
      syncDatasetMeta();
      loadRow(activeRowIndex, true);
      showToast('Reloaded calibrated Traffic.csv profile (2,976 rows)');
    });

    // Scrubber & Prev/Next
    $('datasetScrubber').addEventListener('input', (e) => {
      loadRow(parseInt(e.target.value, 10), false);
    });
    $('btnPrevRow').addEventListener('click', () => loadRow(activeRowIndex - 1, false));
    $('btnNextRow').addEventListener('click', () => loadRow(activeRowIndex + 1, false));

    // Benchmark & Project Analytics Modals
    $('btnBenchmark').addEventListener('click', openBenchmark);
    $('btnCloseBench').addEventListener('click', () => $('benchModal').classList.remove('open'));
    $('benchModal').addEventListener('click', (e) => {
      if (e.target === $('benchModal')) $('benchModal').classList.remove('open');
    });
    $('btnProjectInfo').addEventListener('click', openProjectModal);
    $('btnCloseProject').addEventListener('click', () => $('projectModal').classList.remove('open'));
    $('projectModal').addEventListener('click', (e) => {
      if (e.target === $('projectModal')) $('projectModal').classList.remove('open');
    });

    // Click-to-Inspect Junction Drawer controls & Canvas Hover Tooltip
    $('btnCloseJi').addEventListener('click', () => {
      renderer.selectedJunctionId = null;
      document.querySelectorAll('.j-card').forEach((el) => el.classList.remove('selected'));
      renderJunctionInspector();
    });
    $('btnForceNextArm').addEventListener('click', () => {
      const j = sim.junctionMap[renderer.selectedJunctionId];
      if (!j || j.state !== 'GREEN') return;
      j.state = 'YELLOW';
      j.stateTimer = 0;
      j.switches++;
      sim.logEvent(j.id, `Manual advance triggered from ${j.activeArm}`, 'batch');
      showToast(`Triggering safe YELLOW → ALL-RED → next priority arm at ${j.id}`);
    });

    simCanvas.addEventListener('mousemove', (e) => {
      const pt = renderer.screenToWorld(e.clientX, e.clientY);
      // Check junction hover
      let hovJ = null;
      for (const j of sim.junctions) {
        if (Math.hypot(pt.x - j.x, pt.y - j.y) <= 56) {
          hovJ = j;
          break;
        }
      }
      renderer.hoveredJunctionId = hovJ ? hovJ.id : null;
      simCanvas.style.cursor = hovJ ? 'pointer' : 'default';

      // Check vehicle hover tooltip
      let hovV = null;
      for (const v of sim.vehicles) {
        if (Math.hypot(pt.x - v.x, pt.y - v.y) <= Math.max(16, v.length * 0.55)) {
          hovV = v;
          break;
        }
      }
      const tip = $('vehTooltip');
      if (hovV) {
        const spec = VEHICLE_SPECS[hovV.type];
        const kmh = Math.round(hovV.speed * 0.65);
        tip.hidden = false;
        tip.innerHTML = `<strong style="color:${spec.color};">${spec.fullName} #${hovV.id}</strong><br/>Weight: <strong>${sim.weights[hovV.type]} PCU</strong> · Speed: ${kmh} km/h<br/>Wait: ${hovV.waitTime.toFixed(1)}s · YOLO: ${hovV.detected ? `${Math.round(hovV.conf * 100)}%` : '<span style="color:#fb7185;">MISSED</span>'}`;
        tip.style.left = `${Math.min(simCanvas.clientWidth - 190, pt.sx + 14)}px`;
        tip.style.top = `${Math.max(48, pt.sy - 14)}px`;
      } else {
        tip.hidden = true;
      }
    });

    simCanvas.addEventListener('mouseleave', () => {
      renderer.hoveredJunctionId = null;
      $('vehTooltip').hidden = true;
    });

    simCanvas.addEventListener('click', (e) => {
      const pt = renderer.screenToWorld(e.clientX, e.clientY);
      for (const j of sim.junctions) {
        if (Math.hypot(pt.x - j.x, pt.y - j.y) <= 56) {
          selectJunction(j.id);
          return;
        }
      }
    });

    // Export
    $('btnExportCsv').addEventListener('click', exportTelemetryCsv);

    // Drag & Drop CSV anywhere on window
    const dz = $('csvDropzone');
    window.addEventListener('dragover', (e) => {
      e.preventDefault();
      dz.classList.add('active');
    });
    dz.addEventListener('dragleave', (e) => {
      if (e.target === dz) dz.classList.remove('active');
    });
    dz.addEventListener('drop', (e) => {
      e.preventDefault();
      dz.classList.remove('active');
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleCsvFile(e.dataTransfer.files[0]);
      }
    });

    // Resize listener
    window.addEventListener('resize', () => {
      renderer.resize();
      const isDay = renderer.theme === 'day';
      Charts.drawDemandChart(demandCanvas, dataset, activeRowIndex, isDay);
      Charts.drawTelemetrySparkline(telemetryCanvas, sim.history, isDay);
      Charts.drawPressureBars(pressureCanvas, sim.junctions, isDay, sim.signalMode);
    });

    // Keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        $('btnPlayPause').click();
      } else if (e.key === 'b' || e.key === 'B') {
        openBenchmark();
      } else if (e.key === 'e' || e.key === 'E') {
        $('btnEmergency').click();
      } else if (e.key === 'ArrowRight') {
        loadRow(activeRowIndex + 1, false);
      } else if (e.key === 'ArrowLeft') {
        loadRow(activeRowIndex - 1, false);
      }
    });
  }

  // ---- Boot ----
  buildWeightageUI();
  buildControllerUI();
  buildRecallUI();
  buildJunctionCards();
  syncDatasetMeta();
  bindEvents();
  loadRow(activeRowIndex, true);
  $('activeControllerBadge').textContent = '● MAPPO (Vision) · 1-Arm Batch';
  updateUI();
  requestAnimationFrame(loop);
})();
