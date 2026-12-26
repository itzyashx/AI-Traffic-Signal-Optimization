/* ============================================================================
 * TrafficMARL — Dataset Loader & Calibrated Traffic.csv Generator
 * Matches Project SoAI-197 empirical distributions (2,976 15-min intervals,
 * 31 days, 96 slots/day, Date < 24 train / Date >= 24 unseen EVAL split).
 * Also supports drag-and-drop / upload of the user's real Traffic.csv file.
 * ============================================================================ */
(function (global) {
  'use strict';

  const TM = (global.TrafficMARL = global.TrafficMARL || {});

  const REGIME_STATS = {
    low:    { count: 304,  testCount: 76,  car: 42.96,  bike: 9.78,  bus: 4.49,  truck: 7.77,  total: 64.99 },
    normal: { count: 1669, testCount: 429, car: 45.25,  bike: 9.54,  bus: 8.54,  truck: 19.84, total: 83.17 },
    high:   { count: 321,  testCount: 90,  car: 82.85,  bike: 16.18, bus: 22.84, truck: 20.55, total: 142.43 },
    heavy:  { count: 682,  testCount: 173, car: 130.89, bike: 29.78, bus: 33.01, truck: 5.18,  total: 198.86 },
  };

  const DAYS_OF_WEEK = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];

  // Deterministic PRNG (Mulberry32) so sample dataset is 100% reproducible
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

  function gaussian(rng) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  function formatSlotTime(slot) {
    const totalMins = slot * 15;
    const h24 = Math.floor(totalMins / 60) % 24;
    const m = totalMins % 60;
    const period = h24 >= 12 ? 'PM' : 'AM';
    const h12 = h24 % 12 === 0 ? 12 : h24 % 12;
    return `${h12}:${String(m).padStart(2, '0')} ${period}`;
  }

  function parseHourFromTimeStr(timeStr, fallbackSlot) {
    if (!timeStr) return (fallbackSlot * 15) / 60;
    const match = String(timeStr).trim().match(/(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(AM|PM)?/i);
    if (!match) return (fallbackSlot * 15) / 60;
    let h = parseInt(match[1], 10);
    const m = parseInt(match[2], 10);
    const ampm = match[4] ? match[4].toUpperCase() : '';
    if (ampm === 'PM' && h < 12) h += 12;
    if (ampm === 'AM' && h === 12) h = 0;
    return h + m / 60;
  }

  /**
   * Build a diurnal regime schedule matching exact Traffic.csv counts:
   * Total 2,976 rows (31 days x 96 15-min slots).
   * Train (Date 1..23) = 2,208 rows; Test (Date 24..31) = 768 rows.
   * Test regime counts match report exactly: low=76, normal=429, high=90, heavy=173.
   */
  function assignRegimesForPool(poolSlots, targetCounts, rng) {
    const scored = poolSlots.map((info) => {
      const hour = (info.slot * 15) / 60;
      const isWeekend = info.dow === 'Saturday' || info.dow === 'Sunday';
      const wk = isWeekend ? -0.45 : 0.12;
      // Realistic urban demand profile: morning peak 7:30-10:00, evening peak 17:00-20:30, night lull 0:00-5:30
      const morningPeak = Math.exp(-Math.pow((hour - 8.75) / 1.55, 2)) * 2.1;
      const middayBump = Math.exp(-Math.pow((hour - 13.5) / 2.2, 2)) * 0.72;
      const eveningPeak = Math.exp(-Math.pow((hour - 18.25) / 1.85, 2)) * 2.35;
      const nightDip = hour < 5.2 || hour > 22.7 ? -1.45 : 0;
      const demandScore = morningPeak + middayBump + eveningPeak + nightDip + wk + gaussian(rng) * 0.28;
      return { idx: info.idx, demandScore };
    });

    scored.sort((a, b) => a.demandScore - b.demandScore);
    const out = new Array(poolSlots.length);
    const lowEnd = targetCounts.low;
    const normalEnd = lowEnd + targetCounts.normal;
    const highEnd = normalEnd + targetCounts.high;

    for (let i = 0; i < scored.length; i++) {
      let regime = 'heavy';
      if (i < lowEnd) regime = 'low';
      else if (i < normalEnd) regime = 'normal';
      else if (i < highEnd) regime = 'high';
      out[scored[i].idx] = regime;
    }
    return out;
  }

  function generateCalibratedDataset(seed) {
    const rng = createRng(seed || 19701);
    const rows = [];
    const trainSlots = [];
    const testSlots = [];

    for (let day = 1; day <= 31; day++) {
      const dow = DAYS_OF_WEEK[(day - 1) % 7];
      for (let slot = 0; slot < 96; slot++) {
        const entry = {
          index: rows.length,
          day,
          slot,
          dow,
          time: formatSlotTime(slot),
          hour: (slot * 15) / 60,
          split: day < 24 ? 'train' : 'eval',
          car: 0,
          bike: 0,
          bus: 0,
          truck: 0,
          other: 0,
          total: 0,
          situation: 'normal',
        };
        if (day < 24) trainSlots.push({ idx: trainSlots.length, ref: entry, slot, dow });
        else testSlots.push({ idx: testSlots.length, ref: entry, slot, dow });
        rows.push(entry);
      }
    }

    const trainTargets = {
      low: REGIME_STATS.low.count - REGIME_STATS.low.testCount,
      normal: REGIME_STATS.normal.count - REGIME_STATS.normal.testCount,
      high: REGIME_STATS.high.count - REGIME_STATS.high.testCount,
      heavy: REGIME_STATS.heavy.count - REGIME_STATS.heavy.testCount,
    };
    const testTargets = {
      low: REGIME_STATS.low.testCount,
      normal: REGIME_STATS.normal.testCount,
      high: REGIME_STATS.high.testCount,
      heavy: REGIME_STATS.heavy.testCount,
    };

    const trainRegimes = assignRegimesForPool(trainSlots, trainTargets, rng);
    const testRegimes = assignRegimesForPool(testSlots, testTargets, rng);

    trainSlots.forEach((s, i) => (s.ref.situation = trainRegimes[i]));
    testSlots.forEach((s, i) => (s.ref.situation = testRegimes[i]));

    // Populate vehicle counts calibrated to exact verified regime means
    const groups = { low: [], normal: [], high: [], heavy: [] };
    for (const r of rows) groups[r.situation].push(r);

    for (const [regime, items] of Object.entries(groups)) {
      const target = REGIME_STATS[regime];
      const raw = { car: [], bike: [], bus: [], truck: [] };
      const sums = { car: 0, bike: 0, bus: 0, truck: 0 };

      for (const r of items) {
        const hourWave = 0.86 + 0.28 * Math.sin((r.hour / 24) * Math.PI * 2 - 1.1);
        for (const cls of ['car', 'bike', 'bus', 'truck']) {
          const noise = Math.max(0.35, 1 + gaussian(rng) * (cls === 'truck' ? 0.36 : 0.24));
          const val = Math.max(0, target[cls] * noise * hourWave);
          raw[cls].push(val);
          sums[cls] += val;
        }
      }

      for (const cls of ['car', 'bike', 'bus', 'truck']) {
        const meanNow = sums[cls] / Math.max(1, items.length);
        const scale = meanNow > 0 ? target[cls] / meanNow : 1;
        for (let i = 0; i < items.length; i++) {
          items[i][cls] = Math.max(0, Math.round(raw[cls][i] * scale));
        }
      }

      for (const r of items) {
        r.total = r.car + r.bike + r.bus + r.truck + r.other;
      }
    }

    // Mark the 12 stratified unseen EVAL episodes (3 per regime from Date >= 24)
    const evalSampleIndices = [];
    for (const regime of ['low', 'normal', 'high', 'heavy']) {
      const candidates = rows.filter((r) => r.split === 'eval' && r.situation === regime);
      const step = Math.max(1, Math.floor(candidates.length / 3));
      for (let k = 0; k < Math.min(3, candidates.length); k++) {
        const picked = candidates[Math.min(candidates.length - 1, Math.floor((k + 0.5) * step))];
        picked.isEvalSample = true;
        evalSampleIndices.push(picked.index);
      }
    }

    return {
      sourceName: 'Calibrated Traffic.csv Profile (Report Verified)',
      isUploaded: false,
      rows,
      evalSampleIndices,
      summary: computeDatasetSummary(rows),
    };
  }

  function normalizeHeader(h) {
    return String(h || '')
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]/g, '');
  }

  function findColumn(headers, candidates) {
    const norm = headers.map(normalizeHeader);
    for (const cand of candidates) {
      const target = normalizeHeader(cand);
      const idx = norm.indexOf(target);
      if (idx >= 0) return idx;
    }
    for (const cand of candidates) {
      const target = normalizeHeader(cand);
      const idx = norm.findIndex((h) => h.includes(target));
      if (idx >= 0) return idx;
    }
    return -1;
  }

  function splitCsvLine(line) {
    const result = [];
    let cur = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === ',' && !inQuotes) {
        result.push(cur);
        cur = '';
      } else {
        cur += ch;
      }
    }
    result.push(cur);
    return result;
  }

  function inferSituation(total) {
    if (total < 75) return 'low';
    if (total < 115) return 'normal';
    if (total < 165) return 'high';
    return 'heavy';
  }

  function parseCsvText(csvText, fileName) {
    const lines = String(csvText || '')
      .replace(/\r\n/g, '\n')
      .replace(/\r/g, '\n')
      .split('\n')
      .filter((l) => l.trim().length > 0);

    if (lines.length < 2) {
      throw new Error('CSV file must have a header row and at least one data row.');
    }

    const headers = splitCsvLine(lines[0]);
    const idxTime = findColumn(headers, ['Time', 'timestamp', 'clock']);
    const idxDate = findColumn(headers, ['Date', 'day', 'daynum']);
    const idxDow = findColumn(headers, ['Day of the week', 'dayofweek', 'weekday']);
    const idxCar = findColumn(headers, ['CarCount', 'cars', 'car']);
    const idxBike = findColumn(headers, ['BikeCount', 'bikes', 'bike', 'motorcycle', 'twowheeler']);
    const idxBus = findColumn(headers, ['BusCount', 'buses', 'bus']);
    const idxTruck = findColumn(headers, ['TruckCount', 'trucks', 'truck', 'heavy']);
    const idxOther = findColumn(headers, ['OtherCount', 'other', 'emergency', 'auto', 'van']);
    const idxTotal = findColumn(headers, ['Total', 'totalcount', 'volume']);
    const idxSit = findColumn(headers, ['Traffic Situation', 'situation', 'regime', 'level', 'status']);

    if (idxCar < 0 && idxBike < 0 && idxBus < 0 && idxTruck < 0 && idxTotal < 0) {
      throw new Error('Could not detect vehicle count columns (expected CarCount, BikeCount, BusCount, TruckCount).');
    }

    const rows = [];
    for (let i = 1; i < lines.length; i++) {
      const cols = splitCsvLine(lines[i]);
      if (cols.length < 2) continue;

      const slot = (i - 1) % 96;
      const dayRaw = idxDate >= 0 ? parseInt(cols[idxDate], 10) : Math.floor((i - 1) / 96) + 1;
      const day = Number.isFinite(dayRaw) ? dayRaw : Math.floor((i - 1) / 96) + 1;
      const timeStr = idxTime >= 0 ? cols[idxTime].trim() : formatSlotTime(slot);
      const dow = idxDow >= 0 && cols[idxDow] ? cols[idxDow].trim() : DAYS_OF_WEEK[(day - 1) % 7];

      const num = (idx) => {
        if (idx < 0 || cols[idx] == null) return 0;
        const v = parseFloat(cols[idx]);
        return Number.isFinite(v) ? Math.max(0, Math.round(v)) : 0;
      };

      let car = num(idxCar);
      let bike = num(idxBike);
      let bus = num(idxBus);
      let truck = num(idxTruck);
      const other = num(idxOther);
      let total = idxTotal >= 0 ? num(idxTotal) : car + bike + bus + truck + other;

      if (idxCar < 0 && idxBike < 0 && idxBus < 0 && idxTruck < 0 && total > 0) {
        car = Math.round(total * 0.6);
        bike = Math.round(total * 0.16);
        bus = Math.round(total * 0.11);
        truck = Math.max(0, total - car - bike - bus);
      } else if (total === 0) {
        total = car + bike + bus + truck + other;
      }

      let situation = idxSit >= 0 ? String(cols[idxSit] || '').trim().toLowerCase() : inferSituation(total);
      if (!['low', 'normal', 'high', 'heavy'].includes(situation)) {
        situation = inferSituation(total);
      }

      rows.push({
        index: rows.length,
        day,
        slot,
        dow,
        time: timeStr,
        hour: parseHourFromTimeStr(timeStr, slot),
        split: day < 24 ? 'train' : 'eval',
        car,
        bike,
        bus,
        truck,
        other,
        total,
        situation,
      });
    }

    if (rows.length === 0) {
      throw new Error('No valid traffic rows could be parsed from the uploaded CSV.');
    }

    const evalSampleIndices = [];
    for (const regime of ['low', 'normal', 'high', 'heavy']) {
      const cands = rows.filter((r) => r.split === 'eval' && r.situation === regime);
      const pool = cands.length > 0 ? cands : rows.filter((r) => r.situation === regime);
      const step = Math.max(1, Math.floor(pool.length / 3));
      for (let k = 0; k < Math.min(3, pool.length); k++) {
        const picked = pool[Math.min(pool.length - 1, Math.floor((k + 0.5) * step))];
        picked.isEvalSample = true;
        evalSampleIndices.push(picked.index);
      }
    }

    return {
      sourceName: fileName || 'Uploaded Traffic.csv',
      isUploaded: true,
      rows,
      evalSampleIndices,
      summary: computeDatasetSummary(rows),
    };
  }

  function computeDatasetSummary(rows) {
    const byRegime = {
      low: { count: 0, car: 0, bike: 0, bus: 0, truck: 0, total: 0 },
      normal: { count: 0, car: 0, bike: 0, bus: 0, truck: 0, total: 0 },
      high: { count: 0, car: 0, bike: 0, bus: 0, truck: 0, total: 0 },
      heavy: { count: 0, car: 0, bike: 0, bus: 0, truck: 0, total: 0 },
    };
    let trainCount = 0;
    let evalCount = 0;

    for (const r of rows) {
      if (r.split === 'eval') evalCount++;
      else trainCount++;
      const bucket = byRegime[r.situation] || byRegime.normal;
      bucket.count++;
      bucket.car += r.car;
      bucket.bike += r.bike;
      bucket.bus += r.bus;
      bucket.truck += r.truck;
      bucket.total += r.total;
    }

    for (const bucket of Object.values(byRegime)) {
      if (bucket.count > 0) {
        bucket.meanCar = bucket.car / bucket.count;
        bucket.meanBike = bucket.bike / bucket.count;
        bucket.meanBus = bucket.bus / bucket.count;
        bucket.meanTruck = bucket.truck / bucket.count;
        bucket.meanTotal = bucket.total / bucket.count;
      } else {
        bucket.meanCar = bucket.meanBike = bucket.meanBus = bucket.meanTruck = bucket.meanTotal = 0;
      }
    }

    return {
      totalRows: rows.length,
      trainCount,
      evalCount,
      byRegime,
    };
  }

  TM.Dataset = {
    REGIME_STATS,
    generateCalibratedDataset,
    parseCsvText,
    computeDatasetSummary,
    formatSlotTime,
  };
})(window);
