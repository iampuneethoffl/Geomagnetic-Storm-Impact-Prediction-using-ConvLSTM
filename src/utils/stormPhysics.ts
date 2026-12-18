export type StormPhase = 'Quiet' | 'Initial' | 'Main' | 'Recovery';

export interface HourlyTelemetry {
  hourIndex: number;
  timestampLabel: string;
  utcHour: number;
  dst: number;
  kp: number;
  bz: number;
  speed: number;
  phase: StormPhase;
  indiaTec: number;
}

export const GRID_LAT_COUNT = 36;
export const GRID_LON_COUNT = 72;

// Deterministic 192-hour (8-day) test storm timeline matching Cell 4 & Cell 5 physics
export function generateTestStormTimeline(): HourlyTelemetry[] {
  const totalHours = 192;
  const startDate = Date.UTC(2015, 2, 16, 0, 0, 0); // March 16, 2015 00:00 UTC (St. Patrick's Day storm window)
  const dstArr = new Float32Array(totalHours);
  const bzArr = new Float32Array(totalHours);
  const speedArr = new Float32Array(totalHours);
  const kpArr = new Float32Array(totalHours);

  // Pseudo-random deterministic noise helper
  const noise = (i: number, seed: number) =>
    Math.sin(i * 12.9898 + seed * 78.233) * 0.5 + Math.cos(i * 4.123 + seed * 19.1) * 0.5;

  for (let i = 0; i < totalHours; i++) {
    dstArr[i] = -6 + noise(i, 1) * 2.5;
    bzArr[i] = 0.5 + noise(i, 2) * 1.4;
    speedArr[i] = 360 + noise(i, 3) * 15;
    kpArr[i] = Math.max(0, Math.min(9, 1.3 + noise(i, 4) * 0.35));
  }

  // Add full storm starting at hour 42 (Initial 6h -> Main 13h -> Recovery ~58h)
  const startHr = 42;
  const sscLen = 6;
  const mainDur = 13;
  const peakSsc = 26;
  const minDst = -215;
  const recTau = 26;

  for (let k = 0; k < sscLen; k++) {
    const idx = startHr + k;
    const frac = Math.sin((Math.PI * (k + 1)) / (sscLen + 1));
    dstArr[idx] += peakSsc * frac + 8;
    speedArr[idx] += (220 * (k + 1)) / sscLen;
    bzArr[idx] += 4 * frac;
    kpArr[idx] = Math.min(9, kpArr[idx] + 2.5);
  }

  const mainStart = startHr + sscLen;
  for (let k = 0; k < mainDur; k++) {
    const idx = mainStart + k;
    const progress = (k + 1) / mainDur;
    dstArr[idx] = minDst * Math.pow(progress, 1.15) + noise(idx, 5) * 3;
    bzArr[idx] = -18 * Math.sin(Math.PI * progress) - 4 + noise(idx, 6) * 1.2;
    speedArr[idx] = 630 + 90 * progress + noise(idx, 7) * 15;
    kpArr[idx] = Math.min(9, 4.5 + 3.8 * progress + noise(idx, 8) * 0.3);
  }

  const recStart = mainStart + mainDur;
  for (let k = 0; k < 110; k++) {
    const idx = recStart + k;
    if (idx < totalHours) {
      const decay = Math.exp(-k / recTau);
      dstArr[idx] = minDst * decay - 8 * (1 - decay) + noise(idx, 9) * 2.5;
      bzArr[idx] = -3 * decay + noise(idx, 10) * 1.2;
      speedArr[idx] = 370 + 280 * decay + noise(idx, 11) * 12;
      kpArr[idx] = Math.min(9, Math.max(0, 1.5 + 4.5 * decay + noise(idx, 12) * 0.3));
    }
  }

  const timeline: HourlyTelemetry[] = [];
  for (let i = 0; i < totalHours; i++) {
    const d = new Date(startDate + i * 3600 * 1000);
    const monthNames = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    const dd = String(d.getUTCDate()).padStart(2, '0');
    const hh = String(d.getUTCHours()).padStart(2, '0');
    const timestampLabel = `${monthNames[d.getUTCMonth()]} ${dd}, ${hh}:00 UTC`;

    let phase: StormPhase = 'Quiet';
    if (i >= startHr && i < mainStart) {
      phase = 'Initial';
    } else if (i >= mainStart && i < recStart) {
      phase = 'Main';
    } else if (i >= recStart && dstArr[i] <= -30) {
      phase = 'Recovery';
    }

    const tecAtIndia = computePointTec(15.0, 75.0, d.getUTCHours(), dstArr[i], bzArr[i], kpArr[i], i > 0 ? dstArr[i] - dstArr[i - 1] : 0);

    timeline.push({
      hourIndex: i,
      timestampLabel,
      utcHour: d.getUTCHours(),
      dst: Number(dstArr[i].toFixed(1)),
      kp: Number(kpArr[i].toFixed(2)),
      bz: Number(bzArr[i].toFixed(1)),
      speed: Number(speedArr[i].toFixed(0)),
      phase,
      indiaTec: Number(tecAtIndia.toFixed(1)),
    });
  }

  return timeline;
}

export function computePointTec(
  lat: number,
  lon: number,
  utcHour: number,
  dst: number,
  bz: number,
  kp: number,
  dstRate: number
): number {
  const eiaNorth = Math.exp(-Math.pow(lat - 15.0, 2) / (2 * 13.0 * 13.0));
  const eiaSouth = Math.exp(-Math.pow(lat + 15.0, 2) / (2 * 13.0 * 13.0));
  const eqBase = Math.exp(-Math.pow(lat, 2) / (2 * 28.0 * 28.0));
  const latStructure = 8.0 + 26.0 * (0.65 * eiaNorth + 0.60 * eiaSouth + 0.35 * eqBase);

  const auroralMask = Math.exp(-Math.pow(Math.abs(lat) - 66.0, 2) / (2 * 6.0 * 6.0));
  const midlatMask = Math.exp(-Math.pow(Math.abs(lat) - 42.0, 2) / (2 * 14.0 * 14.0));

  const subsolarLon = (12.0 - utcHour) * 15.0;
  const localAngle = ((lon - subsolarLon) * Math.PI) / 180.0;
  const diurnal = 0.42 + 0.58 * Math.max(0.0, Math.cos(localAngle - (30.0 * Math.PI) / 180.0));
  const quietTec = latStructure * diurnal;

  let posTrigger = Math.max(0.0, -bz / 20.0) * (dstRate < -1.0 ? 1.0 : 0.4);
  if (dst > 10.0) posTrigger += 0.25;
  const positiveStorm = 14.0 * posTrigger * (0.7 * eiaNorth + 0.7 * eiaSouth) * diurnal;

  const negStrength = Math.max(0.0, (-dst - 40.0) / 160.0);
  const negativeStorm = -11.0 * negStrength * midlatMask * (0.5 + 0.5 * diurnal);

  const auroralBoost = 10.0 * (kp / 9.0) * auroralMask;

  return Math.max(1.5, Math.min(110.0, quietTec + positiveStorm + negativeStorm + auroralBoost));
}

export function computeTecGrid(entry: HourlyTelemetry, prevDst: number): Float32Array {
  const grid = new Float32Array(GRID_LAT_COUNT * GRID_LON_COUNT);
  const dstRate = entry.dst - prevDst;
  for (let r = 0; r < GRID_LAT_COUNT; r++) {
    const lat = 87.5 - (r / (GRID_LAT_COUNT - 1)) * 175.0;
    for (let c = 0; c < GRID_LON_COUNT; c++) {
      const lon = -180.0 + (c / (GRID_LON_COUNT - 1)) * 355.0;
      grid[r * GRID_LON_COUNT + c] = computePointTec(
        lat,
        lon,
        entry.utcHour,
        entry.dst,
        entry.bz,
        entry.kp,
        dstRate
      );
    }
  }
  return grid;
}

// Color ramp inspired by scientific plasma/turbo colormap (deep navy -> cyan -> emerald -> amber -> crimson)
export function tecToRgb(tecu: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, tecu / 62));
  const stops: [number, [number, number, number]][] = [
    [0.0, [11, 19, 43]],
    [0.25, [28, 88, 168]],
    [0.5, [6, 182, 212]],
    [0.72, [245, 158, 11]],
    [1.0, [220, 38, 38]],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (t >= t0 && t <= t1) {
      const f = (t - t0) / (t1 - t0);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * f),
        Math.round(c0[1] + (c1[1] - c0[1]) * f),
        Math.round(c0[2] + (c1[2] - c0[2]) * f),
      ];
    }
  }
  return [220, 38, 38];
}
