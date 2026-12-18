import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  FileCode2,
  FolderArchive,
  Pause,
  Play,
  RotateCcw,
} from 'lucide-react';
import readmeRaw from '../README.md?raw';
import requirementsRaw from '../requirements.txt?raw';
import notebookRaw from '../notebooks/Geomagnetic_Storm_TEC_ConvLSTM.ipynb?raw';
import pythonScriptRaw from '../src_python/geomagnetic_storm_tec_convlstm.py?raw';
import reportRaw from '../docs/REPORT_AND_VIVA.md?raw';
import { NOTEBOOK_CELLS } from './data/notebookCells';
import { createZipBlob } from './utils/zipBuilder';
import {
  computeTecGrid,
  generateTestStormTimeline,
  GRID_LAT_COUNT,
  GRID_LON_COUNT,
  StormPhase,
  tecToRgb,
} from './utils/stormPhysics';

type ActiveTab = 'simulator' | 'notebook' | 'report' | 'files';

interface RepoFileItem {
  path: string;
  filename: string;
  description: string;
  content: string;
}

const PHASE_STYLE: Record<StormPhase, { bg: string; text: string; band: string; rule: string }> = {
  Quiet: {
    bg: 'bg-emerald-50 border-emerald-200',
    text: 'text-emerald-700',
    band: 'rgba(16, 185, 129, 0.16)',
    rule: 'Dst > -30 nT, calm baseline',
  },
  Initial: {
    bg: 'bg-amber-50 border-amber-200',
    text: 'text-amber-700',
    band: 'rgba(245, 158, 11, 0.22)',
    rule: 'Sudden Storm Commencement (+Dst)',
  },
  Main: {
    bg: 'bg-rose-50 border-rose-200',
    text: 'text-rose-700',
    band: 'rgba(244, 63, 94, 0.22)',
    rule: 'Steep drop below -50 nT to Dst_min',
  },
  Recovery: {
    bg: 'bg-sky-50 border-sky-200',
    text: 'text-sky-700',
    band: 'rgba(14, 165, 233, 0.18)',
    rule: 'Gradual return toward 0 nT',
  },
};

const VIVA_QA: { q: string; a: string }[] = [
  {
    q: 'What is the main goal of your project?',
    a: 'To predict global ionospheric TEC maps one hour ahead during geomagnetic storms using a ConvLSTM2D model and evaluate its accuracy separately across Quiet, Initial, Main, and Recovery phases.',
  },
  {
    q: 'Why is predicting TEC important in real life?',
    a: 'Free electrons in the ionosphere delay GPS/GNSS radio signals; forecasting TEC helps correct positioning errors in aviation, shipping, surveying, and satellite communication.',
  },
  {
    q: 'Why did you choose ConvLSTM instead of a standard LSTM or a plain CNN?',
    a: 'A plain CNN ignores time history, and a standard LSTM flattens the 2D grid and loses spatial neighborhood patterns. ConvLSTM uses 2D convolutions inside LSTM gates to learn space and time together.',
  },
  {
    q: 'What are the 5 input channels fed into the model at each time step?',
    a: 'Normalized TEC map, plus four space-weather drivers—Dst, Kp, IMF Bz, and Solar Wind Speed—broadcast across the latitude-longitude grid.',
  },
  {
    q: 'Why did you broadcast 1D parameters like Dst and Kp into 2D grids?',
    a: 'ConvLSTM2D expects 2D spatial frames per channel, so broadcasting global indices across the grid lets every grid cell combine space-weather forcing with local TEC.',
  },
  {
    q: 'Why is southward IMF Bz important for geomagnetic storms?',
    a: 'Negative (southward) Bz reconnects with Earth’s northward magnetic field, transferring large solar wind energy into the magnetosphere and triggering the storm Main phase.',
  },
  {
    q: 'What is the Equatorial Ionization Anomaly (EIA)?',
    a: 'It is a double band of high TEC peaking around ±15° magnetic latitude (covering India) caused by daytime upward plasma drift at the magnetic equator.',
  },
  {
    q: 'Why split chronologically without shuffling before train/val/test?',
    a: 'Shuffling leaks nearby storm hours from the test storm into training, producing falsely optimistic error scores on time-series forecasts.',
  },
  {
    q: 'Why fit MinMaxScaler only on the training set?',
    a: 'Fitting on all data leaks test-set minimum and maximum statistics into normalization. Fitting strictly on training data keeps evaluation honest.',
  },
  {
    q: 'What is the Persistence baseline, and why compare against it?',
    a: 'Persistence assumes the next hour’s TEC map equals the current map. Beating it proves the ConvLSTM genuinely learned diurnal rotation and storm physics.',
  },
  {
    q: 'Why use return_sequences=True in early ConvLSTM layers and False in the last?',
    a: 'Early layers pass the full 12-hour sequence forward, while the final ConvLSTM layer summarizes the sequence into one 2D spatial feature map for next-hour prediction.',
  },
  {
    q: 'Why use linear activation in the final Conv2D layer?',
    a: 'Severe test storms can push TEC values above the training maximum (> 1.0 scaled). Linear activation predicts storm spikes without clipping.',
  },
  {
    q: 'What do EarlyStopping and ReduceLROnPlateau do?',
    a: 'EarlyStopping halts training when validation loss stops improving to prevent overfitting, while ReduceLROnPlateau lowers the learning rate for finer convergence.',
  },
  {
    q: 'Why evaluate metrics separately per storm phase?',
    a: 'Quiet hours dominate overall averages, so phase-wise metrics are essential to prove accuracy during rapid Initial, Main, and Recovery storm transitions.',
  },
  {
    q: 'What does BatchNormalization do after each ConvLSTM layer?',
    a: 'It normalizes activations across mini-batches, stabilizing gradient flow and accelerating convergence.',
  },
];

const FUTURE_WORK = [
  'Multi-Step Forecasting (6-hr / 12-hr / 24-hr Ahead) using an Encoder-Decoder ConvLSTM sequence-to-sequence architecture.',
  'Spatial and Temporal Attention Layers (CBAM or Self-Attention) to focus on the Equatorial Ionization Anomaly and auroral ovals.',
  'Training across 10–20 historical storms from Solar Cycles 24 and 25 using authenticated NASA CDDIS IONEX archives.',
  'High-resolution regional TEC mapping (1° × 1°) over the Indian sector using GAGAN/IGS dual-frequency GNSS stations.',
  'Additional solar EUV proxy (F10.7), local solar time encodings, and phase-weighted loss emphasizing Main-phase accuracy.',
];

function triggerBrowserDownload(filename: string, content: string | Blob, mimeType = 'text/plain;charset=utf-8') {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('simulator');
  const [hourIdx, setHourIdx] = useState<number>(56); // Peak main phase of St. Patrick's Day test storm
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [selectedCell, setSelectedCell] = useState<number>(1);
  const [openVivaIdx, setOpenVivaIdx] = useState<number | null>(0);
  const [hoverProbe, setHoverProbe] = useState<{ lat: number; lon: number; tecu: number } | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const timeline = useMemo(() => generateTestStormTimeline(), []);

  const repoFiles: RepoFileItem[] = useMemo(
    () => [
      {
        path: 'notebooks/Geomagnetic_Storm_TEC_ConvLSTM.ipynb',
        filename: 'Geomagnetic_Storm_TEC_ConvLSTM.ipynb',
        description: 'Ready-to-run 12-cell Google Colab notebook (IONEX + OMNIWeb + synthetic fallback + ConvLSTM + 5 plots)',
        content: notebookRaw,
      },
      {
        path: 'src_python/geomagnetic_storm_tec_convlstm.py',
        filename: 'geomagnetic_storm_tec_convlstm.py',
        description: 'Standalone Python script version of the full pipeline for terminal or server execution',
        content: pythonScriptRaw,
      },
      {
        path: 'requirements.txt',
        filename: 'requirements.txt',
        description: 'Exact Python dependencies (TensorFlow, NumPy, Pandas, SciPy, scikit-learn, Matplotlib, unlzw3)',
        content: requirementsRaw,
      },
      {
        path: 'README.md',
        filename: 'README.md',
        description: 'GitHub repository documentation with architecture overview, storm rules, and Colab quickstart',
        content: readmeRaw,
      },
      {
        path: 'docs/REPORT_AND_VIVA.md',
        filename: 'REPORT_AND_VIVA.md',
        description: 'Project report outline, concept explanations, 15 viva Q&A, and 5 future improvements',
        content: reportRaw,
      },
    ],
    []
  );

  const currentTelemetry = timeline[hourIdx];
  const prevDst = hourIdx > 0 ? timeline[hourIdx - 1].dst : currentTelemetry.dst;
  const tecGrid = useMemo(() => computeTecGrid(currentTelemetry, prevDst), [currentTelemetry, prevDst]);

  // Animation playback loop
  useEffect(() => {
    if (!isPlaying) return;
    const timer = window.setInterval(() => {
      setHourIdx((prev) => (prev + 1) % timeline.length);
    }, 240);
    return () => window.clearInterval(timer);
  }, [isPlaying, timeline.length]);

  // Render 36x72 Global TEC Heatmap onto canvas
  useEffect(() => {
    if (activeTab !== 'simulator') return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const offscreen = document.createElement('canvas');
    offscreen.width = GRID_LON_COUNT;
    offscreen.height = GRID_LAT_COUNT;
    const offCtx = offscreen.getContext('2d');
    if (!offCtx) return;

    const imgData = offCtx.createImageData(GRID_LON_COUNT, GRID_LAT_COUNT);
    for (let i = 0; i < tecGrid.length; i++) {
      const [r, g, b] = tecToRgb(tecGrid[i]);
      const p = i * 4;
      imgData.data[p] = r;
      imgData.data[p + 1] = g;
      imgData.data[p + 2] = b;
      imgData.data[p + 3] = 255;
    }
    offCtx.putImageData(imgData, 0, 0);

    ctx.imageSmoothingEnabled = true;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(offscreen, 0, 0, canvas.width, canvas.height);

    // Subtle lat/lon coordinate graticule
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
    ctx.lineWidth = 1;
    for (const lat of [-60, -30, 0, 30, 60]) {
      const y = ((90 - lat) / 180) * canvas.height;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(canvas.width, y);
      ctx.stroke();
    }
    for (const lon of [-120, -60, 0, 60, 120]) {
      const x = ((lon + 180) / 360) * canvas.width;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, canvas.height);
      ctx.stroke();
    }

    // Highlight India probe location (15°N, 75°E)
    const indiaX = ((75 + 180) / 360) * canvas.width;
    const indiaY = ((90 - 15) / 180) * canvas.height;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(indiaX, indiaY, 6, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = '#06b6d4';
    ctx.beginPath();
    ctx.arc(indiaX, indiaY, 3, 0, Math.PI * 2);
    ctx.fill();
  }, [activeTab, tecGrid]);

  const handleCanvasMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const nx = Math.max(0, Math.min(0.999, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(0.999, (e.clientY - rect.top) / rect.height));
    const col = Math.floor(nx * GRID_LON_COUNT);
    const row = Math.floor(ny * GRID_LAT_COUNT);
    const lat = 87.5 - (row / (GRID_LAT_COUNT - 1)) * 175.0;
    const lon = -180.0 + (col / (GRID_LON_COUNT - 1)) * 355.0;
    const tecu = tecGrid[row * GRID_LON_COUNT + col];
    setHoverProbe({ lat, lon, tecu });
  };

  const handleCopy = (id: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(null), 1600);
  };

  const handleDownloadZipBundle = () => {
    const blob = createZipBlob(
      repoFiles.map((f) => ({
        path: `geomagnetic-storm-tec-convlstm/${f.path}`,
        content: f.content,
      }))
    );
    triggerBrowserDownload('geomagnetic-storm-tec-convlstm.zip', blob, 'application/zip');
  };

  const jumpToPhase = (phase: StormPhase) => {
    setIsPlaying(false);
    const matches = timeline.filter((t) => t.phase === phase);
    if (matches.length > 0) {
      const target = matches[Math.floor(matches.length / 2)];
      setHourIdx(target.hourIndex);
    }
  };

  // Compute SVG chart coordinates for Dst & India TEC
  const svgW = 960;
  const svgH = 210;
  const padL = 44;
  const padR = 44;
  const padT = 16;
  const padB = 26;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const dstPath = useMemo(() => {
    return timeline
      .map((pt, i) => {
        const x = padL + (i / (timeline.length - 1)) * plotW;
        const y = padT + ((40 - pt.dst) / 270) * plotH; // Dst range: +40 to -230 nT
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  }, [timeline, plotW, plotH]);

  const tecPath = useMemo(() => {
    return timeline
      .map((pt, i) => {
        const x = padL + (i / (timeline.length - 1)) * plotW;
        const y = padT + ((65 - pt.indiaTec) / 60) * plotH; // TEC range: 5 to 65 TECU
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  }, [timeline, plotW, plotH]);

  const phaseSpans = useMemo(() => {
    const spans: { phase: StormPhase; start: number; end: number }[] = [];
    let s = 0;
    for (let i = 1; i <= timeline.length; i++) {
      if (i === timeline.length || timeline[i].phase !== timeline[s].phase) {
        spans.push({ phase: timeline[s].phase, start: s, end: i - 1 });
        s = i;
      }
    }
    return spans;
  }, [timeline]);

  const activeCell = NOTEBOOK_CELLS.find((c) => c.number === selectedCell) || NOTEBOOK_CELLS[0];
  const cursorX = padL + (hourIdx / (timeline.length - 1)) * plotW;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Top Navigation Bar (Strict 3-zone contract) */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('simulator');
            }}
            className="text-lg font-semibold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            Ionosphere TEC Lab
          </a>

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-600">
            <button
              type="button"
              onClick={() => setActiveTab('simulator')}
              className={`py-1 whitespace-nowrap shrink-0 transition-colors border-b-2 ${
                activeTab === 'simulator'
                  ? 'text-sky-700 border-sky-600'
                  : 'border-transparent hover:text-slate-900'
              }`}
            >
              Simulator
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('notebook')}
              className={`py-1 whitespace-nowrap shrink-0 transition-colors border-b-2 ${
                activeTab === 'notebook'
                  ? 'text-sky-700 border-sky-600'
                  : 'border-transparent hover:text-slate-900'
              }`}
            >
              Colab Notebook
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('report')}
              className={`py-1 whitespace-nowrap shrink-0 transition-colors border-b-2 ${
                activeTab === 'report'
                  ? 'text-sky-700 border-sky-600'
                  : 'border-transparent hover:text-slate-900'
              }`}
            >
              Report &amp; Viva
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('files')}
              className={`py-1 whitespace-nowrap shrink-0 transition-colors border-b-2 ${
                activeTab === 'files'
                  ? 'text-sky-700 border-sky-600'
                  : 'border-transparent hover:text-slate-900'
              }`}
            >
              GitHub Files
            </button>
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={handleDownloadZipBundle}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-sky-600 hover:bg-sky-700 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <FolderArchive className="w-3.5 h-3.5" />
              Download ZIP
            </button>
          </div>
        </div>

        {/* Mobile navigation fallback */}
        <div className="md:hidden flex items-center gap-4 px-6 py-2 border-t border-slate-100 overflow-x-auto text-xs font-medium text-slate-600">
          {(
            [
              ['simulator', 'Simulator'],
              ['notebook', 'Colab Notebook'],
              ['report', 'Report & Viva'],
              ['files', 'GitHub Files'],
            ] as [ActiveTab, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setActiveTab(id)}
              className={`py-1 whitespace-nowrap shrink-0 ${
                activeTab === id ? 'text-sky-700 font-semibold' : 'text-slate-600'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-8">
        {/* Project Header Band */}
        <section className="pb-6 mb-6 border-b border-slate-200 flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4">
          <div className="max-w-3xl">
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 mb-2 font-mono">
              <span>ConvLSTM2D Encoder</span>
              <span aria-hidden="true">·</span>
              <span>36 × 72 Global Grid</span>
              <span aria-hidden="true">·</span>
              <span>12-Hour Input Sequence</span>
              <span aria-hidden="true">·</span>
              <span>4 Dst Storm Phases</span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
              Geomagnetic Storm Impact Prediction using ConvLSTM
            </h1>
            <p className="mt-2 text-sm text-slate-600 leading-relaxed">
              Complete TensorFlow/Keras Google Colab notebook, standalone Python script, interactive storm simulator, and GitHub-ready documentation.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() =>
                triggerBrowserDownload(
                  'Geomagnetic_Storm_TEC_ConvLSTM.ipynb',
                  notebookRaw,
                  'application/x-ipynb+json'
                )
              }
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-slate-900 bg-white border border-slate-300 hover:bg-slate-100 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5 text-sky-600" />
              Download .ipynb for Colab
            </button>
          </div>
        </section>

        {/* TAB 1: INTERACTIVE SIMULATOR */}
        {activeTab === 'simulator' && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
              {/* Left Telemetry & Control Column */}
              <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between gap-5">
                <div className="space-y-4">
                  <div className="flex items-center justify-between">
                    <h2 className="text-sm font-semibold text-slate-900">Test Storm Playback</h2>
                    <span className="text-xs font-mono tabular-nums text-slate-500">
                      Hour {currentTelemetry.hourIndex + 1} / {timeline.length}
                    </span>
                  </div>

                  <div className="text-xs font-mono tabular-nums text-slate-700 bg-slate-50 border border-slate-200 rounded px-3 py-2">
                    {currentTelemetry.timestampLabel}
                  </div>

                  <div>
                    <input
                      type="range"
                      min={0}
                      max={timeline.length - 1}
                      value={hourIdx}
                      onChange={(e) => {
                        setIsPlaying(false);
                        setHourIdx(Number(e.target.value));
                      }}
                      aria-label="Storm hour timeline scrubber"
                      className="w-full accent-sky-600 cursor-pointer"
                    />
                    <div className="flex items-center justify-between gap-2 mt-3">
                      <button
                        type="button"
                        onClick={() => setIsPlaying((p) => !p)}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-slate-900 text-white hover:bg-slate-800 rounded transition-colors cursor-pointer whitespace-nowrap shrink-0"
                      >
                        {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                        {isPlaying ? 'Pause' : 'Animate Storm'}
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setIsPlaying(false);
                          setHourIdx(56);
                        }}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded transition-colors cursor-pointer whitespace-nowrap shrink-0"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                        Peak Storm
                      </button>
                    </div>
                  </div>

                  {/* Phase Quick-Jump */}
                  <div className="pt-2 border-t border-slate-100">
                    <p className="text-xs font-medium text-slate-500 mb-2">Jump to Storm Phase</p>
                    <div className="grid grid-cols-4 gap-1.5">
                      {(['Quiet', 'Initial', 'Main', 'Recovery'] as StormPhase[]).map((ph) => {
                        const active = currentTelemetry.phase === ph;
                        return (
                          <button
                            key={ph}
                            type="button"
                            onClick={() => jumpToPhase(ph)}
                            className={`px-2 py-1.5 text-xs font-medium rounded border transition-colors cursor-pointer whitespace-nowrap ${
                              active
                                ? `${PHASE_STYLE[ph].bg} ${PHASE_STYLE[ph].text} font-semibold`
                                : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                            }`}
                          >
                            {ph}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </div>

                {/* Live Telemetry Readouts */}
                <div className="pt-4 border-t border-slate-200 space-y-3">
                  <div
                    className={`flex items-center justify-between px-3 py-2 rounded border ${
                      PHASE_STYLE[currentTelemetry.phase].bg
                    }`}
                  >
                    <span className="text-xs font-medium text-slate-700">Active Storm Phase</span>
                    <span className={`text-xs font-mono font-semibold ${PHASE_STYLE[currentTelemetry.phase].text}`}>
                      {currentTelemetry.phase}
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-3 text-left">
                    <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                      <div className="text-[11px] text-slate-500">Dst Index</div>
                      <div className="text-lg font-mono font-semibold tabular-nums text-slate-900">
                        {currentTelemetry.dst.toFixed(1)}
                        <span className="text-[11px] font-normal text-slate-500 ml-1">nT</span>
                      </div>
                    </div>
                    <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                      <div className="text-[11px] text-slate-500">India TEC (15°N, 75°E)</div>
                      <div className="text-lg font-mono font-semibold tabular-nums text-slate-900">
                        {currentTelemetry.indiaTec.toFixed(1)}
                        <span className="text-[11px] font-normal text-slate-500 ml-1">TECU</span>
                      </div>
                    </div>
                    <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                      <div className="text-[11px] text-slate-500">IMF Bz (GSM)</div>
                      <div className="text-lg font-mono font-semibold tabular-nums text-slate-900">
                        {currentTelemetry.bz.toFixed(1)}
                        <span className="text-[11px] font-normal text-slate-500 ml-1">nT</span>
                      </div>
                    </div>
                    <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                      <div className="text-[11px] text-slate-500">Solar Wind / Kp</div>
                      <div className="text-lg font-mono font-semibold tabular-nums text-slate-900">
                        {currentTelemetry.speed}
                        <span className="text-[11px] font-normal text-slate-500 ml-1">
                          km/s · Kp {currentTelemetry.kp.toFixed(1)}
                        </span>
                      </div>
                    </div>
                  </div>
                </div>
              </aside>

              {/* Right Global Spatial TEC Map Viewport */}
              <div className="lg:col-span-8 bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between gap-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">
                      Global Ionospheric TEC Map (36 × 72 Spatial Grid)
                    </h2>
                    <p className="text-xs text-slate-500">
                      Move cursor across the map to probe TECU · White ring marks India low-latitude station (15°N, 75°E)
                    </p>
                  </div>
                  <div className="text-xs font-mono tabular-nums text-slate-700 bg-slate-50 border border-slate-200 rounded px-2.5 py-1">
                    {hoverProbe
                      ? `${hoverProbe.lat.toFixed(1)}° Lat, ${hoverProbe.lon.toFixed(1)}° Lon → ${hoverProbe.tecu.toFixed(1)} TECU`
                      : 'Probe: Hover over map'}
                  </div>
                </div>

                <div className="relative rounded-md overflow-hidden border border-slate-800 bg-[#0b132b]">
                  <canvas
                    ref={canvasRef}
                    width={720}
                    height={360}
                    onMouseMove={handleCanvasMove}
                    onMouseLeave={() => setHoverProbe(null)}
                    className="w-full h-auto block cursor-crosshair"
                  />
                </div>

                {/* Colorbar Legend */}
                <div className="flex items-center justify-between gap-4 text-xs font-mono tabular-nums text-slate-600">
                  <span>0 TECU</span>
                  <div
                    className="flex-1 h-2.5 rounded-sm border border-slate-200"
                    style={{
                      background:
                        'linear-gradient(90deg, rgb(11,19,43) 0%, rgb(28,88,168) 25%, rgb(6,182,212) 50%, rgb(245,158,11) 72%, rgb(220,38,38) 100%)',
                    }}
                  />
                  <span>62+ TECU</span>
                </div>
              </div>
            </div>

            {/* Bottom Synchronized Dst & TEC Telemetry Chart */}
            <section className="bg-white border border-slate-200 rounded-lg p-5">
              <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    Test Storm Timeline: Dst Index vs India (15°N, 75°E) TEC
                  </h2>
                  <p className="text-xs text-slate-500">
                    Click anywhere on the timeline to inspect that hour on the global map above
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-3 h-0.5 bg-slate-900 inline-block" /> Dst (nT)
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-3 h-0.5 bg-sky-600 inline-block" /> India TEC (TECU)
                  </span>
                </div>
              </div>

              <div className="overflow-x-auto">
                <svg
                  viewBox={`0 0 ${svgW} ${svgH}`}
                  className="w-full min-w-[640px] h-52 select-none cursor-pointer"
                  onClick={(e) => {
                    const rect = e.currentTarget.getBoundingClientRect();
                    const clickX = ((e.clientX - rect.left) / rect.width) * svgW;
                    const ratio = Math.max(0, Math.min(1, (clickX - padL) / plotW));
                    setIsPlaying(false);
                    setHourIdx(Math.round(ratio * (timeline.length - 1)));
                  }}
                >
                  {/* Shaded Storm Phase Regions */}
                  {phaseSpans.map((sp, i) => {
                    const x1 = padL + (sp.start / (timeline.length - 1)) * plotW;
                    const x2 = padL + (sp.end / (timeline.length - 1)) * plotW;
                    return (
                      <rect
                        key={i}
                        x={x1}
                        y={padT}
                        width={Math.max(2, x2 - x1)}
                        height={plotH}
                        fill={PHASE_STYLE[sp.phase].band}
                      />
                    );
                  })}

                  {/* Horizontal reference lines */}
                  {[-200, -100, -50, 0].map((dstTick) => {
                    const y = padT + ((40 - dstTick) / 270) * plotH;
                    return (
                      <g key={dstTick}>
                        <line
                          x1={padL}
                          y1={y}
                          x2={padL + plotW}
                          y2={y}
                          stroke={dstTick === -50 ? '#e11d48' : '#e2e8f0'}
                          strokeDasharray={dstTick === -50 ? '4 4' : undefined}
                          strokeWidth={1}
                        />
                        <text
                          x={padL - 6}
                          y={y + 3}
                          textAnchor="end"
                          className="fill-slate-500 text-[10px] font-mono"
                        >
                          {dstTick}
                        </text>
                      </g>
                    );
                  })}

                  {/* Dst Curve */}
                  <path d={dstPath} fill="none" stroke="#0f172a" strokeWidth={2} />

                  {/* India TEC Curve */}
                  <path d={tecPath} fill="none" stroke="#0284c7" strokeWidth={1.8} strokeDasharray="5 3" />

                  {/* Current Time Cursor */}
                  <line
                    x1={cursorX}
                    y1={padT}
                    x2={cursorX}
                    y2={padT + plotH}
                    stroke="#0284c7"
                    strokeWidth={1.5}
                  />
                  <circle
                    cx={cursorX}
                    cy={padT + ((40 - currentTelemetry.dst) / 270) * plotH}
                    r={4}
                    fill="#0f172a"
                  />

                  {/* Axis labels */}
                  <text x={8} y={padT + 10} className="fill-slate-500 text-[10px] font-mono">
                    Dst (nT)
                  </text>
                  <text
                    x={svgW - 6}
                    y={padT + 10}
                    textAnchor="end"
                    className="fill-sky-700 text-[10px] font-mono"
                  >
                    TECU
                  </text>
                </svg>
              </div>
            </section>
          </div>
        )}

        {/* TAB 2: COLAB NOTEBOOK VIEWER */}
        {activeTab === 'notebook' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-900">12 Notebook Cells</span>
                <span className="text-xs font-mono text-slate-500">.ipynb</span>
              </div>
              <div className="divide-y divide-slate-100 max-h-[600px] overflow-y-auto">
                {NOTEBOOK_CELLS.map((cell) => {
                  const active = cell.number === selectedCell;
                  return (
                    <button
                      key={cell.number}
                      type="button"
                      onClick={() => setSelectedCell(cell.number)}
                      className={`w-full text-left px-4 py-3 transition-colors cursor-pointer ${
                        active ? 'bg-sky-50 text-sky-900' : 'hover:bg-slate-50 text-slate-700'
                      }`}
                    >
                      <div className="text-xs font-mono text-slate-500">Cell {cell.number}</div>
                      <div className="text-sm font-medium mt-0.5">{cell.title}</div>
                    </button>
                  );
                })}
              </div>
            </aside>

            <section className="lg:col-span-8 bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-xs font-mono text-sky-700">Cell {activeCell.number} of 12</div>
                  <h2 className="text-base font-semibold text-slate-900">{activeCell.title}</h2>
                  <p className="text-xs text-slate-600 mt-1">{activeCell.summary}</p>
                </div>
                <button
                  type="button"
                  onClick={() => handleCopy(`cell-${activeCell.number}`, activeCell.code)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded transition-colors cursor-pointer shrink-0"
                >
                  {copiedId === `cell-${activeCell.number}` ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-600" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      Copy Cell
                    </>
                  )}
                </button>
              </div>
              <pre className="p-5 text-xs font-mono leading-relaxed bg-slate-950 text-slate-100 overflow-x-auto max-h-[560px]">
                <code>{activeCell.code}</code>
              </pre>
            </section>
          </div>
        )}

        {/* TAB 3: REPORT & VIVA */}
        {activeTab === 'report' && (
          <div className="space-y-8">
            {/* Simple Concept Cards */}
            <section className="bg-white border border-slate-200 rounded-lg p-6">
              <div className="flex flex-wrap items-center justify-between gap-3 pb-4 mb-5 border-b border-slate-200">
                <div>
                  <h2 className="text-lg font-semibold text-slate-900">Key Concepts in Simple English</h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Core definitions for your presentation and viva introduction
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => triggerBrowserDownload('REPORT_AND_VIVA.md', reportRaw, 'text/markdown')}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download Report &amp; Viva (.md)
                </button>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">TEC (Total Electron Content)</h3>
                  <p className="text-sm text-slate-600 mt-1 leading-relaxed">
                    Counts free electrons along a 1 m² column between a GPS satellite and a ground receiver (1 TECU = 10¹⁶ electrons/m²). Higher TEC slows GPS signals and increases positioning error.
                  </p>
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">Dst Index (Disturbance Storm Time)</h3>
                  <p className="text-sm text-slate-600 mt-1 leading-relaxed">
                    Measures disturbances in Earth’s equatorial magnetic field (in nT). Quiet days stay above -30 nT, while strong geomagnetic storms drop Dst below -50 nT to -200+ nT.
                  </p>
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">Four Storm Phases</h3>
                  <p className="text-sm text-slate-600 mt-1 leading-relaxed">
                    Quiet (normal daily cycle), Initial (brief positive Dst jump from solar wind compression), Main (steep drop below -50 nT), and Recovery (gradual rise back toward 0 nT).
                  </p>
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">ConvLSTM2D Architecture</h3>
                  <p className="text-sm text-slate-600 mt-1 leading-relaxed">
                    Replaces dense matrix multiplications inside LSTM gates with 2D convolutions, allowing the network to learn global spatial patterns and multi-hour storm movement simultaneously.
                  </p>
                </div>
              </div>
            </section>

            {/* 15 Viva Q&A */}
            <section className="bg-white border border-slate-200 rounded-lg p-6">
              <h2 className="text-lg font-semibold text-slate-900 pb-4 border-b border-slate-200">
                15 Viva Questions &amp; Short Answers
              </h2>
              <div className="divide-y divide-slate-200">
                {VIVA_QA.map((item, idx) => {
                  const isOpen = openVivaIdx === idx;
                  return (
                    <div key={idx} className="py-3">
                      <button
                        type="button"
                        onClick={() => setOpenVivaIdx(isOpen ? null : idx)}
                        className="w-full flex items-center justify-between gap-4 text-left py-1 cursor-pointer"
                      >
                        <span className="text-sm font-medium text-slate-900">
                          <span className="font-mono text-slate-400 mr-2">
                            {String(idx + 1).padStart(2, '0')}.
                          </span>
                          {item.q}
                        </span>
                        {isOpen ? (
                          <ChevronUp className="w-4 h-4 text-slate-400 shrink-0" />
                        ) : (
                          <ChevronDown className="w-4 h-4 text-slate-400 shrink-0" />
                        )}
                      </button>
                      {isOpen && (
                        <p className="mt-2 pl-7 text-sm text-slate-600 leading-relaxed">{item.a}</p>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>

            {/* Future Improvements */}
            <section className="bg-white border border-slate-200 rounded-lg p-6">
              <h2 className="text-lg font-semibold text-slate-900 pb-3 border-b border-slate-200">
                5 Improvements for Future Work
              </h2>
              <ol className="mt-4 space-y-2.5 text-sm text-slate-700 list-decimal pl-5">
                {FUTURE_WORK.map((line, i) => (
                  <li key={i} className="leading-relaxed">
                    {line}
                  </li>
                ))}
              </ol>
            </section>
          </div>
        )}

        {/* TAB 4: GITHUB FILES & EXPORT */}
        {activeTab === 'files' && (
          <div className="space-y-6">
            <section className="bg-white border border-slate-200 rounded-lg p-6">
              <div className="flex flex-wrap items-center justify-between gap-4 pb-5 border-b border-slate-200">
                <div>
                  <h2 className="text-lg font-semibold text-slate-900">Ready-to-Upload GitHub Repository Files</h2>
                  <p className="text-xs text-slate-500 mt-1">
                    Download the complete ZIP bundle or grab individual files to push to GitHub or open in Google Colab.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={handleDownloadZipBundle}
                  className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-sky-600 hover:bg-sky-700 rounded-md transition-colors cursor-pointer"
                >
                  <FolderArchive className="w-4 h-4" />
                  Download Full GitHub Bundle (.zip)
                </button>
              </div>

              <div className="divide-y divide-slate-200">
                {repoFiles.map((file) => (
                  <div
                    key={file.path}
                    className="py-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <FileCode2 className="w-4 h-4 text-sky-600 shrink-0" />
                        <span className="text-sm font-mono font-medium text-slate-900 truncate">
                          {file.path}
                        </span>
                        <span className="text-xs font-mono tabular-nums text-slate-400 shrink-0">
                          {(new Blob([file.content]).size / 1024).toFixed(1)} KB
                        </span>
                      </div>
                      <p className="text-xs text-slate-600 mt-1 pl-6">{file.description}</p>
                    </div>

                    <div className="flex items-center gap-2 shrink-0 pl-6 sm:pl-0">
                      <button
                        type="button"
                        onClick={() => handleCopy(file.path, file.content)}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 rounded cursor-pointer"
                      >
                        {copiedId === file.path ? (
                          <Check className="w-3.5 h-3.5 text-emerald-600" />
                        ) : (
                          <Copy className="w-3.5 h-3.5" />
                        )}
                        {copiedId === file.path ? 'Copied' : 'Copy'}
                      </button>
                      <button
                        type="button"
                        onClick={() => triggerBrowserDownload(file.filename, file.content)}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-white border border-slate-300 hover:bg-slate-50 text-slate-800 rounded cursor-pointer"
                      >
                        <Download className="w-3.5 h-3.5" />
                        Download
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section className="bg-white border border-slate-200 rounded-lg p-6">
              <div className="flex items-center justify-between gap-3 mb-3">
                <h3 className="text-sm font-semibold text-slate-900">Quick Git Commands to Push to GitHub</h3>
                <button
                  type="button"
                  onClick={() =>
                    handleCopy(
                      'git-cmds',
                      `unzip geomagnetic-storm-tec-convlstm.zip\ncd geomagnetic-storm-tec-convlstm\ngit init\ngit add .\ngit commit -m "Add ConvLSTM geomagnetic storm TEC prediction project"\ngit branch -M main\ngit remote add origin https://github.com/<your-username>/geomagnetic-storm-tec-convlstm.git\ngit push -u origin main`
                    )
                  }
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded cursor-pointer"
                >
                  {copiedId === 'git-cmds' ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                  {copiedId === 'git-cmds' ? 'Copied' : 'Copy Commands'}
                </button>
              </div>
              <pre className="p-4 text-xs font-mono bg-slate-950 text-slate-100 rounded-md overflow-x-auto leading-relaxed">
                <code>{`unzip geomagnetic-storm-tec-convlstm.zip
cd geomagnetic-storm-tec-convlstm
git init
git add .
git commit -m "Add ConvLSTM geomagnetic storm TEC prediction project"
git branch -M main
git remote add origin https://github.com/<your-username>/geomagnetic-storm-tec-convlstm.git
git push -u origin main`}</code>
              </pre>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
