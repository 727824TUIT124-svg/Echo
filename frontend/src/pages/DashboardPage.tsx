import { useEffect, useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowUpRight,
  AudioWaveform,
  Camera,
  Info,
  Network,
  ShieldCheck,
} from 'lucide-react';
import { api } from '../api';
import type { OverviewResponse, PredictionRow, TaskKey } from '../types';
import { Sidebar } from '../components/Sidebar';
import { PageTransition } from '../components/PageTransition';
import { AnimatedCounter } from '../components/AnimatedCounter';
import { ForestAtmosphere } from '../components/ForestAtmosphere';

const TASK_LABELS: Record<TaskKey, string> = {
  audio: 'Audio (ESC-50)',
  image: 'Camera Trap',
  frog: 'Anuran MFCC',
};

export function DashboardPage() {
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [activeTask, setActiveTask] = useState<TaskKey>('audio');
  const [rows, setRows] = useState<PredictionRow[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.overview().then(setOverview).catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    api
      .predictions(activeTask, 120)
      .then((res) => setRows(res.rows))
      .catch(() => setRows([]));
  }, [activeTask]);

  const current = useMemo(
    () => overview?.tasks.find((t) => t.task === activeTask) ?? null,
    [overview, activeTask],
  );

  const scatterPoints = useMemo(
    () =>
      rows.slice(0, 90).map((r) => ({
        score: parseFloat(r.score),
        distance: parseFloat(r.distance),
        status: r.status,
        truth: r.truth,
        pred: r.closest_prediction,
        source: r.source,
      })),
    [rows],
  );

  return (
    <PageTransition direction="up">
      <div className="app-shell">
        <Sidebar />
        <main className="workspace-main" style={{ position: 'relative', overflow: 'hidden' }}>
          <ForestAtmosphere intensity="dashboard" showRays={false} showLeaves={false} showFog={false} />

          <div style={{ position: 'relative', zIndex: 2, maxWidth: 1320, margin: '0 auto' }}>
            {/* Top header */}
            <header
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                justifyContent: 'space-between',
                alignItems: 'flex-end',
                gap: '1.25rem',
                marginBottom: '2rem',
              }}
            >
              <div>
                <div className="eyebrow" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <Activity size={14} />
                  Facility Telemetry · Live Baseline
                </div>
                <h1 style={{ margin: '0.5rem 0 0', fontSize: 'clamp(1.8rem, 3.2vw, 2.6rem)', fontWeight: 600, letterSpacing: '-0.02em' }}>
                  Observation Overview
                </h1>
              </div>

              <div style={{ display: 'flex', gap: '0.7rem', flexWrap: 'wrap' }}>
                <Link to="/acoustic" className="btn-primary" style={{ padding: '0.68rem 1.25rem', fontSize: '0.76rem' }}>
                  <AudioWaveform size={15} />
                  Analyze Audio
                </Link>
                <Link to="/visual" className="btn-ghost" style={{ padding: '0.68rem 1.25rem', fontSize: '0.76rem' }}>
                  <Camera size={15} />
                  Analyze Image
                </Link>
              </div>
            </header>

            {error && (
              <div className="glass-panel" style={{ padding: '1rem 1.2rem', borderColor: 'rgba(240,123,123,0.4)', color: '#f2a29d', marginBottom: '1.5rem' }}>
                API Error: {error}. Ensure `api.py` is running on port 8000.
              </div>
            )}

            {/* Task switcher tabs with Framer Motion layoutId */}
            <div
              className="glass-panel"
              style={{
                display: 'inline-flex',
                padding: '0.32rem',
                gap: '0.3rem',
                borderRadius: 999,
                marginBottom: '1.75rem',
              }}
            >
              {(['audio', 'image', 'frog'] as TaskKey[]).map((key) => {
                const active = activeTask === key;
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setActiveTask(key)}
                    style={{
                      position: 'relative',
                      border: 'none',
                      background: 'transparent',
                      color: active ? '#04130d' : '#9bb5a9',
                      padding: '0.52rem 1.15rem',
                      borderRadius: 999,
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.74rem',
                      letterSpacing: '0.06em',
                      textTransform: 'uppercase',
                      cursor: 'pointer',
                      fontWeight: active ? 600 : 400,
                      transition: 'color 0.2s ease',
                    }}
                  >
                    {active && (
                      <motion.span
                        layoutId="dashboard-task-tab"
                        transition={{ type: 'spring', stiffness: 380, damping: 32 }}
                        style={{
                          position: 'absolute',
                          inset: 0,
                          borderRadius: 999,
                          background: 'linear-gradient(135deg, #4de09d, #31b67b)',
                          zIndex: 0,
                        }}
                      />
                    )}
                    <span style={{ position: 'relative', zIndex: 1 }}>{TASK_LABELS[key]}</span>
                  </button>
                );
              })}
            </div>

            {/* KPI Cards */}
            {current && (
              <motion.div
                key={current.task}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.35 }}
              >
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
                    gap: '1rem',
                    marginBottom: '1.5rem',
                  }}
                >
                  {[
                    { label: 'Closed Macro F1', val: current.metrics.closed_macro_f1 * 100, dec: 1, suf: '%', accent: '#6ef0b4' },
                    { label: 'Confidence AUROC', val: current.metrics.confidence_auroc, dec: 3, suf: '', accent: '#4de09d' },
                    { label: 'Distance AUROC', val: current.metrics.distance_auroc, dec: 3, suf: '', accent: '#63d3f2' },
                    { label: 'Unfamiliar Flagged', val: current.metrics.confidence_unfamiliar_flagged, dec: 0, suf: ` / ${current.metrics.test_unfamiliar}`, accent: '#f3b562' },
                  ].map((kpi) => (
                    <div key={kpi.label} className="glass-panel" style={{ padding: '1.35rem' }}>
                      <div className="mono-label">{kpi.label}</div>
                      <div style={{ fontSize: '2.1rem', fontWeight: 600, color: kpi.accent, marginTop: '0.5rem', letterSpacing: '-0.02em' }}>
                        <AnimatedCounter value={kpi.val} decimals={kpi.dec} suffix={kpi.suf} />
                      </div>
                      <div
                        style={{
                          marginTop: '0.8rem',
                          height: 3,
                          borderRadius: 999,
                          background: 'rgba(114,224,173,0.1)',
                          overflow: 'hidden',
                        }}
                      >
                        <motion.div
                          initial={{ width: 0 }}
                          animate={{
                            width: `${Math.min(
                              100,
                              kpi.suf === '%'
                                ? kpi.val
                                : kpi.label === 'Unfamiliar Flagged'
                                ? (current.metrics.confidence_unfamiliar_flagged /
                                    Math.max(1, current.metrics.test_unfamiliar)) *
                                  100
                                : kpi.val * 100,
                            )}%`,
                          }}
                          transition={{ duration: 0.9, ease: [0.16, 1, 0.3, 1] }}
                          style={{ height: '100%', background: kpi.accent }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                {/* Main visualizations grid */}
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))',
                    gap: '1.25rem',
                    marginBottom: '1.5rem',
                  }}
                >
                  {/* Score vs Centroid Distance Scatter Plot */}
                  <div className="glass-panel" style={{ padding: '1.4rem' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.9rem' }}>
                      <div>
                        <div className="mono-label" style={{ color: '#9bf0c6' }}>
                          Open-Set Decision Boundary
                        </div>
                        <div style={{ fontSize: '1.05rem', fontWeight: 500, marginTop: 2 }}>
                          Score vs. Centroid Distance
                        </div>
                      </div>
                      <div className="mono-label">Floor {current.floor.toFixed(3)}</div>
                    </div>

                    <svg viewBox="0 0 420 240" style={{ width: '100%', height: 240, display: 'block' }}>
                      {/* Grid */}
                      {[0, 0.25, 0.5, 0.75, 1].map((g) => (
                        <line
                          key={g}
                          x1={38}
                          x2={406}
                          y1={20 + (1 - g) * 185}
                          y2={20 + (1 - g) * 185}
                          stroke="rgba(114,224,173,0.08)"
                        />
                      ))}
                      {/* Floor line */}
                      <line
                        x1={38 + current.floor * 368}
                        x2={38 + current.floor * 368}
                        y1={20}
                        y2={205}
                        stroke="#f3b562"
                        strokeDasharray="4 4"
                        strokeWidth={1.3}
                      />
                      {/* Threshold line */}
                      <line
                        x1={38}
                        x2={406}
                        y1={20 + (1 - Math.min(1, current.threshold)) * 185}
                        y2={20 + (1 - Math.min(1, current.threshold)) * 185}
                        stroke="#63d3f2"
                        strokeDasharray="4 4"
                        strokeWidth={1.2}
                      />
                      {scatterPoints.map((pt, i) => {
                        const cx = 38 + Math.min(1, Math.max(0, pt.score)) * 368;
                        const cy = 20 + (1 - Math.min(1, Math.max(0, pt.distance))) * 185;
                        const fill =
                          pt.status === 'unfamiliar_review'
                            ? '#f3b562'
                            : pt.status === 'ambiguous'
                            ? '#f07b7b'
                            : pt.status === 'known'
                            ? '#4de09d'
                            : '#9bb5a9';
                        return (
                          <motion.circle
                            key={`${pt.source}-${i}`}
                            cx={cx}
                            cy={cy}
                            r={4.2}
                            fill={fill}
                            fillOpacity={0.82}
                            initial={{ scale: 0, opacity: 0 }}
                            animate={{ scale: 1, opacity: 0.85 }}
                            transition={{ delay: i * 0.006, duration: 0.35 }}
                          >
                            <title>{`${pt.source} | truth: ${pt.truth} | pred: ${pt.pred} | score: ${pt.score}`}</title>
                          </motion.circle>
                        );
                      })}
                      <text x={222} y={230} fill="#607a6e" fontSize={10} textAnchor="middle" fontFamily="JetBrains Mono">
                        Top Class Score → (amber dashed = review floor)
                      </text>
                      <text
                        x={14}
                        y={114}
                        fill="#607a6e"
                        fontSize={10}
                        textAnchor="middle"
                        fontFamily="JetBrains Mono"
                        transform="rotate(-90 14 114)"
                      >
                        Centroid Distance →
                      </text>
                    </svg>
                  </div>

                  {/* Classes, Splits & Held-Out Details */}
                  <div className="glass-panel" style={{ padding: '1.4rem', display: 'flex', flexDirection: 'column', gap: '1.1rem' }}>
                    <div>
                      <div className="mono-label" style={{ color: '#9bf0c6' }}>Known Reference Classes</div>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem', marginTop: '0.6rem' }}>
                        {current.classes.map((c) => (
                          <span
                            key={c}
                            className="mono-label"
                            style={{
                              padding: '0.3rem 0.65rem',
                              borderRadius: 999,
                              background: 'rgba(77, 224, 157, 0.1)',
                              border: '1px solid rgba(77, 224, 157, 0.25)',
                              color: '#c8f5de',
                              textTransform: 'none',
                            }}
                          >
                            {c}
                          </span>
                        ))}
                      </div>
                    </div>

                    <div>
                      <div className="mono-label" style={{ color: '#f3b562' }}>Withheld Unfamiliar Labels</div>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem', marginTop: '0.55rem' }}>
                        {current.metrics.held_out.map((c) => (
                          <span
                            key={c}
                            className="mono-label"
                            style={{
                              padding: '0.3rem 0.65rem',
                              borderRadius: 999,
                              background: 'rgba(243, 181, 98, 0.12)',
                              border: '1px solid rgba(243, 181, 98, 0.3)',
                              color: '#f7c97e',
                              textTransform: 'none',
                            }}
                          >
                            {c}
                          </span>
                        ))}
                      </div>
                    </div>

                    <div
                      style={{
                        display: 'grid',
                        gridTemplateColumns: 'repeat(2, 1fr)',
                        gap: '0.75rem',
                        marginTop: 'auto',
                      }}
                    >
                      {[
                        ['Train', current.metrics.train],
                        ['Validation', current.metrics.validation],
                        ['Known Test', current.metrics.test_known],
                        ['Unfamiliar Test', current.metrics.test_unfamiliar],
                      ].map(([k, v]) => (
                        <div key={String(k)} style={{ padding: '0.7rem', borderRadius: 10, background: 'rgba(4,12,9,0.6)', border: '1px solid rgba(114,224,173,0.08)' }}>
                          <div className="mono-label">{k}</div>
                          <div style={{ fontSize: '1.15rem', fontWeight: 600, marginTop: 2 }}>{v}</div>
                        </div>
                      ))}
                    </div>

                    {current.task === 'frog' && (
                      <div
                        style={{
                          padding: '0.72rem 0.9rem',
                          borderRadius: 10,
                          background: 'rgba(243, 181, 98, 0.08)',
                          border: '1px solid rgba(243, 181, 98, 0.24)',
                          color: '#f7c97e',
                          fontSize: '0.76rem',
                          lineHeight: 1.5,
                        }}
                      >
                        Tabular MFCC feature model only (22 ordered UCI features via{' '}
                        <span className="font-mono-tech">POST /api/predict/frog</span>). Does not
                        accept arbitrary raw audio uploads.
                      </div>
                    )}

                    {current.task !== 'frog' && (
                      <Link
                        to="/ecology"
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: 6,
                          color: '#6ef0b4',
                          fontSize: '0.82rem',
                          textDecoration: 'none',
                        }}
                      >
                        <Network size={15} />
                        Inspect {current.cluster_summary.queued} queued items ({current.cluster_summary.groups} clusters, {current.cluster_summary.unassigned} unassigned)
                        <ArrowUpRight size={14} />
                      </Link>
                    )}
                  </div>
                </div>

                {/* Comparison bars across all 3 models */}
                {overview && (
                  <div className="glass-panel" style={{ padding: '1.4rem', marginBottom: '1.5rem' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
                      <div className="mono-label" style={{ color: '#9bf0c6' }}>Cross-Modality Benchmark Comparison</div>
                      <ShieldCheck size={16} style={{ color: '#4de09d' }} />
                    </div>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                      {overview.tasks.map((t) => (
                        <div key={t.task}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.84rem', marginBottom: 6 }}>
                            <span>{TASK_LABELS[t.task]}</span>
                            <span className="font-mono-tech" style={{ color: '#9bf0c6' }}>
                              F1 {(t.metrics.closed_macro_f1 * 100).toFixed(1)}% · Conf AUROC {t.metrics.confidence_auroc.toFixed(3)}
                            </span>
                          </div>
                          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                            <div style={{ height: 6, borderRadius: 999, background: 'rgba(114,224,173,0.1)', overflow: 'hidden' }}>
                              <motion.div
                                initial={{ width: 0 }}
                                animate={{ width: `${t.metrics.closed_macro_f1 * 100}%` }}
                                transition={{ duration: 0.9, ease: [0.16, 1, 0.3, 1] }}
                                style={{ height: '100%', background: '#4de09d' }}
                              />
                            </div>
                            <div style={{ height: 6, borderRadius: 999, background: 'rgba(243,181,98,0.1)', overflow: 'hidden' }}>
                              <motion.div
                                initial={{ width: 0 }}
                                animate={{ width: `${t.metrics.confidence_auroc * 100}%` }}
                                transition={{ duration: 1.0, ease: [0.16, 1, 0.3, 1] }}
                                style={{ height: '100%', background: '#f3b562' }}
                              />
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Honest scientific note */}
                <div
                  className="glass-panel"
                  style={{
                    padding: '1rem 1.25rem',
                    display: 'flex',
                    alignItems: 'flex-start',
                    gap: '0.85rem',
                    color: '#9bb5a9',
                    fontSize: '0.84rem',
                    lineHeight: 1.6,
                  }}
                >
                  <Info size={18} style={{ color: '#4de09d', flexShrink: 0, marginTop: 2 }} />
                  <div>
                    {overview?.limitations}
                  </div>
                </div>
              </motion.div>
            )}
          </div>
        </main>
      </div>
    </PageTransition>
  );
}
