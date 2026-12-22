import { useEffect, useMemo, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Network, X } from 'lucide-react';
import { api } from '../api';
import type { ClusterNode } from '../types';
import { Sidebar } from '../components/Sidebar';
import { PageTransition } from '../components/PageTransition';
import { UnknownClusterCanvas } from '../components/UnknownClusterCanvas';

export function EcologyPage() {
  const [task, setTask] = useState<'audio' | 'image'>('image');
  const [nodes, setNodes] = useState<ClusterNode[]>([]);
  const [selected, setSelected] = useState<ClusterNode | null>(null);

  useEffect(() => {
    api.clusters(task).then((res) => setNodes(res.rows)).catch(() => setNodes([]));
  }, [task]);

  const stats = useMemo(() => {
    const groups = new Set(nodes.filter((n) => n.cluster !== -1).map((n) => n.cluster));
    const unassigned = nodes.filter((n) => n.cluster === -1).length;
    return { total: nodes.length, groups: groups.size, unassigned };
  }, [nodes]);

  return (
    <PageTransition direction="up">
      <div className="app-shell">
        <Sidebar />
        <main className="workspace-main">
          <div style={{ maxWidth: 1280, margin: '0 auto' }}>
            <header style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'flex-end', gap: '1rem', marginBottom: '2rem' }}>
              <div>
                <div className="eyebrow" style={{ display: 'flex', alignItems: 'center', gap: 8, color: '#f3b562' }}>
                  <Network size={14} />
                  DBSCAN Unknowns Explorer
                </div>
                <h1 style={{ margin: '0.5rem 0 0', fontSize: 'clamp(1.8rem, 3.1vw, 2.5rem)', fontWeight: 600 }}>
                  Unfamiliar Review Constellation
                </h1>
              </div>

              <div className="glass-panel" style={{ display: 'inline-flex', padding: '0.3rem', borderRadius: 999, gap: 4 }}>
                {(['image', 'audio'] as const).map((t) => {
                  const active = task === t;
                  return (
                    <button
                      key={t}
                      type="button"
                      onClick={() => {
                        setTask(t);
                        setSelected(null);
                      }}
                      style={{
                        position: 'relative',
                        border: 'none',
                        background: 'transparent',
                        color: active ? '#04130d' : '#9bb5a9',
                        padding: '0.48rem 1.05rem',
                        borderRadius: 999,
                        fontFamily: 'var(--font-mono)',
                        fontSize: '0.72rem',
                        textTransform: 'uppercase',
                        cursor: 'pointer',
                        fontWeight: active ? 600 : 400,
                      }}
                    >
                      {active && (
                        <motion.span
                          layoutId="ecology-task-pill"
                          transition={{ type: 'spring', stiffness: 360, damping: 30 }}
                          style={{ position: 'absolute', inset: 0, borderRadius: 999, background: '#f3b562', zIndex: 0 }}
                        />
                      )}
                      <span style={{ position: 'relative', zIndex: 1 }}>{t} Queue</span>
                    </button>
                  );
                })}
              </div>
            </header>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: '1rem', marginBottom: '1.25rem' }}>
              {[
                { label: 'Queued Observations', value: stats.total, color: '#eef6f1' },
                { label: 'DBSCAN Clusters', value: stats.groups, color: '#f3b562' },
                { label: 'Unassigned (-1)', value: stats.unassigned, color: '#9bb5a9' },
              ].map((item) => (
                <div key={item.label} className="glass-panel" style={{ padding: '1.1rem 1.3rem' }}>
                  <div className="mono-label">{item.label}</div>
                  <div style={{ fontSize: '1.85rem', fontWeight: 600, color: item.color, marginTop: 4 }}>{item.value}</div>
                </div>
              ))}
            </div>

            <div className="glass-panel" style={{ padding: '1.2rem', marginBottom: '1.5rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: '0.5rem' }}>
                <span className="mono-label" style={{ color: '#f3b562' }}>
                  Interactive Node Map · Hover to inspect · Click a node for details
                </span>
                <span className="mono-label">Cosine DBSCAN · ε = 0.45</span>
              </div>
              <UnknownClusterCanvas nodes={nodes} height={460} interactive onSelectNode={setSelected} />
            </div>

            <div className="glass-panel" style={{ padding: '1.3rem' }}>
              <div className="mono-label" style={{ color: '#9bf0c6', marginBottom: '0.9rem' }}>
                Clustered Queue Records ({task}_clusters.csv)
              </div>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>File</th>
                      <th>Cluster</th>
                      <th>Indep. Sources</th>
                      <th>Truth</th>
                      <th>Status</th>
                      <th>Closest</th>
                      <th>Score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {nodes.map((n) => (
                      <tr key={n.file} onClick={() => setSelected(n)} style={{ cursor: 'pointer' }}>
                        <td className="font-mono-tech">{n.file.length > 24 ? `${n.file.slice(0, 20)}…` : n.file}</td>
                        <td className="font-mono-tech" style={{ color: n.cluster === -1 ? '#9bb5a9' : '#f3b562' }}>
                          {n.cluster}
                        </td>
                        <td className="font-mono-tech">{n.independent_sources}</td>
                        <td>{n.truth}</td>
                        <td>
                          <span className={`status-pill status-${n.status}`}>{n.status.replace('_', ' ')}</span>
                        </td>
                        <td>{n.closest_prediction}</td>
                        <td className="font-mono-tech">{n.score?.toFixed(4) ?? '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Node detail modal */}
          <AnimatePresence>
            {selected && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                onClick={() => setSelected(null)}
                style={{
                  position: 'fixed',
                  inset: 0,
                  zIndex: 200,
                  background: 'rgba(2, 6, 5, 0.78)',
                  backdropFilter: 'blur(8px)',
                  display: 'grid',
                  placeItems: 'center',
                  padding: '1rem',
                }}
              >
                <motion.div
                  initial={{ opacity: 0, scale: 0.94, y: 14 }}
                  animate={{ opacity: 1, scale: 1, y: 0 }}
                  exit={{ opacity: 0, scale: 0.95 }}
                  transition={{ duration: 0.25 }}
                  onClick={(e) => e.stopPropagation()}
                  className="glass-panel-bright"
                  style={{ width: '100%', maxWidth: 460, padding: '1.6rem' }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span className="eyebrow" style={{ color: '#f3b562' }}>
                      {selected.cluster === -1 ? 'Unassigned (-1)' : `Cluster ${selected.cluster}`}
                    </span>
                    <button
                      type="button"
                      onClick={() => setSelected(null)}
                      style={{ background: 'transparent', border: 'none', color: '#9bb5a9', cursor: 'pointer' }}
                    >
                      <X size={18} />
                    </button>
                  </div>
                  <div className="font-mono-tech" style={{ fontSize: '0.86rem', marginTop: 10, color: '#eef6f1', wordBreak: 'break-all' }}>
                    {selected.file}
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.8rem', marginTop: '1.2rem' }}>
                    {[
                      ['Eval Truth', selected.truth],
                      ['Closest Class', selected.closest_prediction],
                      ['Top Score', selected.score?.toFixed(4) ?? '—'],
                      ['Distance', selected.distance?.toFixed(4) ?? '—'],
                      ['Split', selected.split],
                      ['Indep. Sources', String(selected.independent_sources)],
                    ].map(([k, v]) => (
                      <div key={k} style={{ padding: '0.7rem', borderRadius: 10, background: 'rgba(3,9,7,0.6)', border: '1px solid rgba(114,224,173,0.1)' }}>
                        <div className="mono-label">{k}</div>
                        <div style={{ marginTop: 3, fontWeight: 500 }}>{v}</div>
                      </div>
                    ))}
                  </div>
                  <div style={{ marginTop: '1rem' }}>
                    <span className={`status-pill status-${selected.status}`}>{selected.status.replace('_', ' ')}</span>
                  </div>
                </motion.div>
              </motion.div>
            )}
          </AnimatePresence>
        </main>
      </div>
    </PageTransition>
  );
}
