import { useEffect, useRef, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Camera, Download, Loader2, ScanLine, Upload } from 'lucide-react';
import { api } from '../api';
import type { PredictResponse, PredictionRow } from '../types';
import { Sidebar } from '../components/Sidebar';
import { PageTransition } from '../components/PageTransition';

export function VisualLabPage() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<PredictResponse | null>(null);
  const [queueRows, setQueueRows] = useState<PredictionRow[]>([]);

  useEffect(() => {
    api.predictions('image', 25).then((r) => setQueueRows(r.rows)).catch(() => {});
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFile = async (selected: File) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
    setResponse(null);
    setError(null);
    setLoading(true);

    try {
      const result = await api.predictFile(selected);
      setResponse(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Visual inference failed');
    } finally {
      setLoading(false);
    }
  };

  const result = response?.results?.[0];

  const exportJson = () => {
    if (!response) return;
    const blob = new Blob([JSON.stringify(response, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${response.file}.echotrace.json`;
    a.click();
  };

  return (
    <PageTransition direction="up">
      <div className="app-shell">
        <Sidebar />
        <main className="workspace-main">
          <div style={{ maxWidth: 1260, margin: '0 auto' }}>
            <header style={{ marginBottom: '2rem', display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'flex-end', gap: '1rem' }}>
              <div>
                <div className="eyebrow" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <Camera size={14} />
                  Visual Intelligence Studio
                </div>
                <h1 style={{ margin: '0.5rem 0 0', fontSize: 'clamp(1.8rem, 3.1vw, 2.5rem)', fontWeight: 600 }}>
                  Camera-Trap Inference Lab
                </h1>
              </div>
              {response && (
                <button type="button" onClick={exportJson} className="btn-ghost" style={{ cursor: 'pointer' }}>
                  <Download size={15} />
                  Export Review JSON
                </button>
              )}
            </header>

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(310px, 1fr))',
                gap: '1.5rem',
                marginBottom: '2rem',
              }}
            >
              {/* Upload & live optical scan frame */}
              <div
                onClick={() => inputRef.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  const f = e.dataTransfer.files?.[0];
                  if (f) handleFile(f);
                }}
                data-cursor="interactive"
                className="glass-panel"
                style={{
                  position: 'relative',
                  minHeight: 340,
                  overflow: 'hidden',
                  cursor: 'pointer',
                  display: 'grid',
                  placeItems: 'center',
                  borderStyle: previewUrl ? 'solid' : 'dashed',
                  borderColor: loading ? '#4de09d' : 'rgba(114,224,173,0.28)',
                }}
              >
                <input
                  ref={inputRef}
                  type="file"
                  accept=".jpg,.jpeg,.png,.webp,.bmp"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleFile(f);
                  }}
                />
                {previewUrl ? (
                  <>
                    <motion.img
                      src={previewUrl}
                      alt={file?.name || 'Uploaded camera-trap preview'}
                      initial={{ opacity: 0, scale: 1.04 }}
                      animate={{ opacity: 1, scale: 1 }}
                      transition={{ duration: 0.55 }}
                      style={{ width: '100%', height: '100%', maxHeight: 440, objectFit: 'cover', display: 'block' }}
                    />
                    {loading && (
                      <div aria-hidden="true" style={{ position: 'absolute', inset: 0, background: 'rgba(3,10,8,0.38)' }}>
                        <div
                          style={{
                            position: 'absolute',
                            left: 0,
                            right: 0,
                            height: 3,
                            background: 'linear-gradient(90deg, transparent, #4de09d, transparent)',
                            boxShadow: '0 0 24px #4de09d',
                            animation: 'scanSweepY 1.8s linear infinite',
                          }}
                        />
                        <div
                          style={{
                            position: 'absolute',
                            bottom: 14,
                            left: 14,
                            padding: '0.4rem 0.8rem',
                            borderRadius: 999,
                            background: 'rgba(3,10,8,0.82)',
                            border: '1px solid rgba(77,224,157,0.4)',
                            display: 'flex',
                            alignItems: 'center',
                            gap: 8,
                          }}
                        >
                          <Loader2 size={14} style={{ color: '#4de09d', animation: 'spinSlow 1s linear infinite' }} />
                          <span className="mono-label" style={{ color: '#9bf0c6' }}>
                            Running DINOv2 Small ONNX...
                          </span>
                        </div>
                      </div>
                    )}
                  </>
                ) : (
                  <div style={{ textAlign: 'center', padding: '2rem' }}>
                    <Upload size={30} style={{ color: '#4de09d', marginBottom: '0.7rem' }} />
                    <div style={{ fontSize: '1.05rem', fontWeight: 500 }}>
                      Drop a camera-trap frame or click to upload
                    </div>
                    <div className="mono-label" style={{ marginTop: 6 }}>
                      JPG · PNG · WEBP · BMP
                    </div>
                  </div>
                )}
              </div>

              {/* Results panel */}
              <div className="glass-panel" style={{ padding: '1.6rem', display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
                <AnimatePresence mode="wait">
                  {loading ? (
                    <motion.div
                      key="loading"
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      exit={{ opacity: 0 }}
                      style={{ textAlign: 'center', padding: '2rem 0' }}
                    >
                      <ScanLine size={34} style={{ color: '#4de09d', marginBottom: 12 }} />
                      <div style={{ fontSize: '1.1rem', fontWeight: 500 }}>Extracting visual embedding...</div>
                      <div className="mono-label" style={{ marginTop: 8 }}>224×224 bicubic · DINOv2 CPU session</div>
                    </motion.div>
                  ) : error ? (
                    <motion.div key="error" initial={{ opacity: 0 }} animate={{ opacity: 1 }} style={{ color: '#f2a29d' }}>
                      {error}
                    </motion.div>
                  ) : result ? (
                    <motion.div
                      key="result"
                      initial={{ opacity: 0, y: 14 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ duration: 0.45 }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <span className="mono-label">{response?.file}</span>
                        <span className={`status-pill status-${result.status}`}>
                          {result.status.replace('_', ' ')}
                        </span>
                      </div>
                      <div style={{ fontSize: '2.4rem', fontWeight: 600, marginTop: '0.8rem', textTransform: 'capitalize' }}>
                        {result.closest_prediction}
                      </div>
                      <div style={{ marginTop: '1.4rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                        <div>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem' }}>
                            <span className="mono-label">Top Score (floor {result.score_floor})</span>
                            <span className="font-mono-tech">{result.score.toFixed(4)}</span>
                          </div>
                          <div style={{ marginTop: 6, height: 7, borderRadius: 999, background: 'rgba(114,224,173,0.1)', overflow: 'hidden' }}>
                            <motion.div
                              initial={{ width: 0 }}
                              animate={{ width: `${result.score * 100}%` }}
                              transition={{ duration: 0.75, ease: [0.16, 1, 0.3, 1] }}
                              style={{ height: '100%', background: result.score < result.score_floor ? '#f3b562' : '#4de09d' }}
                            />
                          </div>
                        </div>
                        <div>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem' }}>
                            <span className="mono-label">Centroid Distance (threshold {result.threshold})</span>
                            <span className="font-mono-tech">{result.distance.toFixed(4)}</span>
                          </div>
                          <div style={{ marginTop: 6, height: 7, borderRadius: 999, background: 'rgba(99,211,242,0.1)', overflow: 'hidden' }}>
                            <motion.div
                              initial={{ width: 0 }}
                              animate={{ width: `${Math.min(100, result.distance * 100)}%` }}
                              transition={{ duration: 0.85, ease: [0.16, 1, 0.3, 1] }}
                              style={{ height: '100%', background: result.distance > result.threshold ? '#f07b7b' : '#63d3f2' }}
                            />
                          </div>
                        </div>
                      </div>
                      <p style={{ marginTop: '1.35rem', fontSize: '0.82rem', color: '#8aa598', lineHeight: 1.6 }}>
                        {result.explanation ||
                          'Scores below the calibrated floor queue for human review. Supported known labels: bobcat, coyote, raccoon, empty.'}
                      </p>
                    </motion.div>
                  ) : (
                    <motion.div key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} style={{ color: '#8aa598', textAlign: 'center' }}>
                      <div className="mono-label" style={{ color: '#9bf0c6' }}>Awaiting Input Frame</div>
                      <p style={{ marginTop: 8, fontSize: '0.9rem', lineHeight: 1.65 }}>
                        Upload an image to trigger the live optical scan and DINOv2 open-set evaluation.
                      </p>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </div>

            {/* Evaluation Queue */}
            <div className="glass-panel" style={{ padding: '1.3rem' }}>
              <div className="mono-label" style={{ color: '#9bf0c6', marginBottom: '0.9rem' }}>
                Cached Camera-Trap Evaluation Queue (image_predictions.csv)
              </div>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Source</th>
                      <th>Truth</th>
                      <th>Split</th>
                      <th>Status</th>
                      <th>Closest</th>
                      <th>Score</th>
                      <th>Distance</th>
                    </tr>
                  </thead>
                  <tbody>
                    {queueRows.map((row) => (
                      <tr key={row.source}>
                        <td className="font-mono-tech">{row.source.slice(0, 18)}…</td>
                        <td>{row.truth}</td>
                        <td className="font-mono-tech">{row.split}</td>
                        <td>
                          <span className={`status-pill status-${row.status}`}>{row.status.replace('_', ' ')}</span>
                        </td>
                        <td>{row.closest_prediction}</td>
                        <td className="font-mono-tech">{row.score}</td>
                        <td className="font-mono-tech">{row.distance}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </main>
      </div>
    </PageTransition>
  );
}
