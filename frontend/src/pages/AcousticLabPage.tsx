import { useEffect, useRef, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  AudioWaveform,
  Download,
  Loader2,
  Pause,
  Play,
  Upload,
} from 'lucide-react';
import { api } from '../api';
import type { InferenceResultItem, PredictResponse, PredictionRow } from '../types';
import { Sidebar } from '../components/Sidebar';
import { PageTransition } from '../components/PageTransition';
import { AcousticWaveCanvas } from '../components/AcousticWaveCanvas';

type AnalysisStage = 'idle' | 'loaded' | 'scanning' | 'done' | 'error';

export function AcousticLabPage() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [stage, setStage] = useState<AnalysisStage>('idle');
  const [stageLabel, setStageLabel] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<PredictResponse | null>(null);
  const [playing, setPlaying] = useState(false);
  const [playProgress, setPlayProgress] = useState(0);
  const [queueRows, setQueueRows] = useState<PredictionRow[]>([]);

  useEffect(() => {
    api.predictions('audio', 25).then((r) => setQueueRows(r.rows)).catch(() => {});
  }, []);

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  const handleFile = async (selected: File) => {
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    setFile(selected);
    setAudioUrl(URL.createObjectURL(selected));
    setResponse(null);
    setError(null);
    setPlaying(false);
    setPlayProgress(0);
    setStage('loaded');
    setStageLabel('File entered workspace · Preparing 16 kHz decode...');

    // Smooth visual handoff into real backend inference (never faking results)
    await new Promise((r) => setTimeout(r, 320));
    setStage('scanning');
    setStageLabel('Decoding audio & extracting YAMNet ONNX embeddings...');

    try {
      const result = await api.predictFile(selected);
      setResponse(result);
      setStage('done');
      setStageLabel(`Analysis complete · ${result.results.length} window(s) evaluated`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Inference failed');
      setStage('error');
      setStageLabel('');
    }
  };

  const togglePlay = () => {
    const el = audioRef.current;
    if (!el) return;
    if (playing) el.pause();
    else el.play().catch(() => {});
    setPlaying(!playing);
  };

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
                  <AudioWaveform size={14} />
                  Acoustic Intelligence Studio
                </div>
                <h1 style={{ margin: '0.5rem 0 0', fontSize: 'clamp(1.8rem, 3.1vw, 2.5rem)', fontWeight: 600 }}>
                  Bioacoustic Inference Lab
                </h1>
              </div>
              {response && (
                <button type="button" onClick={exportJson} className="btn-ghost" style={{ cursor: 'pointer' }}>
                  <Download size={15} />
                  Export Review JSON
                </button>
              )}
            </header>

            {/* Upload dropzone */}
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const dropped = e.dataTransfer.files?.[0];
                if (dropped) handleFile(dropped);
              }}
              onClick={() => inputRef.current?.click()}
              data-cursor="interactive"
              className="glass-panel"
              style={{
                padding: '2.2rem',
                borderStyle: 'dashed',
                borderColor: stage === 'scanning' ? '#4de09d' : 'rgba(114, 224, 173, 0.28)',
                textAlign: 'center',
                cursor: 'pointer',
                position: 'relative',
                overflow: 'hidden',
                marginBottom: '1.5rem',
              }}
            >
              <input
                ref={inputRef}
                type="file"
                accept=".wav,.mp3,.ogg,.flac,.m4a"
                hidden
                onChange={(e) => {
                  const picked = e.target.files?.[0];
                  if (picked) handleFile(picked);
                }}
              />
              <Upload size={28} style={{ color: '#4de09d', margin: '0 auto 0.7rem' }} />
              <div style={{ fontSize: '1.05rem', fontWeight: 500 }}>
                {file ? file.name : 'Drop a wildlife audio clip or click to select'}
              </div>
              <div className="mono-label" style={{ marginTop: 6 }}>
                WAV · MP3 · OGG · FLAC · M4A · Capped at 300 s (5 s windows)
              </div>

              {stage === 'scanning' && (
                <motion.div
                  aria-hidden="true"
                  animate={{ x: ['-100%', '220%'] }}
                  transition={{ duration: 1.4, repeat: Infinity, ease: 'easeInOut' }}
                  style={{
                    position: 'absolute',
                    inset: '0 auto 0 0',
                    width: '40%',
                    background: 'linear-gradient(90deg, transparent, rgba(77,224,157,0.18), transparent)',
                    pointerEvents: 'none',
                  }}
                />
              )}
            </div>

            {/* Live analysis stage indicator */}
            <AnimatePresence>
              {(stage === 'loaded' || stage === 'scanning' || stage === 'done' || stage === 'error') && (
                <motion.div
                  initial={{ opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                  className="glass-panel"
                  style={{
                    padding: '1.35rem',
                    marginBottom: '1.5rem',
                    borderColor: stage === 'error' ? 'rgba(240,123,123,0.4)' : 'rgba(77,224,157,0.24)',
                  }}
                >
                  <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: '1rem', marginBottom: '1rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      {stage === 'scanning' || stage === 'loaded' ? (
                        <Loader2 size={17} style={{ color: '#4de09d', animation: 'spinSlow 1s linear infinite' }} />
                      ) : (
                        <span style={{ width: 8, height: 8, borderRadius: '50%', background: stage === 'error' ? '#f07b7b' : '#4de09d' }} />
                      )}
                      <span className="mono-label" style={{ color: stage === 'error' ? '#f2a29d' : '#9bf0c6' }}>
                        {stage === 'error' ? error : stageLabel}
                      </span>
                    </div>

                    {audioUrl && (
                      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                        <audio
                          ref={audioRef}
                          src={audioUrl}
                          onTimeUpdate={(e) => {
                            const el = e.currentTarget;
                            setPlayProgress(el.duration ? el.currentTime / el.duration : 0);
                          }}
                          onEnded={() => setPlaying(false)}
                        />
                        <button
                          type="button"
                          onClick={togglePlay}
                          className="btn-ghost"
                          style={{ padding: '0.45rem 0.95rem', fontSize: '0.72rem', cursor: 'pointer' }}
                        >
                          {playing ? <Pause size={14} /> : <Play size={14} />}
                          {playing ? 'Pause' : 'Play'}
                        </button>
                      </div>
                    )}
                  </div>

                  {/* Real backend waveform envelope OR live scanning wave */}
                  {response?.waveform && response.waveform.length > 0 ? (
                    <div style={{ position: 'relative', height: 120, display: 'flex', alignItems: 'center', gap: 2 }}>
                      {response.waveform.map((amp, i) => {
                        const pos = i / response.waveform!.length;
                        const played = pos <= playProgress;
                        return (
                          <motion.div
                            key={i}
                            initial={{ scaleY: 0 }}
                            animate={{ scaleY: Math.max(0.08, amp) }}
                            transition={{ delay: i * 0.004, duration: 0.35 }}
                            style={{
                              flex: 1,
                              height: '100%',
                              borderRadius: 2,
                              background: played ? '#4de09d' : 'rgba(110, 240, 180, 0.32)',
                              transformOrigin: 'center',
                            }}
                          />
                        );
                      })}
                      {playProgress > 0 && (
                        <div
                          style={{
                            position: 'absolute',
                            top: 0,
                            bottom: 0,
                            left: `${playProgress * 100}%`,
                            width: 2,
                            background: '#f3b562',
                            boxShadow: '0 0 10px #f3b562',
                          }}
                        />
                      )}
                    </div>
                  ) : (
                    <AcousticWaveCanvas mode="dual" height={150} intensity={stage === 'scanning' ? 1.35 : 0.7} />
                  )}
                </motion.div>
              )}
            </AnimatePresence>

            {/* Progressive real inference results */}
            {response?.clip_summary && (
              <div
                className="glass-panel"
                style={{
                  padding: '1rem 1.25rem',
                  marginBottom: '1rem',
                  display: 'flex',
                  flexWrap: 'wrap',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: '0.8rem',
                }}
              >
                <div>
                  <span className="mono-label" style={{ color: '#9bf0c6' }}>Clip-Level Summary (live inference)</span>
                  <div style={{ fontSize: '1.05rem', fontWeight: 500, marginTop: 2, textTransform: 'capitalize' }}>
                    {response.clip_summary.predicted_class} · mean confidence {response.clip_summary.mean_confidence.toFixed(4)}
                  </div>
                </div>
                <span className={`status-pill status-${response.clip_summary.status}`}>
                  {response.clip_summary.status.replace('_', ' ')} ({response.clip_summary.segments_requiring_review}/{response.clip_summary.segments_total} flagged)
                </span>
              </div>
            )}

            {response && (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '1rem', marginBottom: '2rem' }}>
                {response.results.map((seg: InferenceResultItem, idx) => (
                  <motion.div
                    key={idx}
                    initial={{ opacity: 0, y: 16 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: idx * 0.08, duration: 0.4 }}
                    className="glass-panel"
                    style={{ padding: '1.25rem' }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <span className="mono-label">
                        {seg.start?.toFixed(1)}s – {seg.end?.toFixed(1)}s
                      </span>
                      <span className={`status-pill status-${seg.status}`}>{seg.status.replace('_', ' ')}</span>
                    </div>
                    <div style={{ fontSize: '1.45rem', fontWeight: 600, marginTop: '0.7rem', textTransform: 'capitalize' }}>
                      {seg.closest_prediction}
                    </div>
                    <div style={{ marginTop: '0.9rem', display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
                      <div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.76rem' }}>
                          <span className="mono-label">Score (floor {seg.score_floor})</span>
                          <span className="font-mono-tech">{seg.score.toFixed(4)}</span>
                        </div>
                        <div style={{ marginTop: 4, height: 5, borderRadius: 999, background: 'rgba(114,224,173,0.1)', overflow: 'hidden' }}>
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${seg.score * 100}%` }}
                            transition={{ duration: 0.7, ease: [0.16, 1, 0.3, 1] }}
                            style={{ height: '100%', background: seg.score < seg.score_floor ? '#f3b562' : '#4de09d' }}
                          />
                        </div>
                      </div>
                      <div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.76rem' }}>
                          <span className="mono-label">Distance (thr {seg.threshold})</span>
                          <span className="font-mono-tech">{seg.distance.toFixed(4)}</span>
                        </div>
                        <div style={{ marginTop: 4, height: 5, borderRadius: 999, background: 'rgba(99,211,242,0.1)', overflow: 'hidden' }}>
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${Math.min(100, seg.distance * 100)}%` }}
                            transition={{ duration: 0.8, ease: [0.16, 1, 0.3, 1] }}
                            style={{ height: '100%', background: seg.distance > seg.threshold ? '#f07b7b' : '#63d3f2' }}
                          />
                        </div>
                      </div>
                    </div>
                  </motion.div>
                ))}
              </div>
            )}

            {/* Evaluation Queue Sample */}
            <div className="glass-panel" style={{ padding: '1.3rem' }}>
              <div className="mono-label" style={{ color: '#9bf0c6', marginBottom: '0.9rem' }}>
                Cached Audio Evaluation Queue (audio_predictions.csv)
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
                        <td className="font-mono-tech">{row.source}</td>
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
