import React, { useEffect, useRef, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import Plotly from 'plotly.js-dist-min';
import { Download, Play, Pause, Volume2 } from 'lucide-react';
import { api, API_BASE } from '../api/client';
import { DecisionBadge } from '../components/DecisionBadge';
import { ChallengePanel } from '../components/ChallengePanel';

export const AcousticLabPage: React.FC = () => {
  const qc = useQueryClient();
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [selectedSegmentIdx, setSelectedSegmentIdx] = useState<number | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const specDivRef = useRef<HTMLDivElement | null>(null);

  const { data: audioObs = [] } = useQuery({
    queryKey: ['observations', 'audio'],
    queryFn: () => api.observations({ modality: 'audio' }),
  });

  const activeId = selectedId ?? audioObs[0]?.id ?? null;

  const { data: obs } = useQuery({
    queryKey: ['observation', activeId],
    queryFn: () => api.observation(activeId!),
    enabled: activeId !== null,
  });

  const challengeMutation = useMutation({
    mutationFn: (id: number) => api.challenge(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['observation', activeId] }),
  });

  const visuals = obs?.segments?.visuals;
  const segments = obs?.segments?.segments || [];
  const quality = obs?.quality_details;

  useEffect(() => {
    if (!specDivRef.current || !visuals?.spectrogram_db) return;
    Plotly.newPlot(
      specDivRef.current,
      [
        {
          z: visuals.spectrogram_db,
          x: visuals.spec_times_s,
          y: visuals.spec_freqs_hz,
          type: 'heatmap',
          colorscale: [
            [0, '#080C0B'],
            [0.35, '#102A24'],
            [0.65, '#22D3EE'],
            [1, '#34D399'],
          ],
          showscale: false,
        },
      ],
      {
        margin: { t: 10, r: 10, b: 35, l: 50 },
        paper_bgcolor: '#101715',
        plot_bgcolor: '#080C0B',
        font: { color: '#93A49C', size: 11, family: 'JetBrains Mono' },
        xaxis: { title: 'Time (s)', gridcolor: '#24312C' },
        yaxis: { title: 'Freq (Hz)', gridcolor: '#24312C' },
      },
      { responsive: true, displayModeBar: false }
    );
  }, [visuals]);

  const togglePlay = () => {
    if (!audioRef.current) return;
    if (audioRef.current.paused) {
      audioRef.current.play();
      setIsPlaying(true);
    } else {
      audioRef.current.pause();
      setIsPlaying(false);
    }
  };

  const seekToSegment = (startS: number, idx: number) => {
    setSelectedSegmentIdx(idx);
    if (audioRef.current) {
      audioRef.current.currentTime = startS;
      audioRef.current.play();
      setIsPlaying(true);
    }
  };

  const downloadAnalysis = () => {
    if (!obs) return;
    const blob = new Blob([JSON.stringify(obs, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${obs.observation_code}_acoustic_analysis.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      {/* Recording Selector */}
      <div className="rounded-lg border border-[#24312C] bg-[#101715] p-3 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 overflow-x-auto">
          <span className="text-xs text-[#93A49C] shrink-0">Audio Recordings:</span>
          {audioObs.length === 0 ? (
            <span className="text-xs text-[#93A49C]">No audio recordings uploaded yet.</span>
          ) : (
            audioObs.map((o) => (
              <button
                key={o.id}
                onClick={() => {
                  setSelectedId(o.id);
                  setSelectedSegmentIdx(null);
                  setIsPlaying(false);
                }}
                className={`px-2.5 py-1 rounded text-xs font-mono border shrink-0 cursor-pointer ${
                  activeId === o.id
                    ? 'bg-[#151E1B] border-[#34D399] text-[#34D399]'
                    : 'bg-[#0B100F] border-[#24312C] text-[#93A49C] hover:text-[#F3F7F5]'
                }`}
              >
                {o.observation_code} · {o.source_file}
              </button>
            ))
          )}
        </div>
        {obs && (
          <button
            onClick={downloadAnalysis}
            className="inline-flex items-center gap-1.5 px-3 py-1 rounded border border-[#24312C] bg-[#0B100F] text-xs text-[#F3F7F5] hover:border-[#34D399]/50 shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Export JSON
          </button>
        )}
      </div>

      {obs && (
        <>
          {/* Player + Waveform + Quality */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div className="lg:col-span-2 rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <button
                    onClick={togglePlay}
                    className="w-8 h-8 rounded-full bg-[#34D399] text-[#080C0B] flex items-center justify-center hover:bg-[#34D399]/90 cursor-pointer"
                    aria-label={isPlaying ? 'Pause' : 'Play'}
                  >
                    {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
                  </button>
                  <div>
                    <div className="text-sm font-medium text-[#F3F7F5]">{obs.source_file}</div>
                    <div className="text-[11px] font-mono text-[#93A49C]">
                      {quality?.duration_seconds ?? '—'}s · 16kHz Mono · YAMNet Windowed
                    </div>
                  </div>
                </div>
                <DecisionBadge decision={obs.decision} />
              </div>

              {obs.has_media && (
                <audio
                  ref={audioRef}
                  src={`${API_BASE}/observations/${obs.id}/media`}
                  onEnded={() => setIsPlaying(false)}
                  controls
                  className="w-full h-8"
                />
              )}

              {/* Waveform Envelope */}
              {visuals?.waveform_max && (
                <div className="h-20 bg-[#080C0B] border border-[#24312C] rounded p-2 flex items-center gap-[1px]">
                  {visuals.waveform_max.map((v: number, i: number) => {
                    const hPct = Math.min(100, Math.max(4, Math.abs(v) * 140));
                    return (
                      <div
                        key={i}
                        className="flex-1 bg-[#34D399]/70 rounded-xs"
                        style={{ height: `${hPct}%` }}
                      />
                    );
                  })}
                </div>
              )}

              {/* Spectrogram */}
              <div>
                <div className="text-[11px] font-mono text-[#93A49C] mb-1">
                  Spectrogram (First 30s, Hz vs Seconds)
                </div>
                <div ref={specDivRef} className="w-full h-56 rounded border border-[#24312C]" />
              </div>
            </div>

            {/* Signal Quality & Interference Panel */}
            <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-3">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#93A49C]">
                <Volume2 className="w-4 h-4 text-[#22D3EE]" />
                Acoustic Signal Quality
              </div>
              <div className="grid grid-cols-2 gap-2.5 text-xs">
                <div className="p-2.5 rounded bg-[#0B100F] border border-[#24312C]">
                  <div className="text-[#93A49C] text-[11px]">Quality Score</div>
                  <div className="font-mono-num text-base font-semibold text-[#34D399]">
                    {quality?.quality_score != null ? `${(quality.quality_score * 100).toFixed(0)}%` : '—'}
                  </div>
                </div>
                <div className="p-2.5 rounded bg-[#0B100F] border border-[#24312C]">
                  <div className="text-[#93A49C] text-[11px]">Est. SNR</div>
                  <div className="font-mono-num text-base font-semibold text-[#F3F7F5]">
                    {quality?.snr_db != null ? `${quality.snr_db} dB` : '—'}
                  </div>
                </div>
                <div className="p-2.5 rounded bg-[#0B100F] border border-[#24312C]">
                  <div className="text-[#93A49C] text-[11px]">Clipping</div>
                  <div className="font-mono-num text-sm text-[#F3F7F5]">
                    {quality?.clipping_ratio != null ? `${(quality.clipping_ratio * 100).toFixed(2)}%` : '—'}
                  </div>
                </div>
                <div className="p-2.5 rounded bg-[#0B100F] border border-[#24312C]">
                  <div className="text-[#93A49C] text-[11px]">Silence Ratio</div>
                  <div className="font-mono-num text-sm text-[#F3F7F5]">
                    {quality?.silence_ratio != null ? `${(quality.silence_ratio * 100).toFixed(0)}%` : '—'}
                  </div>
                </div>
              </div>

              {quality?.warnings?.length > 0 && (
                <div className="space-y-1">
                  {quality.warnings.map((w: string, i: number) => (
                    <div key={i} className="text-[11px] text-[#FBBF24] bg-[#FBBF24]/10 border border-[#FBBF24]/30 rounded px-2.5 py-1.5">
                      ⚠ {w}
                    </div>
                  ))}
                </div>
              )}

              <div className="pt-2 border-t border-[#24312C]">
                <div className="text-[11px] font-semibold text-[#93A49C] mb-1.5">
                  Segment Timeline ({segments.length} windows)
                </div>
                <div className="space-y-1.5 max-h-52 overflow-y-auto">
                  {segments.map((s: any, idx: number) => (
                    <button
                      key={idx}
                      onClick={() => seekToSegment(s.start_s, idx)}
                      className={`w-full text-left p-2 rounded border text-xs flex items-center justify-between cursor-pointer ${
                        selectedSegmentIdx === idx
                          ? 'bg-[#151E1B] border-[#34D399]'
                          : 'bg-[#0B100F] border-[#24312C] hover:border-[#34D399]/40'
                      }`}
                    >
                      <div>
                        <span className="font-mono text-[#22D3EE]">
                          {s.start_s.toFixed(1)}s–{s.end_s.toFixed(1)}s
                        </span>
                        <span className="ml-2 text-[#F3F7F5]">{s.predicted_category}</span>
                      </div>
                      <span className="font-mono-num text-[#93A49C]">{s.model_score.toFixed(3)}</span>
                    </button>
                  ))}
                </div>
                <p className="text-[10px] text-[#93A49C] mt-2 italic">
                  Windowed classification scores temporal segments independently; it does not separate simultaneous overlapping calls.
                </p>
              </div>
            </div>
          </div>

          <ChallengePanel
            challenge={obs.challenge}
            loading={challengeMutation.isPending}
            onRunChallenge={() => challengeMutation.mutate(obs.id)}
          />
        </>
      )}
    </div>
  );
};
