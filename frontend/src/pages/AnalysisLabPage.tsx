import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertTriangle,
  CheckCircle2,
  FileAudio,
  FileImage,
  FileSpreadsheet,
  Link2,
  Loader2,
  Upload,
} from 'lucide-react';
import { api, ObservationSummary } from '../api/client';
import { DecisionBadge } from '../components/DecisionBadge';
import { ChallengePanel } from '../components/ChallengePanel';
import { HypothesesPanel } from '../components/HypothesesPanel';

export const AnalysisLabPage: React.FC = () => {
  const qc = useQueryClient();
  const [files, setFiles] = useState<File[]>([]);
  const [meta, setMeta] = useState({
    station_id: '',
    latitude: '',
    longitude: '',
    habitat: '',
    temperature: '',
    humidity: '',
    device: '',
    notes: '',
  });
  const [selectedObsId, setSelectedObsId] = useState<number | null>(null);
  const [linkIds, setLinkIds] = useState<number[]>([]);
  const [fusionResult, setFusionResult] = useState<any>(null);
  const [csvPreview, setCsvPreview] = useState<{ headers: string[]; rows: Record<string, any>[] } | null>(null);
  const [csvMapping, setCsvMapping] = useState<Record<string, string>>({});
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const { data: observations = [] } = useQuery({
    queryKey: ['observations'],
    queryFn: () => api.observations(),
  });

  const { data: activeObs } = useQuery({
    queryKey: ['observation', selectedObsId],
    queryFn: () => api.observation(selectedObsId!),
    enabled: selectedObsId !== null,
  });

  const uploadMutation = useMutation({
    mutationFn: async () => {
      setErrorMsg(null);
      const cleanMeta: Record<string, any> = {};
      if (meta.station_id) cleanMeta.station_id = meta.station_id;
      if (meta.latitude) cleanMeta.latitude = parseFloat(meta.latitude);
      if (meta.longitude) cleanMeta.longitude = parseFloat(meta.longitude);
      if (meta.habitat) cleanMeta.habitat = meta.habitat;
      if (meta.temperature) cleanMeta.temperature = parseFloat(meta.temperature);
      if (meta.humidity) cleanMeta.humidity = parseFloat(meta.humidity);
      if (meta.device) cleanMeta.device = meta.device;
      if (meta.notes) cleanMeta.notes = meta.notes;

      if (files.length === 1) {
        const f = files[0];
        const ext = f.name.split('.').pop()?.toLowerCase() || '';
        if (['wav', 'mp3', 'flac', 'ogg', 'm4a'].includes(ext)) {
          return { single: await api.analyzeAudio(f, cleanMeta) };
        }
        if (['jpg', 'jpeg', 'png', 'webp', 'bmp'].includes(ext)) {
          return { single: await api.analyzeImage(f, cleanMeta) };
        }
      }
      return { batch: await api.analyzeBatch(files, cleanMeta) };
    },
    onSuccess: (res: any) => {
      qc.invalidateQueries({ queryKey: ['observations'] });
      qc.invalidateQueries({ queryKey: ['investigations'] });
      qc.invalidateQueries({ queryKey: ['health'] });
      if (res.single) {
        setSelectedObsId(res.single.id);
      } else if (res.batch?.results?.length > 0) {
        const firstObs = res.batch.results.find((r: any) => r.id);
        if (firstObs) setSelectedObsId(firstObs.id);
      }
      setFiles([]);
    },
    onError: (e: Error) => setErrorMsg(e.message),
  });

  const challengeMutation = useMutation({
    mutationFn: (obsId: number) => api.challenge(obsId),
    onSuccess: () => {
      if (selectedObsId) qc.invalidateQueries({ queryKey: ['observation', selectedObsId] });
    },
    onError: (e: Error) => setErrorMsg(e.message),
  });

  const fusionMutation = useMutation({
    mutationFn: () => api.analyzeMultimodal(linkIds, meta.notes || undefined),
    onSuccess: (res) => setFusionResult(res),
    onError: (e: Error) => setErrorMsg(e.message),
  });

  const csvIngestMutation = useMutation({
    mutationFn: () =>
      api.analyzeMetadata({
        rows: csvPreview!.rows,
        column_mapping: csvMapping,
        station_id: meta.station_id || undefined,
        habitat: meta.habitat || undefined,
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['observations'] });
      setCsvPreview(null);
    },
    onError: (e: Error) => setErrorMsg(e.message),
  });

  const handleFileSelect = async (incoming: FileList | null) => {
    if (!incoming) return;
    const arr = Array.from(incoming);
    setFiles((prev) => [...prev, ...arr]);

    // If a CSV is dropped, parse headers for flexible column mapping
    const csvFile = arr.find((f) => f.name.toLowerCase().endsWith('.csv'));
    if (csvFile) {
      const text = await csvFile.text();
      const lines = text.split(/\r?\n/).filter(Boolean);
      if (lines.length >= 2) {
        const headers = lines[0].split(',').map((h) => h.trim());
        const rows = lines.slice(1, 51).map((line) => {
          const vals = line.split(',');
          const obj: Record<string, any> = {};
          headers.forEach((h, i) => (obj[h] = vals[i]?.trim() ?? ''));
          return obj;
        });
        setCsvPreview({ headers, rows });
      }
    }
  };

  const toggleLink = (id: number) => {
    setLinkIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  return (
    <div className="space-y-6">
      {errorMsg && (
        <div className="rounded-md border border-[#F87171]/40 bg-[#F87171]/10 px-4 py-3 text-xs text-[#F87171] flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Upload & Metadata Workspace */}
        <div className="lg:col-span-5 space-y-4">
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              handleFileSelect(e.dataTransfer.files);
            }}
            className="rounded-lg border border-dashed border-[#24312C] bg-[#101715] p-6 text-center hover:border-[#34D399]/60 transition-colors"
          >
            <Upload className="w-7 h-7 text-[#34D399] mx-auto mb-2" />
            <div className="text-sm font-medium text-[#F3F7F5]">
              Drop audio, camera-trap images, or CSV/JSON
            </div>
            <p className="text-xs text-[#93A49C] mt-1">
              WAV, MP3, FLAC, OGG, M4A · JPG, PNG, WEBP · CSV, JSON
            </p>
            <label className="mt-3 inline-block px-3.5 py-1.5 rounded-md bg-[#151E1B] border border-[#24312C] text-xs font-medium text-[#F3F7F5] hover:border-[#34D399]/50 cursor-pointer">
              Select Files
              <input
                type="file"
                multiple
                accept=".wav,.mp3,.flac,.ogg,.m4a,.jpg,.jpeg,.png,.webp,.csv,.json"
                className="hidden"
                onChange={(e) => handleFileSelect(e.target.files)}
              />
            </label>

            {files.length > 0 && (
              <div className="mt-4 text-left space-y-1.5">
                {files.map((f, idx) => (
                  <div
                    key={idx}
                    className="flex items-center justify-between px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-xs"
                  >
                    <span className="flex items-center gap-2 truncate">
                      {f.name.match(/\.(jpg|jpeg|png|webp)$/i) ? (
                        <FileImage className="w-3.5 h-3.5 text-[#22D3EE]" />
                      ) : f.name.match(/\.(csv|json)$/i) ? (
                        <FileSpreadsheet className="w-3.5 h-3.5 text-[#FBBF24]" />
                      ) : (
                        <FileAudio className="w-3.5 h-3.5 text-[#34D399]" />
                      )}
                      <span className="truncate">{f.name}</span>
                    </span>
                    <button
                      onClick={() => setFiles((prev) => prev.filter((_, i) => i !== idx))}
                      className="text-[#93A49C] hover:text-[#F87171] ml-2"
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Optional Metadata Form */}
          <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-3">
            <div className="text-xs font-semibold uppercase tracking-wider text-[#93A49C]">
              Ecological & Station Metadata (Optional)
            </div>
            <div className="grid grid-cols-2 gap-2.5 text-xs">
              <input
                placeholder="Station ID (e.g. NILGIRI-04)"
                value={meta.station_id}
                onChange={(e) => setMeta({ ...meta, station_id: e.target.value })}
                className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-[#F3F7F5] placeholder-[#93A49C]/60"
              />
              <input
                placeholder="Habitat (e.g. Montane Shola)"
                value={meta.habitat}
                onChange={(e) => setMeta({ ...meta, habitat: e.target.value })}
                className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-[#F3F7F5] placeholder-[#93A49C]/60"
              />
              <input
                placeholder="Latitude (e.g. 11.4102)"
                value={meta.latitude}
                onChange={(e) => setMeta({ ...meta, latitude: e.target.value })}
                className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] font-mono text-[#F3F7F5] placeholder-[#93A49C]/60"
              />
              <input
                placeholder="Longitude (e.g. 76.6950)"
                value={meta.longitude}
                onChange={(e) => setMeta({ ...meta, longitude: e.target.value })}
                className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] font-mono text-[#F3F7F5] placeholder-[#93A49C]/60"
              />
              <input
                placeholder="Temperature (°C)"
                value={meta.temperature}
                onChange={(e) => setMeta({ ...meta, temperature: e.target.value })}
                className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] font-mono text-[#F3F7F5] placeholder-[#93A49C]/60"
              />
              <input
                placeholder="Device (e.g. AudioMoth)"
                value={meta.device}
                onChange={(e) => setMeta({ ...meta, device: e.target.value })}
                className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-[#F3F7F5] placeholder-[#93A49C]/60"
              />
            </div>
            <textarea
              rows={2}
              placeholder="Researcher notes..."
              value={meta.notes}
              onChange={(e) => setMeta({ ...meta, notes: e.target.value })}
              className="w-full px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-xs text-[#F3F7F5] placeholder-[#93A49C]/60"
            />
            <button
              onClick={() => uploadMutation.mutate()}
              disabled={files.length === 0 || uploadMutation.isPending}
              className="w-full py-2 rounded-md bg-[#34D399] text-[#080C0B] text-xs font-semibold hover:bg-[#34D399]/90 disabled:opacity-40 flex items-center justify-center gap-2 cursor-pointer"
            >
              {uploadMutation.isPending && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              {uploadMutation.isPending ? 'Running Inference...' : `Analyze ${files.length || ''} File(s)`}
            </button>
          </div>

          {/* Flexible CSV Column Mapper (Surprise Challenge Readiness) */}
          {csvPreview && (
            <div className="rounded-lg border border-[#FBBF24]/40 bg-[#101715] p-4 space-y-3">
              <div className="text-xs font-semibold text-[#FBBF24]">
                Flexible CSV Column Mapper ({csvPreview.rows.length} rows previewed)
              </div>
              <div className="space-y-1.5 max-h-40 overflow-y-auto">
                {csvPreview.headers.map((h) => (
                  <div key={h} className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-mono text-[#93A49C] truncate">{h}</span>
                    <select
                      value={csvMapping[h] || h}
                      onChange={(e) => setCsvMapping({ ...csvMapping, [h]: e.target.value })}
                      className="px-2 py-1 rounded bg-[#0B100F] border border-[#24312C] text-[#F3F7F5]"
                    >
                      <option value={h}>Keep ({h})</option>
                      <option value="station_id">station_id</option>
                      <option value="latitude">latitude</option>
                      <option value="longitude">longitude</option>
                      <option value="habitat">habitat</option>
                      <option value="timestamp">timestamp</option>
                      <option value="label">label</option>
                      <option value="notes">notes</option>
                    </select>
                  </div>
                ))}
              </div>
              <button
                onClick={() => csvIngestMutation.mutate()}
                disabled={csvIngestMutation.isPending}
                className="w-full py-1.5 rounded bg-[#FBBF24] text-[#080C0B] text-xs font-semibold cursor-pointer"
              >
                Ingest Mapped CSV Rows
              </button>
            </div>
          )}

          {/* Explicit Observation Linking (Multimodal Fusion) */}
          <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-semibold text-[#F3F7F5]">
                <Link2 className="w-3.5 h-3.5 text-[#22D3EE]" />
                Explicit Multimodal Linking
              </div>
              <span className="text-[11px] font-mono text-[#93A49C]">{linkIds.length} selected</span>
            </div>
            <p className="text-[11px] text-[#93A49C]">
              EchoTrace never assumes co-uploaded files depict the same animal. Link compatible observations explicitly:
            </p>
            <div className="max-h-36 overflow-y-auto space-y-1">
              {observations.slice(0, 12).map((o) => (
                <label
                  key={o.id}
                  className="flex items-center justify-between px-2 py-1 rounded bg-[#0B100F] border border-[#24312C] text-xs cursor-pointer"
                >
                  <span className="flex items-center gap-2 truncate">
                    <input
                      type="checkbox"
                      checked={linkIds.includes(o.id)}
                      onChange={() => toggleLink(o.id)}
                      className="accent-[#34D399]"
                    />
                    <span className="font-mono text-[#22D3EE]">{o.observation_code}</span>
                    <span className="truncate text-[#F3F7F5]">{o.source_file}</span>
                  </span>
                  <span className="font-mono text-[10px] text-[#93A49C]">{o.modality}</span>
                </label>
              ))}
            </div>
            <button
              onClick={() => fusionMutation.mutate()}
              disabled={linkIds.length < 2 || fusionMutation.isPending}
              className="w-full py-1.5 rounded bg-[#151E1B] border border-[#22D3EE]/50 text-[#22D3EE] text-xs font-semibold disabled:opacity-40 cursor-pointer"
            >
              Run Late-Fusion Evidence Engine
            </button>
            {fusionResult && (
              <div className="p-3 rounded bg-[#0B100F] border border-[#22D3EE]/30 text-xs space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[#22D3EE]">Combined Decision</span>
                  <DecisionBadge decision={fusionResult.combined_decision} />
                </div>
                <p className="text-[#F3F7F5]">{fusionResult.explanation}</p>
                {fusionResult.compatibility_warnings?.map((w: string, i: number) => (
                  <p key={i} className="text-[#FBBF24] text-[11px]">⚠ {w}</p>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Right: Detailed Inspection & Evidence */}
        <div className="lg:col-span-7 space-y-4">
          {/* Observation Selector Strip */}
          <div className="rounded-lg border border-[#24312C] bg-[#101715] p-3 flex items-center gap-2 overflow-x-auto">
            <span className="text-xs text-[#93A49C] shrink-0">Inspect:</span>
            {observations.slice(0, 10).map((o) => (
              <button
                key={o.id}
                onClick={() => setSelectedObsId(o.id)}
                className={`px-2.5 py-1 rounded text-xs font-mono shrink-0 border transition-colors cursor-pointer ${
                  selectedObsId === o.id
                    ? 'bg-[#151E1B] border-[#34D399] text-[#34D399]'
                    : 'bg-[#0B100F] border-[#24312C] text-[#93A49C] hover:text-[#F3F7F5]'
                }`}
              >
                {o.observation_code}
              </button>
            ))}
          </div>

          {!activeObs ? (
            <div className="rounded-lg border border-dashed border-[#24312C] bg-[#101715] p-12 text-center text-xs text-[#93A49C]">
              Upload a file or select an observation above to inspect model scores, novelty evidence, competing hypotheses, and counterfactual stability.
            </div>
          ) : (
            <div className="space-y-4">
              {/* Primary Decision Card */}
              <div className="rounded-lg border border-[#24312C] bg-[#101715] p-5 space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2.5">
                      <span className="font-mono text-xs text-[#22D3EE]">
                        {activeObs.observation_code}
                      </span>
                      <DecisionBadge decision={activeObs.decision} />
                      {activeObs.is_duplicate && (
                        <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-[#FBBF24]/10 text-[#FBBF24] border border-[#FBBF24]/30">
                          DUPLICATE HASH
                        </span>
                      )}
                    </div>
                    <h2 className="text-lg font-semibold text-[#F3F7F5] mt-1.5">
                      {activeObs.predicted_category || 'Unclassified'}
                    </h2>
                    <p className="text-xs text-[#93A49C]">{activeObs.source_file}</p>
                  </div>
                  <div className="text-right">
                    <div className="text-[11px] text-[#93A49C]">Recommended Action</div>
                    <div className="text-xs text-[#F3F7F5] max-w-xs mt-0.5">
                      {activeObs.recommended_action}
                    </div>
                  </div>
                </div>

                {/* Measurable Metrics Grid */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2 border-t border-[#24312C]">
                  <div>
                    <div className="text-[11px] text-[#93A49C]">Model Score (Uncalibrated)</div>
                    <div className="text-base font-mono-num font-semibold text-[#F3F7F5]">
                      {activeObs.model_score?.toFixed(4) ?? '—'}
                    </div>
                    <div className="text-[10px] text-[#93A49C]">
                      Floor: {activeObs.score_floor?.toFixed(4) ?? '—'}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[#93A49C]">Novelty Score</div>
                    <div className="text-base font-mono-num font-semibold text-[#FBBF24]">
                      {activeObs.novelty_score?.toFixed(4) ?? '—'}
                    </div>
                    <div className="text-[10px] text-[#93A49C]">Distance + Margin</div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[#93A49C]">Centroid Distance</div>
                    <div className="text-base font-mono-num font-semibold text-[#F3F7F5]">
                      {activeObs.distance_to_centroid?.toFixed(4) ?? '—'}
                    </div>
                    <div className="text-[10px] text-[#93A49C]">
                      Thresh: {activeObs.distance_threshold?.toFixed(4) ?? '—'}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[#93A49C]">Signal Quality</div>
                    <div className="text-base font-mono-num font-semibold text-[#34D399]">
                      {activeObs.signal_quality != null
                        ? `${(activeObs.signal_quality * 100).toFixed(0)}%`
                        : '—'}
                    </div>
                    <div className="text-[10px] text-[#93A49C]">Measured SNR/Blur</div>
                  </div>
                </div>

                {/* Alternative Predictions */}
                {activeObs.evidence?.alternatives && (
                  <div className="pt-2 border-t border-[#24312C]">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-[#93A49C] mb-2">
                      Alternative Candidate Scores
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {activeObs.evidence.alternatives.map((alt: any, i: number) => (
                        <div
                          key={i}
                          className="px-2.5 py-1 rounded bg-[#0B100F] border border-[#24312C] text-xs font-mono"
                        >
                          <span className="text-[#F3F7F5]">{alt.label}</span>{' '}
                          <span className="text-[#93A49C]">{alt.model_score.toFixed(3)}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Signature Challenge Prediction */}
              {(activeObs.modality === 'audio' || activeObs.modality === 'image') && (
                <ChallengePanel
                  challenge={activeObs.challenge}
                  loading={challengeMutation.isPending}
                  onRunChallenge={() => challengeMutation.mutate(activeObs.id)}
                />
              )}

              {/* Competing Hypotheses H1-H7 */}
              <HypothesesPanel hypotheses={activeObs.hypotheses || []} />
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
