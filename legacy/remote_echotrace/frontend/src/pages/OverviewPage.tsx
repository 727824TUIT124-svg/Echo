import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Cpu,
  FolderSearch,
  Radio,
  Upload,
  Volume2,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api/client';
import { DecisionBadge } from '../components/DecisionBadge';

export const OverviewPage: React.FC = () => {
  const { data: observations = [], isLoading: obsLoading } = useQuery({
    queryKey: ['observations'],
    queryFn: () => api.observations(),
  });
  const { data: investigations = [] } = useQuery({
    queryKey: ['investigations'],
    queryFn: () => api.investigations(),
  });
  const { data: modelsStatus } = useQuery({
    queryKey: ['modelsStatus'],
    queryFn: api.modelsStatus,
  });

  const totalObs = observations.length;
  const knownCount = observations.filter((o) => o.decision === 'KNOWN_SPECIES').length;
  const unfamiliarCount = observations.filter(
    (o) => o.decision === 'UNFAMILIAR_BIOLOGICAL_CANDIDATE' || o.decision === 'AMBIGUOUS_OBSERVATION'
  ).length;
  const noiseCount = observations.filter(
    (o) => o.decision === 'ENVIRONMENTAL_NOISE' || o.decision === 'EMPTY_FRAME'
  ).length;
  const pendingCases = investigations.filter((c) => c.status === 'open' || c.status === 'in_review');

  // Species distribution from real DB observations
  const speciesCounts = React.useMemo(() => {
    const map: Record<string, number> = {};
    observations.forEach((o) => {
      const k = o.verified_label || o.predicted_category || o.decision;
      map[k] = (map[k] || 0) + 1;
    });
    return Object.entries(map)
      .map(([name, count]) => ({ name, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 8);
  }, [observations]);

  // Activity timeline grouped by date
  const timelineData = React.useMemo(() => {
    const map: Record<string, { date: string; known: number; unfamiliar: number; noise: number }> = {};
    observations.forEach((o) => {
      const d = (o.timestamp || o.created_at || '').slice(0, 10) || 'Unknown';
      if (!map[d]) map[d] = { date: d, known: 0, unfamiliar: 0, noise: 0 };
      if (o.decision === 'KNOWN_SPECIES') map[d].known += 1;
      else if (o.decision === 'ENVIRONMENTAL_NOISE' || o.decision === 'EMPTY_FRAME') map[d].noise += 1;
      else map[d].unfamiliar += 1;
    });
    return Object.values(map).sort((a, b) => a.date.localeCompare(b.date));
  }, [observations]);

  const geoPoints = observations.filter((o) => o.latitude != null && o.longitude != null);

  return (
    <div className="space-y-6">
      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4">
          <div className="flex items-center justify-between text-xs text-[#93A49C]">
            <span>Total Observations</span>
            <Activity className="w-3.5 h-3.5 text-[#34D399]" />
          </div>
          <div className="mt-2 text-2xl font-mono-num font-semibold text-[#F3F7F5]">{totalObs}</div>
          <div className="mt-1 text-[11px] text-[#93A49C]">Persisted in SQLite</div>
        </div>

        <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4">
          <div className="flex items-center justify-between text-xs text-[#93A49C]">
            <span>Known Species</span>
            <CheckCircle2 className="w-3.5 h-3.5 text-[#34D399]" />
          </div>
          <div className="mt-2 text-2xl font-mono-num font-semibold text-[#34D399]">{knownCount}</div>
          <div className="mt-1 text-[11px] text-[#93A49C]">Above floor & within centroid</div>
        </div>

        <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4">
          <div className="flex items-center justify-between text-xs text-[#93A49C]">
            <span>Unfamiliar / Review</span>
            <AlertCircle className="w-3.5 h-3.5 text-[#FBBF24]" />
          </div>
          <div className="mt-2 text-2xl font-mono-num font-semibold text-[#FBBF24]">
            {unfamiliarCount}
          </div>
          <div className="mt-1 text-[11px] text-[#93A49C]">Flagged for investigation</div>
        </div>

        <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4">
          <div className="flex items-center justify-between text-xs text-[#93A49C]">
            <span>Env Interference</span>
            <Volume2 className="w-3.5 h-3.5 text-[#22D3EE]" />
          </div>
          <div className="mt-2 text-2xl font-mono-num font-semibold text-[#22D3EE]">{noiseCount}</div>
          <div className="mt-1 text-[11px] text-[#93A49C]">Noise & empty frames</div>
        </div>

        <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4">
          <div className="flex items-center justify-between text-xs text-[#93A49C]">
            <span>Pending Cases</span>
            <FolderSearch className="w-3.5 h-3.5 text-[#F87171]" />
          </div>
          <div className="mt-2 text-2xl font-mono-num font-semibold text-[#F3F7F5]">
            {pendingCases.length}
          </div>
          <div className="mt-1 text-[11px] text-[#93A49C]">Open investigation cases</div>
        </div>
      </div>

      {/* Main Focal Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Biodiversity Activity Timeline */}
        <div className="lg:col-span-2 rounded-lg border border-[#24312C] bg-[#101715] p-4">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h2 className="text-sm font-semibold text-[#F3F7F5]">Biodiversity Activity Timeline</h2>
              <p className="text-xs text-[#93A49C]">Real database detections over observation dates</p>
            </div>
            <Link
              to="/analysis"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#151E1B] border border-[#24312C] text-xs font-medium text-[#34D399] hover:border-[#34D399]/50 transition-colors"
            >
              <Upload className="w-3.5 h-3.5" />
              Upload Observation
            </Link>
          </div>
          {timelineData.length === 0 ? (
            <div className="h-56 flex flex-col items-center justify-center text-center border border-dashed border-[#24312C] rounded-md">
              <Radio className="w-6 h-6 text-[#93A49C] mb-2" />
              <p className="text-xs text-[#93A49C]">No observations recorded yet.</p>
              <Link to="/analysis" className="mt-2 text-xs text-[#34D399] hover:underline">
                Import audio, camera-trap images, or CSV metadata →
              </Link>
            </div>
          ) : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={timelineData}>
                  <CartesianGrid stroke="#24312C" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="date" stroke="#93A49C" fontSize={11} />
                  <YAxis stroke="#93A49C" fontSize={11} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#151E1B',
                      borderColor: '#24312C',
                      fontSize: '12px',
                      color: '#F3F7F5',
                    }}
                  />
                  <Area type="monotone" dataKey="known" stackId="1" stroke="#34D399" fill="#34D399" fillOpacity={0.25} />
                  <Area type="monotone" dataKey="unfamiliar" stackId="1" stroke="#FBBF24" fill="#FBBF24" fillOpacity={0.25} />
                  <Area type="monotone" dataKey="noise" stackId="1" stroke="#22D3EE" fill="#22D3EE" fillOpacity={0.2} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        {/* Model Availability & Hardware Status */}
        <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center gap-2 text-sm font-semibold text-[#F3F7F5]">
              <Cpu className="w-4 h-4 text-[#22D3EE]" />
              Model & Encoder Status
            </div>
            <p className="text-xs text-[#93A49C] mt-0.5">{modelsStatus?.device || 'CPU Inference'}</p>
          </div>

          <div className="space-y-2 text-xs">
            {['audio', 'image', 'frog'].map((k) => {
              const info = modelsStatus?.classifiers?.[k];
              return (
                <div
                  key={k}
                  className="flex items-center justify-between px-3 py-2 rounded bg-[#0B100F] border border-[#24312C]"
                >
                  <div>
                    <div className="font-mono text-[#F3F7F5] uppercase">{k}_model.npz</div>
                    <div className="text-[11px] text-[#93A49C]">
                      {info?.classes?.length ? `${info.classes.length} classes` : 'Not loaded'}
                    </div>
                  </div>
                  <span
                    className={`font-mono text-[11px] ${
                      info?.available ? 'text-[#34D399]' : 'text-[#F87171]'
                    }`}
                  >
                    {info?.available ? 'READY' : 'MISSING'}
                  </span>
                </div>
              );
            })}
            {['audio', 'image'].map((k) => {
              const enc = modelsStatus?.encoders?.[k];
              return (
                <div
                  key={`enc-${k}`}
                  className="flex items-center justify-between px-3 py-2 rounded bg-[#0B100F] border border-[#24312C]"
                >
                  <div>
                    <div className="font-mono text-[#F3F7F5]">{enc?.filename || `${k}.onnx`}</div>
                    <div className="text-[11px] text-[#93A49C]">
                      {k === 'audio' ? 'YAMNet Acoustic Encoder' : 'DINOv2-Small Visual Encoder'}
                    </div>
                  </div>
                  <span
                    className={`font-mono text-[11px] ${
                      enc?.cached_locally ? 'text-[#34D399]' : 'text-[#FBBF24]'
                    }`}
                  >
                    {enc?.cached_locally ? 'CACHED' : 'ON-DEMAND'}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Bottom Row: Species Distribution + Priority Investigation Queue + Recent History */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Species / Category Distribution */}
        <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4">
          <h2 className="text-sm font-semibold text-[#F3F7F5]">Category Distribution</h2>
          <p className="text-xs text-[#93A49C] mb-3">Top predicted or verified labels</p>
          {speciesCounts.length === 0 ? (
            <div className="h-48 flex items-center justify-center text-xs text-[#93A49C] border border-dashed border-[#24312C] rounded">
              Awaiting observations
            </div>
          ) : (
            <div className="h-48">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={speciesCounts} layout="vertical" margin={{ left: 10 }}>
                  <CartesianGrid stroke="#24312C" strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" stroke="#93A49C" fontSize={11} allowDecimals={false} />
                  <YAxis type="category" dataKey="name" stroke="#93A49C" fontSize={11} width={85} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#151E1B',
                      borderColor: '#24312C',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="count" fill="#34D399" radius={[0, 3, 3, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        {/* Priority Investigation Queue */}
        <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h2 className="text-sm font-semibold text-[#F3F7F5]">Priority Investigation Queue</h2>
              <p className="text-xs text-[#93A49C]">Heuristic triage (not discovery probability)</p>
            </div>
            <Link to="/investigations" className="text-xs text-[#22D3EE] hover:underline">
              View all
            </Link>
          </div>
          {pendingCases.length === 0 ? (
            <div className="flex-1 flex items-center justify-center text-xs text-[#93A49C] border border-dashed border-[#24312C] rounded p-6">
              No pending unfamiliar cases
            </div>
          ) : (
            <div className="space-y-2 overflow-y-auto max-h-52">
              {pendingCases.slice(0, 5).map((c) => (
                <Link
                  key={c.id}
                  to="/investigations"
                  className="block p-2.5 rounded border border-[#24312C] bg-[#0B100F] hover:border-[#FBBF24]/50 transition-colors"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-xs font-semibold text-[#FBBF24]">
                      {c.case_code}
                    </span>
                    <span className="font-mono-num text-xs text-[#F3F7F5]">
                      Priority {(c.priority_score * 100).toFixed(0)}
                    </span>
                  </div>
                  <div className="text-xs text-[#F3F7F5] mt-1 truncate">{c.title}</div>
                  <div className="text-[11px] text-[#93A49C] mt-0.5">
                    {c.occurrence_count} occurrence(s) · {c.modality}
                  </div>
                </Link>
              ))}
            </div>
          )}
        </div>

        {/* Geo Telemetry Summary & Recent History */}
        <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h2 className="text-sm font-semibold text-[#F3F7F5]">Recent Analysis History</h2>
              <p className="text-xs text-[#93A49C]">
                {geoPoints.length} geo-tagged · <Link to="/atlas" className="text-[#22D3EE] hover:underline">Open Atlas</Link>
              </p>
            </div>
          </div>
          {obsLoading ? (
            <div className="space-y-2">
              {[1, 2, 3].map((i) => (
                <div key={i} className="h-12 rounded bg-[#151E1B] animate-pulse" />
              ))}
            </div>
          ) : observations.length === 0 ? (
            <div className="flex-1 flex items-center justify-center text-xs text-[#93A49C] border border-dashed border-[#24312C] rounded p-6">
              No analysis history yet
            </div>
          ) : (
            <div className="space-y-2 overflow-y-auto max-h-52">
              {observations.slice(0, 6).map((o) => (
                <div
                  key={o.id}
                  className="p-2.5 rounded border border-[#24312C] bg-[#0B100F] flex items-center justify-between gap-2"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-[11px] text-[#22D3EE]">
                        {o.observation_code}
                      </span>
                      <span className="text-xs text-[#F3F7F5] truncate">{o.source_file}</span>
                    </div>
                    <div className="text-[11px] text-[#93A49C] mt-0.5">
                      {o.predicted_category || '—'} · score {o.model_score?.toFixed(3) ?? '—'}
                    </div>
                  </div>
                  <DecisionBadge decision={o.decision} />
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
