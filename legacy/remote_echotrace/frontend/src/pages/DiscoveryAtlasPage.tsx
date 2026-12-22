import React, { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { MapContainer, TileLayer, CircleMarker, Popup } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';
import { MapPin, WifiOff } from 'lucide-react';
import { api } from '../api/client';
import { DecisionBadge } from '../components/DecisionBadge';

const DEMO_STATIONS = [
  { id: 'demo-1', observation_code: 'DEMO-01', station_id: 'NILGIRI-SHOLA-A', latitude: 11.4102, longitude: 76.695, habitat: 'Montane Shola', decision: 'UNFAMILIAR_BIOLOGICAL_CANDIDATE', predicted_category: 'frog', model_score: 0.39 },
  { id: 'demo-2', observation_code: 'DEMO-02', station_id: 'AVALANCHE-B', latitude: 11.3015, longitude: 76.592, habitat: 'Cloud Forest', decision: 'KNOWN_SPECIES', predicted_category: 'bobcat', model_score: 0.84 },
  { id: 'demo-3', observation_code: 'DEMO-03', station_id: 'MUDUMALAI-C', latitude: 11.5623, longitude: 76.534, habitat: 'Dry Deciduous', decision: 'ENVIRONMENTAL_NOISE', predicted_category: 'wind', model_score: 0.72 },
  { id: 'demo-4', observation_code: 'DEMO-04', station_id: 'PYKARA-D', latitude: 11.461, longitude: 76.601, habitat: 'Riparian Wetland', decision: 'UNFAMILIAR_BIOLOGICAL_CANDIDATE', predicted_category: 'frog', model_score: 0.41 },
];

const DECISION_COLOR: Record<string, string> = {
  KNOWN_SPECIES: '#34D399',
  UNFAMILIAR_BIOLOGICAL_CANDIDATE: '#FBBF24',
  ENVIRONMENTAL_NOISE: '#22D3EE',
  AMBIGUOUS_OBSERVATION: '#F87171',
  EMPTY_FRAME: '#93A49C',
};

export const DiscoveryAtlasPage: React.FC = () => {
  const [decisionFilter, setDecisionFilter] = useState<string>('ALL');
  const [habitatFilter, setHabitatFilter] = useState<string>('ALL');
  const [demoMode, setDemoMode] = useState(false);
  const [offlineGrid, setOfflineGrid] = useState(false);

  const { data: observations = [] } = useQuery({
    queryKey: ['observations'],
    queryFn: () => api.observations(),
  });

  const realGeo = useMemo(
    () => observations.filter((o) => o.latitude != null && o.longitude != null),
    [observations]
  );

  const sourcePoints: any[] = demoMode ? DEMO_STATIONS : realGeo;

  const habitats = useMemo(
    () => Array.from(new Set(sourcePoints.map((p) => p.habitat).filter(Boolean))),
    [sourcePoints]
  );

  const filtered = useMemo(
    () =>
      sourcePoints.filter((p) => {
        if (decisionFilter !== 'ALL' && p.decision !== decisionFilter) return false;
        if (habitatFilter !== 'ALL' && p.habitat !== habitatFilter) return false;
        return true;
      }),
    [sourcePoints, decisionFilter, habitatFilter]
  );

  const center: [number, number] =
    filtered.length > 0 ? [filtered[0].latitude, filtered[0].longitude] : [11.41, 76.69];

  return (
    <div className="space-y-4">
      {/* Filter & Mode Controls */}
      <div className="rounded-lg border border-[#24312C] bg-[#101715] p-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select
            value={decisionFilter}
            onChange={(e) => setDecisionFilter(e.target.value)}
            className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-[#F3F7F5]"
          >
            <option value="ALL">All Decisions</option>
            <option value="KNOWN_SPECIES">Known Species</option>
            <option value="UNFAMILIAR_BIOLOGICAL_CANDIDATE">Unfamiliar Candidate</option>
            <option value="ENVIRONMENTAL_NOISE">Env Interference</option>
            <option value="AMBIGUOUS_OBSERVATION">Ambiguous</option>
          </select>

          <select
            value={habitatFilter}
            onChange={(e) => setHabitatFilter(e.target.value)}
            className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-[#F3F7F5]"
          >
            <option value="ALL">All Habitats</option>
            {habitats.map((h) => (
              <option key={h} value={h}>
                {h}
              </option>
            ))}
          </select>

          <span className="font-mono text-[#93A49C] ml-1">
            {filtered.length} mapped point(s)
          </span>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <button
            onClick={() => setOfflineGrid((v) => !v)}
            className={`px-2.5 py-1.5 rounded border flex items-center gap-1.5 cursor-pointer ${
              offlineGrid
                ? 'bg-[#151E1B] border-[#22D3EE] text-[#22D3EE]'
                : 'bg-[#0B100F] border-[#24312C] text-[#93A49C]'
            }`}
          >
            <WifiOff className="w-3.5 h-3.5" />
            {offlineGrid ? 'Offline Grid Active' : 'Offline Grid Fallback'}
          </button>

          <button
            onClick={() => setDemoMode((d) => !d)}
            className={`px-2.5 py-1.5 rounded border cursor-pointer ${
              demoMode
                ? 'bg-[#FBBF24]/15 border-[#FBBF24] text-[#FBBF24]'
                : 'bg-[#0B100F] border-[#24312C] text-[#93A49C]'
            }`}
          >
            {demoMode ? 'Demo Dataset (Nilgiris)' : 'Show Demo Coordinates'}
          </button>
        </div>
      </div>

      {demoMode && (
        <div className="rounded border border-[#FBBF24]/40 bg-[#FBBF24]/10 px-3 py-2 text-xs text-[#FBBF24]">
          Demonstration dataset mode active — displaying illustrative Nilgiri Biosphere coordinates. Real observations never receive fabricated coordinates.
        </div>
      )}

      {/* Map or Offline Coordinate Grid */}
      <div className="rounded-lg border border-[#24312C] bg-[#101715] overflow-hidden">
        {filtered.length === 0 ? (
          <div className="h-[460px] flex flex-col items-center justify-center text-center p-6">
            <MapPin className="w-7 h-7 text-[#93A49C] mb-2" />
            <div className="text-sm font-medium text-[#F3F7F5]">No geo-tagged observations in database</div>
            <p className="text-xs text-[#93A49C] mt-1 max-w-md">
              Upload observations with Latitude and Longitude metadata in Analysis Lab, or toggle "Show Demo Coordinates" to preview spatial clustering.
            </p>
          </div>
        ) : offlineGrid ? (
          <div className="h-[460px] p-4 bg-[#080C0B] flex flex-col">
            <div className="text-xs font-mono text-[#22D3EE] mb-2">
              Offline Coordinate Projection (Lat / Lon Scatter)
            </div>
            <svg viewBox="0 0 800 400" className="w-full h-full border border-[#24312C] rounded bg-[#0B100F]">
              {[100, 200, 300].map((y) => (
                <line key={y} x1="0" y1={y} x2="800" y2={y} stroke="#24312C" strokeDasharray="4 4" />
              ))}
              {[200, 400, 600].map((x) => (
                <line key={x} x1={x} y1="0" x2={x} y2="400" stroke="#24312C" strokeDasharray="4 4" />
              ))}
              {(() => {
                const lats = filtered.map((p) => p.latitude);
                const lons = filtered.map((p) => p.longitude);
                const minLat = Math.min(...lats) - 0.05;
                const maxLat = Math.max(...lats) + 0.05;
                const minLon = Math.min(...lons) - 0.05;
                const maxLon = Math.max(...lons) + 0.05;
                return filtered.map((p, i) => {
                  const cx = 50 + ((p.longitude - minLon) / Math.max(1e-4, maxLon - minLon)) * 700;
                  const cy = 350 - ((p.latitude - minLat) / Math.max(1e-4, maxLat - minLat)) * 300;
                  const col = DECISION_COLOR[p.decision] || '#93A49C';
                  return (
                    <g key={i}>
                      <circle cx={cx} cy={cy} r="7" fill={col} fillOpacity="0.8" stroke="#080C0B" strokeWidth="2" />
                      <text x={cx + 11} y={cy + 4} fill="#F3F7F5" fontSize="11" fontFamily="JetBrains Mono">
                        {p.station_id || p.observation_code} ({p.predicted_category})
                      </text>
                    </g>
                  );
                });
              })()}
            </svg>
          </div>
        ) : (
          <div className="h-[460px]">
            <MapContainer center={center} zoom={11} style={{ height: '100%', width: '100%' }}>
              <TileLayer
                attribution='&copy; OpenStreetMap contributors'
                url="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
              />
              {filtered.map((p, idx) => (
                <CircleMarker
                  key={idx}
                  center={[p.latitude, p.longitude]}
                  radius={8}
                  pathOptions={{
                    color: DECISION_COLOR[p.decision] || '#93A49C',
                    fillColor: DECISION_COLOR[p.decision] || '#93A49C',
                    fillOpacity: 0.75,
                  }}
                >
                  <Popup>
                    <div className="text-xs text-[#080C0B] space-y-1">
                      <div className="font-mono font-bold">{p.observation_code}</div>
                      <div>Station: {p.station_id || 'N/A'}</div>
                      <div>Habitat: {p.habitat || 'N/A'}</div>
                      <div>Candidate: {p.predicted_category}</div>
                      <div>Score: {p.model_score?.toFixed(3)}</div>
                    </div>
                  </Popup>
                </CircleMarker>
              ))}
            </MapContainer>
          </div>
        )}
      </div>
    </div>
  );
};
