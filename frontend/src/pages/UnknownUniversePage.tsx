import React, { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import Plotly from 'plotly.js-dist-min';
import { api } from '../api/client';

const KIND_COLOR: Record<string, string> = {
  known: '#34D399',
  unfamiliar: '#FBBF24',
  interference: '#22D3EE',
  ambiguous: '#F87171',
};

export const UnknownUniversePage: React.FC = () => {
  const [modality, setModality] = useState<'audio' | 'image'>('audio');
  const [method, setMethod] = useState<'pca' | 'umap'>('pca');
  const [dims, setDims] = useState<'2d' | '3d'>('3d');
  const [selectedPoint, setSelectedPoint] = useState<any>(null);
  const plotRef = useRef<HTMLDivElement | null>(null);

  const { data, isLoading } = useQuery({
    queryKey: ['clusters', modality, method],
    queryFn: () => api.clusters(modality, method),
  });

  useEffect(() => {
    if (!plotRef.current || !data?.points?.length) return;
    const groups: Record<string, any[]> = {};
    data.points.forEach((p: any) => {
      if (!groups[p.kind]) groups[p.kind] = [];
      groups[p.kind].push(p);
    });

    const traces = Object.entries(groups).map(([kind, pts]) => {
      const base: any = {
        name: kind.toUpperCase(),
        x: pts.map((p) => p.x),
        y: pts.map((p) => p.y),
        text: pts.map(
          (p) =>
            `${p.source}<br>Label: ${p.label}<br>Cluster: ${p.cluster}<br>Split: ${p.split}`
        ),
        customdata: pts,
        mode: 'markers',
        marker: {
          size: pts.map((p) => (p.is_live ? 9 : 6)),
          color: KIND_COLOR[kind] || '#93A49C',
          line: { width: 1, color: '#080C0B' },
        },
        hoverinfo: 'text',
      };
      if (dims === '3d') {
        base.type = 'scatter3d';
        base.z = pts.map((p) => p.z);
      } else {
        base.type = 'scatter';
      }
      return base;
    });

    Plotly.newPlot(
      plotRef.current,
      traces,
      {
        margin: { t: 10, r: 10, b: 25, l: 25 },
        paper_bgcolor: '#101715',
        plot_bgcolor: '#080C0B',
        font: { color: '#93A49C', family: 'JetBrains Mono', size: 11 },
        legend: { orientation: 'h', y: 1.05, font: { color: '#F3F7F5' } },
        scene: {
          xaxis: { gridcolor: '#24312C', backgroundcolor: '#080C0B' },
          yaxis: { gridcolor: '#24312C', backgroundcolor: '#080C0B' },
          zaxis: { gridcolor: '#24312C', backgroundcolor: '#080C0B' },
        },
        xaxis: { gridcolor: '#24312C' },
        yaxis: { gridcolor: '#24312C' },
      },
      { responsive: true }
    );

    const el: any = plotRef.current;
    el.on?.('plotly_click', (ev: any) => {
      const pt = ev?.points?.[0]?.customdata;
      if (pt) setSelectedPoint(pt);
    });
  }, [data, dims]);

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-[#24312C] bg-[#101715] p-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs">
          <div className="inline-flex rounded border border-[#24312C] overflow-hidden">
            {(['audio', 'image'] as const).map((m) => (
              <button
                key={m}
                onClick={() => {
                  setModality(m);
                  setSelectedPoint(null);
                }}
                className={`px-3 py-1.5 font-mono uppercase cursor-pointer ${
                  modality === m ? 'bg-[#34D399] text-[#080C0B] font-semibold' : 'bg-[#0B100F] text-[#93A49C]'
                }`}
              >
                {m} Space
              </button>
            ))}
          </div>

          <div className="inline-flex rounded border border-[#24312C] overflow-hidden">
            {(['pca', 'umap'] as const).map((m) => (
              <button
                key={m}
                onClick={() => setMethod(m)}
                className={`px-3 py-1.5 font-mono uppercase cursor-pointer ${
                  method === m ? 'bg-[#22D3EE] text-[#080C0B] font-semibold' : 'bg-[#0B100F] text-[#93A49C]'
                }`}
              >
                {m}
              </button>
            ))}
          </div>

          <div className="inline-flex rounded border border-[#24312C] overflow-hidden">
            {(['2d', '3d'] as const).map((d) => (
              <button
                key={d}
                onClick={() => setDims(d)}
                className={`px-3 py-1.5 font-mono uppercase cursor-pointer ${
                  dims === d ? 'bg-[#151E1B] text-[#F3F7F5] font-semibold' : 'bg-[#0B100F] text-[#93A49C]'
                }`}
              >
                {d}
              </button>
            ))}
          </div>
        </div>

        <div className="text-xs font-mono text-[#93A49C]">
          DBSCAN (cosine, eps={data?.eps ?? 0.45}) · {data?.total_points ?? 0} embeddings
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        <div className="lg:col-span-3 rounded-lg border border-[#24312C] bg-[#101715] p-3">
          {isLoading ? (
            <div className="h-[480px] flex items-center justify-center text-xs text-[#93A49C]">
              Computing embedding projection & DBSCAN clusters...
            </div>
          ) : (
            <div ref={plotRef} className="w-full h-[480px]" />
          )}
          <p className="text-[11px] text-[#93A49C] mt-2">
            Audio (YAMNet 1024-D) and Visual (DINOv2 384-D) spaces are kept strictly separate. Clustering runs in original L2-normalized space before projection.
          </p>
        </div>

        <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-4">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#93A49C]">
              Discovered Clusters
            </h3>
            <div className="mt-2 space-y-1.5 max-h-48 overflow-y-auto">
              {data?.clusters?.map((c: any) => (
                <div
                  key={c.cluster_id}
                  className="flex items-center justify-between px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-xs"
                >
                  <span className="font-mono text-[#F3F7F5]">{c.label}</span>
                  <span className="font-mono-num text-[#22D3EE]">{c.count}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="pt-3 border-t border-[#24312C]">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#93A49C] mb-2">
              Selected Point
            </h3>
            {!selectedPoint ? (
              <p className="text-xs text-[#93A49C]">Click any point in the plot to inspect its embedding metadata.</p>
            ) : (
              <div className="space-y-1.5 text-xs">
                <div className="font-mono text-[#34D399] break-all">{selectedPoint.source}</div>
                <div className="text-[#F3F7F5]">Label: {selectedPoint.label}</div>
                <div className="text-[#93A49C]">Kind: {selectedPoint.kind}</div>
                <div className="text-[#93A49C]">Cluster ID: {selectedPoint.cluster}</div>
                <div className="text-[#93A49C]">Split: {selectedPoint.split}</div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
