import { useEffect, useRef, useState } from 'react';
import type { ClusterNode } from '../types';

interface UnknownClusterCanvasProps {
  nodes?: ClusterNode[];
  height?: number;
  onSelectNode?: (node: ClusterNode) => void;
  interactive?: boolean;
}

interface SimNode {
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  cluster: number;
  label: string;
  color: string;
  sourceNode?: ClusterNode;
}

const CLUSTER_COLORS = [
  '#f3b562',
  '#4de09d',
  '#63d3f2',
  '#e993b7',
  '#a9f282',
  '#f07b7b',
  '#d2b3ff',
];

function colorForCluster(cluster: number): string {
  if (cluster === -1) return '#9bb5a9';
  return CLUSTER_COLORS[Math.abs(cluster) % CLUSTER_COLORS.length];
}

export function UnknownClusterCanvas({
  nodes,
  height = 420,
  onSelectNode,
  interactive = false,
}: UnknownClusterCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const simRef = useRef<SimNode[]>([]);
  const [hovered, setHovered] = useState<{ x: number; y: number; node: SimNode } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let raf = 0;
    let visible = true;
    let w = 0;
    let h = height;

    const buildNodes = () => {
      if (nodes && nodes.length > 0) {
        const groups = Array.from(new Set(nodes.map((n) => n.cluster)));
        const centers = new Map<number, { cx: number; cy: number }>();
        groups.forEach((g, idx) => {
          if (g === -1) {
            centers.set(g, { cx: w * 0.5, cy: h * 0.5 });
          } else {
            const angle = (idx / Math.max(1, groups.length - 1)) * Math.PI * 2;
            const rx = Math.min(w, h) * 0.3;
            centers.set(g, {
              cx: w * 0.5 + Math.cos(angle) * rx,
              cy: h * 0.5 + Math.sin(angle) * rx * 0.85,
            });
          }
        });

        simRef.current = nodes.map((n, idx) => {
          const c = centers.get(n.cluster) || { cx: w * 0.5, cy: h * 0.5 };
          const spread = n.cluster === -1 ? Math.min(w, h) * 0.42 : 48 + Math.min(48, n.independent_sources * 2.2);
          const a = (idx * 2.39996) % (Math.PI * 2);
          const rad = (0.3 + ((idx * 17) % 100) / 140) * spread;
          return {
            x: Math.max(24, Math.min(w - 24, c.cx + Math.cos(a) * rad)),
            y: Math.max(24, Math.min(h - 24, c.cy + Math.sin(a) * rad)),
            vx: (Math.random() - 0.5) * 0.25,
            vy: (Math.random() - 0.5) * 0.25,
            r: n.cluster === -1 ? 4.2 : 5.4 + Math.min(4, n.independent_sources * 0.14),
            cluster: n.cluster,
            label: `${n.truth} → ${n.closest_prediction}`,
            color: colorForCluster(n.cluster),
            sourceNode: n,
          };
        });
      } else {
        // Illustrative constellation for the landing page storytelling section
        const count = window.innerWidth < 768 ? 34 : 58;
        const clusterCenters = [
          { x: w * 0.28, y: h * 0.42, c: 0 },
          { x: w * 0.64, y: h * 0.34, c: 1 },
          { x: w * 0.54, y: h * 0.72, c: 2 },
        ];
        simRef.current = Array.from({ length: count }, (_, i) => {
          const isUnassigned = i % 5 === 0;
          const cc = clusterCenters[i % clusterCenters.length];
          const spread = isUnassigned ? Math.min(w, h) * 0.45 : 78;
          return {
            x: Math.max(20, Math.min(w - 20, cc.x + (Math.random() - 0.5) * spread * 1.9)),
            y: Math.max(20, Math.min(h - 20, cc.y + (Math.random() - 0.5) * spread * 1.4)),
            vx: (Math.random() - 0.5) * 0.35,
            vy: (Math.random() - 0.5) * 0.35,
            r: isUnassigned ? 2.5 : 3.2 + Math.random() * 2.4,
            cluster: isUnassigned ? -1 : cc.c,
            label: isUnassigned ? 'unassigned' : `cluster ${cc.c}`,
            color: isUnassigned ? '#9bb5a9' : cc.c === 0 ? '#f3b562' : cc.c === 1 ? '#4de09d' : '#63d3f2',
          };
        });
      }
    };

    const resize = () => {
      const rect = wrap.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      w = Math.max(1, rect.width);
      h = Math.max(220, height);
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      buildNodes();
    };
    resize();

    const ro = new ResizeObserver(resize);
    ro.observe(wrap);

    const io = new IntersectionObserver(
      (entries) => {
        visible = entries.some((e) => e.isIntersecting);
      },
      { threshold: 0.02 },
    );
    io.observe(wrap);

    const draw = () => {
      ctx.clearRect(0, 0, w, h);
      const list = simRef.current;

      // Subtle concentric radar rings
      ctx.strokeStyle = 'rgba(77, 224, 157, 0.06)';
      ctx.lineWidth = 1;
      for (const rad of [0.18, 0.32, 0.46]) {
        ctx.beginPath();
        ctx.arc(w * 0.5, h * 0.5, Math.min(w, h) * rad, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Connect nearby same-cluster nodes
      const maxDist = nodes && nodes.length ? 115 : 108;
      for (let i = 0; i < list.length; i++) {
        for (let j = i + 1; j < list.length; j++) {
          const a = list[i];
          const b = list[j];
          if (a.cluster === -1 || a.cluster !== b.cluster) continue;
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const d = Math.hypot(dx, dy);
          if (d < maxDist) {
            ctx.strokeStyle = a.color;
            ctx.globalAlpha = (1 - d / maxDist) * 0.28;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
          }
        }
      }
      ctx.globalAlpha = 1;

      // Move & draw nodes
      for (const n of list) {
        if (!reduced) {
          n.x += n.vx;
          n.y += n.vy;
          if (n.x < 22 || n.x > w - 22) n.vx *= -1;
          if (n.y < 22 || n.y > h - 22) n.vy *= -1;
        }

        const glow = ctx.createRadialGradient(n.x, n.y, 0, n.x, n.y, n.r * 3.4);
        glow.addColorStop(0, n.color);
        glow.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.globalAlpha = 0.32;
        ctx.fillStyle = glow;
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r * 3.4, 0, Math.PI * 2);
        ctx.fill();

        ctx.globalAlpha = n.cluster === -1 ? 0.65 : 0.96;
        ctx.fillStyle = n.color;
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    };

    draw();
    if (!reduced) {
      const loop = () => {
        raf = requestAnimationFrame(loop);
        if (!visible || document.hidden) return;
        draw();
      };
      raf = requestAnimationFrame(loop);
    }

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
    };
  }, [nodes, height]);

  const findNearest = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    let best: SimNode | null = null;
    let bestDist = 18;
    for (const n of simRef.current) {
      const d = Math.hypot(n.x - x, n.y - y);
      if (d < bestDist) {
        best = n;
        bestDist = d;
      }
    }
    return best ? { x, y, node: best } : null;
  };

  return (
    <div ref={wrapRef} style={{ position: 'relative', width: '100%', height }}>
      <canvas
        ref={canvasRef}
        onMouseMove={
          interactive
            ? (e) => setHovered(findNearest(e.clientX, e.clientY))
            : undefined
        }
        onMouseLeave={interactive ? () => setHovered(null) : undefined}
        onClick={
          interactive && onSelectNode
            ? (e) => {
                const hit = findNearest(e.clientX, e.clientY);
                if (hit?.node.sourceNode) onSelectNode(hit.node.sourceNode);
              }
            : undefined
        }
        data-cursor={interactive ? 'interactive' : undefined}
        style={{
          display: 'block',
          width: '100%',
          height: '100%',
          cursor: interactive ? 'pointer' : 'default',
        }}
      />

      {hovered && (
        <div
          className="glass-panel-bright"
          style={{
            position: 'absolute',
            left: Math.min(hovered.x + 14, (wrapRef.current?.clientWidth || 400) - 220),
            top: Math.max(12, hovered.y - 54),
            padding: '0.55rem 0.8rem',
            pointerEvents: 'none',
            minWidth: 185,
            zIndex: 8,
            borderRadius: 12,
          }}
        >
          <div className="mono-label" style={{ color: hovered.node.color }}>
            {hovered.node.cluster === -1 ? 'Unassigned (-1)' : `Cluster ${hovered.node.cluster}`}
          </div>
          <div style={{ fontSize: '0.8rem', color: '#eef6f1', marginTop: 2 }}>
            {hovered.node.label}
          </div>
          {hovered.node.sourceNode && (
            <div className="mono-label" style={{ marginTop: 3 }}>
              {hovered.node.sourceNode.file}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
