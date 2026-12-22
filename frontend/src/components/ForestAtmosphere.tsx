import { useEffect, useRef } from 'react';

interface ForestAtmosphereProps {
  intensity?: 'hero' | 'subtle' | 'dashboard';
  showRays?: boolean;
  showLeaves?: boolean;
  showFog?: boolean;
  className?: string;
}

interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  baseAlpha: number;
  phase: number;
  speed: number;
  isFirefly: boolean;
  hue: string;
}

export function ForestAtmosphere({
  intensity = 'hero',
  showRays = true,
  showLeaves = true,
  showFog = true,
  className = '',
}: ForestAtmosphereProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;

    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let visible = true;
    let width = 0;
    let height = 0;
    const isMobile = window.innerWidth < 768;

    const baseCount =
      intensity === 'hero' ? (isMobile ? 28 : 68) : intensity === 'subtle' ? (isMobile ? 16 : 34) : 20;

    let particles: Particle[] = [];

    const resize = () => {
      const rect = wrap.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      width = Math.max(1, rect.width);
      height = Math.max(1, rect.height);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      particles = Array.from({ length: baseCount }, (_, i) => {
        const isFirefly = i % 3 === 0 && intensity !== 'dashboard';
        return {
          x: Math.random() * width,
          y: Math.random() * height,
          vx: (Math.random() - 0.5) * (isFirefly ? 0.36 : 0.16),
          vy: isFirefly ? (Math.random() - 0.5) * 0.28 : -(0.08 + Math.random() * 0.18),
          r: isFirefly ? 1.4 + Math.random() * 2.1 : 0.8 + Math.random() * 1.4,
          baseAlpha: isFirefly ? 0.35 + Math.random() * 0.5 : 0.1 + Math.random() * 0.24,
          phase: Math.random() * Math.PI * 2,
          speed: 0.008 + Math.random() * 0.018,
          isFirefly,
          hue: isFirefly && Math.random() > 0.72 ? '243, 196, 108' : '96, 238, 174',
        };
      });
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(wrap);

    const io = new IntersectionObserver(
      (entries) => {
        visible = entries.some((e) => e.isIntersecting);
      },
      { threshold: 0.01 },
    );
    io.observe(wrap);

    let tick = 0;
    const render = () => {
      rafId = requestAnimationFrame(render);
      if (!visible || document.hidden) return;
      tick += 1;
      ctx.clearRect(0, 0, width, height);

      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        p.phase += p.speed;
        p.x += p.vx + Math.sin(p.phase * 0.9) * (p.isFirefly ? 0.22 : 0.08);
        p.y += p.vy + Math.cos(p.phase * 0.7) * (p.isFirefly ? 0.18 : 0.03);

        if (p.x < -12) p.x = width + 12;
        if (p.x > width + 12) p.x = -12;
        if (p.y < -12) p.y = height + 12;
        if (p.y > height + 12) p.y = -12;

        const twinkle = p.isFirefly ? 0.45 + 0.55 * Math.sin(p.phase * 2.1 + tick * 0.002) : 1;
        const alpha = p.baseAlpha * twinkle;

        if (p.isFirefly) {
          const glow = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, p.r * 5.2);
          glow.addColorStop(0, `rgba(${p.hue}, ${alpha})`);
          glow.addColorStop(0.35, `rgba(${p.hue}, ${alpha * 0.3})`);
          glow.addColorStop(1, `rgba(${p.hue}, 0)`);
          ctx.fillStyle = glow;
          ctx.beginPath();
          ctx.arc(p.x, p.y, p.r * 5.2, 0, Math.PI * 2);
          ctx.fill();
        } else {
          ctx.fillStyle = `rgba(${p.hue}, ${alpha})`;
          ctx.beginPath();
          ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    };

    rafId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      io.disconnect();
    };
  }, [intensity]);

  return (
    <div
      ref={wrapRef}
      aria-hidden="true"
      className={className}
      style={{
        position: 'absolute',
        inset: 0,
        overflow: 'hidden',
        pointerEvents: 'none',
        zIndex: 2,
      }}
    >
      {showRays && (
        <>
          <div className="god-ray" style={{ left: '12%', animationDelay: '0s' }} />
          <div
            className="god-ray"
            style={{ left: '44%', width: '16vw', animationDelay: '-6s', opacity: 0.16 }}
          />
          <div
            className="god-ray"
            style={{ left: '72%', width: '20vw', animationDelay: '-11s', opacity: 0.14 }}
          />
        </>
      )}

      {showFog && (
        <>
          <div className="fog-band" style={{ animationDuration: '28s' }} />
          <div
            className="fog-band"
            style={{ animationDuration: '36s', animationDirection: 'reverse', opacity: 0.18 }}
          />
        </>
      )}

      {showLeaves && (
        <svg
          viewBox="0 0 1440 240"
          preserveAspectRatio="none"
          style={{
            position: 'absolute',
            bottom: 0,
            left: 0,
            width: '100%',
            height: '22%',
            opacity: 0.45,
          }}
        >
          <path
            d="M0,240 L0,165 Q90,120 185,158 Q250,95 360,150 Q480,105 590,165 Q700,130 820,170 Q940,108 1060,162 Q1190,115 1320,152 Q1390,130 1440,160 L1440,240 Z"
            fill="#020605"
          />
        </svg>
      )}

      <canvas
        ref={canvasRef}
        style={{
          position: 'absolute',
          inset: 0,
          width: '100%',
          height: '100%',
        }}
      />
    </div>
  );
}
