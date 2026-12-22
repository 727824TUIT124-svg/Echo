import { useEffect, useRef } from 'react';

interface AcousticWaveCanvasProps {
  mode?: 'waveform' | 'spectrogram' | 'dual';
  intensity?: number;
  height?: number;
  className?: string;
}

export function AcousticWaveCanvas({
  mode = 'dual',
  intensity = 1,
  height = 240,
  className = '',
}: AcousticWaveCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);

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
    let t = 0;

    const resize = () => {
      const rect = wrap.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      w = Math.max(1, rect.width);
      h = Math.max(120, height);
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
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

    const drawFrame = () => {
      ctx.clearRect(0, 0, w, h);

      // Subtle scientific grid
      ctx.strokeStyle = 'rgba(77, 224, 157, 0.07)';
      ctx.lineWidth = 1;
      for (let gy = 0; gy <= 4; gy++) {
        const y = (h / 4) * gy;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
      }

      if (mode === 'spectrogram' || mode === 'dual') {
        const bars = Math.max(36, Math.floor(w / 11));
        const bw = w / bars;
        for (let i = 0; i < bars; i++) {
          const norm = i / bars;
          const env =
            Math.sin(norm * Math.PI) *
            (0.32 +
              0.28 * Math.sin(norm * 16 - t * 2.4) +
              0.22 * Math.cos(norm * 31 + t * 1.7) +
              0.18 * Math.sin(norm * 7 + t * 3.1));
          const mag = Math.max(0.05, Math.min(1, env * intensity));
          const bh = mag * (mode === 'dual' ? h * 0.42 : h * 0.78);
          const x = i * bw + 1.5;
          const y = mode === 'dual' ? h - bh - 4 : (h - bh) / 2;

          const grad = ctx.createLinearGradient(0, y, 0, y + bh);
          grad.addColorStop(0, norm > 0.72 ? 'rgba(243, 181, 98, 0.65)' : 'rgba(110, 240, 180, 0.72)');
          grad.addColorStop(1, 'rgba(17, 73, 52, 0.14)');
          ctx.fillStyle = grad;
          ctx.fillRect(x, y, Math.max(2, bw - 3), bh);
        }
      }

      if (mode === 'waveform' || mode === 'dual') {
        const centerY = mode === 'dual' ? h * 0.36 : h * 0.5;
        const waves = [
          { amp: h * 0.24 * intensity, freq: 0.012, speed: 1.8, color: 'rgba(77, 224, 157, 0.92)', lw: 2.1 },
          { amp: h * 0.16 * intensity, freq: 0.021, speed: -1.35, color: 'rgba(155, 240, 198, 0.45)', lw: 1.3 },
          { amp: h * 0.11 * intensity, freq: 0.032, speed: 2.4, color: 'rgba(243, 181, 98, 0.38)', lw: 1.1 },
        ];

        for (const wave of waves) {
          ctx.beginPath();
          ctx.strokeStyle = wave.color;
          ctx.lineWidth = wave.lw;
          for (let x = 0; x <= w; x += 3) {
            const p = x / w;
            const windowEnv = Math.sin(p * Math.PI);
            const y =
              centerY +
              Math.sin(x * wave.freq + t * wave.speed) *
                Math.cos(x * 0.004 - t * 0.7) *
                wave.amp *
                windowEnv;
            if (x === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();
        }
      }
    };

    drawFrame();
    if (!reduced) {
      const loop = () => {
        raf = requestAnimationFrame(loop);
        if (!visible || document.hidden) return;
        t += 0.016;
        drawFrame();
      };
      raf = requestAnimationFrame(loop);
    }

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
    };
  }, [mode, intensity, height]);

  return (
    <div ref={wrapRef} className={className} style={{ width: '100%', height }}>
      <canvas ref={canvasRef} style={{ display: 'block', width: '100%', height: '100%' }} />
    </div>
  );
}
