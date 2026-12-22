import { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { EchoTraceLogo } from './EchoTraceLogo';
import { ForestAtmosphere } from './ForestAtmosphere';

interface PreloaderProps {
  onComplete: () => void;
}

export function Preloader({ onComplete }: PreloaderProps) {
  const [progress, setProgress] = useState(0);
  const [phase, setPhase] = useState<'loading' | 'reveal' | 'done'>('loading');

  useEffect(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      setPhase('done');
      onComplete();
      return;
    }

    const start = performance.now();
    const duration = 1850;
    let raf = 0;

    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      setProgress(Math.round(eased * 100));
      if (t < 1) {
        raf = requestAnimationFrame(tick);
      } else {
        setPhase('reveal');
        window.setTimeout(() => {
          setPhase('done');
          onComplete();
        }, 720);
      }
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [onComplete]);

  return (
    <AnimatePresence>
      {phase !== 'done' && (
        <motion.div
          key="echotrace-preloader"
          initial={{ opacity: 1 }}
          animate={
            phase === 'reveal'
              ? { opacity: 0, scale: 1.04 }
              : { opacity: 1, scale: 1 }
          }
          exit={{ opacity: 0 }}
          transition={{ duration: 0.72, ease: [0.16, 1, 0.3, 1] }}
          style={{
            position: 'fixed',
            inset: 0,
            zIndex: 1000,
            background: 'radial-gradient(circle at 50% 48%, #071611 0%, #020504 72%)',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            overflow: 'hidden',
          }}
        >
          <ForestAtmosphere intensity="subtle" showLeaves={false} showRays={false} />

          {/* Circular ecological scan rings */}
          <div style={{ position: 'relative', display: 'grid', placeItems: 'center', zIndex: 4 }}>
            <motion.div
              animate={{ scale: [0.86, 1.55], opacity: [0.55, 0] }}
              transition={{ duration: 2.2, repeat: Infinity, ease: 'easeOut' }}
              style={{
                position: 'absolute',
                width: 150,
                height: 150,
                borderRadius: '50%',
                border: '1px solid rgba(77, 224, 157, 0.5)',
              }}
            />
            <motion.div
              animate={{ rotate: 360 }}
              transition={{ duration: 8, repeat: Infinity, ease: 'linear' }}
              style={{
                position: 'absolute',
                width: 128,
                height: 128,
                borderRadius: '50%',
                border: '1px solid transparent',
                borderTopColor: 'rgba(110, 240, 180, 0.85)',
                borderRightColor: 'rgba(243, 181, 98, 0.35)',
              }}
            />
            <motion.div
              initial={{ opacity: 0, scale: 0.78 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.85, ease: [0.16, 1, 0.3, 1] }}
            >
              <EchoTraceLogo size={68} animated />
            </motion.div>
          </div>

          <motion.div
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.25, duration: 0.7, ease: [0.16, 1, 0.3, 1] }}
            style={{
              marginTop: 34,
              textAlign: 'center',
              zIndex: 4,
            }}
          >
            <div
              style={{
                fontSize: '1.35rem',
                letterSpacing: '0.32em',
                fontWeight: 500,
                textTransform: 'uppercase',
                color: '#eef6f1',
              }}
            >
              EchoTrace
            </div>
            <div
              className="mono-label"
              style={{ marginTop: 10, color: 'rgba(155, 240, 198, 0.68)' }}
            >
              Initializing Acoustic Canopy · {progress}%
            </div>
            <div
              style={{
                marginTop: 14,
                width: 210,
                height: 2,
                borderRadius: 999,
                background: 'rgba(77, 224, 157, 0.14)',
                overflow: 'hidden',
              }}
            >
              <div
                style={{
                  width: `${progress}%`,
                  height: '100%',
                  background: 'linear-gradient(90deg, #278057, #6ef0b4)',
                  boxShadow: '0 0 12px rgba(77, 224, 157, 0.8)',
                  transition: 'width 0.08s linear',
                }}
              />
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
