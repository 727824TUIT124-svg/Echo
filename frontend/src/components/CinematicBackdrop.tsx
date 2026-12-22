import { useEffect, useRef, useState } from 'react';

interface CinematicBackdropProps {
  videoSrc?: string;
  posterSrc: string;
  overlayOpacity?: number;
  parallaxY?: number;
  alt?: string;
  kenBurns?: boolean;
  grade?: 'forest' | 'night' | 'portal' | 'void';
  loading?: 'eager' | 'lazy';
}

const GRADES: Record<NonNullable<CinematicBackdropProps['grade']>, string> = {
  forest:
    'linear-gradient(180deg, rgba(3,9,7,0.68) 0%, rgba(4,15,11,0.34) 42%, rgba(3,7,6,0.92) 100%)',
  night:
    'linear-gradient(180deg, rgba(3,8,7,0.72) 0%, rgba(5,16,13,0.42) 50%, rgba(3,7,6,0.94) 100%)',
  portal:
    'radial-gradient(circle at 50% 48%, rgba(77,224,157,0.12) 0%, rgba(3,9,7,0.62) 48%, rgba(2,5,4,0.96) 100%)',
  void:
    'linear-gradient(180deg, rgba(2,6,5,0.82) 0%, rgba(3,10,8,0.65) 55%, rgba(2,5,4,0.98) 100%)',
};

export function CinematicBackdrop({
  videoSrc,
  posterSrc,
  overlayOpacity = 1,
  parallaxY = 0,
  alt = '',
  kenBurns = true,
  grade = 'forest',
  loading = 'eager',
}: CinematicBackdropProps) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [videoReady, setVideoReady] = useState(false);
  const [videoFailed, setVideoFailed] = useState(!videoSrc);
  const [inView, setInView] = useState(true);

  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const io = new IntersectionObserver(
      (entries) => {
        const visible = entries.some((e) => e.isIntersecting);
        setInView(visible);
        if (videoRef.current) {
          if (visible) {
            videoRef.current.play().catch(() => {});
          } else {
            videoRef.current.pause();
          }
        }
      },
      { threshold: 0.05 },
    );
    io.observe(wrap);
    return () => io.disconnect();
  }, []);

  return (
    <div
      ref={wrapRef}
      aria-hidden="true"
      style={{
        position: 'absolute',
        inset: 0,
        overflow: 'hidden',
        zIndex: 0,
        background: '#030706',
      }}
    >
      <div
        style={{
          position: 'absolute',
          inset: '-8%',
          transform: `translate3d(0, ${parallaxY}px, 0)`,
          willChange: 'transform',
        }}
      >
        <img
          src={posterSrc}
          alt={alt}
          loading={loading}
          decoding="async"
          className={kenBurns ? 'ken-burns' : undefined}
          style={{
            width: '100%',
            height: '100%',
            objectFit: 'cover',
            objectPosition: 'center',
            opacity: videoReady && !videoFailed ? 0 : 0.92,
            transition: 'opacity 1.2s ease',
            filter: 'saturate(0.92) contrast(1.06) brightness(0.76)',
          }}
        />

        {videoSrc && !videoFailed && (
          <video
            ref={videoRef}
            autoPlay={inView}
            loop
            muted
            playsInline
            preload="metadata"
            poster={posterSrc}
            onCanPlay={() => setVideoReady(true)}
            onError={() => setVideoFailed(true)}
            style={{
              position: 'absolute',
              inset: 0,
              width: '100%',
              height: '100%',
              objectFit: 'cover',
              opacity: videoReady ? 0.9 : 0,
              transition: 'opacity 1.4s ease',
              filter: 'saturate(0.88) contrast(1.08) brightness(0.72)',
            }}
          >
            <source src={videoSrc} type="video/mp4" />
          </video>
        )}
      </div>

      {/* Emerald cinematic color grade */}
      <div
        style={{
          position: 'absolute',
          inset: 0,
          background:
            'radial-gradient(ellipse 80% 60% at 50% 42%, rgba(28, 102, 71, 0.24), transparent 72%)',
          mixBlendMode: 'screen',
          opacity: 0.7,
        }}
      />

      {/* Contrast & readability gradient overlay */}
      <div
        style={{
          position: 'absolute',
          inset: 0,
          background: GRADES[grade],
          opacity: overlayOpacity,
        }}
      />
    </div>
  );
}
