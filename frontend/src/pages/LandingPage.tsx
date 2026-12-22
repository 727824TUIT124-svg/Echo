import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion, useScroll, useTransform } from 'framer-motion';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import Lenis from 'lenis';
import {
  ArrowDown,
  ArrowRight,
  AudioWaveform,
  Camera,
  Network,
  Radar,
  ShieldAlert,
} from 'lucide-react';
import { api } from '../api';
import { CinematicBackdrop } from '../components/CinematicBackdrop';
import { ForestAtmosphere } from '../components/ForestAtmosphere';
import { AcousticWaveCanvas } from '../components/AcousticWaveCanvas';
import { UnknownClusterCanvas } from '../components/UnknownClusterCanvas';
import { MagneticButton } from '../components/MagneticButton';
import { Navbar } from '../components/Navbar';
import { ScrollProgress } from '../components/ScrollProgress';
import { PageTransition } from '../components/PageTransition';

gsap.registerPlugin(ScrollTrigger);

const HERO_LINE_1 = 'THE FOREST HAS A VOICE.';
const HERO_LINE_2 = "WE'RE LEARNING TO LISTEN.";

const LAYERS = [
  {
    index: '01',
    id: 'acoustic',
    title: 'Acoustic Intelligence',
    subtitle: 'Bioacoustic Spectral Classification',
    description:
      'Audio streams are decoded at 16 kHz, sliced into 5-second windows, and embedded through frozen YAMNet ONNX representations before class-balanced open-set scoring.',
    metricLabel: 'Confidence AUROC',
    metricValue: '0.953',
    secondaryLabel: 'Closed Macro F1',
    secondaryValue: '0.931',
    tags: ['dog', 'rooster', 'frog', 'cow', 'rain', 'wind', 'thunderstorm', 'engine'],
    image: '/assets/acoustic-canopy.jpg',
    video: '/videos/acoustic-canopy.mp4',
    cta: 'Open Acoustic Lab',
    to: '/acoustic',
    icon: AudioWaveform,
  },
  {
    index: '02',
    id: 'visual',
    title: 'Visual Intelligence',
    subtitle: 'Camera-Trap Open-Set Screening',
    description:
      'Field trap frames pass through DINOv2 Small ONNX embeddings. Calibrated score floors and centroid distances separate familiar fauna and empty frames from unfamiliar visitors.',
    metricLabel: 'Unfamiliar Flagged',
    metricValue: '38 / 40',
    secondaryLabel: 'Confidence AUROC',
    secondaryValue: '0.772',
    tags: ['bobcat', 'coyote', 'raccoon', 'empty', 'held-out: opossum & skunk'],
    image: '/assets/camera-trap-bobcat.jpg',
    video: '/videos/camera-trap.mp4',
    cta: 'Open Visual Lab',
    to: '/visual',
    icon: Camera,
  },
  {
    index: '03',
    id: 'ecological',
    title: 'Ecological Intelligence',
    subtitle: 'Cross-Species Pattern Grouping',
    description:
      'Low-confidence and high-distance observations enter an exploratory DBSCAN review queue alongside grouped UCI Anuran MFCC records across distinct recording sessions.',
    metricLabel: 'Anuran Train Records',
    metricValue: '4,780',
    secondaryLabel: 'Held-Out Unfamiliar',
    secondaryValue: '262',
    tags: ['RecordID grouped', 'ScinaxRuber', 'OsteocephalusOophagus', 'DBSCAN ε=0.45'],
    image: '/assets/portal-understory.jpg',
    video: '/videos/ecological-mist.mp4',
    cta: 'Explore Unknowns',
    to: '/ecology',
    icon: Network,
  },
];

function CharacterReveal({
  text,
  delay = 0,
  className = '',
  style,
}: {
  text: string;
  delay?: number;
  className?: string;
  style?: React.CSSProperties;
}) {
  return (
    <span className={className} style={{ ...style, display: 'inline-block' }} aria-label={text}>
      {text.split('').map((char, idx) => (
        <motion.span
          key={`${char}-${idx}`}
          aria-hidden="true"
          initial={{ opacity: 0, y: 26, filter: 'blur(8px)' }}
          animate={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
          transition={{
            duration: 0.62,
            delay: delay + idx * 0.028,
            ease: [0.16, 1, 0.3, 1],
          }}
          style={{ display: 'inline-block', whiteSpace: char === ' ' ? 'pre' : 'normal' }}
        >
          {char}
        </motion.span>
      ))}
    </span>
  );
}

export function LandingPage() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const heroRef = useRef<HTMLElement | null>(null);
  const portalRef = useRef<HTMLElement | null>(null);
  const [videos, setVideos] = useState<Set<string>>(new Set());

  useEffect(() => {
    api
      .health()
      .then((h) => setVideos(new Set(h.videos ?? [])))
      .catch(() => {});
  }, []);

  const videoIfAvailable = (path: string) => {
    const file = path.split('/').pop() || '';
    return videos.has(file) ? path : undefined;
  };

  const { scrollYProgress: heroScroll } = useScroll({
    target: heroRef,
    offset: ['start start', 'end start'],
  });
  const heroParallax = useTransform(heroScroll, [0, 1], [0, 140]);
  const heroTextY = useTransform(heroScroll, [0, 1], [0, -70]);
  const heroOpacity = useTransform(heroScroll, [0, 0.8], [1, 0.05]);

  const { scrollYProgress: portalScroll } = useScroll({
    target: portalRef,
    offset: ['start end', 'end start'],
  });
  const portalScale = useTransform(portalScroll, [0, 0.6], [1.14, 1.0]);

  useEffect(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) return;

    const lenis = new Lenis({
      duration: 1.15,
      easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      smoothWheel: true,
    });

    lenis.on('scroll', ScrollTrigger.update);
    const rafFn = (time: number) => lenis.raf(time * 1000);
    gsap.ticker.add(rafFn);
    gsap.ticker.lagSmoothing(0);

    const ctx = gsap.context(() => {
      gsap.utils.toArray<HTMLElement>('.gsap-reveal').forEach((el) => {
        gsap.fromTo(
          el,
          { y: 56, opacity: 0 },
          {
            y: 0,
            opacity: 1,
            duration: 1.0,
            ease: 'power3.out',
            scrollTrigger: {
              trigger: el,
              start: 'top 84%',
              toggleActions: 'play none none reverse',
            },
          },
        );
      });

      gsap.utils.toArray<HTMLElement>('.clip-reveal').forEach((el) => {
        gsap.fromTo(
          el,
          { clipPath: 'inset(14% 0% 14% 0% round 22px)', scale: 1.06, opacity: 0.2 },
          {
            clipPath: 'inset(0% 0% 0% 0% round 22px)',
            scale: 1,
            opacity: 1,
            duration: 1.15,
            ease: 'power3.out',
            scrollTrigger: {
              trigger: el,
              start: 'top 82%',
              toggleActions: 'play none none reverse',
            },
          },
        );
      });

      gsap.utils.toArray<HTMLElement>('.parallax-layer').forEach((el) => {
        gsap.to(el, {
          y: -48,
          ease: 'none',
          scrollTrigger: {
            trigger: el,
            start: 'top bottom',
            end: 'bottom top',
            scrub: true,
          },
        });
      });

      // Horizontal storytelling rail on desktop
      const rail = document.querySelector<HTMLElement>('.story-rail');
      const railWrap = document.querySelector<HTMLElement>('.story-rail-wrap');
      if (rail && railWrap && window.innerWidth >= 1024) {
        const scrollAmt = () => Math.max(0, rail.scrollWidth - window.innerWidth + 120);
        gsap.to(rail, {
          x: () => -scrollAmt(),
          ease: 'none',
          scrollTrigger: {
            trigger: railWrap,
            start: 'top top',
            end: () => `+=${scrollAmt() + 300}`,
            scrub: 0.8,
            pin: true,
            invalidateOnRefresh: true,
          },
        });
      }
    }, containerRef);

    return () => {
      ctx.revert();
      gsap.ticker.remove(rafFn);
      lenis.destroy();
    };
  }, []);

  return (
    <PageTransition direction="fade">
      <div ref={containerRef} style={{ position: 'relative', background: '#030706' }}>
        <ScrollProgress />
        <Navbar />

        {/* SECTION 1 — THE FOREST */}
        <section
          ref={heroRef}
          id="forest"
          style={{
            position: 'relative',
            minHeight: '100svh',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            overflow: 'hidden',
            padding: '7rem 1.5rem 4rem',
          }}
        >
          <motion.div
            style={{ position: 'absolute', inset: 0, y: heroParallax }}
          >
            <CinematicBackdrop
              videoSrc={videoIfAvailable('/videos/forest-hero.mp4')}
              posterSrc="/assets/hero-canopy.jpg"
              grade="forest"
              alt="Misty rainforest canopy at dawn"
            />
          </motion.div>
          <ForestAtmosphere intensity="hero" />

          <motion.div
            style={{
              position: 'relative',
              zIndex: 5,
              maxWidth: 1080,
              width: '100%',
              textAlign: 'center',
              y: heroTextY,
              opacity: heroOpacity,
            }}
          >
            <motion.div
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.8, delay: 0.1 }}
              className="eyebrow"
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '0.55rem',
                padding: '0.42rem 0.95rem',
                borderRadius: 999,
                background: 'rgba(6, 19, 14, 0.58)',
                border: '1px solid rgba(77, 224, 157, 0.28)',
                marginBottom: '2rem',
              }}
            >
              <span
                style={{
                  width: 6,
                  height: 6,
                  borderRadius: '50%',
                  background: '#4de09d',
                  boxShadow: '0 0 10px #4de09d',
                }}
              />
              Section 01 · The Forest
            </motion.div>

            <h1
              style={{
                margin: 0,
                fontSize: 'clamp(2.55rem, 7.6vw, 6.4rem)',
                fontWeight: 600,
                lineHeight: 0.98,
                letterSpacing: '-0.03em',
                textShadow: '0 22px 60px rgba(0,0,0,0.65)',
              }}
            >
              <CharacterReveal text={HERO_LINE_1} delay={0.28} />
            </h1>

            <p
              className="font-serif-accent"
              style={{
                margin: '1.35rem auto 0',
                fontSize: 'clamp(1.65rem, 3.8vw, 3.1rem)',
                color: '#9bf0c6',
                letterSpacing: '0.01em',
                textShadow: '0 10px 34px rgba(0,0,0,0.6)',
              }}
            >
              <CharacterReveal text={HERO_LINE_2} delay={1.0} />
            </p>

            <motion.p
              initial={{ opacity: 0, y: 18 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.85, delay: 1.65, ease: [0.16, 1, 0.3, 1] }}
              style={{
                margin: '2rem auto 0',
                maxWidth: 620,
                fontSize: 'clamp(0.95rem, 1.3vw, 1.08rem)',
                lineHeight: 1.68,
                color: '#bfd6cc',
              }}
            >
              An open-set ecological listening baseline combining YAMNet acoustics, DINOv2 camera-trap
              vision, and calibrated uncertainty review for living ecosystems.
            </motion.p>

            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.85, delay: 1.9, ease: [0.16, 1, 0.3, 1] }}
              style={{
                marginTop: '2.6rem',
                display: 'flex',
                flexWrap: 'wrap',
                alignItems: 'center',
                justifyContent: 'center',
                gap: '1rem',
              }}
            >
              <MagneticButton>
                <Link to="/dashboard" className="btn-primary">
                  Explore EchoTrace
                  <ArrowRight size={16} />
                </Link>
              </MagneticButton>
              <MagneticButton strength={0.2}>
                <a href="#beyond" className="btn-ghost">
                  Begin Journey
                  <ArrowDown size={15} />
                </a>
              </MagneticButton>
            </motion.div>
          </motion.div>

          {/* Subtle scroll cue */}
          <motion.div
            animate={{ y: [0, 8, 0] }}
            transition={{ duration: 2.2, repeat: Infinity, ease: 'easeInOut' }}
            style={{
              position: 'absolute',
              bottom: '1.8rem',
              left: '50%',
              transform: 'translateX(-50%)',
              zIndex: 6,
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: '0.45rem',
            }}
          >
            <span className="mono-label" style={{ fontSize: '0.62rem', color: 'rgba(155, 240, 198, 0.7)' }}>
              Scroll to descend
            </span>
            <div style={{ width: 1, height: 34, background: 'linear-gradient(180deg, #4de09d, transparent)' }} />
          </motion.div>
        </section>

        <div className="section-divider" />

        {/* SECTION 2 — BEYOND THE VISIBLE */}
        <section
          id="beyond"
          style={{
            position: 'relative',
            minHeight: '95svh',
            display: 'flex',
            alignItems: 'center',
            padding: '7rem clamp(1.25rem, 5vw, 5rem)',
            background: 'radial-gradient(circle at 50% 35%, rgba(16, 56, 41, 0.34), #030706 68%)',
            overflow: 'hidden',
          }}
        >
          <ForestAtmosphere intensity="subtle" showRays={false} showLeaves={false} />
          <div style={{ position: 'relative', zIndex: 4, maxWidth: 1220, margin: '0 auto', width: '100%' }}>
            <div className="gsap-reveal" style={{ maxWidth: 820 }}>
              <div className="eyebrow">Section 02 · Beyond The Visible</div>
              <h2
                style={{
                  margin: '1.2rem 0 0',
                  fontSize: 'clamp(2.1rem, 4.8vw, 4.1rem)',
                  lineHeight: 1.08,
                  fontWeight: 500,
                  letterSpacing: '-0.025em',
                }}
              >
                Nature holds millions of stories{' '}
                <span className="font-serif-accent text-gradient-emerald">beyond human perception.</span>
              </h2>
              <p
                style={{
                  marginTop: '1.4rem',
                  maxWidth: 640,
                  color: '#9bb5a9',
                  lineHeight: 1.72,
                  fontSize: '1.03rem',
                }}
              >
                Between rainstorms, rustling foliage, and nocturnal trail passes, critical biological
                signals vanish into noise. EchoTrace transforms raw waveforms and frames into calibrated
                embeddings—flagging what looks familiar and isolating what demands a scientist&apos;s ear.
              </p>
            </div>

            <div
              className="glass-panel clip-reveal"
              style={{
                marginTop: '3.2rem',
                padding: 'clamp(1rem, 2.5vw, 2rem)',
                position: 'relative',
                overflow: 'hidden',
              }}
            >
              <div
                style={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: '1rem',
                  marginBottom: '1rem',
                }}
              >
                <div className="mono-label" style={{ color: '#9bf0c6' }}>
                  Live Harmonic Visualization · 16 kHz Acoustic Window
                </div>
                <div className="mono-label">5-second frame segmentation · YAMNet ONNX</div>
              </div>
              <AcousticWaveCanvas mode="dual" height={260} intensity={1.05} />
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
                  gap: '1rem',
                  marginTop: '1.4rem',
                  paddingTop: '1.2rem',
                  borderTop: '1px solid rgba(114, 224, 173, 0.1)',
                }}
              >
                {[
                  { k: 'Sampling Cap', v: '300 s @ 16 kHz' },
                  { k: 'Audio Window', v: '5.0 s / segment' },
                  { k: 'Open-Set Rule', v: 'Floor + Centroid + Gap' },
                  { k: 'Species Proof', v: 'Human review required' },
                ].map((item) => (
                  <div key={item.k}>
                    <div className="mono-label">{item.k}</div>
                    <div style={{ marginTop: 4, fontSize: '0.96rem', color: '#eef6f1', fontWeight: 500 }}>
                      {item.v}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        <div className="section-divider" />

        {/* SECTION 3 — THREE INTELLIGENCE LAYERS */}
        <section id="layers" style={{ position: 'relative', padding: '6rem 0', background: '#030806' }}>
          <div style={{ maxWidth: 1280, margin: '0 auto', padding: '0 clamp(1.25rem, 5vw, 4rem)' }}>
            <div className="gsap-reveal" style={{ marginBottom: '4rem' }}>
              <div className="eyebrow">Section 03 · Three Intelligence Layers</div>
              <h2
                style={{
                  margin: '1rem 0 0',
                  fontSize: 'clamp(2rem, 4.4vw, 3.6rem)',
                  fontWeight: 500,
                  letterSpacing: '-0.025em',
                }}
              >
                One ecosystem. <span className="font-serif-accent text-gradient-emerald">Three perceptual lenses.</span>
              </h2>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '7rem' }}>
              {LAYERS.map((layer, idx) => {
                const Icon = layer.icon;
                const reversed = idx % 2 === 1;
                return (
                  <article
                    key={layer.id}
                    style={{
                      display: 'grid',
                      gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
                      gap: 'clamp(2rem, 5vw, 4.5rem)',
                      alignItems: 'center',
                    }}
                  >
                    <div
                      className="clip-reveal parallax-layer"
                      style={{
                        position: 'relative',
                        aspectRatio: '16 / 10',
                        borderRadius: 22,
                        overflow: 'hidden',
                        border: '1px solid rgba(114, 224, 173, 0.22)',
                        order: reversed ? 2 : 1,
                        boxShadow: '0 28px 80px rgba(0, 0, 0, 0.55)',
                      }}
                    >
                      <CinematicBackdrop
                        videoSrc={videoIfAvailable(layer.video)}
                        posterSrc={layer.image}
                        grade={idx === 1 ? 'night' : 'forest'}
                        alt={layer.title}
                      />
                      {/* Scanning overlay for visual intelligence */}
                      {idx === 1 && (
                        <div
                          aria-hidden="true"
                          style={{ position: 'absolute', inset: 0, zIndex: 4, pointerEvents: 'none' }}
                        >
                          <div
                            style={{
                              position: 'absolute',
                              left: 0,
                              right: 0,
                              height: 2,
                              background: 'linear-gradient(90deg, transparent, #4de09d, transparent)',
                              boxShadow: '0 0 22px #4de09d',
                              animation: 'scanSweepY 4.5s linear infinite',
                            }}
                          />
                          <div
                            style={{
                              position: 'absolute',
                              inset: '16% 24% 20% 22%',
                              border: '1px solid rgba(77, 224, 157, 0.55)',
                              borderRadius: 8,
                            }}
                          >
                            <span
                              className="mono-label"
                              style={{
                                position: 'absolute',
                                top: -22,
                                left: 0,
                                color: '#9bf0c6',
                                background: 'rgba(3,10,8,0.8)',
                                padding: '2px 8px',
                                borderRadius: 4,
                              }}
                            >
                              DINOv2 · OPEN-SET SCAN
                            </span>
                          </div>
                        </div>
                      )}
                      {/* Acoustic overlay */}
                      {idx === 0 && (
                        <div
                          style={{
                            position: 'absolute',
                            inset: 'auto 0 0 0',
                            padding: '1rem',
                            zIndex: 4,
                          }}
                        >
                          <AcousticWaveCanvas mode="spectrogram" height={110} intensity={0.9} />
                        </div>
                      )}
                      {/* Corner index badge */}
                      <div
                        className="mono-label"
                        style={{
                          position: 'absolute',
                          top: 16,
                          left: 16,
                          zIndex: 5,
                          padding: '0.35rem 0.7rem',
                          borderRadius: 999,
                          background: 'rgba(3, 9, 7, 0.72)',
                          border: '1px solid rgba(114, 224, 173, 0.25)',
                          color: '#9bf0c6',
                        }}
                      >
                        {layer.index} / 03
                      </div>
                    </div>

                    <div className="gsap-reveal" style={{ order: reversed ? 1 : 2 }}>
                      <div style={{ display: 'inline-flex', alignItems: 'center', gap: 10, color: '#4de09d' }}>
                        <Icon size={18} />
                        <span className="eyebrow">{layer.subtitle}</span>
                      </div>
                      <h3
                        style={{
                          margin: '0.85rem 0 0',
                          fontSize: 'clamp(1.85rem, 3.2vw, 2.8rem)',
                          fontWeight: 500,
                          letterSpacing: '-0.02em',
                        }}
                      >
                        {layer.title}
                      </h3>
                      <p style={{ marginTop: '1rem', color: '#9bb5a9', lineHeight: 1.72, fontSize: '0.98rem' }}>
                        {layer.description}
                      </p>

                      <div
                        style={{
                          display: 'grid',
                          gridTemplateColumns: '1fr 1fr',
                          gap: '1rem',
                          marginTop: '1.75rem',
                        }}
                      >
                        <div className="glass-panel" style={{ padding: '1rem 1.15rem', borderRadius: 14 }}>
                          <div className="mono-label">{layer.metricLabel}</div>
                          <div style={{ fontSize: '1.7rem', fontWeight: 600, color: '#eef6f1', marginTop: 4 }}>
                            {layer.metricValue}
                          </div>
                        </div>
                        <div className="glass-panel" style={{ padding: '1rem 1.15rem', borderRadius: 14 }}>
                          <div className="mono-label">{layer.secondaryLabel}</div>
                          <div style={{ fontSize: '1.7rem', fontWeight: 600, color: '#9bf0c6', marginTop: 4 }}>
                            {layer.secondaryValue}
                          </div>
                        </div>
                      </div>

                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem', marginTop: '1.35rem' }}>
                        {layer.tags.map((tag) => (
                          <span
                            key={tag}
                            className="mono-label"
                            style={{
                              padding: '0.28rem 0.62rem',
                              borderRadius: 999,
                              background: 'rgba(13, 30, 24, 0.7)',
                              border: '1px solid rgba(114, 224, 173, 0.16)',
                              color: '#b6d2c5',
                              textTransform: 'none',
                              letterSpacing: '0.04em',
                            }}
                          >
                            {tag}
                          </span>
                        ))}
                      </div>

                      <div style={{ marginTop: '1.9rem' }}>
                        <MagneticButton strength={0.2}>
                          <Link to={layer.to} className="btn-ghost">
                            {layer.cta}
                            <ArrowRight size={15} />
                          </Link>
                        </MagneticButton>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          </div>

          {/* Horizontal pinned storytelling strip (desktop) */}
          <div className="story-rail-wrap" style={{ marginTop: '7rem', overflow: 'hidden', padding: '4rem 0' }}>
            <div style={{ maxWidth: 1280, margin: '0 auto 2rem', padding: '0 clamp(1.25rem, 5vw, 4rem)' }}>
              <div className="eyebrow">Pipeline Architecture · Horizontal Walkthrough</div>
            </div>
            <div
              className="story-rail"
              style={{
                display: 'flex',
                gap: '1.5rem',
                padding: '0 clamp(1.25rem, 5vw, 4rem)',
                width: 'max-content',
                maxWidth: '100%',
                overflowX: 'auto',
              }}
            >
              {[
                { step: '01', title: 'Field Capture', detail: 'Short WAV/MP3/FLAC recordings or camera-trap JPEG/PNG frames arrive from field sites.' },
                { step: '02', title: 'Frozen Encoders', detail: 'YAMNet ONNX extracts acoustic embeddings; DINOv2 Small ONNX extracts visual embeddings on CPU.' },
                { step: '03', title: 'Open-Set Scoring', detail: 'Class-balanced logistic regression computes score floor, top-two margin, and centroid distance.' },
                { step: '04', title: 'Review Queue', detail: 'Low-confidence or high-distance signals are flagged unfamiliar_review or ambiguous — never auto-claimed as discovery.' },
                { step: '05', title: 'DBSCAN Grouping', detail: 'Queued observations are clustered by cosine similarity to surface recurring unknown patterns.' },
              ].map((card) => (
                <div
                  key={card.step}
                  className="glass-panel"
                  style={{
                    width: 'clamp(260px, 28vw, 350px)',
                    flexShrink: 0,
                    padding: '1.9rem',
                  }}
                >
                  <div className="mono-label" style={{ color: '#4de09d' }}>
                    Stage {card.step}
                  </div>
                  <h4 style={{ margin: '0.7rem 0 0.6rem', fontSize: '1.35rem', fontWeight: 500 }}>
                    {card.title}
                  </h4>
                  <p style={{ margin: 0, color: '#9bb5a9', lineHeight: 1.65, fontSize: '0.9rem' }}>
                    {card.detail}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </section>

        <div className="section-divider" />

        {/* SECTION 4 — THE UNKNOWN */}
        <section
          id="unknown"
          style={{
            position: 'relative',
            minHeight: '95svh',
            display: 'flex',
            alignItems: 'center',
            padding: '7rem clamp(1.25rem, 5vw, 4rem)',
            background: 'radial-gradient(circle at 60% 50%, rgba(243, 181, 98, 0.08), #030706 62%)',
            overflow: 'hidden',
          }}
        >
          <div style={{ maxWidth: 1280, margin: '0 auto', width: '100%' }}>
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
                gap: '3.5rem',
                alignItems: 'center',
              }}
            >
              <div className="gsap-reveal">
                <div className="eyebrow" style={{ color: '#f3b562' }}>
                  Section 04 · The Unknown
                </div>
                <h2
                  style={{
                    margin: '1.1rem 0 0',
                    fontSize: 'clamp(2.2rem, 5vw, 4.2rem)',
                    lineHeight: 1.02,
                    fontWeight: 600,
                    letterSpacing: '-0.03em',
                  }}
                >
                  NOT EVERYTHING IN NATURE HAS A NAME.{' '}
                  <span className="font-serif-accent" style={{ color: '#f3b562' }}>
                    YET.
                  </span>
                </h2>
                <p style={{ marginTop: '1.4rem', color: '#9bb5a9', lineHeight: 1.72, fontSize: '1rem' }}>
                  Standard classifiers force every recording into a known bucket. EchoTrace withholds
                  entire species during evaluation—like cats, crows, opossums, skunks, and two anuran
                  species—to measure how reliably uncertainty routes unfamiliar signals to human review.
                </p>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem', marginTop: '1.8rem' }}>
                  <div className="glass-panel" style={{ padding: '0.9rem 1.1rem', display: 'flex', gap: 12, alignItems: 'flex-start' }}>
                    <Radar size={18} style={{ color: '#f3b562', flexShrink: 0, marginTop: 2 }} />
                    <div>
                      <div style={{ fontSize: '0.88rem', fontWeight: 500 }}>Confidence Floor &amp; Centroid Distance</div>
                      <div style={{ fontSize: '0.8rem', color: '#8aa598', marginTop: 2 }}>
                        Scores below the calibrated floor queue <span className="font-mono-tech">unfamiliar_review</span>. High distance or narrow top-two margin flags <span className="font-mono-tech">ambiguous</span>.
                      </div>
                    </div>
                  </div>
                  <div className="glass-panel" style={{ padding: '0.9rem 1.1rem', display: 'flex', gap: 12, alignItems: 'flex-start' }}>
                    <ShieldAlert size={18} style={{ color: '#4de09d', flexShrink: 0, marginTop: 2 }} />
                    <div>
                      <div style={{ fontSize: '0.88rem', fontWeight: 500 }}>Scientifically Honest Baseline</div>
                      <div style={{ fontSize: '0.8rem', color: '#8aa598', marginTop: 2 }}>
                        Flagging an observation never proves novelty—it preserves evidence for expert bioacoustic verification.
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              <div className="glass-panel clip-reveal" style={{ padding: '1rem', overflow: 'hidden' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '0.35rem 0.6rem' }}>
                  <span className="mono-label" style={{ color: '#f3b562' }}>Embedding Constellation</span>
                  <span className="mono-label">DBSCAN Queue Preview</span>
                </div>
                <UnknownClusterCanvas height={400} />
                <div style={{ display: 'flex', gap: '1.2rem', flexWrap: 'wrap', padding: '0.6rem' }}>
                  {[
                    { c: '#f3b562', l: 'Unfamiliar Cluster' },
                    { c: '#4de09d', l: 'Recurring Pattern' },
                    { c: '#9bb5a9', l: 'Unassigned (-1)' },
                  ].map((x) => (
                    <div key={x.l} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      <span style={{ width: 8, height: 8, borderRadius: '50%', background: x.c }} />
                      <span className="mono-label" style={{ fontSize: '0.64rem' }}>{x.l}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* SECTION 5 — ENTER THE INTELLIGENCE */}
        <section
          ref={portalRef}
          id="enter"
          style={{
            position: 'relative',
            minHeight: '88svh',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            overflow: 'hidden',
            padding: '6rem 1.5rem',
          }}
        >
          <motion.div style={{ position: 'absolute', inset: 0, scale: portalScale }}>
            <CinematicBackdrop
              videoSrc={videoIfAvailable('/videos/portal-forest.mp4')}
              posterSrc="/assets/portal-understory.jpg"
              grade="portal"
              loading="lazy"
              alt="Glowing clearing deep within misty rainforest"
            />
          </motion.div>
          <ForestAtmosphere intensity="hero" showLeaves={false} />

          <div
            className="gsap-reveal"
            style={{
              position: 'relative',
              zIndex: 6,
              textAlign: 'center',
              maxWidth: 780,
            }}
          >
            <div className="eyebrow">Section 05 · Enter The Intelligence</div>
            <h2
              style={{
                margin: '1.1rem 0 0',
                fontSize: 'clamp(2.4rem, 5.8vw, 4.9rem)',
                lineHeight: 1.0,
                fontWeight: 600,
                letterSpacing: '-0.03em',
                textShadow: '0 20px 55px rgba(0,0,0,0.72)',
              }}
            >
              Step inside the{' '}
              <span className="font-serif-accent text-gradient-emerald">research facility.</span>
            </h2>
            <p style={{ margin: '1.4rem auto 0', maxWidth: 560, color: '#c7ddd3', lineHeight: 1.7 }}>
              Upload real audio clips or camera-trap images, run live ONNX inference, inspect calibrated
              confidence metrics, and explore clustered review queues.
            </p>
            <div style={{ marginTop: '2.6rem' }}>
              <MagneticButton strength={0.3}>
                <Link to="/dashboard" className="btn-primary" style={{ padding: '1.05rem 2.35rem', fontSize: '0.92rem' }}>
                  Explore EchoTrace
                  <ArrowRight size={17} />
                </Link>
              </MagneticButton>
            </div>
          </div>
        </section>

        {/* Minimal footer */}
        <footer
          style={{
            borderTop: '1px solid rgba(114, 224, 173, 0.12)',
            padding: '2rem clamp(1.25rem, 5vw, 4rem)',
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'space-between',
            gap: '1rem',
            background: '#020504',
          }}
        >
          <div className="mono-label">EchoTrace · Exploratory Ecological Baseline</div>
          <div className="mono-label">ESC-50 · UCI Anuran Calls · Caltech Camera Traps · YAMNet · DINOv2</div>
        </footer>
      </div>
    </PageTransition>
  );
}
