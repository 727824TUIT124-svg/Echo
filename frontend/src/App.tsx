import { Suspense, lazy, useEffect, useState } from 'react';
import { AnimatePresence } from 'framer-motion';
import { Route, Routes, useLocation } from 'react-router-dom';
import { CustomCursor } from './components/CustomCursor';
import { Preloader } from './components/Preloader';

const LandingPage = lazy(() =>
  import('./pages/LandingPage').then((m) => ({ default: m.LandingPage })),
);
const DashboardPage = lazy(() =>
  import('./pages/DashboardPage').then((m) => ({ default: m.DashboardPage })),
);
const AcousticLabPage = lazy(() =>
  import('./pages/AcousticLabPage').then((m) => ({ default: m.AcousticLabPage })),
);
const VisualLabPage = lazy(() =>
  import('./pages/VisualLabPage').then((m) => ({ default: m.VisualLabPage })),
);
const EcologyPage = lazy(() =>
  import('./pages/EcologyPage').then((m) => ({ default: m.EcologyPage })),
);

function RouteFallback() {
  return (
    <div
      style={{
        minHeight: '100svh',
        background: '#030706',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        color: 'rgba(134, 239, 172, 0.72)',
        fontFamily: 'JetBrains Mono, monospace',
        fontSize: '0.78rem',
        letterSpacing: '0.2em',
        textTransform: 'uppercase',
      }}
      role="status"
      aria-live="polite"
    >
      Loading module…
    </div>
  );
}

export default function App() {
  const location = useLocation();
  const [booted, setBooted] = useState(false);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [location.pathname]);

  return (
    <>
      <div className="film-grain" aria-hidden="true" />
      <CustomCursor />
      {!booted && <Preloader onComplete={() => setBooted(true)} />}

      <AnimatePresence mode="wait">
        <Suspense fallback={<RouteFallback />}>
          <Routes location={location} key={location.pathname}>
            <Route path="/" element={<LandingPage />} />
            <Route path="/dashboard" element={<DashboardPage />} />
            <Route path="/acoustic" element={<AcousticLabPage />} />
            <Route path="/visual" element={<VisualLabPage />} />
            <Route path="/ecology" element={<EcologyPage />} />
            <Route path="*" element={<LandingPage />} />
          </Routes>
        </Suspense>
      </AnimatePresence>
    </>
  );
}
