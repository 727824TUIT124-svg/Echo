import { useEffect, useState } from 'react';
import { AnimatePresence } from 'framer-motion';
import { Route, Routes, useLocation } from 'react-router-dom';
import { CustomCursor } from './components/CustomCursor';
import { Preloader } from './components/Preloader';
import { LandingPage } from './pages/LandingPage';
import { DashboardPage } from './pages/DashboardPage';
import { AcousticLabPage } from './pages/AcousticLabPage';
import { VisualLabPage } from './pages/VisualLabPage';
import { EcologyPage } from './pages/EcologyPage';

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
        <Routes location={location} key={location.pathname}>
          <Route path="/" element={<LandingPage />} />
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/acoustic" element={<AcousticLabPage />} />
          <Route path="/visual" element={<VisualLabPage />} />
          <Route path="/ecology" element={<EcologyPage />} />
          <Route path="*" element={<LandingPage />} />
        </Routes>
      </AnimatePresence>
    </>
  );
}
