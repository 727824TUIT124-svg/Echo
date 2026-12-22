import { useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Activity,
  AudioWaveform,
  Camera,
  ChevronLeft,
  ChevronRight,
  Compass,
  Menu,
  Network,
  X,
} from 'lucide-react';
import { EchoTraceLogo } from './EchoTraceLogo';

const NAV_ITEMS = [
  { to: '/dashboard', label: 'Overview', icon: Activity },
  { to: '/acoustic', label: 'Acoustic Lab', icon: AudioWaveform },
  { to: '/visual', label: 'Visual Lab', icon: Camera },
  { to: '/ecology', label: 'Unknowns', icon: Network },
  { to: '/', label: 'Story Mode', icon: Compass },
];

export function Sidebar() {
  const { pathname } = useLocation();
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  const renderLinks = (isMobile = false) => (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem', marginTop: '1.75rem' }}>
      {NAV_ITEMS.map(({ to, label, icon: Icon }) => {
        const active = pathname === to;
        return (
          <Link
            key={to}
            to={to}
            onClick={() => isMobile && setMobileOpen(false)}
            style={{
              position: 'relative',
              display: 'flex',
              alignItems: 'center',
              gap: '0.85rem',
              padding: collapsed && !isMobile ? '0.8rem' : '0.78rem 0.95rem',
              justifyContent: collapsed && !isMobile ? 'center' : 'flex-start',
              borderRadius: 12,
              textDecoration: 'none',
              color: active ? '#eef6f1' : '#89a598',
              fontSize: '0.87rem',
              fontWeight: active ? 500 : 400,
              overflow: 'hidden',
              transition: 'color 0.2s ease',
            }}
          >
            {active && (
              <motion.span
                layoutId={isMobile ? 'mobile-nav-pill' : 'sidebar-nav-pill'}
                transition={{ type: 'spring', stiffness: 360, damping: 30 }}
                style={{
                  position: 'absolute',
                  inset: 0,
                  borderRadius: 12,
                  background: 'rgba(77, 224, 157, 0.13)',
                  border: '1px solid rgba(77, 224, 157, 0.28)',
                  zIndex: 0,
                }}
              />
            )}
            <Icon size={17} style={{ position: 'relative', zIndex: 1, color: active ? '#6ef0b4' : 'currentColor', flexShrink: 0 }} />
            {(!collapsed || isMobile) && (
              <span style={{ position: 'relative', zIndex: 1, whiteSpace: 'nowrap' }}>{label}</span>
            )}
          </Link>
        );
      })}
    </div>
  );

  return (
    <>
      {/* Desktop sidebar */}
      <motion.aside
        animate={{ width: collapsed ? 76 : 244 }}
        transition={{ duration: 0.32, ease: [0.16, 1, 0.3, 1] }}
        className="desktop-sidebar"
        style={{
          position: 'sticky',
          top: 0,
          height: '100vh',
          flexShrink: 0,
          background: 'rgba(5, 13, 10, 0.92)',
          borderRight: '1px solid rgba(114, 224, 173, 0.12)',
          padding: '1.25rem 0.85rem',
          display: 'flex',
          flexDirection: 'column',
          zIndex: 50,
          backdropFilter: 'blur(16px)',
        }}
      >
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: collapsed ? 'center' : 'space-between',
            padding: '0 0.2rem',
          }}
        >
          <Link
            to="/"
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '0.65rem',
              textDecoration: 'none',
              color: '#eef6f1',
              overflow: 'hidden',
            }}
          >
            <EchoTraceLogo size={30} animated />
            {!collapsed && (
              <div>
                <div style={{ fontSize: '0.9rem', letterSpacing: '0.18em', fontWeight: 600, textTransform: 'uppercase' }}>
                  EchoTrace
                </div>
                <div className="mono-label" style={{ fontSize: '0.58rem', marginTop: 1 }}>
                  Research Facility
                </div>
              </div>
            )}
          </Link>
        </div>

        {renderLinks(false)}

        <div style={{ marginTop: 'auto', display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
          {!collapsed && (
            <div
              className="glass-panel"
              style={{
                padding: '0.8rem',
                borderRadius: 12,
                fontSize: '0.72rem',
                color: '#89a598',
                lineHeight: 1.45,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
                <span
                  style={{
                    width: 6,
                    height: 6,
                    borderRadius: '50%',
                    background: '#4de09d',
                    boxShadow: '0 0 8px #4de09d',
                  }}
                />
                <span className="mono-label" style={{ color: '#9bf0c6' }}>
                  Local Inference
                </span>
              </div>
              Exploratory baseline. Low confidence flags review, not confirmed discovery.
            </div>
          )}

          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 6,
              padding: '0.58rem',
              borderRadius: 10,
              border: '1px solid rgba(114, 224, 173, 0.14)',
              background: 'rgba(11, 24, 19, 0.6)',
              color: '#9bb5a9',
              cursor: 'pointer',
              fontSize: '0.72rem',
            }}
          >
            {collapsed ? <ChevronRight size={15} /> : <ChevronLeft size={15} />}
            {!collapsed && <span className="mono-label">Collapse</span>}
          </button>
        </div>
      </motion.aside>

      {/* Mobile header */}
      <div
        className="mobile-header"
        style={{
          position: 'fixed',
          top: 0,
          left: 0,
          right: 0,
          height: 58,
          zIndex: 80,
          background: 'rgba(4, 11, 9, 0.9)',
          borderBottom: '1px solid rgba(114, 224, 173, 0.14)',
          backdropFilter: 'blur(12px)',
          padding: '0 1rem',
          display: 'none',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        <Link to="/" style={{ display: 'flex', alignItems: 'center', gap: 8, textDecoration: 'none', color: '#eef6f1' }}>
          <EchoTraceLogo size={26} />
          <span style={{ letterSpacing: '0.18em', fontWeight: 600, fontSize: '0.86rem', textTransform: 'uppercase' }}>
            EchoTrace
          </span>
        </Link>
        <button
          type="button"
          onClick={() => setMobileOpen(true)}
          aria-label="Open menu"
          style={{
            background: 'transparent',
            border: '1px solid rgba(114, 224, 173, 0.2)',
            borderRadius: 8,
            color: '#eef6f1',
            padding: 6,
            display: 'grid',
            placeItems: 'center',
          }}
        >
          <Menu size={18} />
        </button>
      </div>

      <AnimatePresence>
        {mobileOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            style={{
              position: 'fixed',
              inset: 0,
              zIndex: 150,
              background: 'rgba(2, 5, 4, 0.82)',
              backdropFilter: 'blur(10px)',
            }}
            onClick={() => setMobileOpen(false)}
          >
            <motion.div
              initial={{ x: -280 }}
              animate={{ x: 0 }}
              exit={{ x: -280 }}
              transition={{ duration: 0.3, ease: [0.16, 1, 0.3, 1] }}
              onClick={(e) => e.stopPropagation()}
              style={{
                width: 264,
                height: '100%',
                background: '#050d0a',
                borderRight: '1px solid rgba(114, 224, 173, 0.16)',
                padding: '1.2rem 1rem',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <span style={{ letterSpacing: '0.2em', fontWeight: 600, textTransform: 'uppercase' }}>EchoTrace</span>
                <button
                  type="button"
                  onClick={() => setMobileOpen(false)}
                  aria-label="Close menu"
                  style={{ background: 'transparent', border: 'none', color: '#9bb5a9', padding: 4 }}
                >
                  <X size={20} />
                </button>
              </div>
              {renderLinks(true)}
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      <style>{`
        @media (max-width: 960px) {
          .desktop-sidebar { display: none !important; }
          .mobile-header { display: flex !important; }
        }
      `}</style>
    </>
  );
}
