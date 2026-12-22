import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight } from 'lucide-react';
import { EchoTraceLogo } from './EchoTraceLogo';
import { MagneticButton } from './MagneticButton';

export function Navbar() {
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 48);
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  return (
    <header
      style={{
        position: 'fixed',
        top: 0,
        left: 0,
        right: 0,
        zIndex: 90,
        padding: scrolled ? '0.8rem 2rem' : '1.35rem 2rem',
        background: scrolled ? 'rgba(3, 8, 6, 0.78)' : 'transparent',
        backdropFilter: scrolled ? 'blur(14px)' : 'none',
        borderBottom: scrolled ? '1px solid rgba(114, 224, 173, 0.14)' : '1px solid transparent',
        transition: 'all 0.35s cubic-bezier(0.16, 1, 0.3, 1)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: '1rem',
      }}
    >
      <Link
        to="/"
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: '0.7rem',
          textDecoration: 'none',
          color: '#eef6f1',
        }}
      >
        <EchoTraceLogo size={30} animated={scrolled} />
        <span style={{ fontSize: '0.96rem', letterSpacing: '0.22em', fontWeight: 600, textTransform: 'uppercase' }}>
          EchoTrace
        </span>
      </Link>

      <nav
        aria-label="Primary"
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '1.5rem',
        }}
      >
        <a
          href="#layers"
          className="mono-label"
          style={{ textDecoration: 'none', color: '#c7ddd3' }}
        >
          Intelligence
        </a>
        <a
          href="#unknown"
          className="mono-label"
          style={{ textDecoration: 'none', color: '#c7ddd3' }}
        >
          Unknowns
        </a>
        <MagneticButton strength={0.22}>
          <Link to="/dashboard" className="btn-ghost" style={{ padding: '0.55rem 1.05rem', fontSize: '0.72rem' }}>
            Dashboard
            <ArrowUpRight size={14} />
          </Link>
        </MagneticButton>
      </nav>
    </header>
  );
}
