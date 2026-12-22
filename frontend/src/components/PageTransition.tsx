import type { ReactNode } from 'react';
import { motion } from 'framer-motion';

interface PageTransitionProps {
  children: ReactNode;
  direction?: 'up' | 'fade' | 'zoom';
}

export function PageTransition({ children, direction = 'up' }: PageTransitionProps) {
  const initial =
    direction === 'zoom'
      ? { opacity: 0, scale: 0.985 }
      : direction === 'fade'
      ? { opacity: 0 }
      : { opacity: 0, y: 18 };

  const animate =
    direction === 'zoom'
      ? { opacity: 1, scale: 1 }
      : direction === 'fade'
      ? { opacity: 1 }
      : { opacity: 1, y: 0 };

  const exit =
    direction === 'zoom'
      ? { opacity: 0, scale: 1.015 }
      : direction === 'fade'
      ? { opacity: 0 }
      : { opacity: 0, y: -12 };

  return (
    <motion.div
      initial={initial}
      animate={animate}
      exit={exit}
      transition={{ duration: 0.38, ease: [0.16, 1, 0.3, 1] }}
      style={{ minHeight: '100vh' }}
    >
      {children}
    </motion.div>
  );
}
