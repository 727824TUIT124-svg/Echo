import { motion, useScroll, useSpring } from 'framer-motion';

export function ScrollProgress() {
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, {
    stiffness: 180,
    damping: 32,
    restDelta: 0.001,
  });

  return (
    <motion.div
      aria-hidden="true"
      style={{
        position: 'fixed',
        top: 0,
        left: 0,
        right: 0,
        height: 2,
        background: 'linear-gradient(90deg, #1b6a48, #4de09d, #f3b562)',
        transformOrigin: '0% 50%',
        scaleX,
        zIndex: 120,
        boxShadow: '0 0 12px rgba(77, 224, 157, 0.7)',
      }}
    />
  );
}
