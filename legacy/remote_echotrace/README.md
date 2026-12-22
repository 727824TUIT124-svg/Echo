# Preserved Remote EchoTrace Prototype (`fe92d3d`)

This directory preserves the parallel FastAPI + SQLite + Plotly/Leaflet/Recharts EchoTrace implementation committed on `origin/main` (`fe92d3d`, author `Arfan2803`) during the unrelated-histories merge with the active Starlette + Phase 1–5.1 + Ghost Population + Adaption AI repository.

Why archived here instead of merged into active `backend/` / `frontend/`?
- Active `backend/schemas/` and `backend/services/` are Python package directories, which collide with the remote prototype's `backend/schemas.py` and `backend/services.py` modules.
- Active `frontend/package.json` uses Framer Motion + GSAP + Lenis without Plotly/Leaflet/Recharts/TanStack Query; placing remote TSX pages directly in `frontend/src/` would break `tsc -b && vite build`.

All original remote files—including `node_modules`, `dist`, `backend_data/`, and `backup_starter/`—remain permanently accessible in Git commit `fe92d3d` (and local backup branch `backup/remote-main-fe92d3d`).
