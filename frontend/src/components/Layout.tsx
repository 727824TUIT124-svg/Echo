import React, { useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  LayoutDashboard,
  FlaskConical,
  AudioWaveform,
  ScanEye,
  MapPin,
  Orbit,
  FolderSearch,
  BookOpen,
  Gauge,
  Settings,
  PanelLeftClose,
  PanelLeftOpen,
  Upload,
} from 'lucide-react';
import { EchoTraceLogo } from './EchoTraceLogo';
import { api } from '../api/client';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard },
  { to: '/analysis', label: 'Analysis Lab', icon: FlaskConical },
  { to: '/acoustic', label: 'Acoustic Lab', icon: AudioWaveform },
  { to: '/vision', label: 'Vision Lab', icon: ScanEye },
  { to: '/atlas', label: 'Discovery Atlas', icon: MapPin },
  { to: '/universe', label: 'Unknown Universe', icon: Orbit },
  { to: '/investigations', label: 'Investigations', icon: FolderSearch },
  { to: '/species', label: 'Species Library', icon: BookOpen },
  { to: '/benchmark', label: 'Benchmark Lab', icon: Gauge },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export const Layout: React.FC = () => {
  const [collapsed, setCollapsed] = useState(false);
  const location = useLocation();
  const { data: health } = useQuery({ queryKey: ['health'], queryFn: api.health, refetchInterval: 15000 });
  const { data: modelStatus } = useQuery({ queryKey: ['modelsStatus'], queryFn: api.modelsStatus });

  const currentNav = NAV_ITEMS.find((n) => n.to === location.pathname) || NAV_ITEMS[0];
  const encodersReady =
    modelStatus?.encoders?.audio?.cached_locally && modelStatus?.encoders?.image?.cached_locally;

  return (
    <div className="min-h-screen flex bg-[#080C0B] text-[#F3F7F5]">
      {/* Collapsible Left Navigation */}
      <aside
        className={`${
          collapsed ? 'w-16' : 'w-60'
        } shrink-0 bg-[#0B100F] border-r border-[#24312C] flex flex-col transition-all duration-200`}
      >
        <div className="h-14 px-3.5 flex items-center justify-between border-b border-[#24312C]">
          <div className="flex items-center gap-2.5 overflow-hidden">
            <EchoTraceLogo className="w-7 h-7 shrink-0" />
            {!collapsed && (
              <div className="leading-tight">
                <div className="text-sm font-semibold tracking-tight text-[#F3F7F5]">EchoTrace</div>
                <div className="text-[10px] font-mono text-[#93A49C] uppercase tracking-wider">
                  Biodiversity AI
                </div>
              </div>
            )}
          </div>
          <button
            onClick={() => setCollapsed((c) => !c)}
            className="p-1.5 rounded text-[#93A49C] hover:text-[#F3F7F5] hover:bg-[#151E1B] transition-colors"
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {collapsed ? <PanelLeftOpen className="w-4 h-4" /> : <PanelLeftClose className="w-4 h-4" />}
          </button>
        </div>

        <nav className="flex-1 py-3 px-2 space-y-0.5 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                className={({ isActive }) =>
                  `flex items-center gap-2.5 px-2.5 py-2 rounded-md text-[13px] font-medium transition-colors ${
                    isActive
                      ? 'bg-[#151E1B] text-[#34D399] border border-[#24312C]'
                      : 'text-[#93A49C] hover:text-[#F3F7F5] hover:bg-[#101715] border border-transparent'
                  }`
                }
                title={collapsed ? item.label : undefined}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {!collapsed && <span className="truncate">{item.label}</span>}
              </NavLink>
            );
          })}
        </nav>

        {!collapsed && (
          <div className="p-3 border-t border-[#24312C] text-[11px] text-[#93A49C] space-y-1">
            <div className="flex items-center justify-between">
              <span>API Status</span>
              <span className="flex items-center gap-1.5 font-mono text-[#34D399]">
                <span className="w-1.5 h-1.5 rounded-full bg-[#34D399]" />
                {health?.status === 'ok' ? 'ONLINE' : 'SYNCING'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span>ONNX Encoders</span>
              <span className={`font-mono ${encodersReady ? 'text-[#34D399]' : 'text-[#FBBF24]'}`}>
                {encodersReady ? 'CACHED' : 'ON-DEMAND'}
              </span>
            </div>
            <div className="pt-1 text-[10px] text-[#93A49C]/70 italic">
              Every unknown deserves an investigation.
            </div>
          </div>
        )}
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Compact Top Bar */}
        <header className="h-14 px-6 border-b border-[#24312C] bg-[#0B100F]/70 flex items-center justify-between shrink-0">
          <div className="flex items-center gap-3">
            <h1 className="text-sm font-semibold text-[#F3F7F5]">{currentNav.label}</h1>
            <span className="text-xs text-[#24312C]">|</span>
            <span className="text-xs font-mono text-[#93A49C]">
              {health ? `${health.observations_count} observations · ${health.investigations_count} cases` : 'Loading telemetry...'}
            </span>
          </div>
          <div className="flex items-center gap-3">
            <NavLink
              to="/analysis"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#34D399] text-[#080C0B] text-xs font-semibold hover:bg-[#34D399]/90 transition-colors"
            >
              <Upload className="w-3.5 h-3.5" />
              Import Observations
            </NavLink>
          </div>
        </header>

        <main className="flex-1 p-6 overflow-y-auto">
          <Outlet />
        </main>
      </div>
    </div>
  );
};
