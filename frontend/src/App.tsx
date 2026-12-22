import React from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { Layout } from './components/Layout';
import { OverviewPage } from './pages/OverviewPage';
import { AnalysisLabPage } from './pages/AnalysisLabPage';
import { AcousticLabPage } from './pages/AcousticLabPage';
import { VisionLabPage } from './pages/VisionLabPage';
import { DiscoveryAtlasPage } from './pages/DiscoveryAtlasPage';
import { UnknownUniversePage } from './pages/UnknownUniversePage';
import { InvestigationsPage } from './pages/InvestigationsPage';
import { SpeciesLibraryPage } from './pages/SpeciesLibraryPage';
import { BenchmarkLabPage } from './pages/BenchmarkLabPage';
import { SettingsPage } from './pages/SettingsPage';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 10_000,
      retry: 1,
    },
  },
});

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/analysis" element={<AnalysisLabPage />} />
            <Route path="/acoustic" element={<AcousticLabPage />} />
            <Route path="/vision" element={<VisionLabPage />} />
            <Route path="/atlas" element={<DiscoveryAtlasPage />} />
            <Route path="/universe" element={<UnknownUniversePage />} />
            <Route path="/investigations" element={<InvestigationsPage />} />
            <Route path="/species" element={<SpeciesLibraryPage />} />
            <Route path="/benchmark" element={<BenchmarkLabPage />} />
            <Route path="/settings" element={<SettingsPage />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  );
}

export default App;
