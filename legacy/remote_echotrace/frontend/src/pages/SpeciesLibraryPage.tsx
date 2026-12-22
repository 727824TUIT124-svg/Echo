import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { BookOpen, Plus, Search, ShieldAlert } from 'lucide-react';
import { api } from '../api/client';

export const SpeciesLibraryPage: React.FC = () => {
  const qc = useQueryClient();
  const [search, setSearch] = useState('');
  const [tab, setTab] = useState<'species' | 'negative'>('species');
  const [showAdd, setShowAdd] = useState(false);
  const [form, setForm] = useState({ name: '', scientific_name: '', taxonomy: '', modality: 'audio', habitat: '', source_attribution: '' });

  const { data: species = [] } = useQuery({ queryKey: ['species'], queryFn: api.species });
  const { data: negEvidence = [] } = useQuery({ queryKey: ['negativeEvidence'], queryFn: api.negativeEvidence });

  const addMutation = useMutation({
    mutationFn: () => api.addSpeciesReference(form),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['species'] });
      setShowAdd(false);
      setForm({ name: '', scientific_name: '', taxonomy: '', modality: 'audio', habitat: '', source_attribution: '' });
    },
  });

  const filteredSpecies = species.filter(
    (s: any) =>
      s.name.toLowerCase().includes(search.toLowerCase()) ||
      (s.scientific_name || '').toLowerCase().includes(search.toLowerCase()) ||
      (s.habitat || '').toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-[#24312C] bg-[#101715] p-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <button
            onClick={() => setTab('species')}
            className={`px-3 py-1.5 rounded text-xs font-medium flex items-center gap-1.5 cursor-pointer ${
              tab === 'species' ? 'bg-[#34D399] text-[#080C0B]' : 'bg-[#0B100F] text-[#93A49C]'
            }`}
          >
            <BookOpen className="w-3.5 h-3.5" />
            Reference Species ({species.length})
          </button>
          <button
            onClick={() => setTab('negative')}
            className={`px-3 py-1.5 rounded text-xs font-medium flex items-center gap-1.5 cursor-pointer ${
              tab === 'negative' ? 'bg-[#22D3EE] text-[#080C0B]' : 'bg-[#0B100F] text-[#93A49C]'
            }`}
          >
            <ShieldAlert className="w-3.5 h-3.5" />
            Negative Evidence Memory ({negEvidence.length})
          </button>
        </div>

        <div className="flex items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-[#93A49C] absolute left-2.5 top-2" />
            <input
              placeholder="Search species or habitat..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="pl-8 pr-3 py-1.5 rounded bg-[#0B100F] border border-[#24312C] text-xs text-[#F3F7F5]"
            />
          </div>
          <button
            onClick={() => setShowAdd((s) => !s)}
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded bg-[#151E1B] border border-[#34D399]/50 text-[#34D399] text-xs font-medium cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" />
            Add Reference
          </button>
        </div>
      </div>

      {showAdd && (
        <div className="rounded-lg border border-[#34D399]/40 bg-[#101715] p-4 space-y-3">
          <div className="text-xs font-semibold text-[#34D399]">Add Expert-Verified Reference</div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
            <input placeholder="Common / Category Name *" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C]" />
            <input placeholder="Scientific Name (verified source)" value={form.scientific_name} onChange={(e) => setForm({ ...form, scientific_name: e.target.value })} className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C]" />
            <input placeholder="Taxonomy" value={form.taxonomy} onChange={(e) => setForm({ ...form, taxonomy: e.target.value })} className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C]" />
            <select value={form.modality} onChange={(e) => setForm({ ...form, modality: e.target.value })} className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C]">
              <option value="audio">Audio</option>
              <option value="image">Image</option>
              <option value="multimodal">Multimodal</option>
            </select>
            <input placeholder="Habitat" value={form.habitat} onChange={(e) => setForm({ ...form, habitat: e.target.value })} className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C]" />
            <input placeholder="Source Attribution" value={form.source_attribution} onChange={(e) => setForm({ ...form, source_attribution: e.target.value })} className="px-2.5 py-1.5 rounded bg-[#0B100F] border border-[#24312C]" />
          </div>
          <button
            onClick={() => addMutation.mutate()}
            disabled={!form.name || addMutation.isPending}
            className="px-4 py-1.5 rounded bg-[#34D399] text-[#080C0B] text-xs font-semibold cursor-pointer"
          >
            Save Reference
          </button>
        </div>
      )}

      {tab === 'species' ? (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {filteredSpecies.map((s: any) => (
            <div key={s.id} className="rounded-lg border border-[#24312C] bg-[#101715] p-4 space-y-2">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-sm font-semibold text-[#F3F7F5] capitalize">{s.name}</div>
                  <div className="text-xs italic text-[#93A49C]">{s.scientific_name || 'No scientific name assigned'}</div>
                </div>
                <span className="px-2 py-0.5 rounded text-[10px] font-mono uppercase bg-[#0B100F] border border-[#24312C] text-[#22D3EE]">
                  {s.modality}
                </span>
              </div>
              <div className="text-[11px] text-[#93A49C]">{s.taxonomy || '—'}</div>
              <div className="pt-2 border-t border-[#24312C] flex items-center justify-between text-[11px]">
                <span className="text-[#93A49C]">Habitat: {s.habitat || 'Unspecified'}</span>
                <span className="font-mono text-[#34D399]">{s.verified_count} verified</span>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="rounded-lg border border-[#24312C] bg-[#101715] p-4">
          {negEvidence.length === 0 ? (
            <div className="py-12 text-center text-xs text-[#93A49C]">
              No custom negative evidence recorded yet. Promote false alarms from Investigations to build Negative Evidence Memory.
            </div>
          ) : (
            <div className="space-y-2">
              {negEvidence.map((n: any) => (
                <div key={n.id} className="p-3 rounded bg-[#0B100F] border border-[#24312C] flex items-center justify-between text-xs">
                  <div>
                    <span className="font-semibold text-[#22D3EE]">{n.label}</span>
                    <span className="ml-2 text-[#93A49C]">{n.category} · {n.modality}</span>
                    {n.notes && <div className="text-[11px] text-[#93A49C] mt-0.5">{n.notes}</div>}
                  </div>
                  <span className="font-mono text-[11px] text-[#93A49C]">{n.created_at?.slice(0, 10)}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
