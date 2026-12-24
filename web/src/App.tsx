import React, { useEffect, useState } from 'react';
import { BarChart3, Camera, PawPrint, Radar, ShieldCheck } from 'lucide-react';
import { FurBoostStudio } from './components/FurBoostStudio';
import { UrgentRescueRadar } from './components/UrgentRescueRadar';
import { AntiAbuseGuard } from './components/AntiAbuseGuard';
import { ValidationEconomics } from './components/ValidationEconomics';
import { SimulatedCheckoutModal } from './components/SimulatedCheckoutModal';
import { loadAdoptionModel } from './ml/adoptionEngine';
import { loadAntiAbuseModel } from './ml/antiAbuseEngine';
import { CompactLgbmModel } from './ml/lgbmEval';
import { DonationIntent, MetricsSummary, SamplePet, StudioSample } from './types';

type TabKey = 'studio' | 'radar' | 'guard' | 'metrics';

const TABS: { key: TabKey; label: string; short: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { key: 'studio', label: 'FurBoost Studio', short: 'Studio', icon: Camera },
  { key: 'radar', label: 'Urgent Rescue Radar', short: 'Radar', icon: Radar },
  { key: 'guard', label: 'Anti-Abuse Guard', short: 'Guard', icon: ShieldCheck },
  { key: 'metrics', label: 'Validation & Costs', short: 'Metrics', icon: BarChart3 },
];

export default function App() {
  const [tab, setTab] = useState<TabKey>('studio');
  const [adoptionModel, setAdoptionModel] = useState<CompactLgbmModel | null>(null);
  const [antiAbuseModel, setAntiAbuseModel] = useState<CompactLgbmModel | null>(null);
  const [samplePets, setSamplePets] = useState<SamplePet[]>([]);
  const [studioSamples, setStudioSamples] = useState<StudioSample[]>([]);
  const [metrics, setMetrics] = useState<MetricsSummary | null>(null);
  const [checkoutIntent, setCheckoutIntent] = useState<DonationIntent | null>(null);
  const [totalRaisedRm, setTotalRaisedRm] = useState<number>(0);

  useEffect(() => {
    loadAdoptionModel().then(setAdoptionModel).catch(console.error);
    loadAntiAbuseModel().then(setAntiAbuseModel).catch(console.error);
    fetch('./samples/sample_pets.json').then((r) => r.json()).then(setSamplePets).catch(console.error);
    fetch('./samples/studio_samples.json').then((r) => r.json()).then(setStudioSamples).catch(console.error);
    fetch('./models/metrics_summary.json').then((r) => r.json()).then(setMetrics).catch(console.error);
  }, []);

  const highestRiskPet = samplePets.length
    ? [...samplePets].sort((a, b) => b.oof_urgency_p4 - a.oof_urgency_p4)[0]
    : null;

  const handleSimulatedSuccess = (amountRm: number, _method: string, intent: DonationIntent) => {
    setTotalRaisedRm((prev) => prev + amountRm + Math.round(amountRm * 0.25));
    intent.onComplete?.(amountRm);
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50">
      {/* Sticky Header */}
      <header className="sticky top-0 z-40 border-b border-slate-200/80 bg-white/95 backdrop-blur-md">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5 shrink-0">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-brand-600 to-brand-800 text-white shadow-sm">
              <PawPrint className="h-5 w-5" />
            </div>
            <div>
              <div className="text-base font-extrabold leading-none text-slate-900">FurFund AI</div>
              <div className="text-[10px] font-semibold text-brand-700 mt-0.5">Zero-Server Rescue Fundraising</div>
            </div>
          </div>

          <nav className="hidden md:flex items-center gap-1 rounded-xl bg-slate-100 p-1">
            {TABS.map(({ key, label, icon: Icon }) => (
              <button
                key={key}
                onClick={() => setTab(key)}
                data-testid={`tab-${key}`}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-bold transition ${
                  tab === key
                    ? 'bg-white text-brand-800 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            ))}
          </nav>

          <div className="flex items-center gap-2 shrink-0">
            {totalRaisedRm > 0 && (
              <span className="hidden sm:inline-flex items-center rounded-full bg-brand-50 border border-brand-200 px-3 py-1 text-xs font-bold text-brand-800">
                Session Pledged: RM {totalRaisedRm}
              </span>
            )}
            <span className="rounded-full bg-amber-100 px-2.5 py-1 text-[10px] font-bold text-amber-800">
              DEMO • SIMULATED PAYMENTS
            </span>
          </div>
        </div>

        {/* Mobile tab strip */}
        <div className="md:hidden border-t border-slate-100 px-2 py-1.5 flex justify-around bg-white">
          {TABS.map(({ key, short, icon: Icon }) => (
            <button
              key={key}
              onClick={() => setTab(key)}
              className={`flex flex-col items-center gap-0.5 rounded-lg px-3 py-1 text-[10px] font-bold ${
                tab === key ? 'text-brand-700 bg-brand-50' : 'text-slate-500'
              }`}
            >
              <Icon className="h-4 w-4" />
              {short}
            </button>
          ))}
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 mx-auto w-full max-w-7xl px-4 sm:px-6 py-6">
        {tab === 'studio' && (
          <FurBoostStudio
            studioSamples={studioSamples}
            pairedRescue={highestRiskPet}
            onRequestCheckout={setCheckoutIntent}
          />
        )}
        {tab === 'radar' && (
          <UrgentRescueRadar
            model={adoptionModel}
            samplePets={samplePets}
            onRequestCheckout={setCheckoutIntent}
          />
        )}
        {tab === 'guard' && <AntiAbuseGuard model={antiAbuseModel} metrics={metrics} />}
        {tab === 'metrics' && <ValidationEconomics metrics={metrics} />}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white mt-10">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 py-5 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-500">
          <div>
            <strong>FurFund AI</strong> · Built for <em>PetFinder.my - AI Fur Good</em> (Kaggle Research Hackathon) · MIT Open-Source License
          </div>
          <div>
            100% browser-native inference (ONNX Runtime Web + TS LightGBM) · Starter datasets only · Zero live PetFinder.my scraping
          </div>
        </div>
      </footer>

      <SimulatedCheckoutModal
        intent={checkoutIntent}
        onClose={() => setCheckoutIntent(null)}
        onSimulatedSuccess={handleSimulatedSuccess}
      />
    </div>
  );
}
