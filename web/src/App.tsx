import React, { useEffect, useState } from 'react';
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

const TABS: { key: TabKey; label: string }[] = [
  { key: 'studio', label: 'Photo studio' },
  { key: 'radar', label: 'Rescue radar' },
  { key: 'guard', label: 'Sponsor guard' },
  { key: 'metrics', label: 'Model & costs' },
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

  const switchTab = (next: TabKey) => {
    setTab(next);
    if (typeof window !== 'undefined') window.scrollTo({ top: 0, behavior: 'auto' });
  };

  return (
    <div className="min-h-screen flex flex-col bg-paper text-ink">
      {/* Quiet single-row header with crisp bottom hairline */}
      <header className="sticky top-0 z-40 bg-paper/95 backdrop-blur-sm border-b border-rule">
        <div className="mx-auto max-w-[1320px] px-5 sm:px-8 h-14 flex items-center justify-between gap-6">
          <div className="flex items-center gap-8 min-w-0">
            <a
              href="#studio"
              onClick={(e) => {
                e.preventDefault();
                switchTab('studio');
              }}
              className="flex items-center gap-2 shrink-0"
            >
              <svg
                width="20"
                height="20"
                viewBox="0 0 20 20"
                fill="none"
                aria-hidden="true"
                className="shrink-0"
              >
                <path d="M2 7V2H7" stroke="#1B4FD8" strokeWidth="2.4" strokeLinecap="square" />
                <path d="M13 2H18V7" stroke="#1B4FD8" strokeWidth="2.4" strokeLinecap="square" />
                <path d="M18 13V18H13" stroke="#1B4FD8" strokeWidth="2.4" strokeLinecap="square" />
                <path d="M7 18H2V13" stroke="#1B4FD8" strokeWidth="2.4" strokeLinecap="square" />
                <circle cx="10" cy="10" r="2.6" fill="#D97706" />
              </svg>
              <span className="font-display text-lg font-extrabold tracking-tight text-ink">
                FurFund
              </span>
            </a>

            <nav className="hidden md:flex items-center gap-6 h-14" aria-label="Primary">
              {TABS.map(({ key, label }) => {
                const active = tab === key;
                return (
                  <button
                    key={key}
                    onClick={() => switchTab(key)}
                    data-testid={`tab-${key}`}
                    className={`relative h-full px-0.5 text-sm font-semibold transition-colors ${
                      active ? 'text-ink' : 'text-muted hover:text-ink'
                    }`}
                  >
                    {label}
                    {active && (
                      <span className="absolute bottom-0 left-0 right-0 h-[2.5px] bg-cobalt" />
                    )}
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-4 shrink-0 text-xs">
            {totalRaisedRm > 0 && (
              <span className="font-semibold text-cobalt tabular">
                Test pledges: RM {totalRaisedRm}
              </span>
            )}
            <span className="text-muted font-medium">Sandbox mode</span>
          </div>
        </div>

        {/* Mobile navigation strip */}
        <nav
          className="md:hidden border-t border-rule px-4 flex items-center gap-5 overflow-x-auto h-11 bg-paper"
          aria-label="Primary mobile"
        >
          {TABS.map(({ key, label }) => {
            const active = tab === key;
            return (
              <button
                key={key}
                onClick={() => setTab(key)}
                className={`relative h-full whitespace-nowrap text-xs font-semibold ${
                  active ? 'text-ink' : 'text-muted'
                }`}
              >
                {label}
                {active && (
                  <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-cobalt" />
                )}
              </button>
            );
          })}
        </nav>
      </header>

      <main className="flex-1 mx-auto w-full max-w-[1320px] px-5 sm:px-8 py-8 sm:py-10">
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

      <footer className="border-t border-rule mt-12">
        <div className="mx-auto max-w-[1320px] px-5 sm:px-8 py-6 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs text-muted">
          <p>
            FurFund for PetFinder.my AI Fur Good. Released under the MIT license.
          </p>
          <p>
            All three models run in your browser using starter datasets only. Test payments never charge a card.
          </p>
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
