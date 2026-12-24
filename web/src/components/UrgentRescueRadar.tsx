import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  Code2,
  Copy,
  Check,
  Heart,
  ShieldAlert,
  Sliders,
  Sparkles,
} from 'lucide-react';
import {
  PetProfileInput,
  predictAdoptionUrgency,
} from '../ml/adoptionEngine';
import { CompactLgbmModel } from '../ml/lgbmEval';
import { DonationIntent, SamplePet } from '../types';

interface Props {
  model: CompactLgbmModel | null;
  samplePets: SamplePet[];
  onRequestCheckout: (intent: DonationIntent) => void;
}

const DEFAULT_PET: PetProfileInput = {
  Type: 1,
  Age: 18,
  Breed1: 307,
  Breed2: 0,
  Gender: 2,
  Color1: 1,
  Color2: 0,
  Color3: 0,
  MaturitySize: 2,
  FurLength: 1,
  Vaccinated: 2,
  Dewormed: 2,
  Sterilized: 2,
  Health: 1,
  Quantity: 1,
  Fee: 0,
  State: 41326,
  VideoAmt: 0,
  PhotoAmt: 2,
  Description: 'Sweet rescued mixed dog looking for a loving forever home.',
};

const SPEED_LABELS = ['Same day', '1–7 days', '8–30 days', '31–90 days', '>100 days'];

export const UrgentRescueRadar: React.FC<Props> = ({ model, samplePets, onRequestCheckout }) => {
  const [form, setForm] = useState<PetProfileInput>(DEFAULT_PET);
  const [selectedWidgetPet, setSelectedWidgetPet] = useState<SamplePet | null>(null);
  const [copiedSnippet, setCopiedSnippet] = useState(false);

  const scoredPets = useMemo(() => {
    if (!model) return [];
    return samplePets
      .map((sp) => ({
        pet: sp,
        pred: predictAdoptionUrgency(model, sp.features),
      }))
      .sort((a, b) => b.pred.urgencyPct - a.pred.urgencyPct);
  }, [model, samplePets]);

  const activeWidget = selectedWidgetPet
    ? {
        pet: selectedWidgetPet,
        pred: model ? predictAdoptionUrgency(model, selectedWidgetPet.features) : null,
      }
    : scoredPets[0] ?? null;

  const livePred = useMemo(() => {
    if (!model) return null;
    return predictAdoptionUrgency(model, form);
  }, [model, form]);

  const tierBadge = (tier: string) => {
    switch (tier) {
      case 'CRITICAL':
        return 'bg-red-100 text-red-800 border-red-200';
      case 'HIGH':
        return 'bg-warm-100 text-warm-700 border-warm-200';
      case 'MODERATE':
        return 'bg-amber-100 text-amber-800 border-amber-200';
      default:
        return 'bg-brand-100 text-brand-800 border-brand-200';
    }
  };

  const embedSnippet = `<!-- FurFund AI Embeddable Widget (Zero-Server Static CDN) -->
<div id="furfund-widget" data-pet-id="${activeWidget?.pet.id ?? 'sample'}" data-theme="teal"></div>
<script src="https://cdn.example.org/furfund-widget.min.js" defer></script>`;

  const handleCopy = () => {
    navigator.clipboard?.writeText(embedSnippet).catch(() => undefined);
    setCopiedSnippet(true);
    setTimeout(() => setCopiedSnippet(false), 1800);
  };

  const breedOptions = model?.breed_options ?? [
    { id: 307, label: 'Mixed Breed (Dog)' },
    { id: 266, label: 'Domestic Short Hair (Cat)' },
  ];
  const stateOptions = model?.state_options ?? [
    { id: 41326, label: 'Selangor' },
    { id: 41401, label: 'Kuala Lumpur' },
    { id: 41327, label: 'Penang' },
  ];

  return (
    <div className="space-y-6">
      <div className="card p-5 bg-gradient-to-r from-warm-50 via-white to-brand-50 border-warm-200/70">
        <div className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-warm-700">
          <ShieldAlert className="h-3.5 w-3.5" /> RescuerID GroupKFold Validated • Pure-TS LightGBM
        </div>
        <h2 className="mt-1 text-2xl font-extrabold text-slate-900">Urgent Rescue Radar &amp; Embeddable Widget</h2>
        <p className="mt-1 max-w-3xl text-sm text-slate-600">
          Spot pets most at risk of staying unadopted beyond 100 days, auto-calculate transparent MYR/USD care-cost
          goals, and embed a lightweight micro-sponsorship card directly onto shelter listings.
        </p>
      </div>

      {/* Fresh Pet Evaluator */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 card p-5">
          <h3 className="text-base font-bold text-slate-900 flex items-center gap-2 mb-4">
            <Sliders className="h-4 w-4 text-brand-700" /> Evaluate Any Fresh Pet Profile (Live Inference)
          </h3>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3.5">
            <div>
              <label className="label-text">Species</label>
              <select
                className="input-field"
                value={form.Type}
                onChange={(e) => setForm({ ...form, Type: Number(e.target.value) })}
              >
                <option value={1}>Dog</option>
                <option value={2}>Cat</option>
              </select>
            </div>
            <div>
              <label className="label-text">Age (months)</label>
              <input
                type="number"
                min={0}
                max={240}
                className="input-field"
                data-testid="input-pet-age"
                value={form.Age}
                onChange={(e) => setForm({ ...form, Age: Number(e.target.value) })}
              />
            </div>
            <div>
              <label className="label-text">Health Status</label>
              <select
                className="input-field"
                data-testid="select-pet-health"
                value={form.Health}
                onChange={(e) => setForm({ ...form, Health: Number(e.target.value) })}
              >
                <option value={1}>Healthy</option>
                <option value={2}>Minor Injury</option>
                <option value={3}>Serious Injury</option>
              </select>
            </div>
            <div>
              <label className="label-text">Vaccinated</label>
              <select
                className="input-field"
                data-testid="select-pet-vaccinated"
                value={form.Vaccinated}
                onChange={(e) => setForm({ ...form, Vaccinated: Number(e.target.value) })}
              >
                <option value={1}>Yes</option>
                <option value={2}>No</option>
                <option value={3}>Not Sure</option>
              </select>
            </div>
            <div>
              <label className="label-text">Sterilized</label>
              <select
                className="input-field"
                value={form.Sterilized}
                onChange={(e) => setForm({ ...form, Sterilized: Number(e.target.value) })}
              >
                <option value={1}>Yes</option>
                <option value={2}>No</option>
                <option value={3}>Not Sure</option>
              </select>
            </div>
            <div>
              <label className="label-text">Dewormed</label>
              <select
                className="input-field"
                value={form.Dewormed}
                onChange={(e) => setForm({ ...form, Dewormed: Number(e.target.value) })}
              >
                <option value={1}>Yes</option>
                <option value={2}>No</option>
                <option value={3}>Not Sure</option>
              </select>
            </div>
            <div>
              <label className="label-text">Primary Breed</label>
              <select
                className="input-field"
                value={form.Breed1}
                onChange={(e) => setForm({ ...form, Breed1: Number(e.target.value) })}
              >
                {breedOptions.slice(0, 15).map((b) => (
                  <option key={b.id} value={b.id}>
                    {b.label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="label-text">Malaysian State</label>
              <select
                className="input-field"
                value={form.State}
                onChange={(e) => setForm({ ...form, State: Number(e.target.value) })}
              >
                {stateOptions.map((st) => (
                  <option key={st.id} value={st.id}>
                    {st.label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="label-text">Photos Uploaded</label>
              <input
                type="number"
                min={0}
                max={30}
                className="input-field"
                value={form.PhotoAmt}
                onChange={(e) => setForm({ ...form, PhotoAmt: Number(e.target.value) })}
              />
            </div>
          </div>

          <div className="mt-3.5 grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div>
              <label className="label-text">Coat Color</label>
              <select
                className="input-field"
                value={form.Color1}
                onChange={(e) => setForm({ ...form, Color1: Number(e.target.value) })}
              >
                <option value={1}>Black</option>
                <option value={2}>Brown</option>
                <option value={3}>Golden</option>
                <option value={5}>Cream</option>
                <option value={7}>White</option>
              </select>
            </div>
            <div>
              <label className="label-text">Adult Size</label>
              <select
                className="input-field"
                value={form.MaturitySize}
                onChange={(e) => setForm({ ...form, MaturitySize: Number(e.target.value) })}
              >
                <option value={1}>Small</option>
                <option value={2}>Medium</option>
                <option value={3}>Large</option>
              </select>
            </div>
            <div>
              <label className="label-text">Fee (MYR)</label>
              <input
                type="number"
                min={0}
                max={2000}
                className="input-field"
                value={form.Fee}
                onChange={(e) => setForm({ ...form, Fee: Number(e.target.value) })}
              />
            </div>
            <div>
              <label className="label-text">Quantity</label>
              <input
                type="number"
                min={1}
                max={20}
                className="input-field"
                value={form.Quantity}
                onChange={(e) => setForm({ ...form, Quantity: Number(e.target.value) })}
              />
            </div>
          </div>

          <div className="mt-3.5">
            <label className="label-text">Listing Bio Description</label>
            <textarea
              rows={2}
              className="input-field"
              value={form.Description}
              onChange={(e) => setForm({ ...form, Description: e.target.value })}
              placeholder="Write a short bio — medical, urgent, friendly, or shy keywords update the model live."
            />
          </div>
        </div>

        {/* Live Output Panel */}
        <div className="lg:col-span-5 card p-5 flex flex-col justify-between">
          {livePred ? (
            <div className="space-y-4">
              <div className="flex items-start justify-between">
                <div>
                  <span className={`inline-block rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${tierBadge(livePred.riskTier)}`}>
                    {livePred.riskTier} URGENCY
                  </span>
                  <div className="mt-2 flex items-baseline gap-2">
                    <span className="text-4xl font-extrabold text-slate-900" data-testid="live-urgency-pct">
                      {livePred.urgencyPct.toFixed(1)}%
                    </span>
                    <span className="text-xs font-medium text-slate-500">risk of &gt;100d unadopted</span>
                  </div>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Est. shelter stay: <strong>{livePred.expectedDays} days</strong> · Slow (&gt;30d): <strong>{livePred.slowPct}%</strong>
                  </p>
                </div>
                <div className="text-right rounded-xl bg-brand-50 border border-brand-200 px-3 py-2">
                  <div className="text-[10px] font-bold uppercase text-brand-700">Suggested Goal</div>
                  <div className="text-xl font-extrabold text-brand-900" data-testid="live-care-goal">
                    RM {livePred.careCost.totalMyr}
                  </div>
                  <div className="text-[10px] text-brand-700">≈ ${livePred.careCost.totalUsd} USD</div>
                </div>
              </div>

              {/* 5-class probability distribution */}
              <div>
                <div className="label-text mb-1.5">Calibrated Adoption-Speed Probabilities</div>
                <div className="space-y-1.5">
                  {livePred.probs.map((pr, idx) => (
                    <div key={idx} className="flex items-center gap-2 text-xs">
                      <span className="w-16 text-slate-500 shrink-0">{SPEED_LABELS[idx]}</span>
                      <div className="flex-1 h-2.5 rounded-full bg-slate-100 overflow-hidden">
                        <div
                          className={`h-full rounded-full ${
                            idx === 4 ? 'bg-red-500' : idx === 3 ? 'bg-warm-500' : 'bg-brand-600'
                          }`}
                          style={{ width: `${Math.max(2, Math.round(pr * 100))}%` }}
                        />
                      </div>
                      <span className="w-10 text-right font-semibold text-slate-700">{Math.round(pr * 100)}%</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Itemized care cost */}
              <div className="rounded-xl bg-slate-50 border border-slate-200 p-3 text-xs space-y-1">
                <div className="font-bold text-slate-800 mb-1">Transparent Care-Cost Formula (MYR)</div>
                <div className="flex justify-between">
                  <span>Food &amp; boarding (capped 120d @ RM {livePred.careCost.dailyRateMyr}/d)</span>
                  <span className="font-semibold">RM {livePred.careCost.foodBoardingMyr}</span>
                </div>
                {livePred.careCost.vaccinationMyr > 0 && (
                  <div className="flex justify-between"><span>Vaccination</span><span className="font-semibold">RM {livePred.careCost.vaccinationMyr}</span></div>
                )}
                {livePred.careCost.dewormingMyr > 0 && (
                  <div className="flex justify-between"><span>Deworming</span><span className="font-semibold">RM {livePred.careCost.dewormingMyr}</span></div>
                )}
                {livePred.careCost.sterilizationMyr > 0 && (
                  <div className="flex justify-between"><span>Spay / Neuter</span><span className="font-semibold">RM {livePred.careCost.sterilizationMyr}</span></div>
                )}
                {livePred.careCost.vetBufferMyr > 0 && (
                  <div className="flex justify-between text-red-700 font-semibold"><span>Medical vet buffer</span><span>RM {livePred.careCost.vetBufferMyr}</span></div>
                )}
              </div>

              {/* Top risk factors */}
              <div>
                <div className="label-text mb-1.5">Top Model Attribution Factors</div>
                <div className="flex flex-wrap gap-1.5">
                  {livePred.topFactors.map((f, i) => (
                    <span
                      key={i}
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold border ${
                        f.impact === 'risk'
                          ? 'bg-red-50 text-red-700 border-red-200'
                          : 'bg-brand-50 text-brand-700 border-brand-200'
                      }`}
                    >
                      {f.impact === 'risk' ? '↑ ' : '↓ '}
                      {f.label}
                    </span>
                  ))}
                </div>
              </div>

              <button
                onClick={() =>
                  onRequestCheckout({
                    source: 'rescue_sponsor',
                    petName: 'Custom Rescue Profile',
                    amountRm: Math.min(100, Math.max(20, Math.round(livePred.careCost.totalMyr / 5) * 5)),
                    description: `Sponsor urgent care goal (RM ${livePred.careCost.totalMyr}) computed live by our calibrated LightGBM model.`,
                  })
                }
                className="btn-primary w-full"
              >
                <Heart className="h-4 w-4" /> Sponsor This Care Goal (Simulated)
              </button>
            </div>
          ) : (
            <div className="py-12 text-center text-sm text-slate-400">Loading adoption model…</div>
          )}
        </div>
      </div>

      {/* Embeddable Widget Preview (Sandbox — Zero Scraping!) */}
      {activeWidget && activeWidget.pred && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-7 card p-5">
            <div className="flex items-center justify-between mb-3">
              <div className="text-xs font-bold uppercase tracking-wide text-slate-500 flex items-center gap-1.5">
                <Sparkles className="h-3.5 w-3.5 text-warm-600" /> Live Embeddable Widget Preview (Sandbox Listing)
              </div>
              <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-500">
                Starter Data Only • Zero Live Scraping
              </span>
            </div>

            <div className="rounded-2xl border-2 border-dashed border-brand-300 bg-slate-50 p-4">
              <div className="rounded-xl bg-white shadow-sm border border-slate-200 overflow-hidden grid grid-cols-1 sm:grid-cols-12">
                <img
                  src={activeWidget.pet.image}
                  alt={activeWidget.pet.name}
                  className="sm:col-span-5 h-52 sm:h-full w-full object-cover"
                />
                <div className="sm:col-span-7 p-4 flex flex-col justify-between">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className={`rounded-full border px-2 py-0.5 text-[10px] font-bold ${tierBadge(activeWidget.pred.riskTier)}`}>
                        {activeWidget.pred.riskTier} • {activeWidget.pred.urgencyPct.toFixed(0)}% risk
                      </span>
                      <span className="text-[11px] font-semibold text-slate-500">{activeWidget.pet.state_label}</span>
                    </div>
                    <h4 className="mt-2 text-lg font-extrabold text-slate-900">{activeWidget.pet.name}</h4>
                    <p className="text-xs text-slate-500">
                      {activeWidget.pet.species} · {activeWidget.pet.breed_label} · {activeWidget.pet.features.Age} mo
                    </p>
                    <p className="mt-2 text-xs text-slate-600 line-clamp-2">{activeWidget.pet.features.Description || 'Loving rescue pet seeking urgent sponsorship.'}</p>

                    <div className="mt-3">
                      <div className="flex justify-between text-[11px] font-semibold mb-1">
                        <span className="text-slate-600">Simulated Care Fund</span>
                        <span className="text-brand-800">RM {Math.round(activeWidget.pred.careCost.totalMyr * 0.34)} / RM {activeWidget.pred.careCost.totalMyr}</span>
                      </div>
                      <div className="h-2 rounded-full bg-slate-100 overflow-hidden">
                        <div className="h-full w-[34%] rounded-full bg-gradient-to-r from-brand-600 to-warm-500" />
                      </div>
                    </div>
                  </div>

                  <div className="mt-4 flex flex-wrap gap-2">
                    {[
                      { label: 'Feed 3d (RM 20)', amt: 20 },
                      { label: 'Vaccinate (RM 45)', amt: 45 },
                      { label: 'Sponsor Care (RM 100)', amt: 100 },
                    ].map((tier) => (
                      <button
                        key={tier.amt}
                        onClick={() =>
                          onRequestCheckout({
                            source: 'widget_sponsor',
                            petName: activeWidget.pet.name,
                            amountRm: tier.amt,
                            description: `${tier.label} for ${activeWidget.pet.name} via embeddable FurFund listing widget.`,
                          })
                        }
                        className="rounded-lg border border-brand-200 bg-brand-50 px-2.5 py-1.5 text-[11px] font-bold text-brand-800 hover:bg-brand-100 transition"
                      >
                        {tier.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div className="lg:col-span-5 card p-5 flex flex-col justify-between">
            <div>
              <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2 mb-2">
                <Code2 className="h-4 w-4 text-brand-700" /> Drop-In Shelter Integration
              </h3>
              <p className="text-xs text-slate-600 mb-3">
                PetFinder.my or any shelter site embeds two lines of static HTML. Scoring runs client-side with zero backend API keys or server bills.
              </p>
              <pre className="overflow-x-auto rounded-xl bg-slate-900 p-3.5 text-[11px] leading-relaxed text-brand-200">
                {embedSnippet}
              </pre>
            </div>
            <button onClick={handleCopy} className="btn-secondary mt-3 w-full">
              {copiedSnippet ? <><Check className="h-4 w-4 text-brand-700" /> Copied Snippet!</> : <><Copy className="h-4 w-4" /> Copy Embed Snippet</>}
            </button>
          </div>
        </div>
      )}

      {/* Priority Feed */}
      <div className="card p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <h3 className="text-base font-bold text-slate-900 flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-warm-600" /> Shelter Priority Queue (Sorted by ML Urgency Score)
          </h3>
          <span className="text-xs text-slate-500">Click any pet to load into the embeddable widget above</span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
          {scoredPets.slice(0, 8).map(({ pet, pred }) => (
            <button
              key={pet.id}
              onClick={() => setSelectedWidgetPet(pet)}
              className={`group overflow-hidden rounded-xl border text-left transition hover:shadow-md ${
                activeWidget?.pet.id === pet.id ? 'border-brand-600 ring-2 ring-brand-500/20' : 'border-slate-200'
              }`}
            >
              <div className="relative h-36 overflow-hidden bg-slate-100">
                <img src={pet.image} alt={pet.name} className="h-full w-full object-cover group-hover:scale-105 transition" />
                <span className={`absolute left-2 top-2 rounded-full border px-2 py-0.5 text-[10px] font-bold ${tierBadge(pred.riskTier)}`}>
                  {pred.urgencyPct.toFixed(0)}% risk
                </span>
              </div>
              <div className="p-3 bg-white">
                <div className="font-bold text-sm text-slate-900 truncate">{pet.name}</div>
                <div className="text-[11px] text-slate-500 truncate">{pet.species} · {pet.features.Age} mo · {pet.state_label}</div>
                <div className="mt-2 flex items-center justify-between text-xs">
                  <span className="font-semibold text-brand-700">Goal: RM {pred.careCost.totalMyr}</span>
                  <span className="text-[10px] text-slate-400">~{pred.expectedDays}d stay</span>
                </div>
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
