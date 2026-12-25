import React, { useMemo, useState } from 'react';
import { Copy, Check } from 'lucide-react';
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

const SPEED_LABELS = ['Same day', '1–7 days', '8–30 days', '31–90 days', 'Over 100 days'];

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

  const tierTextClass = (tier: string) => {
    switch (tier) {
      case 'CRITICAL':
        return 'text-crimson';
      case 'HIGH':
        return 'text-marigold';
      case 'MODERATE':
        return 'text-ink';
      default:
        return 'text-forest';
    }
  };

  const tierLabel = (tier: string) => {
    switch (tier) {
      case 'CRITICAL':
        return 'Critical urgency';
      case 'HIGH':
        return 'High urgency';
      case 'MODERATE':
        return 'Moderate urgency';
      default:
        return 'Lower urgency';
    }
  };

  const embedSnippet = `<div id="furfund-widget" data-pet-id="${activeWidget?.pet.id ?? 'sample'}"></div>
<script src="https://ilhanbroutin.github.io/furfund-ai-petfinder/widget.js" defer></script>`;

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
    <div className="space-y-12">
      <div className="border-b border-rule pb-6 max-w-[68ch]">
        <h1 className="text-3xl sm:text-4xl font-bold leading-tight text-ink">
          Prioritize rescues that wait the longest
        </h1>
        <p className="mt-2 text-base text-muted leading-relaxed">
          Enter any shelter listing to estimate long-stay risk, compute an itemized care goal in Malaysian ringgit,
          and preview the two-line widget shelters can drop onto listing pages.
        </p>
      </div>

      {/* Intake form + Care cost ledger */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-start">
        <div className="lg:col-span-7 space-y-6">
          <h2 className="text-lg font-bold text-ink border-b border-rule pb-2">
            Shelter intake profile
          </h2>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-x-4 gap-y-4">
            <div>
              <label className="field-label" htmlFor="rad-species">Species</label>
              <select
                id="rad-species"
                className="field"
                value={form.Type}
                onChange={(e) => setForm({ ...form, Type: Number(e.target.value) })}
              >
                <option value={1}>Dog</option>
                <option value={2}>Cat</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="rad-age">Age (months)</label>
              <input
                id="rad-age"
                type="number"
                min={0}
                max={240}
                className="field tabular"
                data-testid="input-pet-age"
                value={form.Age}
                onChange={(e) => setForm({ ...form, Age: Number(e.target.value) })}
              />
            </div>
            <div>
              <label className="field-label" htmlFor="rad-health">Health</label>
              <select
                id="rad-health"
                className="field"
                data-testid="select-pet-health"
                value={form.Health}
                onChange={(e) => setForm({ ...form, Health: Number(e.target.value) })}
              >
                <option value={1}>Healthy</option>
                <option value={2}>Minor injury</option>
                <option value={3}>Serious injury</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="rad-vacc">Vaccinated</label>
              <select
                id="rad-vacc"
                className="field"
                data-testid="select-pet-vaccinated"
                value={form.Vaccinated}
                onChange={(e) => setForm({ ...form, Vaccinated: Number(e.target.value) })}
              >
                <option value={1}>Yes</option>
                <option value={2}>No</option>
                <option value={3}>Not sure</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="rad-ster">Sterilized</label>
              <select
                id="rad-ster"
                className="field"
                value={form.Sterilized}
                onChange={(e) => setForm({ ...form, Sterilized: Number(e.target.value) })}
              >
                <option value={1}>Yes</option>
                <option value={2}>No</option>
                <option value={3}>Not sure</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="rad-deworm">Dewormed</label>
              <select
                id="rad-deworm"
                className="field"
                value={form.Dewormed}
                onChange={(e) => setForm({ ...form, Dewormed: Number(e.target.value) })}
              >
                <option value={1}>Yes</option>
                <option value={2}>No</option>
                <option value={3}>Not sure</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="rad-breed">Primary breed</label>
              <select
                id="rad-breed"
                className="field"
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
              <label className="field-label" htmlFor="rad-state">State</label>
              <select
                id="rad-state"
                className="field"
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
              <label className="field-label" htmlFor="rad-photos">Photos uploaded</label>
              <input
                id="rad-photos"
                type="number"
                min={0}
                max={30}
                className="field tabular"
                value={form.PhotoAmt}
                onChange={(e) => setForm({ ...form, PhotoAmt: Number(e.target.value) })}
              />
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-x-4 gap-y-4">
            <div>
              <label className="field-label" htmlFor="rad-color">Coat color</label>
              <select
                id="rad-color"
                className="field"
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
              <label className="field-label" htmlFor="rad-size">Adult size</label>
              <select
                id="rad-size"
                className="field"
                value={form.MaturitySize}
                onChange={(e) => setForm({ ...form, MaturitySize: Number(e.target.value) })}
              >
                <option value={1}>Small</option>
                <option value={2}>Medium</option>
                <option value={3}>Large</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="rad-fee">Fee (MYR)</label>
              <input
                id="rad-fee"
                type="number"
                min={0}
                max={2000}
                className="field tabular"
                value={form.Fee}
                onChange={(e) => setForm({ ...form, Fee: Number(e.target.value) })}
              />
            </div>
            <div>
              <label className="field-label" htmlFor="rad-qty">Quantity</label>
              <input
                id="rad-qty"
                type="number"
                min={1}
                max={20}
                className="field tabular"
                value={form.Quantity}
                onChange={(e) => setForm({ ...form, Quantity: Number(e.target.value) })}
              />
            </div>
          </div>

          <div>
            <label className="field-label" htmlFor="rad-bio">Listing description</label>
            <textarea
              id="rad-bio"
              rows={3}
              className="field"
              value={form.Description}
              onChange={(e) => setForm({ ...form, Description: e.target.value })}
              placeholder="Medical, rescue, or temperament wording updates the risk estimate immediately."
            />
          </div>
        </div>

        {/* Right ledger column */}
        <div className="lg:col-span-5 bg-tint border border-rule p-6 space-y-6">
          {livePred ? (
            <>
              <div className="flex items-start justify-between gap-4 border-b border-rule pb-5">
                <div>
                  <span className={`text-xs font-semibold ${tierTextClass(livePred.riskTier)}`}>
                    {tierLabel(livePred.riskTier)}
                  </span>
                  <div
                    className="font-display text-5xl font-bold text-ink mt-1 tabular leading-none"
                    data-testid="live-urgency-pct"
                  >
                    {livePred.urgencyPct.toFixed(1)}%
                  </div>
                  <p className="text-xs text-muted mt-1.5">
                    Risk of staying unadopted past 100 days. Expected stay: {livePred.expectedDays} days.
                  </p>
                </div>

                <div className="text-right shrink-0">
                  <span className="text-xs text-muted block">Care goal</span>
                  <span
                    className="font-display text-2xl font-bold text-cobalt tabular"
                    data-testid="live-care-goal"
                  >
                    RM {livePred.careCost.totalMyr}
                  </span>
                  <span className="text-xs text-muted block tabular">
                    About ${livePred.careCost.totalUsd} USD
                  </span>
                </div>
              </div>

              {/* 5-horizon probabilities */}
              <div>
                <h3 className="text-sm font-bold text-ink mb-2.5">Estimated adoption timeline</h3>
                <div className="space-y-2">
                  {livePred.probs.map((pr, idx) => (
                    <div key={idx} className="grid grid-cols-12 items-center gap-2 text-xs">
                      <span className="col-span-4 text-muted">{SPEED_LABELS[idx]}</span>
                      <div className="col-span-6 h-2 bg-paper overflow-hidden rounded-[2px]">
                        <div
                          className={`h-full ${
                            idx === 4 ? 'bg-crimson' : idx === 3 ? 'bg-marigold' : 'bg-cobalt'
                          }`}
                          style={{ width: `${Math.max(2, Math.round(pr * 100))}%` }}
                        />
                      </div>
                      <span className="col-span-2 text-right font-semibold text-ink tabular">
                        {Math.round(pr * 100)}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Receipt-style care cost breakdown */}
              <div className="border-t border-rule pt-4 text-xs space-y-1.5">
                <h3 className="text-sm font-bold text-ink mb-2">Care cost breakdown</h3>
                <div className="flex justify-between">
                  <span className="text-muted">Food and boarding (max 120d at RM {livePred.careCost.dailyRateMyr}/d)</span>
                  <span className="font-semibold text-ink tabular">RM {livePred.careCost.foodBoardingMyr}</span>
                </div>
                {livePred.careCost.vaccinationMyr > 0 && (
                  <div className="flex justify-between">
                    <span className="text-muted">Vaccination</span>
                    <span className="font-semibold text-ink tabular">RM {livePred.careCost.vaccinationMyr}</span>
                  </div>
                )}
                {livePred.careCost.dewormingMyr > 0 && (
                  <div className="flex justify-between">
                    <span className="text-muted">Deworming</span>
                    <span className="font-semibold text-ink tabular">RM {livePred.careCost.dewormingMyr}</span>
                  </div>
                )}
                {livePred.careCost.sterilizationMyr > 0 && (
                  <div className="flex justify-between">
                    <span className="text-muted">Spay or neuter</span>
                    <span className="font-semibold text-ink tabular">RM {livePred.careCost.sterilizationMyr}</span>
                  </div>
                )}
                {livePred.careCost.vetBufferMyr > 0 && (
                  <div className="flex justify-between text-crimson font-semibold">
                    <span>Medical vet buffer</span>
                    <span className="tabular">RM {livePred.careCost.vetBufferMyr}</span>
                  </div>
                )}
                <div className="flex justify-between border-t border-rule pt-2 text-sm font-bold text-ink">
                  <span>Total goal</span>
                  <span className="tabular">RM {livePred.careCost.totalMyr}</span>
                </div>
              </div>

              {/* Key signals */}
              <div className="border-t border-rule pt-4">
                <h3 className="text-sm font-bold text-ink mb-2">Main drivers</h3>
                <ul className="space-y-1 text-xs">
                  {livePred.topFactors.map((f, i) => (
                    <li key={i} className="flex justify-between">
                      <span className="text-ink">{f.label}</span>
                      <span className={f.impact === 'risk' ? 'font-semibold text-crimson' : 'font-semibold text-forest'}>
                        {f.impact === 'risk' ? 'Raises risk' : 'Lowers risk'}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>

              <button
                onClick={() =>
                  onRequestCheckout({
                    source: 'rescue_sponsor',
                    petName: 'this rescue profile',
                    amountRm: Math.min(100, Math.max(20, Math.round(livePred.careCost.totalMyr / 5) * 5)),
                    description: `Logs a test sponsorship toward the RM ${livePred.careCost.totalMyr} care goal calculated above.`,
                  })
                }
                className="btn-cobalt w-full py-3"
              >
                Sponsor this care goal
              </button>
            </>
          ) : (
            <p className="py-12 text-center text-sm text-muted">Loading adoption model</p>
          )}
        </div>
      </div>

      {/* Embeddable listing widget preview */}
      {activeWidget && activeWidget.pred && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 border-t border-rule pt-10 items-start">
          <div className="lg:col-span-7 space-y-3">
            <div className="flex items-baseline justify-between gap-2">
              <h2 className="text-xl font-bold text-ink">Embeddable shelter listing preview</h2>
              <span className="text-xs text-muted">Starter dataset only, zero live scraping</span>
            </div>

            <div className="border border-rule bg-paper grid grid-cols-1 sm:grid-cols-12">
              <img
                src={activeWidget.pet.image}
                alt={activeWidget.pet.name}
                className="sm:col-span-5 h-56 sm:h-full w-full object-cover block"
              />
              <div className="sm:col-span-7 p-6 flex flex-col justify-between gap-5">
                <div>
                  <div className="flex items-baseline justify-between gap-2">
                    <span className={`text-xs font-semibold ${tierTextClass(activeWidget.pred.riskTier)}`}>
                      {activeWidget.pred.urgencyPct.toFixed(0)}% long-stay risk
                    </span>
                    <span className="text-xs text-muted">{activeWidget.pet.state_label}</span>
                  </div>
                  <h3 className="mt-1 text-2xl font-bold text-ink">{activeWidget.pet.name}</h3>
                  <p className="text-xs text-muted">
                    {activeWidget.pet.species}, {activeWidget.pet.breed_label}, {activeWidget.pet.features.Age} months
                  </p>
                  <p className="mt-3 text-sm text-muted line-clamp-2">
                    {activeWidget.pet.features.Description || 'Rescue pet awaiting care sponsorship.'}
                  </p>

                  <div className="mt-4">
                    <div className="flex justify-between text-xs mb-1.5 tabular">
                      <span className="text-muted">Simulated care fund</span>
                      <span className="font-semibold text-ink">
                        RM {Math.round(activeWidget.pred.careCost.totalMyr * 0.34)} of RM {activeWidget.pred.careCost.totalMyr}
                      </span>
                    </div>
                    <div className="h-2 bg-tint rounded-[2px] overflow-hidden">
                      <div className="h-full w-[34%] bg-marigold" />
                    </div>
                  </div>
                </div>

                <div className="flex flex-wrap gap-2">
                  {[
                    { label: 'Feed 3 days (RM 20)', amt: 20 },
                    { label: 'Vaccinate (RM 45)', amt: 45 },
                    { label: 'Sponsor care (RM 100)', amt: 100 },
                  ].map((tier) => (
                    <button
                      key={tier.amt}
                      onClick={() =>
                        onRequestCheckout({
                          source: 'widget_sponsor',
                          petName: activeWidget.pet.name,
                          amountRm: tier.amt,
                          description: `Logs a test sponsorship (${tier.label}) for ${activeWidget.pet.name}.`,
                        })
                      }
                      className="btn-outline text-xs py-1.5 px-3"
                    >
                      {tier.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          <div className="lg:col-span-5 space-y-3">
            <h2 className="text-xl font-bold text-ink">Two-line shelter embed</h2>
            <p className="text-sm text-muted max-w-[50ch]">
              Any shelter page pastes these two lines. Scoring runs inside each visitor&apos;s browser without API keys or server bills.
            </p>
            <pre className="whitespace-pre-wrap break-all bg-ink text-tint p-4 text-xs leading-relaxed rounded-md">
              {embedSnippet}
            </pre>
            <button onClick={handleCopy} className="btn-outline">
              {copiedSnippet ? (
                <>
                  <Check className="h-4 w-4 text-forest" />
                  Snippet copied
                </>
              ) : (
                <>
                  <Copy className="h-4 w-4" />
                  Copy embed code
                </>
              )}
            </button>
          </div>
        </div>
      )}

      {/* Priority queue */}
      <div className="border-t border-rule pt-10 space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-xl font-bold text-ink">Highest-urgency queue</h2>
          <span className="text-xs text-muted">Select any pet to preview inside the embed above</span>
        </div>

        <div className="grid grid-cols-2 lg:grid-cols-4 gap-5">
          {scoredPets.slice(0, 8).map(({ pet, pred }) => {
            const active = activeWidget?.pet.id === pet.id;
            return (
              <button
                key={pet.id}
                onClick={() => setSelectedWidgetPet(pet)}
                className={`group text-left border-b-2 pb-3 transition-colors ${
                  active ? 'border-cobalt' : 'border-rule hover:border-ink'
                }`}
              >
                <div className="overflow-hidden bg-tint">
                  <img
                    src={pet.image}
                    alt={pet.name}
                    className="h-40 w-full object-cover block"
                  />
                </div>
                <div className="mt-2.5 flex items-baseline justify-between gap-2">
                  <span className="font-display font-bold text-base text-ink truncate">{pet.name}</span>
                  <span className={`text-xs font-semibold tabular shrink-0 ${tierTextClass(pred.riskTier)}`}>
                    {pred.urgencyPct.toFixed(0)}%
                  </span>
                </div>
                <div className="text-xs text-muted truncate">
                  {pet.species}, {pet.features.Age} mo, {pet.state_label}
                </div>
                <div className="mt-1 text-xs font-semibold text-ink tabular">
                  Goal RM {pred.careCost.totalMyr}
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
