import React, { useMemo, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import {
  SessionTelemetry,
  TRAFFIC_PRESETS,
  assessSession,
} from '../ml/antiAbuseEngine';
import { CompactLgbmModel } from '../ml/lgbmEval';
import { MetricsSummary } from '../types';

interface Props {
  model: CompactLgbmModel | null;
  metrics: MetricsSummary | null;
}

const SLIDERS: { key: keyof SessionTelemetry; label: string; min: number; max: number; step: number; unit?: string }[] = [
  { key: 'events_per_min_ip', label: 'IP events per minute', min: 0.1, max: 30, step: 0.1 },
  { key: 'events_per_hour_device', label: 'Device events per hour', min: 0.2, max: 60, step: 0.5 },
  { key: 'median_dwell_sec', label: 'Median dwell time', min: 0.5, max: 120, step: 0.5, unit: ' s' },
  { key: 'photo_phash_dup_count', label: 'Duplicate photo matches', min: 0, max: 12, step: 1 },
  { key: 'referral_reciprocity_ratio', label: 'Mutual referral ratio', min: 0, max: 1, step: 0.02 },
  { key: 'subnet_fanout_1h', label: 'Subnet devices per hour', min: 0, max: 40, step: 1 },
  { key: 'scroll_depth_pct', label: 'Scroll depth', min: 0, max: 100, step: 1, unit: '%' },
  { key: 'pointer_jitter_score', label: 'Pointer movement variance', min: 0, max: 1, step: 0.02 },
];

export const AntiAbuseGuard: React.FC<Props> = ({ model, metrics }) => {
  const [activePreset, setActivePreset] = useState<string>('legit_donor');
  const [telemetry, setTelemetry] = useState<SessionTelemetry>(TRAFFIC_PRESETS[0].data);

  const assessment = useMemo(() => {
    if (!model) return null;
    return assessSession(model, telemetry);
  }, [model, telemetry]);

  const applyPreset = (id: string) => {
    const p = TRAFFIC_PRESETS.find((x) => x.id === id);
    if (!p) return;
    setActivePreset(id);
    setTelemetry({ ...p.data });
  };

  const budgetSim = metrics?.anti_abuse.budget_simulation_per_10k_actions;

  const decisionStyle = (decision: string) => {
    if (decision === 'ALLOW') return 'border-forest text-forest bg-forest-soft/50';
    if (decision === 'CHALLENGE') return 'border-marigold text-marigold bg-marigold-soft/60';
    return 'border-crimson text-crimson bg-crimson-soft/50';
  };

  return (
    <div className="space-y-10">
      <div className="border-b border-rule pb-6 max-w-[68ch]">
        <h1 className="text-3xl sm:text-4xl font-bold leading-tight text-ink">
          Protect matching pools without blocking real supporters
        </h1>
        <p className="mt-2 text-base text-muted leading-relaxed">
          Trained on 25,000 synthetic fundraising sessions, this filter stops click farms, duplicate photo uploads,
          and referral rings while letting genuine viral spikes unlock corporate matching funds.
        </p>
      </div>

      {/* Scenario tabs */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 border-t border-b border-rule divide-y sm:divide-y-0 sm:divide-x divide-rule">
        {TRAFFIC_PRESETS.map((p) => {
          const active = activePreset === p.id;
          return (
            <button
              key={p.id}
              onClick={() => applyPreset(p.id)}
              data-testid={`preset-${p.id}`}
              className={`p-4 text-left transition-colors ${
                active ? 'bg-cobalt-soft/65' : 'bg-paper hover:bg-tint'
              }`}
            >
              <div className="flex items-baseline justify-between gap-2">
                <span className={`text-sm font-bold ${active ? 'text-cobalt' : 'text-ink'}`}>
                  {p.name}
                </span>
              </div>
              <p className="mt-1 text-xs text-muted leading-snug">{p.desc}</p>
            </button>
          );
        })}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-start">
        {/* Telemetry controls */}
        <div className="lg:col-span-7 space-y-6">
          <div className="flex items-baseline justify-between border-b border-rule pb-2">
            <h2 className="text-lg font-bold text-ink">Session signals</h2>
            <button
              onClick={() => applyPreset(activePreset)}
              className="text-xs font-semibold text-muted hover:text-ink inline-flex items-center gap-1"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset scenario
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-8 gap-y-5">
            {SLIDERS.map((s) => (
              <div key={s.key} className="space-y-2">
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-ink">{s.label}</span>
                  <span className="font-semibold text-cobalt tabular">
                    {telemetry[s.key]}
                    {s.unit ?? ''}
                  </span>
                </div>
                <input
                  type="range"
                  min={s.min}
                  max={s.max}
                  step={s.step}
                  value={telemetry[s.key]}
                  onChange={(e) => setTelemetry({ ...telemetry, [s.key]: Number(e.target.value) })}
                  className="studio-range"
                />
              </div>
            ))}
          </div>

          <div className="pt-4 border-t border-rule flex flex-wrap items-center gap-6 text-sm">
            <label className="flex items-center gap-2 font-medium text-ink cursor-pointer">
              <input
                type="checkbox"
                checked={telemetry.viewport_anomaly === 1}
                onChange={(e) => setTelemetry({ ...telemetry, viewport_anomaly: e.target.checked ? 1 : 0 })}
                className="h-4 w-4 accent-cobalt"
              />
              Abnormal headless viewport
            </label>
            <div className="flex items-center gap-2">
              <label htmlFor="ab-age" className="font-medium text-ink">Account age (days)</label>
              <input
                id="ab-age"
                type="number"
                min={0}
                max={2000}
                value={telemetry.account_age_days}
                onChange={(e) => setTelemetry({ ...telemetry, account_age_days: Number(e.target.value) })}
                className="field w-24 py-1.5 tabular"
              />
            </div>
          </div>
        </div>

        {/* Decision ledger */}
        <div className="lg:col-span-5 space-y-6">
          {assessment ? (
            <div className={`border-l-4 p-6 border ${decisionStyle(assessment.decision)}`}>
              <span className="text-xs font-semibold text-ink/70 block">Sponsor gate decision</span>
              <div
                className="font-display text-4xl font-extrabold tracking-tight mt-1"
                data-testid="abuse-decision"
              >
                {assessment.decision}
              </div>
              <p className="mt-1.5 text-sm text-ink tabular">
                Abuse probability: <strong data-testid="abuse-risk-pct">{assessment.riskPct.toFixed(1)}%</strong>
              </p>
              <p className="mt-1 text-xs text-ink/80">
                {assessment.sponsorMatchEligible
                  ? 'Qualifies for the $0.50 corporate sponsor match.'
                  : 'Sponsor match is held until the session passes review.'}
              </p>

              {/* Threshold scale */}
              <div className="mt-5">
                <div className="h-2 bg-paper overflow-hidden rounded-[2px]">
                  <div
                    className={`h-full transition-all duration-200 ${
                      assessment.decision === 'ALLOW'
                        ? 'bg-forest'
                        : assessment.decision === 'CHALLENGE'
                          ? 'bg-marigold'
                          : 'bg-crimson'
                    }`}
                    style={{ width: `${Math.min(100, Math.max(2, assessment.riskPct))}%` }}
                  />
                </div>
                <div className="mt-1.5 flex justify-between text-[11px] text-ink/70 tabular">
                  <span>0% allow</span>
                  <span>35% review</span>
                  <span>70% block</span>
                  <span>100%</span>
                </div>
              </div>
            </div>
          ) : (
            <p className="py-12 text-center text-sm text-muted">Loading filter model</p>
          )}

          {assessment && (
            <div>
              <h3 className="text-sm font-bold text-ink border-b border-rule pb-2 mb-2">
                Top contributing signals
              </h3>
              <ul className="divide-y divide-rule/70 text-xs">
                {assessment.triggers.map((tr) => (
                  <li key={tr.feature} className="py-2 flex items-center justify-between">
                    <span className="text-ink">{tr.label}</span>
                    <span className={tr.direction === 'risk' ? 'font-semibold text-crimson' : 'font-semibold text-forest'}>
                      {tr.direction === 'risk' ? 'Pushes toward block' : 'Looks human'}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {budgetSim && (
            <div className="border-t border-rule pt-4 space-y-2 text-xs">
              <h3 className="text-sm font-bold text-ink">
                Simulated savings per 10,000 matched actions
              </h3>
              <div className="flex justify-between">
                <span className="text-muted">Saved compared with no filter</span>
                <span className="font-bold text-ink tabular">${budgetSim.saved_vs_no_filter_usd.toFixed(2)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-muted">Saved compared with static rate limit</span>
                <span className="font-bold text-cobalt tabular">${budgetSim.saved_vs_static_rule_usd.toFixed(2)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-muted">False blocks on viral legitimate bursts</span>
                <span className="font-semibold text-ink tabular">
                  {metrics?.anti_abuse.triage.viral_legit_false_block_rule_pct}% down to{' '}
                  {metrics?.anti_abuse.triage.viral_legit_false_block_lgb_pct}%
                </span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
