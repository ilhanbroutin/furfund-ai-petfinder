import React, { useMemo, useState } from 'react';
import { ShieldCheck, ShieldX, AlertOctagon, RotateCcw, Users } from 'lucide-react';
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
  { key: 'events_per_min_ip', label: 'IP Events / min', min: 0.1, max: 30, step: 0.1 },
  { key: 'events_per_hour_device', label: 'Device Events / hr', min: 0.2, max: 60, step: 0.5 },
  { key: 'median_dwell_sec', label: 'Median Dwell Time', min: 0.5, max: 120, step: 0.5, unit: 's' },
  { key: 'photo_phash_dup_count', label: 'Duplicate Photo pHash', min: 0, max: 12, step: 1 },
  { key: 'referral_reciprocity_ratio', label: 'Referral Reciprocity', min: 0, max: 1, step: 0.02 },
  { key: 'subnet_fanout_1h', label: 'Subnet Fan-out (1h)', min: 0, max: 40, step: 1 },
  { key: 'scroll_depth_pct', label: 'Scroll Depth', min: 0, max: 100, step: 1, unit: '%' },
  { key: 'pointer_jitter_score', label: 'Human Pointer Jitter', min: 0, max: 1, step: 0.02 },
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

  return (
    <div className="space-y-6">
      <div className="card p-5 bg-gradient-to-r from-slate-900 via-brand-900 to-slate-900 text-white border-0">
        <div className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-brand-200">
          <Users className="h-3.5 w-3.5" /> Community Engagement • Synthetic 25,000-Session Benchmark
        </div>
        <h2 className="mt-1 text-2xl font-extrabold">Sponsor Match &amp; Anti-Abuse Guard</h2>
        <p className="mt-1 max-w-3xl text-sm text-slate-200">
          Protects corporate sponsor matching pools from click-farms, duplicate photo farmers, and referral rings—while
          keeping <strong>legitimate viral creator bursts</strong> eligible to unlock rescue funding.
        </p>
      </div>

      {/* Presets */}
      <div className="card p-4">
        <div className="text-xs font-bold uppercase tracking-wide text-slate-500 mb-3">
          Test Live Traffic Archetypes (Instant Pure-TS LightGBM Scoring)
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5">
          {TRAFFIC_PRESETS.map((p) => {
            const tagCls =
              p.tag === 'SAFE'
                ? 'bg-brand-100 text-brand-800'
                : p.tag === 'HARD NEG'
                  ? 'bg-sky-100 text-sky-800'
                  : 'bg-red-100 text-red-700';
            return (
              <button
                key={p.id}
                onClick={() => applyPreset(p.id)}
                data-testid={`preset-${p.id}`}
                className={`rounded-xl border p-3 text-left transition ${
                  activePreset === p.id
                    ? 'border-brand-600 bg-brand-50/70 ring-2 ring-brand-500/20'
                    : 'border-slate-200 hover:bg-slate-50'
                }`}
              >
                <span className={`inline-block rounded-md px-1.5 py-0.5 text-[10px] font-bold ${tagCls}`}>
                  {p.tag}
                </span>
                <div className="mt-1.5 text-sm font-bold text-slate-900">{p.name}</div>
                <div className="mt-0.5 text-[11px] text-slate-500 line-clamp-2">{p.desc}</div>
              </button>
            );
          })}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Sliders */}
        <div className="lg:col-span-7 card p-5">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-base font-bold text-slate-900">Session Telemetry Controls</h3>
            <button onClick={() => applyPreset(activePreset)} className="text-xs font-semibold text-slate-500 hover:text-slate-800 flex items-center gap-1">
              <RotateCcw className="h-3.5 w-3.5" /> Reset Preset
            </button>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {SLIDERS.map((s) => (
              <div key={s.key} className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="font-semibold text-slate-700">{s.label}</span>
                  <span className="font-bold text-brand-800">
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
                  className="w-full accent-brand-700"
                />
              </div>
            ))}
          </div>

          <div className="mt-4 pt-4 border-t border-slate-100 flex flex-wrap gap-4 text-xs">
            <label className="flex items-center gap-2 font-semibold text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={telemetry.viewport_anomaly === 1}
                onChange={(e) => setTelemetry({ ...telemetry, viewport_anomaly: e.target.checked ? 1 : 0 })}
                className="rounded accent-brand-700"
              />
              Headless / abnormal viewport flag
            </label>
            <div className="flex items-center gap-2">
              <span className="font-semibold text-slate-700">Account age (days):</span>
              <input
                type="number"
                min={0}
                max={2000}
                value={telemetry.account_age_days}
                onChange={(e) => setTelemetry({ ...telemetry, account_age_days: Number(e.target.value) })}
                className="w-20 rounded-lg border border-slate-200 px-2 py-1 text-xs"
              />
            </div>
          </div>
        </div>

        {/* Decision Card */}
        <div className="lg:col-span-5 space-y-5">
          <div className="card p-5">
            {assessment ? (
              <>
                <div
                  className={`rounded-2xl p-4 flex items-center gap-3.5 border ${
                    assessment.decision === 'ALLOW'
                      ? 'bg-brand-50 border-brand-200 text-brand-900'
                      : assessment.decision === 'CHALLENGE'
                        ? 'bg-amber-50 border-amber-200 text-amber-900'
                        : 'bg-red-50 border-red-200 text-red-900'
                  }`}
                >
                  {assessment.decision === 'ALLOW' ? (
                    <ShieldCheck className="h-10 w-10 text-brand-700 shrink-0" />
                  ) : assessment.decision === 'CHALLENGE' ? (
                    <AlertOctagon className="h-10 w-10 text-amber-600 shrink-0" />
                  ) : (
                    <ShieldX className="h-10 w-10 text-red-600 shrink-0" />
                  )}
                  <div>
                    <div className="text-[11px] font-bold uppercase tracking-wider opacity-75">Gate Decision</div>
                    <div className="text-3xl font-extrabold" data-testid="abuse-decision">
                      {assessment.decision}
                    </div>
                    <div className="text-xs font-medium">
                      Abuse Risk: <strong data-testid="abuse-risk-pct">{assessment.riskPct.toFixed(1)}%</strong> ·{' '}
                      {assessment.sponsorMatchEligible ? 'Eligible for $0.50 sponsor match' : 'Sponsor match held / paused'}
                    </div>
                  </div>
                </div>

                {/* Risk meter */}
                <div className="mt-4">
                  <div className="h-3 rounded-full bg-slate-100 overflow-hidden relative">
                    <div
                      className={`h-full transition-all duration-300 ${
                        assessment.decision === 'ALLOW'
                          ? 'bg-brand-600'
                          : assessment.decision === 'CHALLENGE'
                            ? 'bg-amber-500'
                            : 'bg-red-600'
                      }`}
                      style={{ width: `${Math.min(100, Math.max(2, assessment.riskPct))}%` }}
                    />
                  </div>
                  <div className="mt-1 flex justify-between text-[10px] font-semibold text-slate-400">
                    <span>0% ALLOW</span>
                    <span>35% CHALLENGE</span>
                    <span>70% BLOCK</span>
                    <span>100%</span>
                  </div>
                </div>

                {/* Top triggers */}
                <div className="mt-4">
                  <div className="label-text mb-2">Top Telemetry Contributions</div>
                  <div className="space-y-1.5">
                    {assessment.triggers.map((tr) => (
                      <div key={tr.feature} className="flex items-center justify-between text-xs rounded-lg bg-slate-50 px-3 py-1.5">
                        <span className="font-medium text-slate-700">{tr.label}</span>
                        <span className={`font-bold ${tr.direction === 'risk' ? 'text-red-600' : 'text-brand-700'}`}>
                          {tr.direction === 'risk' ? '↑ Risk' : '↓ Safe'}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            ) : (
              <div className="py-12 text-center text-sm text-slate-400">Loading anti-abuse model…</div>
            )}
          </div>

          {budgetSim && (
            <div className="card p-5 bg-brand-50/50 border-brand-200/80">
              <div className="text-xs font-bold uppercase tracking-wide text-brand-800">
                Simulated Sponsor Pool Saved (per 10,000 Actions)
              </div>
              <div className="mt-2 grid grid-cols-2 gap-3 text-center">
                <div className="rounded-xl bg-white border border-slate-200 p-3">
                  <div className="text-[11px] text-slate-500">Saved vs No Filter</div>
                  <div className="text-xl font-extrabold text-brand-700">${budgetSim.saved_vs_no_filter_usd.toFixed(0)}</div>
                </div>
                <div className="rounded-xl bg-white border border-slate-200 p-3">
                  <div className="text-[11px] text-slate-500">Saved vs Static Rule</div>
                  <div className="text-xl font-extrabold text-warm-600">${budgetSim.saved_vs_static_rule_usd.toFixed(0)}</div>
                </div>
              </div>
              <p className="mt-2 text-[11px] text-slate-600">
                At <strong>$0.50/action</strong> match: viral legit false-blocks drop from{' '}
                <strong>{metrics?.anti_abuse.triage.viral_legit_false_block_rule_pct}%</strong> (static rule) to{' '}
                <strong>{metrics?.anti_abuse.triage.viral_legit_false_block_lgb_pct}%</strong> (LightGBM).
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
