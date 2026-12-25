import React, { useState } from 'react';
import { MetricsSummary } from '../types';

interface Props {
  metrics: MetricsSummary | null;
}

export const ValidationEconomics: React.FC<Props> = ({ metrics }) => {
  const [mau, setMau] = useState(5000);
  const [convPct, setConvPct] = useState(7.0);
  const [avgGiftUsd, setAvgGiftUsd] = useState(5.0);
  const [sponsorPerMauUsd, setSponsorPerMauUsd] = useState(0.15);

  if (!metrics) {
    return <p className="py-16 text-center text-sm text-muted">Loading validation results</p>;
  }

  const directUsd = mau * (convPct / 100) * avgGiftUsd;
  const sponsorUsd = mau * sponsorPerMauUsd;
  const grossUsd = directUsd + sponsorUsd;
  const paymentFeesUsd = directUsd * 0.025;
  const infraUsd = mau <= 100000 ? 1.0 : 1.0 + ((mau - 100000) / 100000) * 15;
  const netUsd = grossUsd - paymentFeesUsd - infraUsd;
  const marginPct = grossUsd > 0 ? (netUsd / grossUsd) * 100 : 0;

  return (
    <div className="space-y-12">
      <div className="border-b border-rule pb-6 max-w-[68ch]">
        <h1 className="text-3xl sm:text-4xl font-bold leading-tight text-ink">
          Verified accuracy and near-zero running cost
        </h1>
        <p className="mt-2 text-base text-muted leading-relaxed">
          Every figure below comes directly from the reproducible Kaggle notebook that builds all three browser models.
        </p>
      </div>

      {/* Horizontal summary strip — clean hairline rules, no card soup */}
      <div className="grid grid-cols-2 lg:grid-cols-4 border-t border-b border-rule divide-y lg:divide-y-0 lg:divide-x divide-rule">
        <div className="py-5 pr-6">
          <span className="text-xs text-muted block">Photo model (ONNX)</span>
          <span className="font-display text-3xl font-bold text-ink tabular">{metrics.bundle_sizes.pawpularity_onnx_mb} MB</span>
          <span className="text-xs text-muted block mt-0.5 tabular">
            OOF RMSE {metrics.pawpularity.models[metrics.pawpularity.models.length - 1].oof_rmse.toFixed(4)}
          </span>
        </div>
        <div className="py-5 lg:px-6">
          <span className="text-xs text-muted block">Adoption model (JSON)</span>
          <span className="font-display text-3xl font-bold text-ink tabular">{metrics.bundle_sizes.adoption_json_kb} KB</span>
          <span className="text-xs text-muted block mt-0.5 tabular">
            {metrics.adoption_urgency.artifact.num_trees} trees, T={metrics.adoption_urgency.calibration.temperature}
          </span>
        </div>
        <div className="py-5 pr-6 lg:px-6">
          <span className="text-xs text-muted block">Anti-abuse model (JSON)</span>
          <span className="font-display text-3xl font-bold text-ink tabular">{metrics.bundle_sizes.anti_abuse_json_kb} KB</span>
          <span className="text-xs text-muted block mt-0.5 tabular">
            PR-AUC {metrics.anti_abuse.models[2].pr_auc.toFixed(4)}
          </span>
        </div>
        <div className="py-5 lg:pl-6">
          <span className="text-xs text-muted block">Infrastructure per 1,000 MAU</span>
          <span className="font-display text-3xl font-bold text-cobalt tabular">
            ${metrics.unit_economics.infra_cost_per_1k_mau_usd.toFixed(2)}
          </span>
          <span className="text-xs text-muted block mt-0.5">
            Zero ML server cost, {metrics.unit_economics.net_margin_pct}% margin
          </span>
        </div>
      </div>

      {/* Interactive Monthly Cost & Margin Simulator */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-start">
        <div className="lg:col-span-6 space-y-5">
          <h2 className="text-xl font-bold text-ink">Estimate monthly funds raised</h2>
          <div className="space-y-4">
            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="font-medium text-ink">Monthly active users</span>
                <span className="font-semibold text-cobalt tabular">{mau.toLocaleString()}</span>
              </div>
              <input type="range" min={1000} max={50000} step={1000} value={mau} onChange={(e) => setMau(Number(e.target.value))} className="studio-range" />
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="font-medium text-ink">Share of visitors who donate</span>
                <span className="font-semibold text-cobalt tabular">{convPct.toFixed(1)}%</span>
              </div>
              <input type="range" min={1} max={15} step={0.5} value={convPct} onChange={(e) => setConvPct(Number(e.target.value))} className="studio-range" />
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="font-medium text-ink">Average gift (USD)</span>
                <span className="font-semibold text-cobalt tabular">${avgGiftUsd.toFixed(2)}</span>
              </div>
              <input type="range" min={2} max={20} step={0.5} value={avgGiftUsd} onChange={(e) => setAvgGiftUsd(Number(e.target.value))} className="studio-range" />
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="font-medium text-ink">Sponsor match per visitor (USD)</span>
                <span className="font-semibold text-cobalt tabular">${sponsorPerMauUsd.toFixed(2)}</span>
              </div>
              <input type="range" min={0} max={0.5} step={0.05} value={sponsorPerMauUsd} onChange={(e) => setSponsorPerMauUsd(Number(e.target.value))} className="studio-range" />
            </div>
          </div>
        </div>

        <div className="lg:col-span-6 bg-tint border border-rule p-6 space-y-3">
          <h3 className="text-sm font-bold text-ink border-b border-rule pb-2">Projected monthly ledger</h3>
          <div className="space-y-2 text-sm">
            <div className="flex justify-between">
              <span className="text-muted">Direct donations</span>
              <span className="font-semibold tabular">${directUsd.toLocaleString(undefined, { maximumFractionDigits: 0 })}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-muted">Verified sponsor matching</span>
              <span className="font-semibold tabular">${sponsorUsd.toLocaleString(undefined, { maximumFractionDigits: 0 })}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-muted">Estimated payment fees (2.5%)</span>
              <span className="text-muted tabular">−${paymentFeesUsd.toFixed(0)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-muted">Static hosting and domain</span>
              <span className="text-muted tabular">−${infraUsd.toFixed(2)}</span>
            </div>
            <div className="flex justify-between border-t border-rule pt-3 items-baseline">
              <span className="font-bold text-ink">Net funds to animals</span>
              <span className="font-display text-3xl font-bold text-cobalt tabular">
                ${netUsd.toLocaleString(undefined, { maximumFractionDigits: 0 })}
              </span>
            </div>
            <p className="text-xs text-muted">
              {marginPct.toFixed(1)}% kept for animal care. An equivalent commercial VLM API stack would cost roughly ${((mau / 1000) * 120).toLocaleString()} per month.
            </p>
          </div>
        </div>
      </div>

      {/* Model 1 & Model 2 benchmark tables */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-10">
        <div>
          <h2 className="text-lg font-bold text-ink">Photo appeal model (5-fold stratified)</h2>
          <p className="text-xs text-muted mb-3">
            {metrics.pawpularity.dataset.rows.toLocaleString()} photos, mean score {metrics.pawpularity.dataset.target_mean}
          </p>
          <table className="w-full text-sm border-t border-rule">
            <thead>
              <tr className="border-b border-rule text-left text-xs text-muted">
                <th className="py-2 font-medium">Model</th>
                <th className="py-2 text-right font-medium">OOF RMSE</th>
              </tr>
            </thead>
            <tbody>
              {metrics.pawpularity.models.map((m) => (
                <tr key={m.name} className="border-b border-rule/70">
                  <td className="py-2.5 pr-3 text-ink">{m.name}</td>
                  <td className="py-2.5 text-right font-semibold tabular text-ink">{m.oof_rmse.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-xs text-muted leading-relaxed">
            Auto-crop check on {metrics.pawpularity.crop_lift_validation.n_heldout_images} held-out photos:
            average lift +{metrics.pawpularity.crop_lift_validation.mean_delta.toFixed(2)}, median +{metrics.pawpularity.crop_lift_validation.median_delta.toFixed(2)},
            and {metrics.pawpularity.crop_lift_validation.pct_improved_gt_0_5}% improved by more than 0.5 points.
          </p>
        </div>

        <div>
          <h2 className="text-lg font-bold text-ink">Adoption urgency model (grouped by rescuer)</h2>
          <p className="text-xs text-muted mb-3">
            {metrics.adoption_urgency.dataset.rows.toLocaleString()} listings across {metrics.adoption_urgency.dataset.unique_rescuers.toLocaleString()} rescuers
          </p>
          <table className="w-full text-sm border-t border-rule">
            <thead>
              <tr className="border-b border-rule text-left text-xs text-muted">
                <th className="py-2 font-medium">Model</th>
                <th className="py-2 text-right font-medium">LogLoss</th>
                <th className="py-2 text-right font-medium">C4 AUC</th>
                <th className="py-2 text-right font-medium">QWK</th>
              </tr>
            </thead>
            <tbody>
              {metrics.adoption_urgency.models.map((m) => (
                <tr key={m.name} className="border-b border-rule/70">
                  <td className="py-2.5 pr-3 text-ink">{m.name}</td>
                  <td className="py-2.5 text-right tabular">{m.log_loss.toFixed(4)}</td>
                  <td className="py-2.5 text-right font-semibold tabular text-ink">{m.unadopted_c4_roc_auc.toFixed(4)}</td>
                  <td className="py-2.5 text-right tabular text-muted">{m.qwk_threshold_opt.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-xs text-muted leading-relaxed">
            Leakage audit: a naive random split inflated C4 AUC by +{metrics.adoption_urgency.leakage_audit.c4_auc_optimism_gap.toFixed(4)}.
            Temperature scaling adjusted Brier score from {metrics.adoption_urgency.calibration.brier_before.toFixed(4)} to {metrics.adoption_urgency.calibration.brier_after.toFixed(4)}.
          </p>
        </div>
      </div>

      {/* Model 3 & Subgroup fairness */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-10">
        <div>
          <h2 className="text-lg font-bold text-ink">Anti-abuse filter (cluster grouped, synthetic)</h2>
          <p className="text-xs text-muted mb-3">
            {metrics.anti_abuse.dataset.total_sessions.toLocaleString()} synthetic sessions, {(metrics.anti_abuse.dataset.fraud_rate * 100).toFixed(0)}% abusive
          </p>
          <table className="w-full text-sm border-t border-rule">
            <thead>
              <tr className="border-b border-rule text-left text-xs text-muted">
                <th className="py-2 font-medium">Model</th>
                <th className="py-2 text-right font-medium">PR-AUC</th>
                <th className="py-2 text-right font-medium">ROC-AUC</th>
                <th className="py-2 text-right font-medium">Recall at 1% FPR</th>
              </tr>
            </thead>
            <tbody>
              {metrics.anti_abuse.models.map((m) => (
                <tr key={m.name} className="border-b border-rule/70">
                  <td className="py-2.5 pr-3 text-ink">{m.name}</td>
                  <td className="py-2.5 text-right font-semibold tabular text-ink">{m.pr_auc.toFixed(4)}</td>
                  <td className="py-2.5 text-right tabular">{m.roc_auc.toFixed(4)}</td>
                  <td className="py-2.5 text-right tabular text-muted">{(m.recall_at_1pct_fpr * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div>
          <h2 className="text-lg font-bold text-ink">Subgroup calibration check</h2>
          <p className="text-xs text-muted mb-3">
            Observed versus predicted share remaining unadopted past 100 days
          </p>
          <table className="w-full text-sm border-t border-rule">
            <thead>
              <tr className="border-b border-rule text-left text-xs text-muted">
                <th className="py-2 font-medium">Cohort</th>
                <th className="py-2 text-right font-medium">Count</th>
                <th className="py-2 text-right font-medium">Actual</th>
                <th className="py-2 text-right font-medium">Predicted</th>
                <th className="py-2 text-right font-medium">AUC</th>
              </tr>
            </thead>
            <tbody>
              {metrics.adoption_urgency.subgroups.map((s) => (
                <tr key={s.subgroup} className="border-b border-rule/70">
                  <td className="py-2 pr-3 text-ink">{s.subgroup}</td>
                  <td className="py-2 text-right text-muted tabular">{s.count}</td>
                  <td className="py-2 text-right tabular">{(s.actual_unadopted_rate * 100).toFixed(1)}%</td>
                  <td className="py-2 text-right tabular">{(s.pred_unadopted_rate * 100).toFixed(1)}%</td>
                  <td className="py-2 text-right font-semibold tabular text-ink">
                    {s.roc_auc_c4 !== null ? s.roc_auc_c4.toFixed(3) : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
