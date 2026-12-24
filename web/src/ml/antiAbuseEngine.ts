import { CompactLgbmModel, explainPathFeatures, predictBinaryProb } from './lgbmEval';

export interface SessionTelemetry {
  events_per_min_ip: number;
  events_per_hour_device: number;
  median_dwell_sec: number;
  interaction_entropy: number;
  photo_phash_dup_count: number;
  referral_reciprocity_ratio: number;
  account_age_days: number;
  subnet_fanout_1h: number;
  checkout_abandon_ratio: number;
  viewport_anomaly: number;
  hour_burst_zscore: number;
  campaign_concentration: number;
  scroll_depth_pct: number;
  pointer_jitter_score: number;
}

export interface AbuseAssessment {
  fraudProb: number;
  riskPct: number;
  decision: 'ALLOW' | 'CHALLENGE' | 'BLOCK';
  sponsorMatchEligible: boolean;
  triggers: { feature: string; label: string; direction: 'risk' | 'safe'; strength: number }[];
}

const TELEMETRY_LABELS: Record<string, string> = {
  events_per_min_ip: 'IP event burst rate',
  events_per_hour_device: 'Device hourly velocity',
  median_dwell_sec: 'Page dwell time',
  interaction_entropy: 'Interaction randomness',
  photo_phash_dup_count: 'Duplicate photo pHash count',
  referral_reciprocity_ratio: 'Referral ring reciprocity',
  account_age_days: 'Account age',
  subnet_fanout_1h: 'Subnet fan-out (1h)',
  checkout_abandon_ratio: 'Checkout abandon ratio',
  viewport_anomaly: 'Headless viewport anomaly',
  hour_burst_zscore: 'Traffic burst z-score',
  campaign_concentration: 'Single-campaign focus',
  scroll_depth_pct: 'Scroll depth engagement',
  pointer_jitter_score: 'Human pointer jitter',
};

export const TRAFFIC_PRESETS: { id: string; name: string; tag: string; desc: string; data: SessionTelemetry }[] = [
  {
    id: 'legit_donor',
    name: 'Genuine Donor',
    tag: 'SAFE',
    desc: 'Returning pet lover browsing shelters organically and completing a micro-donation.',
    data: {
      events_per_min_ip: 1.2,
      events_per_hour_device: 3.5,
      median_dwell_sec: 48,
      interaction_entropy: 2.6,
      photo_phash_dup_count: 0,
      referral_reciprocity_ratio: 0.05,
      account_age_days: 240,
      subnet_fanout_1h: 2,
      checkout_abandon_ratio: 0.15,
      viewport_anomaly: 0,
      hour_burst_zscore: 0.1,
      campaign_concentration: 0.28,
      scroll_depth_pct: 74,
      pointer_jitter_score: 0.78,
    },
  },
  {
    id: 'viral_spike',
    name: 'Viral Creator Spike',
    tag: 'HARD NEG',
    desc: 'TikTok rescue video brings sudden burst traffic, but diverse humans scroll & dwell normally.',
    data: {
      events_per_min_ip: 6.8,
      events_per_hour_device: 4.5,
      median_dwell_sec: 39,
      interaction_entropy: 2.35,
      photo_phash_dup_count: 0,
      referral_reciprocity_ratio: 0.12,
      account_age_days: 45,
      subnet_fanout_1h: 6,
      checkout_abandon_ratio: 0.35,
      viewport_anomaly: 0,
      hour_burst_zscore: 3.8,
      campaign_concentration: 0.78,
      scroll_depth_pct: 66,
      pointer_jitter_score: 0.72,
    },
  },
  {
    id: 'click_farm',
    name: 'Headless Click-Farm',
    tag: 'BOT',
    desc: 'High-velocity scripted clicks with zero scroll depth, flat pointer movement & headless viewport.',
    data: {
      events_per_min_ip: 18.5,
      events_per_hour_device: 42,
      median_dwell_sec: 2.8,
      interaction_entropy: 0.85,
      photo_phash_dup_count: 2,
      referral_reciprocity_ratio: 0.42,
      account_age_days: 1.5,
      subnet_fanout_1h: 19,
      checkout_abandon_ratio: 0.88,
      viewport_anomaly: 1,
      hour_burst_zscore: 5.1,
      campaign_concentration: 0.92,
      scroll_depth_pct: 12,
      pointer_jitter_score: 0.11,
    },
  },
  {
    id: 'photo_farmer',
    name: 'Duplicate Photo Farmer',
    tag: 'ABUSE',
    desc: 'Human-like dwell time, but repeatedly uploads scraped pet photos to farm sponsor credits.',
    data: {
      events_per_min_ip: 2.4,
      events_per_hour_device: 7.5,
      median_dwell_sec: 26,
      interaction_entropy: 2.0,
      photo_phash_dup_count: 7,
      referral_reciprocity_ratio: 0.25,
      account_age_days: 14,
      subnet_fanout_1h: 4,
      checkout_abandon_ratio: 0.52,
      viewport_anomaly: 0,
      hour_burst_zscore: 1.4,
      campaign_concentration: 0.65,
      scroll_depth_pct: 49,
      pointer_jitter_score: 0.52,
    },
  },
  {
    id: 'referral_ring',
    name: 'Referral Ring',
    tag: 'ABUSE',
    desc: 'Coordinated group bouncing mutual referral links to drain matching pool bonuses.',
    data: {
      events_per_min_ip: 3.8,
      events_per_hour_device: 11,
      median_dwell_sec: 15,
      interaction_entropy: 1.7,
      photo_phash_dup_count: 2,
      referral_reciprocity_ratio: 0.84,
      account_age_days: 9,
      subnet_fanout_1h: 11,
      checkout_abandon_ratio: 0.62,
      viewport_anomaly: 0,
      hour_burst_zscore: 2.3,
      campaign_concentration: 0.86,
      scroll_depth_pct: 36,
      pointer_jitter_score: 0.42,
    },
  },
];

let cachedModel: CompactLgbmModel | null = null;

export async function loadAntiAbuseModel(): Promise<CompactLgbmModel> {
  if (cachedModel) return cachedModel;
  const res = await fetch('./models/anti_abuse_model.json');
  if (!res.ok) throw new Error(`Failed to load anti-abuse model (${res.status})`);
  cachedModel = (await res.json()) as CompactLgbmModel;
  return cachedModel;
}

export function telemetryToVector(model: CompactLgbmModel, t: SessionTelemetry): number[] {
  return model.feature_names.map((name) => Number((t as unknown as Record<string, number>)[name] ?? 0));
}

export function assessSession(model: CompactLgbmModel, t: SessionTelemetry): AbuseAssessment {
  const x = telemetryToVector(model, t);
  const prob = predictBinaryProb(model, x);
  const allowMax = model.thresholds?.allow_max ?? 0.35;
  const blockMin = model.thresholds?.block_min ?? 0.7;
  const decision: AbuseAssessment['decision'] =
    prob >= blockMin ? 'BLOCK' : prob >= allowMax ? 'CHALLENGE' : 'ALLOW';

  const triggers = explainPathFeatures(model, x, null)
    .slice(0, 5)
    .map((f) => ({
      feature: f.feature,
      label: TELEMETRY_LABELS[f.feature] ?? f.feature,
      direction: (f.score >= 0 ? 'risk' : 'safe') as 'risk' | 'safe',
      strength: Math.min(100, Math.round(Math.abs(f.score) * 28)),
    }));

  return {
    fraudProb: prob,
    riskPct: Math.round(prob * 1000) / 10,
    decision,
    sponsorMatchEligible: decision === 'ALLOW',
    triggers,
  };
}
