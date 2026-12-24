import {
  CompactLgbmModel,
  explainPathFeatures,
  predictMulticlassProb,
} from './lgbmEval';

export interface PetProfileInput {
  Type: number; // 1 Dog, 2 Cat
  Age: number; // months
  Breed1: number;
  Breed2: number;
  Gender: number; // 1 Male, 2 Female, 3 Mixed
  Color1: number;
  Color2: number;
  Color3: number;
  MaturitySize: number; // 1 S, 2 M, 3 L, 4 XL
  FurLength: number; // 1 Short, 2 Med, 3 Long
  Vaccinated: number; // 1 Yes, 2 No, 3 Not Sure
  Dewormed: number;
  Sterilized: number;
  Health: number; // 1 Healthy, 2 Minor Injury, 3 Serious Injury
  Quantity: number;
  Fee: number;
  State: number;
  VideoAmt: number;
  PhotoAmt: number;
  Description: string;
}

export interface CareCostBreakdown {
  expectedDays: number;
  dailyRateMyr: number;
  foodBoardingMyr: number;
  vaccinationMyr: number;
  dewormingMyr: number;
  sterilizationMyr: number;
  vetBufferMyr: number;
  totalMyr: number;
  totalUsd: number;
}

export interface AdoptionPrediction {
  probs: number[]; // length 5: [same day, 1-7d, 8-30d, 31-90d, >100d]
  urgencyPct: number; // P(Speed == 4) * 100
  slowPct: number; // P(Speed >= 3) * 100
  riskTier: 'CRITICAL' | 'HIGH' | 'MODERATE' | 'LOW';
  expectedDays: number;
  careCost: CareCostBreakdown;
  topFactors: { label: string; impact: 'risk' | 'protective'; magnitude: number }[];
}

const KEYWORD_PATTERNS: [string, RegExp][] = [
  ['kw_medical', /\b(injur|sick|vet|clinic|surgery|medical|wound|treat|fractur|tumor|fip|parvo|mange|blind|amput|disabled)\w*/i],
  ['kw_urgent', /\b(urgent|asap|emergency|help|critical|desperate|deadline|euthan|immediate|save)\w*/i],
  ['kw_rescue', /\b(rescu|stray|abandon|dump|street|highway|drain|found|orphan)\w*/i],
  ['kw_friendly', /\b(friendly|sweet|playful|gentle|affection|cuddly|loving|good with|calm|smart)\w*/i],
  ['kw_vaccinated', /\b(vaccin|vaxxed|deworm|shot)\w*/i],
  ['kw_spayed', /\b(spay|neuter|steril|fixed)\w*/i],
  ['kw_shy', /\b(shy|timid|scared|nervous|fearful|trauma)\w*/i],
];

const FEATURE_LABELS: Record<string, string> = {
  Age: 'Pet age (months)',
  log_age: 'Pet age profile',
  is_baby: 'Young puppy/kitten appeal',
  is_senior: 'Senior pet (3+ yrs)',
  Breed1: 'Breed demand profile',
  Breed2: 'Secondary breed mix',
  is_mixed_breed: 'Mixed local breed',
  Type: 'Species (Dog / Cat)',
  Color1: 'Primary coat color',
  is_dark_coat: 'Dark coat visibility effect',
  MaturitySize: 'Adult body size',
  FurLength: 'Coat length',
  Vaccinated: 'Vaccination status',
  Dewormed: 'Deworming status',
  Sterilized: 'Sterilization status',
  Health: 'Medical health condition',
  care_completeness_score: 'Medical readiness (0-3)',
  medical_need_flag: 'Active injury / illness',
  Quantity: 'Group / litter size',
  Fee: 'Adoption fee (MYR)',
  is_free: 'Zero adoption fee',
  State: 'Malaysian state demand',
  PhotoAmt: 'Number of listing photos',
  has_photo: 'Has listing photo',
  VideoAmt: 'Video included',
  desc_len: 'Description detail length',
  desc_word_count: 'Bio word count',
  desc_exclamations: 'Urgent punctuation in bio',
  desc_upper_ratio: 'All-caps emphasis in bio',
  kw_medical: 'Medical keywords in bio',
  kw_urgent: 'Urgent appeal keywords',
  kw_rescue: 'Rescue origin story',
  kw_friendly: 'Friendly temperament cues',
  kw_vaccinated: 'Vaccination mentioned',
  kw_spayed: 'Spay/neuter mentioned',
  kw_shy: 'Shy/fearful temperament',
};

let cachedModel: CompactLgbmModel | null = null;

export async function loadAdoptionModel(): Promise<CompactLgbmModel> {
  if (cachedModel) return cachedModel;
  const res = await fetch('./models/adoption_urgency_model.json');
  if (!res.ok) throw new Error(`Failed to load adoption model (${res.status})`);
  cachedModel = (await res.json()) as CompactLgbmModel;
  return cachedModel;
}

export function buildAdoptionFeatureVector(p: PetProfileInput): number[] {
  const age = Math.min(Math.max(Number(p.Age) || 0, 0), 300);
  const logAge = Math.log1p(age);
  const isBaby = age <= 3 ? 1 : 0;
  const isSenior = age >= 36 ? 1 : 0;
  const isMixed = p.Breed2 > 0 || [307, 266, 265, 299].includes(p.Breed1) ? 1 : 0;
  const isDarkCoat = p.Color1 === 1 || p.Color1 === 2 ? 1 : 0;
  const careComplete =
    (p.Vaccinated === 1 ? 1 : 0) + (p.Dewormed === 1 ? 1 : 0) + (p.Sterilized === 1 ? 1 : 0);
  const medNeed = p.Health >= 2 ? 1 : 0;
  const qty = Math.min(Math.max(Number(p.Quantity) || 1, 1), 50);
  const fee = Math.min(Math.max(Number(p.Fee) || 0, 0), 5000);
  const isFree = fee === 0 ? 1 : 0;
  const videoAmt = Math.min(Math.max(Number(p.VideoAmt) || 0, 0), 20);
  const photoAmt = Math.min(Math.max(Number(p.PhotoAmt) || 0, 0), 50);
  const hasPhoto = photoAmt > 0 ? 1 : 0;

  const desc = (p.Description || '').toString();
  const descLen = Math.min(desc.length, 5000);
  const trimmed = desc.trim();
  const wordCount = trimmed ? Math.min(trimmed.split(/\s+/).length, 1000) : 0;
  const excl = Math.min((desc.match(/!/g) || []).length, 30);
  let upperCount = 0;
  for (let i = 0; i < desc.length; i++) {
    const ch = desc[i];
    if (ch >= 'A' && ch <= 'Z') upperCount++;
  }
  const upperRatio = upperCount / Math.max(desc.length, 1);

  const kwVals = KEYWORD_PATTERNS.map(([, re]) => (re.test(desc) ? 1 : 0));

  return [
    p.Type,
    age,
    logAge,
    isBaby,
    isSenior,
    p.Breed1,
    p.Breed2,
    isMixed,
    p.Gender,
    p.Color1,
    p.Color2,
    p.Color3,
    isDarkCoat,
    p.MaturitySize,
    p.FurLength,
    p.Vaccinated,
    p.Dewormed,
    p.Sterilized,
    p.Health,
    careComplete,
    medNeed,
    qty,
    fee,
    isFree,
    p.State,
    videoAmt,
    photoAmt,
    hasPhoto,
    descLen,
    wordCount,
    excl,
    upperRatio,
    ...kwVals,
  ];
}

export function computeCareCost(p: PetProfileInput, expectedDays: number, model: CompactLgbmModel): CareCostBreakdown {
  const priors = model.cost_priors_myr ?? {
    daily_cat_small: 4.5,
    daily_med_dog: 7.0,
    daily_large_dog: 10.0,
    max_days_cap: 120,
    vaccination: 45,
    deworming: 20,
    sterilization_cat: 120,
    sterilization_dog: 180,
    vet_minor_injury: 250,
    vet_serious_injury: 650,
    myr_per_usd: 4.45,
  };
  const daysCapped = Math.min(Math.max(expectedDays, 1), priors.max_days_cap);
  const isCat = p.Type === 2;
  const dailyRate = isCat || p.MaturitySize === 1 ? priors.daily_cat_small : p.MaturitySize === 2 ? priors.daily_med_dog : priors.daily_large_dog;
  const foodBoarding = Math.round(daysCapped * dailyRate);
  const vacc = p.Vaccinated === 1 ? 0 : priors.vaccination;
  const deworm = p.Dewormed === 1 ? 0 : priors.deworming;
  const ster = p.Sterilized === 1 ? 0 : isCat ? priors.sterilization_cat : priors.sterilization_dog;
  const vet = p.Health === 2 ? priors.vet_minor_injury : p.Health >= 3 ? priors.vet_serious_injury : 0;
  const totalMyr = foodBoarding + vacc + deworm + ster + vet;
  return {
    expectedDays: Math.round(expectedDays * 10) / 10,
    dailyRateMyr: dailyRate,
    foodBoardingMyr: foodBoarding,
    vaccinationMyr: vacc,
    dewormingMyr: deworm,
    sterilizationMyr: ster,
    vetBufferMyr: vet,
    totalMyr,
    totalUsd: Math.round((totalMyr / priors.myr_per_usd) * 100) / 100,
  };
}

export function predictAdoptionUrgency(model: CompactLgbmModel, p: PetProfileInput): AdoptionPrediction {
  const x = buildAdoptionFeatureVector(p);
  const probs = predictMulticlassProb(model, x);
  const daysByClass = model.expected_days_by_class ?? [0.5, 4, 19, 60, 145];
  const expectedDays = probs.reduce((acc, pr, i) => acc + pr * daysByClass[i], 0);
  const urgencyPct = Math.round(probs[4] * 1000) / 10;
  const slowPct = Math.round((probs[3] + probs[4]) * 1000) / 10;
  const riskTier =
    urgencyPct >= 45 ? 'CRITICAL' : urgencyPct >= 32 ? 'HIGH' : urgencyPct >= 20 ? 'MODERATE' : 'LOW';

  const rawFactors = explainPathFeatures(model, x, 4).slice(0, 6);
  const seen = new Set<string>();
  const topFactors: { label: string; impact: 'risk' | 'protective'; magnitude: number }[] = [];
  for (const f of rawFactors) {
    const label = FEATURE_LABELS[f.feature] ?? f.feature;
    if (seen.has(label)) continue;
    seen.add(label);
    topFactors.push({
      label,
      impact: f.score >= 0 ? 'risk' : 'protective',
      magnitude: Math.min(100, Math.round(Math.abs(f.score) * 110)),
    });
    if (topFactors.length === 4) break;
  }

  return {
    probs,
    urgencyPct,
    slowPct,
    riskTier,
    expectedDays: Math.round(expectedDays * 10) / 10,
    careCost: computeCareCost(p, expectedDays, model),
    topFactors,
  };
}
