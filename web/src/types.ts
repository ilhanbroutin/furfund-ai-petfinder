import { PetProfileInput, CareCostBreakdown } from './ml/adoptionEngine';

export interface SamplePet {
  id: string;
  name: string;
  image: string;
  species: 'Dog' | 'Cat';
  breed_label: string;
  state_label: string;
  color_label: string;
  features: PetProfileInput;
  true_adoption_speed: number;
  oof_urgency_p4: number;
  care_cost: {
    expected_days: number;
    daily_rate_myr: number;
    food_boarding_myr: number;
    vaccination_myr: number;
    deworming_myr: number;
    sterilization_myr: number;
    vet_buffer_myr: number;
    total_myr: number;
    total_usd: number;
  };
}

export interface StudioSample {
  id: string;
  label: string;
  image: string;
  true_pawpularity: number;
  oof_pred: number;
}

export interface MetricsSummary {
  project: string;
  competition: string;
  pawpularity: {
    dataset: { name: string; rows: number; target_mean: number; target_std: number; cv_scheme: string };
    backbone: string;
    models: { name: string; oof_rmse: number; fold_rmses?: number[]; mean_attr_roc_auc?: number }[];
    improvement_vs_mean_rmse: number;
    improvement_vs_handcrafted_rmse: number;
    auxiliary_attr_aucs: Record<string, number>;
    crop_lift_validation: {
      n_heldout_images: number;
      mean_orig_score: number;
      mean_best_score: number;
      mean_delta: number;
      median_delta: number;
      p90_delta: number;
      pct_improved_gt_0_5: number;
      pct_improved_gt_2_0: number;
      pct_original_already_best: number;
      winner_counts: Record<string, number>;
    };
    error_analysis: {
      by_flag: { flag: string; count: number; mean_true: number; mean_pred: number; rmse: number }[];
      by_quintile: { quintile: string; count: number; mean_true: number; mean_pred: number; rmse: number; mae: number }[];
    };
    artifact: { size_mb: number; pt_vs_ort_max_abs_diff: number; opset: number };
  };
  adoption_urgency: {
    dataset: { name: string; rows: number; unique_rescuers: number; cv_scheme: string; sentiment_files_used: number };
    models: {
      name: string;
      log_loss: number;
      brier_score: number;
      qwk_argmax_expected: number;
      qwk_threshold_opt: number;
      unadopted_c4_roc_auc: number;
      unadopted_c4_pr_auc: number;
      slow_c34_roc_auc: number;
    }[];
    leakage_audit: {
      leaky_random_kfold: { log_loss: number; unadopted_c4_roc_auc: number };
      honest_rescuer_group_kfold: { log_loss: number; unadopted_c4_roc_auc: number };
      log_loss_optimism_gap: number;
      c4_auc_optimism_gap: number;
    };
    calibration: {
      temperature: number;
      brier_before: number;
      brier_after: number;
      bins_c4: { bin_center: number; mean_pred: number; empirical_rate: number; count: number }[];
    };
    subgroups: {
      subgroup: string;
      count: number;
      actual_unadopted_rate: number;
      pred_unadopted_rate: number;
      calibration_gap: number;
      roc_auc_c4: number | null;
      log_loss: number;
    }[];
    feature_importance: { feature: string; gain_pct: number }[];
    artifact: { size_kb: number; num_trees: number; python_export_max_raw_diff: number };
  };
  anti_abuse: {
    dataset: { name: string; total_sessions: number; fraud_rate: number; cv_scheme: string };
    models: { name: string; pr_auc: number; roc_auc: number; recall_at_1pct_fpr: number; f1_at_0_5: number }[];
    triage: {
      viral_legit_false_block_rule_pct: number;
      viral_legit_false_block_lgb_pct: number;
      allow_count: number;
      challenge_count: number;
      block_count: number;
    };
    budget_simulation_per_10k_actions: {
      match_per_action_usd: number;
      total_fraud_exposure_usd: number;
      leaked_static_rule_usd: number;
      leaked_lgb_block_only_usd: number;
      leaked_lgb_block_plus_challenge_usd: number;
      saved_vs_no_filter_usd: number;
      saved_vs_static_rule_usd: number;
    };
    by_archetype: Record<
      string,
      { count: number; is_fraud: number; mean_score: number; allow_pct: number; challenge_pct: number; block_pct: number }
    >;
    artifact: { size_kb: number; python_export_max_raw_diff: number };
  };
  unit_economics: {
    mau_basis: number;
    infra_cost_per_1k_mau_usd: number;
    payment_processing_fees_usd: number;
    total_cost_per_1k_mau_usd: number;
    direct_donations_usd: number;
    sponsor_match_usd: number;
    gross_raised_per_1k_mau_usd: number;
    net_to_animals_usd: number;
    net_margin_pct: number;
    roi_multiple_vs_infra: number;
    cost_comparison_vs_cloud_llm: { architecture: string; cost_per_1k_mau_usd: number }[];
  };
  bundle_sizes: {
    pawpularity_onnx_mb: number;
    adoption_json_kb: number;
    anti_abuse_json_kb: number;
  };
}

export interface DonationIntent {
  source: 'studio_card' | 'rescue_sponsor' | 'widget_sponsor';
  petName: string;
  amountRm: number;
  description: string;
  careCost?: CareCostBreakdown;
  onComplete?: (amountRm: number) => void;
}
