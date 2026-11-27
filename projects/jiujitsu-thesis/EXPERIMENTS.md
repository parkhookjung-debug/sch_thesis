# 실험·검증·개발 산출물 목록

## 최종 논문에 정리한 후속 실험

다음은 검토 반영 원고 Table 7의 기존 결과다. 단위와 개발·독립·실사용 조건을 함께 읽어야 한다. 최신 결론은 [최종 원고](README.md#최종-원고)를 따른다.

| Approach | Main result | Verdict |
| --- | --- | --- |
| Video tracking + leg reassignment | Development swaps 208 → 104; independent live accuracy 0.575 → 0.345 | Not confirmed in independent test |
| Masking the opponent | Development swaps 208 → 108; independent live accuracy 0.575 → 0.469 | Not confirmed in independent test |
| Video-based swap warning | Development AUROC 0.840; independent live 0.530 (score 0.660) | Failed independent test |
| Mask tracking → mask-conditioned pose | Live third-person jump rate 34% → 13% | Not a candidate |
| Better first-frame assignment | Live accuracy 0.618; cross-validated accuracy change −0.079 | Not a candidate |
| Start-mask correction, simulated clicks | Swap rate 0.153 → 0.097; accuracy 0.636 → 0.692 | Passed on development data |
| Automatic start and clicks | Accuracy 0.387 | Failed |
| Training with pasted opponent legs | Swap rate 0.230 → 0.217; missing 120 → 172 | Failed |
| Real-use check, human clicks on new matches | Judged swap rate 0.320 → 0.348 | Failed |
| Joint-specified input, simulated clicks | Unclicked-joint swap 0.183 → 0.129; accuracy 0.510 → 0.482 | Failed |

## 전체 산출물 디렉터리

초기 탐색과 후속 개발·도구 검증을 포함해 현재 확보한 구조화된 산출물의 디렉터리 390개를 연결했다. 파일 수는 보존된 파일의 수이며 정확도·관절 수·성공 실험 수를 뜻하지 않는다. 기계 판독용 전체 목록은 [catalog/experiments.tsv](catalog/experiments.tsv)다.

`SYNTHETIC`, `smoke`, `QA` 표기는 인공 자료·도구 검증 기록으로 구분해 읽는다. 최종 논문의 성능 수치와 평가 표본은 최종 원고에 명시한 주 평가 자료를 기준으로 한다.

| 산출물 디렉터리 | 보존 파일 | MiB | 연결 문서 |
|---|---:|---:|---|
| `environment_video_batch_v2` | [18개](project/data/derived/environment_video_batch_v2/) | 8.42 | 목록 내 산출물 확인 |
| `two_athlete` | [7개](project/data/derived/two_athlete/) | 0.03 | [two_athlete_tracking.md](project/docs/two_athlete_tracking.md) |
| `agreement_v89` | [2개](project/data/derived/two_athlete/agreement_v89/) | 0.00 | [agreement_v89.md](project/docs/agreement_v89.md) · [agreement_v89b.md](project/docs/agreement_v89b.md) |
| `ai_owner_audit_v1` | [2개](project/data/derived/two_athlete/ai_owner_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `ai_owner_inspect_v1` | [1개](project/data/derived/two_athlete/ai_owner_inspect_v1/) | 0.02 | 목록 내 산출물 확인 |
| `ai_owner_install_v1` | [2개](project/data/derived/two_athlete/ai_owner_install_v1/) | 0.05 | 목록 내 산출물 확인 |
| `ai_owner_preview_v1` | [1개](project/data/derived/two_athlete/ai_owner_preview_v1/) | 0.00 | 목록 내 산출물 확인 |
| `ai_owner_probe_v1` | [2개](project/data/derived/two_athlete/ai_owner_probe_v1/) | 0.00 | 목록 내 산출물 확인 |
| `ai_owner_rank_only_v1` | [41개](project/data/derived/two_athlete/ai_owner_rank_only_v1/) | 0.11 | 목록 내 산출물 확인 |
| `ai_owner_v1` | [45개](project/data/derived/two_athlete/ai_owner_v1/) | 0.33 | [ai_owner_v1.md](project/docs/ai_owner_v1.md) |
| `ai_video_audit_v2` | [2개](project/data/derived/two_athlete/ai_video_audit_v2/) | 0.00 | 목록 내 산출물 확인 |
| `ai_video_install_v2` | [2개](project/data/derived/two_athlete/ai_video_install_v2/) | 0.01 | 목록 내 산출물 확인 |
| `ai_video_labels_v2` | [4개](project/data/derived/two_athlete/ai_video_labels_v2/) | 0.09 | [ai_video_labels_v2.md](project/docs/ai_video_labels_v2.md) |
| `ai_video_review_qa_v2` | [2개](project/data/derived/two_athlete/ai_video_review_qa_v2/) | 0.04 | 목록 내 산출물 확인 |
| `audit_yolo11x` | [1개](project/data/derived/two_athlete/audit_yolo11x/) | 0.36 | 목록 내 산출물 확인 |
| `body_chain_audit_v1` | [1개](project/data/derived/two_athlete/body_chain_audit_v1/) | 0.01 | 목록 내 산출물 확인 |
| `body_chain_compare_v1` | [93개](project/data/derived/two_athlete/body_chain_compare_v1/) | 1.66 | 목록 내 산출물 확인 |
| `body_chain_diagnostics_v1` | [1개](project/data/derived/two_athlete/body_chain_diagnostics_v1/) | 0.02 | 목록 내 산출물 확인 |
| `body_chain_fit_v1` | [39개](project/data/derived/two_athlete/body_chain_fit_v1/) | 0.58 | 목록 내 산출물 확인 |
| `body_chain_packet_v1` | [92개](project/data/derived/two_athlete/body_chain_packet_v1/) | 9.63 | 목록 내 산출물 확인 |
| `buctd_audit_v1` | [3개](project/data/derived/two_athlete/buctd_audit_v1/) | 0.02 | 목록 내 산출물 확인 |
| `buctd_compare_v2` | [88개](project/data/derived/two_athlete/buctd_compare_v2/) | 3.27 | 목록 내 산출물 확인 |
| `buctd_domain_audit_v1` | [1개](project/data/derived/two_athlete/buctd_domain_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `buctd_domain_install_v2` | [1개](project/data/derived/two_athlete/buctd_domain_install_v2/) | 0.03 | 목록 내 산출물 확인 |
| `buctd_domain_live_probe_v1` | [1개](project/data/derived/two_athlete/buctd_domain_live_probe_v1/) | 0.00 | 목록 내 산출물 확인 |
| `buctd_domain_preview_v1` | [1개](project/data/derived/two_athlete/buctd_domain_preview_v1/) | 0.00 | 목록 내 산출물 확인 |
| `buctd_domain_v2` | [52개](project/data/derived/two_athlete/buctd_domain_v2/) | 0.88 | [buctd_domain_v2.md](project/docs/buctd_domain_v2.md) |
| `buctd_install_v1` | [1개](project/data/derived/two_athlete/buctd_install_v1/) | 0.05 | 목록 내 산출물 확인 |
| `buctd_replay_v1` | [1개](project/data/derived/two_athlete/buctd_replay_v1/) | 0.00 | 목록 내 산출물 확인 |
| `buctd_upright_v1` | [86개](project/data/derived/two_athlete/buctd_upright_v1/) | 1.51 | 목록 내 산출물 확인 |
| `candidate_validator_audit_v1` | [2개](project/data/derived/two_athlete/candidate_validator_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `candidate_validator_install_v1` | [2개](project/data/derived/two_athlete/candidate_validator_install_v1/) | 0.03 | 목록 내 산출물 확인 |
| `candidate_validator_v1` | [43개](project/data/derived/two_athlete/candidate_validator_v1/) | 2.10 | [candidate_validator_v1.md](project/docs/candidate_validator_v1.md) |
| `causal_leg_audit_v1` | [1개](project/data/derived/two_athlete/causal_leg_audit_v1/) | 0.01 | 목록 내 산출물 확인 |
| `causal_leg_compare_v1` | [12개](project/data/derived/two_athlete/causal_leg_compare_v1/) | 3.58 | 목록 내 산출물 확인 |
| `contact_feature_audit_v2` | [2개](project/data/derived/two_athlete/contact_feature_audit_v2/) | 0.00 | 목록 내 산출물 확인 |
| `contact_feature_install_v2` | [2개](project/data/derived/two_athlete/contact_feature_install_v2/) | 0.06 | 목록 내 산출물 확인 |
| `contact_feature_v1` | [12개](project/data/derived/two_athlete/contact_feature_v1/) | 0.07 | 목록 내 산출물 확인 |
| `contact_feature_v2` | [12개](project/data/derived/two_athlete/contact_feature_v2/) | 0.07 | [contact_feature_v2.md](project/docs/contact_feature_v2.md) |
| `contact_head_clean_v1` | [24개](project/data/derived/two_athlete/contact_head_clean_v1/) | 0.26 | 목록 내 산출물 확인 |
| `contact_head_easy_v1` | [24개](project/data/derived/two_athlete/contact_head_easy_v1/) | 0.26 | 목록 내 산출물 확인 |
| `contact_head_occlusion_direct_v1` | [24개](project/data/derived/two_athlete/contact_head_occlusion_direct_v1/) | 0.26 | 목록 내 산출물 확인 |
| `contact_head_occlusion_v1` | [24개](project/data/derived/two_athlete/contact_head_occlusion_v1/) | 0.26 | 목록 내 산출물 확인 |
| `contact_head_spatial_clean_v1` | [25개](project/data/derived/two_athlete/contact_head_spatial_clean_v1/) | 0.26 | 목록 내 산출물 확인 |
| `contact_head_spatial_occlusion_v1` | [25개](project/data/derived/two_athlete/contact_head_spatial_occlusion_v1/) | 0.26 | 목록 내 산출물 확인 |
| `contact_learning_audit_v1` | [1개](project/data/derived/two_athlete/contact_learning_audit_v1/) | 0.01 | 목록 내 산출물 확인 |
| `contact_new_video_probe_v1` | [29개](project/data/derived/two_athlete/contact_new_video_probe_v1/) | 0.31 | 목록 내 산출물 확인 |
| `contact_new_video_probe_v2` | [42개](project/data/derived/two_athlete/contact_new_video_probe_v2/) | 0.88 | 목록 내 산출물 확인 |
| `contact_new_video_probe_v3` | [43개](project/data/derived/two_athlete/contact_new_video_probe_v3/) | 0.88 | 목록 내 산출물 확인 |
| `contact_pair_features_v1` | [23개](project/data/derived/two_athlete/contact_pair_features_v1/) | 0.27 | 목록 내 산출물 확인 |
| `contact_sources_v1` | [14개](project/data/derived/two_athlete/contact_sources_v1/) | 3.60 | 목록 내 산출물 확인 |
| `cotracker3_render_resume_test` | [2개](project/data/derived/two_athlete/cotracker3_render_resume_test/) | 0.57 | 목록 내 산출물 확인 |
| `cotracker3_short_v1` | [5개](project/data/derived/two_athlete/cotracker3_short_v1/) | 0.60 | [cotracker3_short_v1.md](project/docs/cotracker3_short_v1.md) |
| `cotracker3_six_second_audit_v1` | [3개](project/data/derived/two_athlete/cotracker3_six_second_audit_v1/) | 0.01 | 목록 내 산출물 확인 |
| `cotracker3_six_second_diagnostics_v1` | [5개](project/data/derived/two_athlete/cotracker3_six_second_diagnostics_v1/) | 1.71 | 목록 내 산출물 확인 |
| `cotracker3_six_second_v1` | [4개](project/data/derived/two_athlete/cotracker3_six_second_v1/) | 1.71 | [cotracker3_six_second_v1.md](project/docs/cotracker3_six_second_v1.md) |
| `cross_model_temporal_audit_v1` | [825개](project/data/derived/two_athlete/cross_model_temporal_audit_v1/) | 10.57 | 목록 내 산출물 확인 |
| `cross_model_temporal_dedup_v1` | [201개](project/data/derived/two_athlete/cross_model_temporal_dedup_v1/) | 2.90 | 목록 내 산출물 확인 |
| `cross_model_temporal_install_v1` | [2개](project/data/derived/two_athlete/cross_model_temporal_install_v1/) | 0.01 | 목록 내 산출물 확인 |
| `cross_model_temporal_v1` | [205개](project/data/derived/two_athlete/cross_model_temporal_v1/) | 3.54 | [cross_model_temporal_v1.md](project/docs/cross_model_temporal_v1.md) |
| `cross_video_mask_v1` | [15개](project/data/derived/two_athlete/cross_video_mask_v1/) | 0.15 | [cross_video_mask_v1.md](project/docs/cross_video_mask_v1.md) |
| `cross_video_pose_v1` | [13개](project/data/derived/two_athlete/cross_video_pose_v1/) | 0.12 | [cross_video_pose_v1.md](project/docs/cross_video_pose_v1.md) |
| `demo_intake_v1` | [2개](project/data/derived/two_athlete/demo_intake_v1/) | 0.00 | 목록 내 산출물 확인 |
| `demo_upper_v1` | [1개](project/data/derived/two_athlete/demo_upper_v1/) | 0.03 | 목록 내 산출물 확인 |
| `detrpose_v1` | [4개](project/data/derived/two_athlete/detrpose_v1/) | 0.04 | [pave_detrpose_v1.md](project/docs/pave_detrpose_v1.md) |
| `detrpose_v2` | [14개](project/data/derived/two_athlete/detrpose_v2/) | 0.26 | 목록 내 산출물 확인 |
| `early_sources_v1` | [10개](project/data/derived/two_athlete/early_sources_v1/) | 1.96 | 목록 내 산출물 확인 |
| `early_upper_audit_v2` | [2개](project/data/derived/two_athlete/early_upper_audit_v2/) | 0.06 | 목록 내 산출물 확인 |
| `early_upper_late_v1` | [27개](project/data/derived/two_athlete/early_upper_late_v1/) | 0.27 | 목록 내 산출물 확인 |
| `early_upper_prefix_v1` | [26개](project/data/derived/two_athlete/early_upper_prefix_v1/) | 0.28 | 목록 내 산출물 확인 |
| `early_upper_prompt_direct_v1` | [27개](project/data/derived/two_athlete/early_upper_prompt_direct_v1/) | 0.27 | 목록 내 산출물 확인 |
| `early_upper_prompt_v1` | [27개](project/data/derived/two_athlete/early_upper_prompt_v1/) | 0.27 | 목록 내 산출물 확인 |
| `early_upper_video_compare_v1` | [54개](project/data/derived/two_athlete/early_upper_video_compare_v1/) | 1.43 | 목록 내 산출물 확인 |
| `early_upper_video_prefix_v1` | [54개](project/data/derived/two_athlete/early_upper_video_prefix_v1/) | 1.04 | 목록 내 산출물 확인 |
| `early_upper_zero_v1` | [27개](project/data/derived/two_athlete/early_upper_zero_v1/) | 0.27 | 목록 내 산출물 확인 |
| `eda_v98` | [1개](project/data/derived/two_athlete/eda_v98/) | 0.01 | [eda_v98.md](project/docs/eda_v98.md) |
| `eda_v99` | [1개](project/data/derived/two_athlete/eda_v99/) | 0.02 | 목록 내 산출물 확인 |
| `environment_comparison_v1` | [1개](project/data/derived/two_athlete/environment_comparison_v1/) | 0.02 | 목록 내 산출물 확인 |
| `environment_pose_v1` | [66개](project/data/derived/two_athlete/environment_pose_v1/) | 1.31 | 목록 내 산출물 확인 |
| `environment_review_v1` | [2개](project/data/derived/two_athlete/environment_review_v1/) | 0.05 | 목록 내 산출물 확인 |
| `eval_inference_h82` | [175개](project/data/derived/two_athlete/eval_inference_h82/) | 30.85 | 목록 내 산출물 확인 |
| `eval_inference_v77` | [346개](project/data/derived/two_athlete/eval_inference_v77/) | 47.47 | 목록 내 산출물 확인 |
| `eval_inference_v80` | [84개](project/data/derived/two_athlete/eval_inference_v80/) | 8.79 | 목록 내 산출물 확인 |
| `eval_keyframes_h82` | [50개](project/data/derived/two_athlete/eval_keyframes_h82/) | 0.09 | 목록 내 산출물 확인 |
| `eval_keyframes_v76` | [125개](project/data/derived/two_athlete/eval_keyframes_v76/) | 9.06 | 목록 내 산출물 확인 |
| `eval_keyframes_v77` | [129개](project/data/derived/two_athlete/eval_keyframes_v77/) | 0.71 | 목록 내 산출물 확인 |
| `eval_keyframes_v79` | [144개](project/data/derived/two_athlete/eval_keyframes_v79/) | 1.07 | 목록 내 산출물 확인 |
| `eval_v112_oracle` | [2개](project/data/derived/two_athlete/eval_v112_oracle/) | 0.01 | 목록 내 산출물 확인 |
| `eval_v77_SYNTHETIC_smoke` | [65개](project/data/derived/two_athlete/eval_v77_SYNTHETIC_smoke/) | 0.78 | 목록 내 산출물 확인 |
| `eval_v79_SYNTHETIC_smoke` | [57개](project/data/derived/two_athlete/eval_v79_SYNTHETIC_smoke/) | 1.63 | 목록 내 산출물 확인 |
| `eval_v83_interim` | [4개](project/data/derived/two_athlete/eval_v83_interim/) | 1.04 | 목록 내 산출물 확인 |
| `eval_v84_interim` | [4개](project/data/derived/two_athlete/eval_v84_interim/) | 1.05 | 목록 내 산출물 확인 |
| `eval_v87_results` | [5개](project/data/derived/two_athlete/eval_v87_results/) | 1.39 | 목록 내 산출물 확인 |
| `eval_v88_merged_annotations` | [59개](project/data/derived/two_athlete/eval_v88_merged_annotations/) | 0.42 | 목록 내 산출물 확인 |
| `eval_v88_results` | [5개](project/data/derived/two_athlete/eval_v88_results/) | 1.40 | 목록 내 산출물 확인 |
| `eval_v91_oks` | [4개](project/data/derived/two_athlete/eval_v91_oks/) | 0.01 | 목록 내 산출물 확인 |
| `eval_v91b_extra` | [2개](project/data/derived/two_athlete/eval_v91b_extra/) | 0.00 | 목록 내 산출물 확인 |
| `eval_v92_warn` | [1개](project/data/derived/two_athlete/eval_v92_warn/) | 0.01 | 목록 내 산출물 확인 |
| `eval_v93_vidwarn` | [1개](project/data/derived/two_athlete/eval_v93_vidwarn/) | 0.01 | 목록 내 산출물 확인 |
| `eval_v94_longtrack` | [1개](project/data/derived/two_athlete/eval_v94_longtrack/) | 0.01 | 목록 내 산출물 확인 |
| `eval_v95_combo` | [1개](project/data/derived/two_athlete/eval_v95_combo/) | 0.01 | 목록 내 산출물 확인 |
| `eval_v98_merged` | [429개](project/data/derived/two_athlete/eval_v98_merged/) | 50.10 | 목록 내 산출물 확인 |
| `expanded_weak_v1` | [17개](project/data/derived/two_athlete/expanded_weak_v1/) | 0.35 | 목록 내 산출물 확인 |
| `expanded_weak_v2` | [24개](project/data/derived/two_athlete/expanded_weak_v2/) | 0.41 | [expanded_weak_v2.md](project/docs/expanded_weak_v2.md) |
| `extension_realtime_replay_v1` | [10개](project/data/derived/two_athlete/extension_realtime_replay_v1/) | 0.30 | 목록 내 산출물 확인 |
| `extension_realtime_replay_v2` | [10개](project/data/derived/two_athlete/extension_realtime_replay_v2/) | 0.36 | 목록 내 산출물 확인 |
| `extension_realtime_replay_v3` | [10개](project/data/derived/two_athlete/extension_realtime_replay_v3/) | 0.31 | 목록 내 산출물 확인 |
| `extension_warning_audit_v1` | [1개](project/data/derived/two_athlete/extension_warning_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `extension_warning_shadow_v1` | [7개](project/data/derived/two_athlete/extension_warning_shadow_v1/) | 0.92 | 목록 내 산출물 확인 |
| `finetune_v117` | [1개](project/data/derived/two_athlete/finetune_v117/) | 0.02 | 목록 내 산출물 확인 |
| `flow_roi_audit_v1` | [1개](project/data/derived/two_athlete/flow_roi_audit_v1/) | 0.01 | 목록 내 산출물 확인 |
| `flow_roi_compare_v1` | [89개](project/data/derived/two_athlete/flow_roi_compare_v1/) | 4.18 | 목록 내 산출물 확인 |
| `flow_roi_packet_v1` | [1개](project/data/derived/two_athlete/flow_roi_packet_v1/) | 0.57 | 목록 내 산출물 확인 |
| `flow_roi_reinfer_v1` | [2개](project/data/derived/two_athlete/flow_roi_reinfer_v1/) | 0.00 | 목록 내 산출물 확인 |
| `followup10_v113` | [177개](project/data/derived/two_athlete/followup10_v113/) | 2.70 | 목록 내 산출물 확인 |
| `followup11_v114` | [39개](project/data/derived/two_athlete/followup11_v114/) | 1.80 | 목록 내 산출물 확인 |
| `followup12_v115` | [178개](project/data/derived/two_athlete/followup12_v115/) | 3.13 | 목록 내 산출물 확인 |
| `followup13_v116` | [317개](project/data/derived/two_athlete/followup13_v116/) | 7.25 | 목록 내 산출물 확인 |
| `followup15_v118` | [46개](project/data/derived/two_athlete/followup15_v118/) | 36.76 | 목록 내 산출물 확인 |
| `followup16_v119` | [156개](project/data/derived/two_athlete/followup16_v119/) | 5.34 | 목록 내 산출물 확인 |
| `followup2_v100` | [79개](project/data/derived/two_athlete/followup2_v100/) | 19.54 | 목록 내 산출물 확인 |
| `followup3_v101` | [49개](project/data/derived/two_athlete/followup3_v101/) | 42.12 | 목록 내 산출물 확인 |
| `followup4_v102` | [107개](project/data/derived/two_athlete/followup4_v102/) | 3.30 | 목록 내 산출물 확인 |
| `followup5_v103` | [104개](project/data/derived/two_athlete/followup5_v103/) | 2.50 | 목록 내 산출물 확인 |
| `followup6_v105` | [308개](project/data/derived/two_athlete/followup6_v105/) | 5.80 | 목록 내 산출물 확인 |
| `followup7_v106` | [157개](project/data/derived/two_athlete/followup7_v106/) | 3.20 | 목록 내 산출물 확인 |
| `followup8_v110` | [5개](project/data/derived/two_athlete/followup8_v110/) | 0.02 | 목록 내 산출물 확인 |
| `followup9_v111` | [370개](project/data/derived/two_athlete/followup9_v111/) | 13.40 | 목록 내 산출물 확인 |
| `followup9_v111d` | [2개](project/data/derived/two_athlete/followup9_v111d/) | 0.09 | 목록 내 산출물 확인 |
| `ground_candidates_v1` | [4개](project/data/derived/two_athlete/ground_candidates_v1/) | 0.09 | 목록 내 산출물 확인 |
| `hard_contact_intake_v1` | [1개](project/data/derived/two_athlete/hard_contact_intake_v1/) | 0.03 | 목록 내 산출물 확인 |
| `harmony_audit_v1` | [1개](project/data/derived/two_athlete/harmony_audit_v1/) | 0.01 | 목록 내 산출물 확인 |
| `harmony_contact_audit_v1` | [1개](project/data/derived/two_athlete/harmony_contact_audit_v1/) | 0.02 | 목록 내 산출물 확인 |
| `harmony_external_v82` | [53개](project/data/derived/two_athlete/harmony_external_v82/) | 0.90 | 목록 내 산출물 확인 |
| `heatmap_focus_audit_v1` | [2개](project/data/derived/two_athlete/heatmap_focus_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `heatmap_focus_install_v1` | [2개](project/data/derived/two_athlete/heatmap_focus_install_v1/) | 0.02 | 목록 내 산출물 확인 |
| `heatmap_focus_v1` | [15개](project/data/derived/two_athlete/heatmap_focus_v1/) | 0.15 | [heatmap_focus_v1.md](project/docs/heatmap_focus_v1.md) |
| `heel_binary_comparison_v36` | [37개](project/data/derived/two_athlete/heel_binary_comparison_v36/) | 0.32 | [heel_binary_comparison_v36.md](project/docs/heel_binary_comparison_v36.md) |
| `heel_comparison_full_review_v32` | [16개](project/data/derived/two_athlete/heel_comparison_full_review_v32/) | 0.13 | 목록 내 산출물 확인 |
| `heel_comparison_results_v31` | [11개](project/data/derived/two_athlete/heel_comparison_results_v31/) | 0.08 | 목록 내 산출물 확인 |
| `heel_comparison_v30` | [23개](project/data/derived/two_athlete/heel_comparison_v30/) | 0.48 | [heel_comparison_v30.md](project/docs/heel_comparison_v30.md) |
| `heel_contact_controls_v65` | [361개](project/data/derived/two_athlete/heel_contact_controls_v65/) | 8.35 | 목록 내 산출물 확인 |
| `heel_contact_v64` | [1,359개](project/data/derived/two_athlete/heel_contact_v64/) | 11.05 | 목록 내 산출물 확인 |
| `heel_context_v44` | [323개](project/data/derived/two_athlete/heel_context_v44/) | 3.40 | 목록 내 산출물 확인 |
| `heel_contrast_ablation_v43` | [65개](project/data/derived/two_athlete/heel_contrast_ablation_v43/) | 0.80 | 목록 내 산출물 확인 |
| `heel_contrast_result_v42` | [14개](project/data/derived/two_athlete/heel_contrast_result_v42/) | 0.07 | [heel_contrast_result_v42.md](project/docs/heel_contrast_result_v42.md) |
| `heel_data_ablation_v40` | [52개](project/data/derived/two_athlete/heel_data_ablation_v40/) | 0.37 | [heel_data_ablation_v40.md](project/docs/heel_data_ablation_v40.md) |
| `heel_dense_owner_v68` | [43개](project/data/derived/two_athlete/heel_dense_owner_v68/) | 3.58 | 목록 내 산출물 확인 |
| `heel_dino_rank_v61` | [155개](project/data/derived/two_athlete/heel_dino_rank_v61/) | 3.79 | 목록 내 산출물 확인 |
| `heel_dino_v60` | [818개](project/data/derived/two_athlete/heel_dino_v60/) | 6.65 | 목록 내 산출물 확인 |
| `heel_domain_tail_v46` | [158개](project/data/derived/two_athlete/heel_domain_tail_v46/) | 1.68 | 목록 내 산출물 확인 |
| `heel_event_body_v8` | [128개](project/data/derived/two_athlete/heel_event_body_v8/) | 1.81 | [heel_event_body_v8.md](project/docs/heel_event_body_v8.md) |
| `heel_event_condition_v13` | [389개](project/data/derived/two_athlete/heel_event_condition_v13/) | 3.47 | [heel_event_condition_v13.md](project/docs/heel_event_condition_v13.md) |
| `heel_event_consistency_v6` | [109개](project/data/derived/two_athlete/heel_event_consistency_v6/) | 0.64 | 목록 내 산출물 확인 |
| `heel_event_fallback_v12` | [133개](project/data/derived/two_athlete/heel_event_fallback_v12/) | 3.13 | [heel_event_fallback_v12.md](project/docs/heel_event_fallback_v12.md) |
| `heel_event_flow_v11` | [385개](project/data/derived/two_athlete/heel_event_flow_v11/) | 7.60 | [heel_event_flow_v11.md](project/docs/heel_event_flow_v11.md) |
| `heel_event_heatmap_v14` | [138개](project/data/derived/two_athlete/heel_event_heatmap_v14/) | 2.48 | [heel_event_heatmap_v14.md](project/docs/heel_event_heatmap_v14.md) |
| `heel_event_pair_v9` | [128개](project/data/derived/two_athlete/heel_event_pair_v9/) | 1.93 | [heel_event_pair_v9.md](project/docs/heel_event_pair_v9.md) |
| `heel_event_reference_v4` | [59개](project/data/derived/two_athlete/heel_event_reference_v4/) | 5.21 | [heel_event_reference_v4.md](project/docs/heel_event_reference_v4.md) |
| `heel_event_rotation_v10` | [475개](project/data/derived/two_athlete/heel_event_rotation_v10/) | 4.02 | [heel_event_rotation_v10.md](project/docs/heel_event_rotation_v10.md) |
| `heel_event_stability_v5` | [17개](project/data/derived/two_athlete/heel_event_stability_v5/) | 0.09 | [heel_event_stability_v5.md](project/docs/heel_event_stability_v5.md) |
| `heel_event_temporal_v7` | [15개](project/data/derived/two_athlete/heel_event_temporal_v7/) | 0.41 | [heel_event_temporal_v7.md](project/docs/heel_event_temporal_v7.md) |
| `heel_failure_audit_v62` | [13개](project/data/derived/two_athlete/heel_failure_audit_v62/) | 6.09 | 목록 내 산출물 확인 |
| `heel_feature_scale_v63` | [202개](project/data/derived/two_athlete/heel_feature_scale_v63/) | 5.32 | 목록 내 산출물 확인 |
| `heel_guarded_residual_v47` | [63개](project/data/derived/two_athlete/heel_guarded_residual_v47/) | 0.75 | 목록 내 산출물 확인 |
| `heel_hard_negative_v41` | [75개](project/data/derived/two_athlete/heel_hard_negative_v41/) | 1.06 | [heel_hard_negative_v41.md](project/docs/heel_hard_negative_v41.md) |
| `heel_hook_event_learning_v1` | [37개](project/data/derived/two_athlete/heel_hook_event_learning_v1/) | 0.10 | [heel_hook_event_learning_v1.md](project/docs/heel_hook_event_learning_v1.md) |
| `heel_hook_event_rebuild_v2` | [111개](project/data/derived/two_athlete/heel_hook_event_rebuild_v2/) | 1.00 | 목록 내 산출물 확인 |
| `heel_hook_regions_v1` | [295개](project/data/derived/two_athlete/heel_hook_regions_v1/) | 2.13 | [heel_hook_regions_v1.md](project/docs/heel_hook_regions_v1.md) |
| `heel_hook_rgb_features_v1` | [17개](project/data/derived/two_athlete/heel_hook_rgb_features_v1/) | 0.10 | [heel_hook_rgb_features_v1.md](project/docs/heel_hook_rgb_features_v1.md) |
| `heel_hook_rgb_tiles_v1` | [37개](project/data/derived/two_athlete/heel_hook_rgb_tiles_v1/) | 0.57 | [heel_hook_rgb_tiles_v1.md](project/docs/heel_hook_rgb_tiles_v1.md) |
| `heel_instance_masks_v70` | [98개](project/data/derived/two_athlete/heel_instance_masks_v70/) | 12.27 | 목록 내 산출물 확인 |
| `heel_interaction_v67` | [154개](project/data/derived/two_athlete/heel_interaction_v67/) | 7.04 | 목록 내 산출물 확인 |
| `heel_interval_task_v26` | [48개](project/data/derived/two_athlete/heel_interval_task_v26/) | 0.14 | [heel_interval_task_v26.md](project/docs/heel_interval_task_v26.md) |
| `heel_local_v57` | [970개](project/data/derived/two_athlete/heel_local_v57/) | 8.97 | 목록 내 산출물 확인 |
| `heel_mask_candidates_v69` | [31개](project/data/derived/two_athlete/heel_mask_candidates_v69/) | 4.07 | 목록 내 산출물 확인 |
| `heel_nested_svm_v58` | [2,075개](project/data/derived/two_athlete/heel_nested_svm_v58/) | 10.49 | 목록 내 산출물 확인 |
| `heel_new_result_v39` | [8개](project/data/derived/two_athlete/heel_new_result_v39/) | 0.02 | [heel_new_result_v39.md](project/docs/heel_new_result_v39.md) |
| `heel_new_review_v38` | [20개](project/data/derived/two_athlete/heel_new_review_v38/) | 0.39 | [heel_new_review_v38.md](project/docs/heel_new_review_v38.md) |
| `heel_pose_refiner_v72` | [17개](project/data/derived/two_athlete/heel_pose_refiner_v72/) | 0.44 | 목록 내 산출물 확인 |
| `heel_prevention_v28` | [7개](project/data/derived/two_athlete/heel_prevention_v28/) | 0.07 | 목록 내 산출물 확인 |
| `heel_recheck_result_v56` | [14개](project/data/derived/two_athlete/heel_recheck_result_v56/) | 3.98 | 목록 내 산출물 확인 |
| `heel_score_fusion_v59` | [272개](project/data/derived/two_athlete/heel_score_fusion_v59/) | 5.85 | 목록 내 산출물 확인 |
| `heel_segment_screen_v74` | [7개](project/data/derived/two_athlete/heel_segment_screen_v74/) | 0.09 | [heel_segment_screen_v74.md](project/docs/heel_segment_screen_v74.md) |
| `heel_selective_v48` | [29개](project/data/derived/two_athlete/heel_selective_v48/) | 0.47 | 목록 내 산출물 확인 |
| `heel_semantic_recheck_v55` | [6개](project/data/derived/two_athlete/heel_semantic_recheck_v55/) | 0.02 | 목록 내 산출물 확인 |
| `heel_semantic_result_v35` | [8개](project/data/derived/two_athlete/heel_semantic_result_v35/) | 0.02 | [heel_semantic_result_v35.md](project/docs/heel_semantic_result_v35.md) |
| `heel_semantic_v34` | [9개](project/data/derived/two_athlete/heel_semantic_v34/) | 0.05 | 목록 내 산출물 확인 |
| `heel_sensitivity_v33` | [8개](project/data/derived/two_athlete/heel_sensitivity_v33/) | 0.03 | 목록 내 산출물 확인 |
| `heel_setup_continuous_packet_v1` | [3개](project/data/derived/two_athlete/heel_setup_continuous_packet_v1/) | 0.01 | 목록 내 산출물 확인 |
| `heel_setup_geometry_v1` | [60개](project/data/derived/two_athlete/heel_setup_geometry_v1/) | 0.22 | 목록 내 산출물 확인 |
| `heel_setup_kade_match_packet_v1` | [2개](project/data/derived/two_athlete/heel_setup_kade_match_packet_v1/) | 0.01 | 목록 내 산출물 확인 |
| `heel_setup_match_audit_v1` | [10개](project/data/derived/two_athlete/heel_setup_match_audit_v1/) | 0.07 | 목록 내 산출물 확인 |
| `heel_setup_pair_expansion_v1` | [180개](project/data/derived/two_athlete/heel_setup_pair_expansion_v1/) | 4.04 | [heel_setup_pair_expansion_v1.md](project/docs/heel_setup_pair_expansion_v1.md) |
| `heel_setup_tonon_match_context_v1` | [2개](project/data/derived/two_athlete/heel_setup_tonon_match_context_v1/) | 0.01 | 목록 내 산출물 확인 |
| `heel_setup_tonon_match_packet_v3` | [2개](project/data/derived/two_athlete/heel_setup_tonon_match_packet_v3/) | 0.01 | 목록 내 산출물 확인 |
| `heel_setup_tonon_review_results_v1` | [9개](project/data/derived/two_athlete/heel_setup_tonon_review_results_v1/) | 0.04 | 목록 내 산출물 확인 |
| `heel_setup_video_audit_v1` | [7개](project/data/derived/two_athlete/heel_setup_video_audit_v1/) | 0.05 | 목록 내 산출물 확인 |
| `heel_source_ablation_v52` | [59개](project/data/derived/two_athlete/heel_source_ablation_v52/) | 1.22 | [heel_source_ablation_v52.md](project/docs/heel_source_ablation_v52.md) |
| `heel_source_balance_v53` | [82개](project/data/derived/two_athlete/heel_source_balance_v53/) | 1.60 | [heel_source_balance_v53.md](project/docs/heel_source_balance_v53.md) |
| `heel_source_result_v51` | [10개](project/data/derived/two_athlete/heel_source_result_v51/) | 0.56 | [heel_source_result_v51.md](project/docs/heel_source_result_v51.md) |
| `heel_source_review_v50` | [45개](project/data/derived/two_athlete/heel_source_review_v50/) | 6.97 | [heel_source_review_v50.md](project/docs/heel_source_review_v50.md) |
| `heel_source_search_v49` | [273개](project/data/derived/two_athlete/heel_source_search_v49/) | 2.60 | 목록 내 산출물 확인 |
| `heel_spatial_v55` | [395개](project/data/derived/two_athlete/heel_spatial_v55/) | 5.88 | 목록 내 산출물 확인 |
| `heel_video_v45` | [496개](project/data/derived/two_athlete/heel_video_v45/) | 2.30 | 목록 내 산출물 확인 |
| `heel_videomae_v54` | [661개](project/data/derived/two_athlete/heel_videomae_v54/) | 7.79 | 목록 내 산출물 확인 |
| `heel_wholebody_v66` | [43개](project/data/derived/two_athlete/heel_wholebody_v66/) | 3.39 | 목록 내 산출물 확인 |
| `heel_youtube_bulk_v73` | [289개](project/data/derived/two_athlete/heel_youtube_bulk_v73/) | 7.67 | 목록 내 산출물 확인 |
| `heel_youtube_collect_v75` | [1,695개](project/data/derived/two_athlete/heel_youtube_collect_v75/) | 11.87 | 목록 내 산출물 확인 |
| `heel_youtube_cycle_v37` | [73개](project/data/derived/two_athlete/heel_youtube_cycle_v37/) | 0.97 | [heel_youtube_cycle_v37.md](project/docs/heel_youtube_cycle_v37.md) |
| `highres_paf_observations_v2` | [6개](project/data/derived/two_athlete/highres_paf_observations_v2/) | 0.08 | 목록 내 산출물 확인 |
| `holdout_v101` | [138개](project/data/derived/two_athlete/holdout_v101/) | 25.00 | 목록 내 산출물 확인 |
| `holdout_v96` | [188개](project/data/derived/two_athlete/holdout_v96/) | 59.61 | 목록 내 산출물 확인 |
| `identity_feedback_qa_v1` | [13개](project/data/derived/two_athlete/identity_feedback_qa_v1/) | 1.56 | 목록 내 산출물 확인 |
| `joint_graph_audit_v1` | [1개](project/data/derived/two_athlete/joint_graph_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `joint_ownership_graph_direct_v2` | [50개](project/data/derived/two_athlete/joint_ownership_graph_direct_v2/) | 0.72 | 목록 내 산출물 확인 |
| `joint_ownership_graph_high_v2` | [50개](project/data/derived/two_athlete/joint_ownership_graph_high_v2/) | 0.70 | 목록 내 산출물 확인 |
| `joint_ownership_graph_v2` | [50개](project/data/derived/two_athlete/joint_ownership_graph_v2/) | 0.72 | 목록 내 산출물 확인 |
| `joint_shank_audit_v1` | [2개](project/data/derived/two_athlete/joint_shank_audit_v1/) | 0.03 | 목록 내 산출물 확인 |
| `joint_shank_compare_v1` | [120개](project/data/derived/two_athlete/joint_shank_compare_v1/) | 2.66 | 목록 내 산출물 확인 |
| `joint_shank_diagnostics_v1` | [3개](project/data/derived/two_athlete/joint_shank_diagnostics_v1/) | 0.01 | 목록 내 산출물 확인 |
| `joint_shank_weak_heatmaps_v1` | [98개](project/data/derived/two_athlete/joint_shank_weak_heatmaps_v1/) | 0.41 | 목록 내 산출물 확인 |
| `learned_identity_audit_v1` | [1개](project/data/derived/two_athlete/learned_identity_audit_v1/) | 0.01 | 목록 내 산출물 확인 |
| `learned_identity_features_v1` | [50개](project/data/derived/two_athlete/learned_identity_features_v1/) | 1.77 | 목록 내 산출물 확인 |
| `learned_identity_selective_direct_v1` | [50개](project/data/derived/two_athlete/learned_identity_selective_direct_v1/) | 3.35 | 목록 내 산출물 확인 |
| `learned_identity_selective_v1` | [50개](project/data/derived/two_athlete/learned_identity_selective_v1/) | 3.35 | 목록 내 산출물 확인 |
| `learned_identity_v1` | [50개](project/data/derived/two_athlete/learned_identity_v1/) | 2.51 | [learned_identity_v1.md](project/docs/learned_identity_v1.md) |
| `limb_hypothesis_raft_v1` | [16개](project/data/derived/two_athlete/limb_hypothesis_raft_v1/) | 1.51 | 목록 내 산출물 확인 |
| `limb_hypothesis_v1` | [15개](project/data/derived/two_athlete/limb_hypothesis_v1/) | 1.49 | 목록 내 산출물 확인 |
| `limb_motion_audit_v1` | [1개](project/data/derived/two_athlete/limb_motion_audit_v1/) | 0.02 | 목록 내 산출물 확인 |
| `limb_motion_audit_v2` | [1개](project/data/derived/two_athlete/limb_motion_audit_v2/) | 0.02 | 목록 내 산출물 확인 |
| `limb_motion_evidence_v1` | [1개](project/data/derived/two_athlete/limb_motion_evidence_v1/) | 0.00 | 목록 내 산출물 확인 |
| `limb_parts_ablation_v1` | [16개](project/data/derived/two_athlete/limb_parts_ablation_v1/) | 1.62 | 목록 내 산출물 확인 |
| `link_diag_v90` | [2개](project/data/derived/two_athlete/link_diag_v90/) | 0.02 | 목록 내 산출물 확인 |
| `linked_owner_audit_v1` | [2개](project/data/derived/two_athlete/linked_owner_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `linked_owner_install_v1` | [2개](project/data/derived/two_athlete/linked_owner_install_v1/) | 0.03 | 목록 내 산출물 확인 |
| `linked_owner_v1` | [44개](project/data/derived/two_athlete/linked_owner_v1/) | 2.83 | [linked_owner_v1.md](project/docs/linked_owner_v1.md) |
| `lower_aux_diagnostic_v25` | [21개](project/data/derived/two_athlete/lower_aux_diagnostic_v25/) | 0.25 | [lower_aux_diagnostic_v25.md](project/docs/lower_aux_diagnostic_v25.md) |
| `lower_candidate_correction_v22` | [27개](project/data/derived/two_athlete/lower_candidate_correction_v22/) | 0.14 | [lower_candidate_correction_v22.md](project/docs/lower_candidate_correction_v22.md) |
| `lower_candidate_review_result_v23` | [13개](project/data/derived/two_athlete/lower_candidate_review_result_v23/) | 0.14 | [lower_candidate_review_result_v23.md](project/docs/lower_candidate_review_result_v23.md) |
| `lower_candidate_review_result_v24` | [13개](project/data/derived/two_athlete/lower_candidate_review_result_v24/) | 0.14 | [lower_candidate_review_result_v24.md](project/docs/lower_candidate_review_result_v24.md) |
| `lower_candidate_v21` | [125개](project/data/derived/two_athlete/lower_candidate_v21/) | 7.59 | [lower_candidate_v21.md](project/docs/lower_candidate_v21.md) |
| `lower_owner_compare_v16` | [14개](project/data/derived/two_athlete/lower_owner_compare_v16/) | 0.14 | [lower_owner_compare_v16.md](project/docs/lower_owner_compare_v16.md) |
| `lower_owner_packet_v15` | [3개](project/data/derived/two_athlete/lower_owner_packet_v15/) | 0.02 | 목록 내 산출물 확인 |
| `lower_owner_partial_v17` | [21개](project/data/derived/two_athlete/lower_owner_partial_v17/) | 0.20 | [lower_owner_partial_v17.md](project/docs/lower_owner_partial_v17.md) |
| `lower_owner_reassociate_v18` | [16개](project/data/derived/two_athlete/lower_owner_reassociate_v18/) | 0.25 | [lower_owner_reassociate_v18.md](project/docs/lower_owner_reassociate_v18.md) |
| `lower_owner_review_qa_v15` | [4개](project/data/derived/two_athlete/lower_owner_review_qa_v15/) | 0.02 | 목록 내 산출물 확인 |
| `lower_owner_supervised_v20` | [53개](project/data/derived/two_athlete/lower_owner_supervised_v20/) | 0.51 | [lower_owner_supervised_v20.md](project/docs/lower_owner_supervised_v20.md) |
| `lower_owner_temporal_comparison_v19` | [11개](project/data/derived/two_athlete/lower_owner_temporal_comparison_v19/) | 0.09 | 목록 내 산출물 확인 |
| `lower_owner_temporal_raw_v19` | [18개](project/data/derived/two_athlete/lower_owner_temporal_raw_v19/) | 0.54 | 목록 내 산출물 확인 |
| `lower_owner_temporal_v19` | [18개](project/data/derived/two_athlete/lower_owner_temporal_v19/) | 0.34 | [lower_owner_temporal_v19.md](project/docs/lower_owner_temporal_v19.md) |
| `mask_conditioned_train_v1` | [25개](project/data/derived/two_athlete/mask_conditioned_train_v1/) | 0.35 | 목록 내 산출물 확인 |
| `mask_matched_control_v1` | [25개](project/data/derived/two_athlete/mask_matched_control_v1/) | 0.35 | 목록 내 산출물 확인 |
| `mask_strength_v1` | [18개](project/data/derived/two_athlete/mask_strength_v1/) | 0.55 | [mask_strength_v1.md](project/docs/mask_strength_v1.md) |
| `mask_training_compare_v1` | [39개](project/data/derived/two_athlete/mask_training_compare_v1/) | 0.41 | 목록 내 산출물 확인 |
| `masked_pose_rotation_direct_v1` | [28개](project/data/derived/two_athlete/masked_pose_rotation_direct_v1/) | 1.08 | 목록 내 산출물 확인 |
| `masked_pose_rotation_v1` | [28개](project/data/derived/two_athlete/masked_pose_rotation_v1/) | 1.08 | [masked_pose_rotation_v1.md](project/docs/masked_pose_rotation_v1.md) |
| `masked_rotation_audit_v1` | [1개](project/data/derived/two_athlete/masked_rotation_audit_v1/) | 0.01 | 목록 내 산출물 확인 |
| `maskpose_audit_v1` | [5개](project/data/derived/two_athlete/maskpose_audit_v1/) | 0.04 | 목록 내 산출물 확인 |
| `maskpose_v1` | [8개](project/data/derived/two_athlete/maskpose_v1/) | 0.11 | [maskpose_v1.md](project/docs/maskpose_v1.md) |
| `models` | [28개](project/data/derived/two_athlete/models/) | 0.09 | [eval_models_v80.md](project/docs/eval_models_v80.md) · [models_plan_v108.md](project/docs/models_plan_v108.md) · [models_plan_v109.md](project/docs/models_plan_v109.md) · [models_results_v108.md](project/docs/models_results_v108.md) |
| `models_v108` | [382개](project/data/derived/two_athlete/models_v108/) | 32.03 | 목록 내 산출물 확인 |
| `models_v109` | [192개](project/data/derived/two_athlete/models_v109/) | 9.58 | 목록 내 산출물 확인 |
| `nolabel_v97` | [497개](project/data/derived/two_athlete/nolabel_v97/) | 74.21 | [nolabel_v97_env.md](project/docs/nolabel_v97_env.md) |
| `nonjoint_audit_v1` | [2개](project/data/derived/two_athlete/nonjoint_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `nonjoint_install_v1` | [2개](project/data/derived/two_athlete/nonjoint_install_v1/) | 0.02 | 목록 내 산출물 확인 |
| `nonjoint_v1` | [13개](project/data/derived/two_athlete/nonjoint_v1/) | 0.10 | [nonjoint_v1.md](project/docs/nonjoint_v1.md) |
| `open_guard_audit_v1` | [2개](project/data/derived/two_athlete/open_guard_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `open_guard_intake_v1` | [1개](project/data/derived/two_athlete/open_guard_intake_v1/) | 0.03 | 목록 내 산출물 확인 |
| `open_guard_training_v1` | [12개](project/data/derived/two_athlete/open_guard_training_v1/) | 0.09 | [open_guard_training_v1.md](project/docs/open_guard_training_v1.md) |
| `ownership_positive_negative_v1` | [32개](project/data/derived/two_athlete/ownership_positive_negative_v1/) | 0.35 | 목록 내 산출물 확인 |
| `ownership_positive_v1` | [32개](project/data/derived/two_athlete/ownership_positive_v1/) | 0.34 | 목록 내 산출물 확인 |
| `paired_decoder_audit_v1` | [4개](project/data/derived/two_athlete/paired_decoder_audit_v1/) | 0.01 | 목록 내 산출물 확인 |
| `paired_decoder_install_v1` | [2개](project/data/derived/two_athlete/paired_decoder_install_v1/) | 0.03 | 목록 내 산출물 확인 |
| `paired_decoder_v1` | [14개](project/data/derived/two_athlete/paired_decoder_v1/) | 0.14 | [paired_decoder_v1.md](project/docs/paired_decoder_v1.md) |
| `paper_october_v29` | [4개](project/data/derived/two_athlete/paper_october_v29/) | 0.01 | 목록 내 산출물 확인 |
| `paper_tpl_v2` | [1개](project/data/derived/two_athlete/paper_tpl_v2/) | 0.00 | 목록 내 산출물 확인 |
| `paper_tpl_v6` | [3개](project/data/derived/two_athlete/paper_tpl_v6/) | 0.04 | 목록 내 산출물 확인 |
| `paper_tpl_v7` | [3개](project/data/derived/two_athlete/paper_tpl_v7/) | 0.04 | 목록 내 산출물 확인 |
| `paper_v95` | [1개](project/data/derived/two_athlete/paper_v95/) | 0.00 | 목록 내 산출물 확인 |
| `paper_v97f` | [1개](project/data/derived/two_athlete/paper_v97f/) | 0.02 | 목록 내 산출물 확인 |
| `paper_v97g` | [1개](project/data/derived/two_athlete/paper_v97g/) | 0.02 | 목록 내 산출물 확인 |
| `pave_preflight_v1` | [2개](project/data/derived/two_athlete/pave_preflight_v1/) | 0.01 | 목록 내 산출물 확인 |
| `pmpose_v1` | [16개](project/data/derived/two_athlete/pmpose_v1/) | 0.37 | 목록 내 산출물 확인 |
| `pose_mask_refine_v1` | [8개](project/data/derived/two_athlete/pose_mask_refine_v1/) | 0.10 | 목록 내 산출물 확인 |
| `pose_mask_refine_v2` | [8개](project/data/derived/two_athlete/pose_mask_refine_v2/) | 0.10 | 목록 내 산출물 확인 |
| `pose_mask_refine_v3` | [30개](project/data/derived/two_athlete/pose_mask_refine_v3/) | 0.33 | 목록 내 산출물 확인 |
| `pose_reacquisition_v1` | [19개](project/data/derived/two_athlete/pose_reacquisition_v1/) | 0.95 | [pose_reacquisition_v1.md](project/docs/pose_reacquisition_v1.md) |
| `pose_reference_eval_blocked_v1` | [3개](project/data/derived/two_athlete/pose_reference_eval_blocked_v1/) | 0.04 | 목록 내 산출물 확인 |
| `pose_reference_eval_v1` | [3개](project/data/derived/two_athlete/pose_reference_eval_v1/) | 0.04 | 목록 내 산출물 확인 |
| `prompt_feature_audit_v1` | [1개](project/data/derived/two_athlete/prompt_feature_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `prompt_feature_conditioned_direct_v1` | [18개](project/data/derived/two_athlete/prompt_feature_conditioned_direct_v1/) | 0.19 | 목록 내 산출물 확인 |
| `prompt_feature_conditioned_v1` | [18개](project/data/derived/two_athlete/prompt_feature_conditioned_v1/) | 0.19 | 목록 내 산출물 확인 |
| `prompt_feature_control_v1` | [18개](project/data/derived/two_athlete/prompt_feature_control_v1/) | 0.19 | 목록 내 산출물 확인 |
| `prompt_feature_maskbox_v2` | [37개](project/data/derived/two_athlete/prompt_feature_maskbox_v2/) | 0.47 | 목록 내 산출물 확인 |
| `prompt_feature_ranked_control_v1` | [19개](project/data/derived/two_athlete/prompt_feature_ranked_control_v1/) | 0.19 | 목록 내 산출물 확인 |
| `prompt_feature_ranked_maskbox_v2` | [37개](project/data/derived/two_athlete/prompt_feature_ranked_maskbox_v2/) | 0.47 | 목록 내 산출물 확인 |
| `prompt_feature_ranked_v1` | [19개](project/data/derived/two_athlete/prompt_feature_ranked_v1/) | 0.19 | 목록 내 산출물 확인 |
| `prompt_feature_ranked_video_v1` | [67개](project/data/derived/two_athlete/prompt_feature_ranked_video_v1/) | 0.89 | 목록 내 산출물 확인 |
| `prompt_feature_video_v1` | [66개](project/data/derived/two_athlete/prompt_feature_video_v1/) | 0.89 | 목록 내 산출물 확인 |
| `prompt_maskbox_audit_v1` | [1개](project/data/derived/two_athlete/prompt_maskbox_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `prompt_pair_features_v2` | [18개](project/data/derived/two_athlete/prompt_pair_features_v2/) | 0.30 | 목록 내 산출물 확인 |
| `public_masks_distributed_v1` | [26개](project/data/derived/two_athlete/public_masks_distributed_v1/) | 0.14 | 목록 내 산출물 확인 |
| `public_masks_v1` | [26개](project/data/derived/two_athlete/public_masks_v1/) | 0.14 | 목록 내 산출물 확인 |
| `raft_flow_v1` | [6개](project/data/derived/two_athlete/raft_flow_v1/) | 0.17 | 목록 내 산출물 확인 |
| `recovery_texture_control_v1` | [3개](project/data/derived/two_athlete/recovery_texture_control_v1/) | 0.05 | 목록 내 산출물 확인 |
| `recovery_texture_control_v2` | [2개](project/data/derived/two_athlete/recovery_texture_control_v2/) | 0.00 | 목록 내 산출물 확인 |
| `recovery_texture_v1` | [8개](project/data/derived/two_athlete/recovery_texture_v1/) | 0.02 | [recovery_texture_v1.md](project/docs/recovery_texture_v1.md) |
| `reference_packet_v1` | [3개](project/data/derived/two_athlete/reference_packet_v1/) | 0.70 | 목록 내 산출물 확인 |
| `review_bridge_rejected_v1` | [2개](project/data/derived/two_athlete/review_bridge_rejected_v1/) | 0.06 | 목록 내 산출물 확인 |
| `review_bridge_v1` | [3개](project/data/derived/two_athlete/review_bridge_v1/) | 0.07 | [review_bridge_v1.md](project/docs/review_bridge_v1.md) |
| `review_ui_qa_v1` | [2개](project/data/derived/two_athlete/review_ui_qa_v1/) | 0.01 | 목록 내 산출물 확인 |
| `rotation_occlusion_audit_v1` | [3개](project/data/derived/two_athlete/rotation_occlusion_audit_v1/) | 0.01 | 목록 내 산출물 확인 |
| `rotation_occlusion_install_v1` | [2개](project/data/derived/two_athlete/rotation_occlusion_install_v1/) | 0.07 | 목록 내 산출물 확인 |
| `rotation_occlusion_review_v1` | [1개](project/data/derived/two_athlete/rotation_occlusion_review_v1/) | 0.00 | 목록 내 산출물 확인 |
| `rotation_occlusion_v1` | [2개](project/data/derived/two_athlete/rotation_occlusion_v1/) | 0.01 | [rotation_occlusion_v1.md](project/docs/rotation_occlusion_v1.md) |
| `rotation_occlusion_v1_verified` | [13개](project/data/derived/two_athlete/rotation_occlusion_v1_verified/) | 0.11 | 목록 내 산출물 확인 |
| `rtmo_device_abba_v1` | [7개](project/data/derived/two_athlete/rtmo_device_abba_v1/) | 0.96 | 목록 내 산출물 확인 |
| `rtmo_latency_abba_v1` | [7개](project/data/derived/two_athlete/rtmo_latency_abba_v1/) | 0.97 | 목록 내 산출물 확인 |
| `rtmo_v1` | [13개](project/data/derived/two_athlete/rtmo_v1/) | 0.23 | [rtmo_v1.md](project/docs/rtmo_v1.md) |
| `rtmw_rotation_v1` | [8개](project/data/derived/two_athlete/rtmw_rotation_v1/) | 0.18 | [rtmw_rotation_v1.md](project/docs/rtmw_rotation_v1.md) |
| `sam2_assisted` | [5개](project/data/derived/two_athlete/sam2_assisted/) | 1.89 | 목록 내 산출물 확인 |
| `sam2_full` | [4개](project/data/derived/two_athlete/sam2_full/) | 1.94 | 목록 내 산출물 확인 |
| `sam2_nonoverlap_only` | [5개](project/data/derived/two_athlete/sam2_nonoverlap_only/) | 1.89 | 목록 내 산출물 확인 |
| `sam2_ownership_gate_v1` | [7개](project/data/derived/two_athlete/sam2_ownership_gate_v1/) | 4.77 | 목록 내 산출물 확인 |
| `sam2_pilot` | [4개](project/data/derived/two_athlete/sam2_pilot/) | 0.23 | 목록 내 산출물 확인 |
| `schp_parts_sequence_v1` | [93개](project/data/derived/two_athlete/schp_parts_sequence_v1/) | 0.86 | 목록 내 산출물 확인 |
| `schp_parts_v1` | [21개](project/data/derived/two_athlete/schp_parts_v1/) | 0.18 | 목록 내 산출물 확인 |
| `segment_selection_v76` | [97개](project/data/derived/two_athlete/segment_selection_v76/) | 14.64 | [segment_selection_v76.md](project/docs/segment_selection_v76.md) |
| `shank_quality_audit_v1` | [1개](project/data/derived/two_athlete/shank_quality_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `shank_quality_compare_v1` | [91개](project/data/derived/two_athlete/shank_quality_compare_v1/) | 1.01 | 목록 내 산출물 확인 |
| `shank_quality_fit_v1` | [37개](project/data/derived/two_athlete/shank_quality_fit_v1/) | 0.29 | 목록 내 산출물 확인 |
| `shank_quality_packet_v1` | [90개](project/data/derived/two_athlete/shank_quality_packet_v1/) | 3.58 | 목록 내 산출물 확인 |
| `small_expert_review_audit_v1` | [7개](project/data/derived/two_athlete/small_expert_review_audit_v1/) | 0.02 | 목록 내 산출물 확인 |
| `small_expert_review_packet_v1` | [2개](project/data/derived/two_athlete/small_expert_review_packet_v1/) | 0.03 | 목록 내 산출물 확인 |
| `small_expert_review_results_v1` | [9개](project/data/derived/two_athlete/small_expert_review_results_v1/) | 0.06 | 목록 내 산출물 확인 |
| `supervision_trust_audit_v1` | [8개](project/data/derived/two_athlete/supervision_trust_audit_v1/) | 0.01 | 목록 내 산출물 확인 |
| `supervision_trust_install_v1` | [2개](project/data/derived/two_athlete/supervision_trust_install_v1/) | 0.03 | 목록 내 산출물 확인 |
| `supervision_trust_v1` | [16개](project/data/derived/two_athlete/supervision_trust_v1/) | 0.21 | [supervision_trust_v1.md](project/docs/supervision_trust_v1.md) |
| `supp_v107s` | [4개](project/data/derived/two_athlete/supp_v107s/) | 0.09 | 목록 내 산출물 확인 |
| `temporal_flow_direct_v1` | [182개](project/data/derived/two_athlete/temporal_flow_direct_v1/) | 0.32 | 목록 내 산출물 확인 |
| `temporal_flow_v1` | [185개](project/data/derived/two_athlete/temporal_flow_v1/) | 0.34 | [temporal_flow_v1.md](project/docs/temporal_flow_v1.md) |
| `topdown_pose_v1` | [9개](project/data/derived/two_athlete/topdown_pose_v1/) | 0.06 | [topdown_pose_v1.md](project/docs/topdown_pose_v1.md) |
| `torso_appearance_audit_v1` | [7개](project/data/derived/two_athlete/torso_appearance_audit_v1/) | 0.11 | 목록 내 산출물 확인 |
| `torso_appearance_direct_v1` | [51개](project/data/derived/two_athlete/torso_appearance_direct_v1/) | 2.92 | 목록 내 산출물 확인 |
| `torso_appearance_v1` | [51개](project/data/derived/two_athlete/torso_appearance_v1/) | 2.92 | [torso_appearance_v1.md](project/docs/torso_appearance_v1.md) |
| `torso_paf_audit_v1` | [4개](project/data/derived/two_athlete/torso_paf_audit_v1/) | 0.03 | 목록 내 산출물 확인 |
| `torso_paf_v1` | [16개](project/data/derived/two_athlete/torso_paf_v1/) | 0.22 | [torso_paf_v1.md](project/docs/torso_paf_v1.md) |
| `torso_temporal_audit_v1` | [6개](project/data/derived/two_athlete/torso_temporal_audit_v1/) | 0.07 | 목록 내 산출물 확인 |
| `torso_temporal_observations_v1` | [48개](project/data/derived/two_athlete/torso_temporal_observations_v1/) | 0.61 | 목록 내 산출물 확인 |
| `torso_temporal_recovery_direct_v1` | [48개](project/data/derived/two_athlete/torso_temporal_recovery_direct_v1/) | 1.12 | 목록 내 산출물 확인 |
| `torso_temporal_recovery_v1` | [48개](project/data/derived/two_athlete/torso_temporal_recovery_v1/) | 1.12 | 목록 내 산출물 확인 |
| `torso_temporal_v1` | [48개](project/data/derived/two_athlete/torso_temporal_v1/) | 0.96 | [torso_temporal_v1.md](project/docs/torso_temporal_v1.md) |
| `track_v90` | [54개](project/data/derived/two_athlete/track_v90/) | 38.32 | 목록 내 산출물 확인 |
| `tracked_pose_audit_v1` | [1개](project/data/derived/two_athlete/tracked_pose_audit_v1/) | 0.01 | 목록 내 산출물 확인 |
| `tracked_pose_refine_direct_v1` | [52개](project/data/derived/two_athlete/tracked_pose_refine_direct_v1/) | 0.93 | 목록 내 산출물 확인 |
| `tracked_pose_refine_v1` | [52개](project/data/derived/two_athlete/tracked_pose_refine_v1/) | 0.93 | [tracked_pose_refine_v1.md](project/docs/tracked_pose_refine_v1.md) |
| `tracking_comparison_v1` | [2개](project/data/derived/two_athlete/tracking_comparison_v1/) | 0.09 | 목록 내 산출물 확인 |
| `training_infra_audit_v1` | [1개](project/data/derived/two_athlete/training_infra_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `training_smoke_direct_v1` | [10개](project/data/derived/two_athlete/training_smoke_direct_v1/) | 0.08 | 목록 내 산출물 확인 |
| `training_smoke_v1` | [10개](project/data/derived/two_athlete/training_smoke_v1/) | 0.08 | 목록 내 산출물 확인 |
| `two_only_refine_audit_v1` | [1개](project/data/derived/two_athlete/two_only_refine_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `two_only_refine_v1` | [131개](project/data/derived/two_athlete/two_only_refine_v1/) | 2.83 | [two_only_refine_v1.md](project/docs/two_only_refine_v1.md) |
| `upper_group_audit_v1` | [1개](project/data/derived/two_athlete/upper_group_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `upper_group_direct_v3` | [33개](project/data/derived/two_athlete/upper_group_direct_v3/) | 1.96 | 목록 내 산출물 확인 |
| `upper_group_v1` | [33개](project/data/derived/two_athlete/upper_group_v1/) | 1.96 | [upper_group_v1.md](project/docs/upper_group_v1.md) |
| `upper_identity_audit_v1` | [7개](project/data/derived/two_athlete/upper_identity_audit_v1/) | 0.11 | 목록 내 산출물 확인 |
| `upper_identity_direct_v1` | [51개](project/data/derived/two_athlete/upper_identity_direct_v1/) | 2.13 | 목록 내 산출물 확인 |
| `upper_identity_v1` | [51개](project/data/derived/two_athlete/upper_identity_v1/) | 2.13 | [upper_identity_v1.md](project/docs/upper_identity_v1.md) |
| `upper_prompt_diagnostic_audit_v1` | [2개](project/data/derived/two_athlete/upper_prompt_diagnostic_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `upper_prompt_diagnostic_install_v1` | [2개](project/data/derived/two_athlete/upper_prompt_diagnostic_install_v1/) | 0.04 | 목록 내 산출물 확인 |
| `upper_prompt_diagnostic_v1` | [20개](project/data/derived/two_athlete/upper_prompt_diagnostic_v1/) | 0.22 | [upper_prompt_diagnostic_v1.md](project/docs/upper_prompt_diagnostic_v1.md) |
| `upper_robust_audit_v1` | [2개](project/data/derived/two_athlete/upper_robust_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `upper_robust_install_v1` | [2개](project/data/derived/two_athlete/upper_robust_install_v1/) | 0.07 | 목록 내 산출물 확인 |
| `upper_robust_preview_v1` | [1개](project/data/derived/two_athlete/upper_robust_preview_v1/) | 0.01 | 목록 내 산출물 확인 |
| `upper_robust_v1` | [14개](project/data/derived/two_athlete/upper_robust_v1/) | 0.21 | [upper_robust_v1.md](project/docs/upper_robust_v1.md) |
| `upper_sequence_analysis_v1` | [13개](project/data/derived/two_athlete/upper_sequence_analysis_v1/) | 1.24 | 목록 내 산출물 확인 |
| `upper_sequence_audit_v1` | [2개](project/data/derived/two_athlete/upper_sequence_audit_v1/) | 0.00 | 목록 내 산출물 확인 |
| `upper_sequence_frames_v1` | [3개](project/data/derived/two_athlete/upper_sequence_frames_v1/) | 0.09 | 목록 내 산출물 확인 |
| `upper_sequence_rtmo_v1` | [86개](project/data/derived/two_athlete/upper_sequence_rtmo_v1/) | 0.82 | 목록 내 산출물 확인 |
| `vicos_hard_packet_v1` | [7개](project/data/derived/two_athlete/vicos_hard_packet_v1/) | 0.08 | 목록 내 산출물 확인 |
| `weak_adaptation_v1` | [20개](project/data/derived/two_athlete/weak_adaptation_v1/) | 0.19 | [weak_adaptation_v1.md](project/docs/weak_adaptation_v1.md) |
| `weak_loader_audit_v1` | [3개](project/data/derived/two_athlete/weak_loader_audit_v1/) | 0.01 | 목록 내 산출물 확인 |
| `weak_loader_v1` | [18개](project/data/derived/two_athlete/weak_loader_v1/) | 0.09 | 목록 내 산출물 확인 |
| `why_hard_v98` | [1개](project/data/derived/two_athlete/why_hard_v98/) | 0.02 | [why_hard_v98.md](project/docs/why_hard_v98.md) |
| `youtube_event_diversity_v2` | [111개](project/data/derived/two_athlete/youtube_event_diversity_v2/) | 6.28 | [youtube_event_diversity_v2.md](project/docs/youtube_event_diversity_v2.md) |
| `youtube_event_spatial_v3` | [75개](project/data/derived/two_athlete/youtube_event_spatial_v3/) | 4.09 | [youtube_event_spatial_v3.md](project/docs/youtube_event_spatial_v3.md) |
| `youtube_event_weak_v1` | [111개](project/data/derived/two_athlete/youtube_event_weak_v1/) | 2.13 | [youtube_event_weak_v1.md](project/docs/youtube_event_weak_v1.md) |
| `video_batch_v1` | [31개](project/data/derived/video_batch_v1/) | 1.00 | 목록 내 산출물 확인 |
| `youtube_smoke` | [4개](project/data/derived/youtube_smoke/) | 3.47 | 목록 내 산출물 확인 |
