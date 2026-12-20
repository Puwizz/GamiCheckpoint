import { describe, it, expect, beforeEach } from 'vitest';
import { StepSessionEngine } from './session-engine';
import {
  OrigamiFigureDetail,
  STEPS,
  VerificationResult,
  buildStepMatchRulesFromFigure,
} from './types';

describe('StepSessionEngine (Deep Module Contract)', () => {
  let engine: StepSessionEngine;

  beforeEach(() => {
    engine = new StepSessionEngine(1);
  });

  it('starts at Step 1 with 0 streak', () => {
    const state = engine.getState();
    expect(state.currentStep).toBe(1);
    expect(state.stepStreak).toBe(0);
    expect(state.completedSteps.size).toBe(0);
  });

  it('accumulates streak with Leaky Bucket on matching predictions', () => {
    const matchingPrediction: VerificationResult = {
      recognized: true,
      step: 'Chk1',
      step_number: 1,
      confidence: 85,
      top_gap: 20,
    };

    const action1 = engine.evaluatePrediction(matchingPrediction);
    expect(action1.type).toBe('CONFIRMING');
    if (action1.type === 'CONFIRMING') {
      expect(action1.streak).toBe(1);
    }

    const action2 = engine.evaluatePrediction(matchingPrediction);
    expect(action2.type).toBe('CONFIRMING');
    if (action2.type === 'CONFIRMING') {
      expect(action2.streak).toBe(2);
    }

    const action3 = engine.evaluatePrediction(matchingPrediction);
    expect(action3.type).toBe('MATCH_SUCCESS');
    if (action3.type === 'MATCH_SUCCESS') {
      expect(action3.finishedStep).toBe(1);
      expect(action3.nextStep).toBe(2);
    }
  });

  it('decays streak by 1 on single missed frame (Leaky Bucket grace frame)', () => {
    const match: VerificationResult = {
      recognized: true,
      step: 'Chk1',
      step_number: 1,
      confidence: 85,
      top_gap: 20,
    };

    engine.evaluatePrediction(match); // streak = 1
    expect(engine.getState().stepStreak).toBe(1);

    // 1 frame of Unrecognized noise
    const noise: VerificationResult = {
      recognized: false,
      prediction: 'Chk0_NonOrigami',
      recognition_reason: 'non_origami',
    };
    const noiseAction = engine.evaluatePrediction(noise);
    expect(noiseAction.type).toBe('UNRECOGNIZED');
    expect(engine.getState().stepStreak).toBe(0); // Decayed by 1

    // Next frame recovers
    const recoveryAction = engine.evaluatePrediction(match);
    expect(recoveryAction.type).toBe('CONFIRMING');
    expect(engine.getState().stepStreak).toBe(1);
  });

  it('suppresses red LOCK on Step 6 when Step 5 is momentarily detected', () => {
    const engineStep6 = new StepSessionEngine(6);

    const step5Prediction: VerificationResult = {
      recognized: true,
      step: 'Chk5',
      step_number: 5,
      confidence: 80,
      top_gap: 15,
    };

    const action = engineStep6.evaluatePrediction(step5Prediction);
    expect(action.type).toBe('LOCKED_MISMATCH');
    if (action.type === 'LOCKED_MISMATCH') {
      expect(action.status.kind).toBe('waiting'); // Not 'incorrect' (no red lock)
      expect(action.status.icon).toBe('WING');
      expect(action.status.title).toContain('กางปีกออกให้กว้าง');
    }
  });

  it('handles completion through Step 6', () => {
    const engineStep6 = new StepSessionEngine(6);

    const step6Prediction: VerificationResult = {
      recognized: true,
      step: 'Chk6',
      step_number: 6,
      confidence: 85,
      top_gap: 20,
    };

    engineStep6.evaluatePrediction(step6Prediction); // 1
    engineStep6.evaluatePrediction(step6Prediction); // 2
    const finalAction = engineStep6.evaluatePrediction(step6Prediction); // 3

    expect(finalAction.type).toBe('ALL_COMPLETE');
    expect(engineStep6.getState().completedSteps.has(6)).toBe(true);
    expect(engineStep6.getState().currentStep).toBe(7);
  });

  it('supports dynamic figure steps and uses configured step names in mismatch messages', () => {
    const customSteps = [
      { name: 'Waterbomb Base', tip: 'พับฐานลูกบอลน้ำ', reference: 'พับฐานลูกบอลน้ำ' },
      { name: 'Front Legs Fold', tip: 'พับขากบด้านหน้า', reference: 'พับขากบด้านหน้า' },
    ];

    engine.reconfigure(2, customSteps);
    expect(engine.getState().currentStep).toBe(1);

    // Mismatch when detecting Step 2 while waiting for Step 1
    const step2Prediction: VerificationResult = {
      recognized: true,
      step: 'Chk2',
      step_number: 2,
      confidence: 80,
      top_gap: 15,
    };

    const action = engine.evaluatePrediction(step2Prediction);
    expect(action.type).toBe('LOCKED_MISMATCH');
    if (action.type === 'LOCKED_MISMATCH') {
      // Must use custom step name 'Waterbomb Base', not crane's 'Square Base'
      expect(action.status.description).toContain('Waterbomb Base');
      expect(action.status.description).not.toContain('Square Base');
    }
  });

  it('clamps and updates step state on setStep() and resets streak', () => {
    // Accumulate streak first
    const match: VerificationResult = {
      recognized: true,
      step: 'Chk1',
      step_number: 1,
      confidence: 85,
    };
    engine.evaluatePrediction(match);
    expect(engine.getState().stepStreak).toBe(1);

    // Set step explicitly to 3 with completed steps [1, 2]
    engine.setStep(3, [1, 2]);
    const state = engine.getState();
    expect(state.currentStep).toBe(3);
    expect(state.stepStreak).toBe(0);
    expect(state.completedSteps.has(1)).toBe(true);
    expect(state.completedSteps.has(2)).toBe(true);

    // Test out of range clamping
    engine.setStep(-5);
    expect(engine.getState().currentStep).toBe(1);

    engine.setStep(99);
    expect(engine.getState().currentStep).toBe(7); // totalSteps (6) + 1
  });

  it('handles frame_ready false gracefully by decaying streak and returning FRAME_NOT_READY', () => {
    const match: VerificationResult = {
      recognized: true,
      step: 'Chk1',
      step_number: 1,
      confidence: 85,
    };
    engine.evaluatePrediction(match);
    expect(engine.getState().stepStreak).toBe(1);

    const unreadyFrame: VerificationResult = {
      frame_ready: false,
      recognized: false,
      recognition_reason: 'camera_placeholder_or_too_dark',
    };

    const action = engine.evaluatePrediction(unreadyFrame);
    expect(action.type).toBe('FRAME_NOT_READY');
    expect(engine.getState().stepStreak).toBe(0); // Decayed by 1
    if (action.type === 'FRAME_NOT_READY') {
      expect(action.status.kind).toBe('waiting');
      expect(action.status.icon).toBe('💡');
      expect(action.status.title).toBe('แสงสว่างไม่เพียงพอ');
      expect(action.status.description).toContain('มืดเกินไป');
    }
  });

  it('returns targeted Thai status for camera_placeholder_or_too_dark', () => {
    const unreadyFrame: VerificationResult = {
      frame_ready: false,
      recognized: false,
      reason: 'camera_placeholder_or_too_dark',
    };

    const action = engine.evaluatePrediction(unreadyFrame);
    expect(action.type).toBe('FRAME_NOT_READY');
    if (action.type === 'FRAME_NOT_READY') {
      expect(action.status.icon).toBe('💡');
      expect(action.status.title).toBe('แสงสว่างไม่เพียงพอ');
      expect(action.status.description).toContain('มืดเกินไป');
    }
  });

  it('returns targeted Thai status for frame_has_too_little_detail', () => {
    const unreadyFrame: VerificationResult = {
      frame_ready: false,
      recognized: false,
      reason: 'frame_has_too_little_detail',
    };

    const action = engine.evaluatePrediction(unreadyFrame);
    expect(action.type).toBe('FRAME_NOT_READY');
    if (action.type === 'FRAME_NOT_READY') {
      expect(action.status.icon).toBe('🔍');
      expect(action.status.title).toBe('ภาพไม่ชัดเจนหรือแสงสะท้อนจ้า');
      expect(action.status.description).toContain('ขาดความคมชัด');
    }
  });

  it('returns targeted Thai status for empty_frame', () => {
    const emptyFrame: VerificationResult = {
      frame_ready: false,
      recognized: false,
      reason: 'empty_frame',
    };

    const action = engine.evaluatePrediction(emptyFrame);
    expect(action.type).toBe('FRAME_NOT_READY');
    if (action.type === 'FRAME_NOT_READY') {
      expect(action.status.icon).toBe('📷');
      expect(action.status.title).toBe('ไม่พบสัญญาณภาพจากกล้อง');
      expect(action.status.description).toContain('จัดตำแหน่ง');
    }
  });

  it('returns default Thai positioning status for missing or unknown unready reason', () => {
    const missingReason: VerificationResult = {
      frame_ready: false,
      recognized: false,
    };
    const action1 = engine.evaluatePrediction(missingReason);
    expect(action1.type).toBe('FRAME_NOT_READY');
    if (action1.type === 'FRAME_NOT_READY') {
      expect(action1.status.icon).toBe('📷');
      expect(action1.status.title).toBe('จัดตำแหน่งกระดาษในกล้อง');
    }

    const unknownReason: VerificationResult = {
      frame_ready: false,
      recognized: false,
      reason: 'invalid_frame_format',
    };
    const action2 = engine.evaluatePrediction(unknownReason);
    expect(action2.type).toBe('FRAME_NOT_READY');
    if (action2.type === 'FRAME_NOT_READY') {
      expect(action2.status.icon).toBe('📷');
      expect(action2.status.title).toBe('จัดตำแหน่งกระดาษในกล้อง');
    }
  });

  it('recovers cleanly from FRAME_NOT_READY back to CONFIRMING when frames become ready', () => {
    const matchingPrediction: VerificationResult = {
      recognized: true,
      step: 'Chk1',
      step_number: 1,
      confidence: 85,
      top_gap: 20,
    };

    const initialAction = engine.evaluatePrediction(matchingPrediction);
    expect(initialAction.type).toBe('CONFIRMING');
    expect(engine.getState().stepStreak).toBe(1);

    const unreadyAction = engine.evaluatePrediction({
      frame_ready: false,
      recognized: false,
      reason: 'camera_placeholder_or_too_dark',
    });
    expect(unreadyAction.type).toBe('FRAME_NOT_READY');
    expect(engine.getState().stepStreak).toBe(0);

    const recoveredAction = engine.evaluatePrediction(matchingPrediction);
    expect(recoveredAction.type).toBe('CONFIRMING');
    if (recoveredAction.type === 'CONFIRMING') {
      expect(recoveredAction.streak).toBe(1);
      expect(recoveredAction.status.title).toContain('กำลังตรวจความถูกต้อง (1/3)');
      expect(recoveredAction.status.title).not.toContain('แสงสว่างไม่เพียงพอ');
    }
  });

  it('includes competing step names in ambiguous_step status and prefers coaching_hint', () => {
    const engineStep3 = new StepSessionEngine(3);

    const ambiguousData: VerificationResult = {
      recognized: false,
      recognition_reason: 'ambiguous_step',
      prediction: 'Chk2',
      step: 'Chk2',
      step_number: 2,
      confidence: 54,
      top_gap: 3.5,
      coaching_hint: 'Your fold is halfway between Kite Folds and Bird Base. Crease the edges firmly to match Step 3 (Bird Base).',
      top_predictions: [
        { class_name: 'Chk2', step_number: 2, step_name: 'Kite Folds', confidence: 54 },
        { class_name: 'Chk3', step_number: 3, step_name: 'Bird Base', confidence: 50.5 },
      ],
    };

    const action = engineStep3.evaluatePrediction(ambiguousData);
    expect(action.type).toBe('UNRECOGNIZED');
    if (action.type === 'UNRECOGNIZED') {
      expect(action.status.description).toContain('Kite Folds');
      expect(action.status.description).toContain('Bird Base');
      expect(action.tip).toBe(ambiguousData.coaching_hint);
    }
  });

  it('falls back cleanly when ambiguous_step has fewer than 2 top_predictions', () => {
    const engineStep2 = new StepSessionEngine(2);
    const singleCandidateAmbiguous: VerificationResult = {
      recognized: false,
      recognition_reason: 'ambiguous_step',
      top_gap: 4.0,
      top_predictions: [{ class_name: 'Chk2', step_number: 2, step_name: '', confidence: 50 }],
    };

    const action = engineStep2.evaluatePrediction(singleCandidateAmbiguous);
    expect(action.type).toBe('UNRECOGNIZED');
    if (action.type === 'UNRECOGNIZED') {
      expect(action.status.description).toContain('top-gap 4.0%');
      expect(action.status.description).not.toContain('undefined');
    }
  });

  it('builds per-step match rules from figure detail config', () => {
    const figure: OrigamiFigureDetail = {
      id: 'test-figure',
      title_th: 'ทดสอบ',
      title_en: 'Test',
      description_th: 'ทดสอบ',
      description_en: 'Test',
      status: 'available',
      difficulty: 'ง่าย',
      difficulty_level: 1,
      estimated_minutes: 5,
      thumbnail: '/thumb.png',
      icon: 'origami',
      total_steps: 3,
      conf_threshold: 0.6,
      min_top_gap: 14,
      match_streak_required: 4,
      steps: [
        {
          step_number: 1,
          class_name: 'Chk1',
          name_en: 'One',
          name_th: 'หนึ่ง',
          fold_tip: 'a',
          checkpoint_tip: 'b',
          reference_description: 'c',
          video_url: '/1.mp4',
          fallback_image_url: '/1.jpg',
          min_confidence: 35,
        },
        {
          step_number: 2,
          class_name: 'Chk2',
          name_en: 'Two',
          name_th: 'สอง',
          fold_tip: 'a',
          checkpoint_tip: 'b',
          reference_description: 'c',
          video_url: '/2.mp4',
          fallback_image_url: '/2.jpg',
          min_confidence: 0.45,
        },
        {
          step_number: 3,
          class_name: 'Chk3',
          name_en: 'Three',
          name_th: 'สาม',
          fold_tip: 'a',
          checkpoint_tip: 'b',
          reference_description: 'c',
          video_url: '/3.mp4',
          fallback_image_url: '/3.jpg',
        },
      ],
    };

    const rules = buildStepMatchRulesFromFigure(figure);
    expect(rules).toEqual({
      1: { minConfidence: 35, minTopGap: 14 },
      2: { minConfidence: 45, minTopGap: 14 },
      3: { minConfidence: 60, minTopGap: 14 },
    });
  });

  it('supports configurable matchStreakRequired and resets config cleanly on reconfigure', () => {
    const customEngine = new StepSessionEngine(1, 6, STEPS, { matchStreakRequired: 4 });
    const match: VerificationResult = {
      recognized: true,
      step: 'Chk1',
      step_number: 1,
      confidence: 80,
      top_gap: 20,
    };

    const a1 = customEngine.evaluatePrediction(match);
    expect(a1.type).toBe('CONFIRMING');
    if (a1.type === 'CONFIRMING') {
      expect(a1.streak).toBe(1);
      expect(a1.requiredStreak).toBe(4);
      expect(a1.status.title).toContain('(1/4)');
    }
    expect(customEngine.evaluatePrediction(match).type).toBe('CONFIRMING');
    expect(customEngine.evaluatePrediction(match).type).toBe('CONFIRMING');
    expect(customEngine.evaluatePrediction(match).type).toBe('MATCH_SUCCESS');

    customEngine.reconfigure(2, STEPS.slice(0, 2), { matchStreakRequired: 2 });
    expect(customEngine.getRequiredStreak()).toBe(2);
    expect(customEngine.evaluatePrediction(match).type).toBe('CONFIRMING');
    expect(customEngine.evaluatePrediction(match).type).toBe('MATCH_SUCCESS');

    customEngine.reconfigure(2, STEPS.slice(0, 2));
    expect(customEngine.getRequiredStreak()).toBe(3);
  });

  it('treats API recognition_thresholds as authoritative and falls back to stepMatchRules', () => {
    const configuredEngine = new StepSessionEngine(2, 6, STEPS, {
      stepMatchRules: {
        2: { minConfidence: 62, minTopGap: 15 },
      },
    });
    const belowApiDynamicGuard: VerificationResult = {
      recognized: true,
      step: 'Chk2',
      step_number: 2,
      confidence: 80,
      top_gap: 20,
      recognition_thresholds: { min_confidence: 85, min_top_gap: 12 },
    };

    configuredEngine.evaluatePrediction(belowApiDynamicGuard);
    configuredEngine.evaluatePrediction(belowApiDynamicGuard);
    expect(configuredEngine.evaluatePrediction(belowApiDynamicGuard).type).toBe('CONFIRMING');

    const partialApiEngine = new StepSessionEngine(2, 6, STEPS, {
      stepMatchRules: {
        2: { minConfidence: 62, minTopGap: 15 },
      },
    });
    const partialApiData: VerificationResult = {
      recognized: true,
      step: 'Chk2',
      step_number: 2,
      confidence: 65,
      top_gap: 10,
      recognition_thresholds: { min_confidence: 55, min_top_gap: Number.NaN },
    };
    partialApiEngine.evaluatePrediction(partialApiData);
    partialApiEngine.evaluatePrediction(partialApiData);
    expect(partialApiEngine.evaluatePrediction(partialApiData).type).toBe('CONFIRMING');

    const offlineEngine = new StepSessionEngine(2, 6, STEPS, {
      stepMatchRules: {
        2: { minConfidence: 62, minTopGap: 15 },
      },
    });
    const belowConfigured: VerificationResult = {
      recognized: true,
      step: 'Chk2',
      step_number: 2,
      confidence: 58,
      top_gap: 20,
    };
    offlineEngine.evaluatePrediction(belowConfigured);
    offlineEngine.evaluatePrediction(belowConfigured);
    expect(offlineEngine.evaluatePrediction(belowConfigured).type).toBe('CONFIRMING');

    const aboveConfigured: VerificationResult = {
      ...belowConfigured,
      confidence: 64,
    };
    expect(offlineEngine.evaluatePrediction(aboveConfigured).type).toBe('MATCH_SUCCESS');
  });

  it('handles noisy flickering sequences and rejects wrong-step interruptions', () => {
    const match: VerificationResult = {
      recognized: true,
      step: 'Chk1',
      step_number: 1,
      confidence: 85,
      top_gap: 25,
    };
    const noise: VerificationResult = {
      recognized: false,
      recognition_reason: 'low_confidence',
    };
    const wrongStep: VerificationResult = {
      recognized: true,
      step: 'Chk3',
      step_number: 3,
      confidence: 90,
      top_gap: 30,
    };

    expect(engine.evaluatePrediction(match).type).toBe('CONFIRMING');
    expect(engine.getState().stepStreak).toBe(1);
    expect(engine.evaluatePrediction(noise).type).toBe('UNRECOGNIZED');
    expect(engine.getState().stepStreak).toBe(0);

    expect(engine.evaluatePrediction(match).type).toBe('CONFIRMING');
    expect(engine.evaluatePrediction(match).type).toBe('CONFIRMING');
    expect(engine.getState().stepStreak).toBe(2);

    const mismatch = engine.evaluatePrediction(wrongStep);
    expect(mismatch.type).toBe('LOCKED_MISMATCH');
    expect(engine.getState().stepStreak).toBe(1);

    expect(engine.evaluatePrediction(match).type).toBe('CONFIRMING');
    expect(engine.evaluatePrediction(match).type).toBe('MATCH_SUCCESS');
  });

  it('decays stale streak and clears delay timer on handleTransientError', () => {
    let clock = 1000;
    const timedEngine = new StepSessionEngine(1, 6, STEPS, { now: () => clock });
    const match: VerificationResult = {
      recognized: true,
      step: 'Chk1',
      step_number: 1,
      confidence: 85,
      top_gap: 20,
    };

    timedEngine.evaluatePrediction(match);
    expect(timedEngine.getState().stepStreak).toBe(1);

    clock = 1500;
    expect(timedEngine.handleTransientError()).toBe(0);
    expect(timedEngine.getState().stepStreak).toBe(0);

    clock = 5000;
    timedEngine.evaluatePrediction(match);
    clock = 5300;
    timedEngine.evaluatePrediction(match);
    clock = 5600;
    const result = timedEngine.evaluatePrediction(match);
    expect(result.type).toBe('MATCH_SUCCESS');
    if (result.type === 'MATCH_SUCCESS') {
      expect(result.verificationDelayMs).toBe(600);
    }
  });

  it('prevents duplicate unlocks and clamps repeated advanceToNextStep calls', () => {
    const match: VerificationResult = {
      recognized: true,
      step: 'Chk1',
      step_number: 1,
      confidence: 85,
      top_gap: 20,
    };

    engine.evaluatePrediction(match);
    engine.evaluatePrediction(match);
    const firstUnlock = engine.evaluatePrediction(match);
    expect(firstUnlock.type).toBe('MATCH_SUCCESS');

    const duplicateAttempt = engine.evaluatePrediction(match);
    expect(duplicateAttempt.type).toBe('CONFIRMING');
    expect(engine.getState().completedSteps.has(1)).toBe(true);

    const step6Engine = new StepSessionEngine(6, 6, STEPS);
    step6Engine.advanceToNextStep();
    expect(step6Engine.getState().currentStep).toBe(7);
    step6Engine.advanceToNextStep();
    expect(step6Engine.getState().currentStep).toBe(7);
  });

  it('measures deterministic verification delay across MATCH_SUCCESS and ALL_COMPLETE', () => {
    let clock = 2000;
    const timedEngine = new StepSessionEngine(5, 6, STEPS, {
      matchStreakRequired: 2,
      now: () => clock,
    });
    const step5Match: VerificationResult = {
      recognized: true,
      step: 'Chk5',
      step_number: 5,
      confidence: 85,
      top_gap: 20,
    };
    const step6Match: VerificationResult = {
      recognized: true,
      step: 'Chk6',
      step_number: 6,
      confidence: 88,
      top_gap: 25,
    };

    timedEngine.evaluatePrediction(step5Match);
    clock = 2450;
    const res5 = timedEngine.evaluatePrediction(step5Match);
    expect(res5.type).toBe('MATCH_SUCCESS');
    if (res5.type === 'MATCH_SUCCESS') {
      expect(res5.verificationDelayMs).toBe(450);
    }

    timedEngine.advanceToNextStep();
    clock = 4000;
    timedEngine.evaluatePrediction(step6Match);
    clock = 4800;
    const res6 = timedEngine.evaluatePrediction(step6Match);
    expect(res6.type).toBe('ALL_COMPLETE');
    if (res6.type === 'ALL_COMPLETE') {
      expect(res6.verificationDelayMs).toBe(800);
    }
    expect(timedEngine.getState().lastVerificationDelayMs).toBe(800);
    expect(timedEngine.getState().verificationDelaysMs).toEqual({
      5: 450,
      6: 800,
    });
  });

  it('allows re-verification when setStep targets a completed step without soft-locking', () => {
    engine.setStep(2, [1, 2]);
    const step2Match: VerificationResult = {
      recognized: true,
      step: 'Chk2',
      step_number: 2,
      confidence: 85,
      top_gap: 20,
    };

    const a1 = engine.evaluatePrediction(step2Match);
    expect(a1.type).toBe('CONFIRMING');
    if (a1.type === 'CONFIRMING') {
      expect(a1.streak).toBe(1);
    }
    expect(engine.evaluatePrediction(step2Match).type).toBe('CONFIRMING');
    expect(engine.evaluatePrediction(step2Match).type).toBe('MATCH_SUCCESS');
  });

  it('validates bounds and defaults in buildStepMatchRulesFromFigure', () => {
    const baseFigure: OrigamiFigureDetail = {
      id: 'frog',
      title_th: 'กบ',
      title_en: 'Frog',
      description_th: 'ทดสอบ',
      description_en: 'Test',
      status: 'coming_soon',
      difficulty: 'ง่าย',
      difficulty_level: 1,
      estimated_minutes: 5,
      thumbnail: '/frog.png',
      icon: 'frog',
      total_steps: 4,
      conf_threshold: -0.2,
      min_top_gap: Number.NaN,
      steps: [
        {
          step_number: 1,
          class_name: 'Chk1',
          name_en: 'One',
          name_th: 'หนึ่ง',
          fold_tip: 'a',
          checkpoint_tip: 'b',
          reference_description: 'c',
          video_url: '/1.mp4',
          fallback_image_url: '/1.jpg',
          min_confidence: 150,
        },
        {
          step_number: 2,
          class_name: 'Chk2',
          name_en: 'Two',
          name_th: 'สอง',
          fold_tip: 'a',
          checkpoint_tip: 'b',
          reference_description: 'c',
          video_url: '/2.mp4',
          fallback_image_url: '/2.jpg',
          min_confidence: 1,
        },
        {
          step_number: 3,
          class_name: 'Chk3',
          name_en: 'Three',
          name_th: 'สาม',
          fold_tip: 'a',
          checkpoint_tip: 'b',
          reference_description: 'c',
          video_url: '/3.mp4',
          fallback_image_url: '/3.jpg',
          min_confidence: 0,
        },
        {
          step_number: 4,
          class_name: 'Chk4',
          name_en: 'Four',
          name_th: 'สี่',
          fold_tip: 'a',
          checkpoint_tip: 'b',
          reference_description: 'c',
          video_url: '/4.mp4',
          fallback_image_url: '/4.jpg',
          min_confidence: -5,
        },
        {
          step_number: 0,
          class_name: 'Invalid',
          name_en: 'Invalid',
          name_th: 'ไม่ถูกต้อง',
          fold_tip: 'a',
          checkpoint_tip: 'b',
          reference_description: 'c',
          video_url: '/0.mp4',
          fallback_image_url: '/0.jpg',
        },
      ],
    };

    expect(buildStepMatchRulesFromFigure(baseFigure)).toEqual({
      1: { minConfidence: 100, minTopGap: 8 },
      2: { minConfidence: 100, minTopGap: 8 },
      3: { minConfidence: 0, minTopGap: 8 },
      4: { minConfidence: 55, minTopGap: 8 },
    });

    const malformed = { ...baseFigure, steps: null as unknown as OrigamiFigureDetail['steps'] };
    expect(buildStepMatchRulesFromFigure(malformed)).toEqual({});
  });

  it('supports single-frame unlock with zero delay and clamps invalid matchStreakRequired', () => {
    let ticks = 0;
    const singleFrameEngine = new StepSessionEngine(1, 6, STEPS, {
      matchStreakRequired: 1,
      now: () => {
        ticks += 1;
        return ticks * 1000;
      },
    });
    const match: VerificationResult = {
      recognized: true,
      step: 'Chk1',
      step_number: 1,
      confidence: 85,
      top_gap: 20,
    };

    const result = singleFrameEngine.evaluatePrediction(match);
    expect(result.type).toBe('MATCH_SUCCESS');
    if (result.type === 'MATCH_SUCCESS') {
      expect(result.verificationDelayMs).toBe(0);
    }

    const zeroEngine = new StepSessionEngine(1, 6, STEPS, { matchStreakRequired: 0 });
    expect(zeroEngine.getRequiredStreak()).toBe(1);
    const nanEngine = new StepSessionEngine(1, 6, STEPS, { matchStreakRequired: Number.NaN });
    expect(nanEngine.getRequiredStreak()).toBe(3);
  });

  it('partially decays streak on handleTransientError when streak >= 2', () => {
    const match: VerificationResult = {
      recognized: true,
      step: 'Chk1',
      step_number: 1,
      confidence: 85,
      top_gap: 20,
    };
    engine.evaluatePrediction(match);
    engine.evaluatePrediction(match);
    expect(engine.getState().stepStreak).toBe(2);

    expect(engine.handleTransientError()).toBe(1);
    expect(engine.getState().stepStreak).toBe(1);

    expect(engine.evaluatePrediction(match).type).toBe('CONFIRMING');
    expect(engine.evaluatePrediction(match).type).toBe('MATCH_SUCCESS');
  });

  it('tracks explicit VerificationState transitions across idle, detecting, waiting, rejected, verified, and error', () => {
    expect(engine.getState().verificationState).toBe('IDLE');

    engine.markDetecting();
    expect(engine.getState().verificationState).toBe('DETECTING');

    engine.evaluatePrediction({ frame_ready: false, reason: 'camera_placeholder_or_too_dark' });
    expect(engine.getState().verificationState).toBe('WAITING');

    const hardWrong: VerificationResult = {
      recognized: true,
      step: 'Chk4',
      step_number: 4,
      confidence: 88,
      top_gap: 25,
    };
    engine.evaluatePrediction(hardWrong);
    expect(engine.getState().verificationState).toBe('REJECTED');

    const match: VerificationResult = {
      recognized: true,
      step: 'Chk1',
      step_number: 1,
      confidence: 85,
      top_gap: 20,
    };
    engine.evaluatePrediction(match);
    expect(engine.getState().verificationState).toBe('DETECTING');
    expect(engine.getState().stepStreak).toBe(1);

    const errAction = engine.recordError('timeout', 'เซิร์ฟเวอร์ตอบสนองช้าเกินกำหนด');
    expect(errAction.type).toBe('ERROR');
    expect(errAction.status.kind).toBe('error');
    expect(engine.getState().verificationState).toBe('ERROR');
    expect(engine.getState().stepStreak).toBe(0);

    engine.markDetecting();
    expect(engine.getState().verificationState).toBe('DETECTING');

    engine.evaluatePrediction(match);
    engine.evaluatePrediction(match);
    expect(engine.evaluatePrediction(match).type).toBe('MATCH_SUCCESS');
    expect(engine.getState().verificationState).toBe('VERIFIED');

    engine.markIdle();
    expect(engine.getState().verificationState).toBe('IDLE');

    engine.setStep(7);
    expect(engine.getState().verificationState).toBe('VERIFIED');
    engine.markDetecting();
    expect(engine.getState().verificationState).toBe('VERIFIED');
  });
});


