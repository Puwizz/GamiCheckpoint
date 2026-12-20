import { StepSessionEngine, UIStatusState } from './session-engine';
import { DetectionOverlayRenderer, formatRoiMethod } from './hud-overlay';
import { CameraStreamAdapter } from './camera';
import { TutorialCoordinator } from './tutorial-coordinator';
import { VideoStepLoader, isVideoFullscreen, toggleVideoFullscreen, exitVideoFullscreenIfActive } from './video-loader';
import {
  VerificationApiClient,
  classifyCameraError,
  DEFAULT_BACKOFF_SCHEDULE_MS,
  DEFAULT_PREDICT_TIMEOUT_MS,
} from './verification-client';
import {
  TOTAL_STEPS,
  STEPS,
  STEP_FOLD_GUIDES,
  StepDefinition,
  StepFoldGuide,
  VerificationResult,
  PlaybackSpeed,
  TutorMode,
  OrigamiFigureSummary,
  OrigamiFigureDetail,
  buildStepMatchRulesFromFigure,
} from './types';

const API_PREDICT_BASE = '/api/predict';
const PREDICT_DEBOUNCE_MS = 150;

document.addEventListener('DOMContentLoaded', () => {
  // --- View Containers & Navigation ---
  const viewGallery = document.getElementById('view-gallery');
  const viewWorkspace = document.getElementById('view-workspace');
  const figuresGrid = document.getElementById('figures-grid');
  const btnBackToGallery = document.getElementById('btn-back-to-gallery') as HTMLButtonElement | null;
  const brandHomeLink = document.getElementById('brand-home-link');
  const brandTitleLink = document.getElementById('brand-title-link');
  const workspaceFigureTag = document.getElementById('workspace-figure-tag');
  const brandHeaderTag = document.getElementById('brand-header-tag');
  const btnCompletionBackGallery = document.getElementById('btn-completion-back-gallery') as HTMLButtonElement | null;
  const filterTabs = document.querySelectorAll<HTMLButtonElement>('.gallery-filters .filter-tab');
  const countAll = document.getElementById('count-all');
  const countAvailable = document.getElementById('count-available');
  const countComingSoon = document.getElementById('count-coming-soon');
  let loadedFigures: OrigamiFigureSummary[] = [];
  let currentGalleryFilter: string = 'all';

  // --- Toast Notification ---
  const appToast = document.getElementById('app-toast');
  const toastIcon = document.getElementById('toast-icon');
  const toastMessage = document.getElementById('toast-message');
  let toastTimeout: any = null;

  // --- DOM Elements: Video Tutorial (Watch View) ---
  const watchStage = document.getElementById('watch-stage');
  const verifyStage = document.getElementById('verify-stage');
  const tutorialVideo = document.getElementById('tutorial-video') as HTMLVideoElement | null;
  const btnVideoOverlayPlay = document.getElementById('btn-video-overlay-play') as HTMLButtonElement | null;
  const videoFallbackContainer = document.getElementById('video-fallback-container');
  const fallbackGuideImage = document.getElementById('fallback-guide-image') as HTMLImageElement | null;
  const videoLoadingOverlay = document.getElementById('video-loading-overlay');

  const modePillWatch = document.getElementById('mode-pill-watch');
  const modePillVerify = document.getElementById('mode-pill-verify');

  const btnVideoPlay = document.getElementById('btn-video-play') as HTMLButtonElement | null;
  const btnSpeed05 = document.getElementById('btn-speed-05') as HTMLButtonElement | null;
  const btnSpeed075 = document.getElementById('btn-speed-075') as HTMLButtonElement | null;
  const btnSpeed10 = document.getElementById('btn-speed-10') as HTMLButtonElement | null;
  const btnVideoLoop = document.getElementById('btn-video-loop') as HTMLButtonElement | null;
  const tutorVideoContainer = document.getElementById('tutor-video-container') as HTMLElement | null;
  const btnVideoFullscreen = document.getElementById('btn-video-fullscreen') as HTMLButtonElement | null;
  const btnVideoFullscreenCorner = document.getElementById('btn-video-fullscreen-corner') as HTMLButtonElement | null;
  const btnVideoMute = document.getElementById('btn-video-mute') as HTMLButtonElement | null;
  const videoTimelineContainer = document.getElementById('video-timeline-container');
  const videoTimelineSlider = document.getElementById('video-timeline-slider') as HTMLInputElement | null;
  const videoTimeCurrent = document.getElementById('video-time-current');
  const videoTimeDuration = document.getElementById('video-time-duration');
  let isUserSeeking = false;
  let videoClickTimer: number | null = null;
  const btnStartVerify = document.getElementById('btn-start-verify') as HTMLButtonElement | null;

  // --- DOM Elements: Camera & AI Verification (Verify View) ---
  const webcam = document.getElementById('webcam') as HTMLVideoElement | null;
  const detectionCanvas = document.getElementById('detection-overlay') as HTMLCanvasElement | null;
  const toggleDetectionBox = document.getElementById('toggle-detection-box') as HTMLInputElement | null;
  const toggleDebugHud = document.getElementById('toggle-debug-hud') as HTMLInputElement | null;
  const roiMethodBadge = document.getElementById('roi-method-badge');

  const btnBackToWatch = document.getElementById('btn-back-to-watch') as HTMLButtonElement | null;
  const btnCameraSettings = document.getElementById('btn-camera-settings') as HTMLButtonElement | null;
  const cameraSettingsPanel = document.getElementById('camera-settings-panel');
  const btnStart = document.getElementById('btn-start') as HTMLButtonElement | null;
  const btnStop = document.getElementById('btn-stop') as HTMLButtonElement | null;
  const btnRefreshCameras = document.getElementById('btn-refresh-cameras') as HTMLButtonElement | null;
  const cameraSelect = document.getElementById('camera-select') as HTMLSelectElement | null;
  const cameraHint = document.getElementById('camera-hint');

  // --- DOM Elements: Escape Hatch & Modals ---
  const escapeHatchBanner = document.getElementById('escape-hatch-banner');
  const btnSkipStep = document.getElementById('btn-skip-step') as HTMLButtonElement | null;

  const figurePreviewModal = document.getElementById('figure-preview-modal');
  const btnClosePreviewModal = document.getElementById('btn-close-preview-modal') as HTMLButtonElement | null;
  const previewFigureImg = document.getElementById('preview-figure-img') as HTMLImageElement | null;
  const previewDifficultyBadge = document.getElementById('preview-difficulty-badge');
  const previewFigureSubtitle = document.getElementById('preview-figure-subtitle');
  const previewFigureTitle = document.getElementById('preview-figure-title');
  const previewFigureDesc = document.getElementById('preview-figure-desc');
  const previewMetaTime = document.getElementById('preview-meta-time');
  const previewMetaSteps = document.getElementById('preview-meta-steps');
  const previewProgressSummary = document.getElementById('preview-progress-summary');
  const previewProgressText = document.getElementById('preview-progress-text');
  const previewProgressFill = document.getElementById('preview-progress-fill');
  const btnPreviewStart = document.getElementById('btn-preview-start') as HTMLButtonElement | null;
  const btnPreviewRestart = document.getElementById('btn-preview-restart') as HTMLButtonElement | null;

  const celebrationModal = document.getElementById('celebration-modal');
  const celebrationTitle = document.getElementById('celebration-title');
  const celebrationSubtitle = document.getElementById('celebration-subtitle');

  const completionModal = document.getElementById('completion-modal');
  const completionTitle = document.getElementById('completion-title');
  const completionSubtitle = document.getElementById('completion-subtitle');
  const btnRestartCourse = document.getElementById('btn-restart-course') as HTMLButtonElement | null;

  // --- DOM Elements: Right Panel (Info & Status) ---
  const btnReset = document.getElementById('btn-reset') as HTMLButtonElement | null;
  const resultDisplay = document.getElementById('result-display');
  const streakBarContainer = document.getElementById('streak-bar-container');
  const streakBarFill = document.getElementById('streak-bar-fill');
  const lblCurrentStep = document.getElementById('lbl-current-step');
  const lblStep = document.getElementById('lbl-step');
  const lblConfidence = document.getElementById('lbl-confidence');
  const senpaiTip = document.getElementById('senpai-tip');
  const currentStepCounter = document.getElementById('current-step-counter');
  const currentStepTitle = document.getElementById('current-step-title');
  const stepFoldTip = document.getElementById('step-fold-tip');
  const stepCheckpointTip = document.getElementById('step-checkpoint-tip');
  const stepProgress = document.getElementById('step-progress');
  const referenceStepTitle = document.getElementById('reference-step-title');
  const referenceStepDescription = document.getElementById('reference-step-description');
  const stepReferenceImage = document.getElementById('step-reference-image') as HTMLImageElement | null;

  if (!webcam || !tutorialVideo) return;

  // --- State Variables ---
  let currentFigureId: string = 'crane';
  let currentFigureDetail: OrigamiFigureDetail | null = null;
  let activeStepDefs: StepDefinition[] = STEPS;
  let activeGuides: StepFoldGuide[] = STEP_FOLD_GUIDES;

  // --- Domain Engines ---
  const sessionEngine = new StepSessionEngine(1, TOTAL_STEPS, activeStepDefs);
  const hudOverlay = new DetectionOverlayRenderer(detectionCanvas, webcam);
  const cameraAdapter = new CameraStreamAdapter(webcam);
  const videoLoader = new VideoStepLoader();
  const verificationClient = new VerificationApiClient({
    baseUrl: API_PREDICT_BASE,
    timeoutMs: DEFAULT_PREDICT_TIMEOUT_MS,
    backoffScheduleMs: DEFAULT_BACKOFF_SCHEDULE_MS,
  });

  let predictTimerId: number | null = null;
  let isProcessing = false;
  let flowVersion = 0;
  let activePredictAbortController: AbortController | null = null;
  let captureFailureCount = 0;
  let userSelectedDeviceId = '';
  let isVideoMuted = false;

  function syncVideoMuteUI(): void {
    if (tutorialVideo) tutorialVideo.muted = isVideoMuted;
    if (btnVideoMute) {
      btnVideoMute.textContent = isVideoMuted ? 'เสียง: ปิด' : 'เสียง: เปิด';
      btnVideoMute.classList.toggle('active', !isVideoMuted);
    }
  }

  function updateVideoFullscreenUI(): void {
    const isFs = isVideoFullscreen(tutorVideoContainer, tutorialVideo);
    if (btnVideoFullscreen) {
      btnVideoFullscreen.textContent = isFs ? 'ย่อจอ' : 'เต็มจอ';
      btnVideoFullscreen.classList.toggle('active', isFs);
    }
    if (btnVideoFullscreenCorner) {
      btnVideoFullscreenCorner.setAttribute('aria-label', isFs ? 'ย่อวิดีโอกลับ' : 'ขยายวิดีโอเต็มจอ');
      btnVideoFullscreenCorner.title = isFs ? 'ย่อจอ' : 'เต็มจอ';
      btnVideoFullscreenCorner.innerHTML = isFs
        ? '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 3v3a2 2 0 0 1-2 2H3m18 0h-3a2 2 0 0 1-2-2V3m0 18v-3a2 2 0 0 1 2-2h3M3 16h3a2 2 0 0 1 2 2v3"/></svg>'
        : '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"/></svg>';
    }
  }

  // --- Initialize Tutorial Coordinator ---
  const tutor = new TutorialCoordinator({
    storageKey: 'gamisenpai_progress_crane',
    totalSteps: TOTAL_STEPS,
    guides: activeGuides,
    onModeChange: (mode: TutorMode) => {
      applyModeUI(mode);
    },
    onStepChange: (step: number) => {
      sessionEngine.setStep(step, tutor.getCompletedSteps());
      if (!cameraAdapter.hasActiveStream() && step <= tutor.getTotalSteps()) {
        sessionEngine.markIdle();
      }
      updateCurrentStepUI();
      loadVideoForStep(step);
    },
    onSpeedChange: (speed: PlaybackSpeed) => {
      if (tutorialVideo) tutorialVideo.playbackRate = speed;
      updateSpeedPillsUI(speed);
    },
    onLoopChange: (loop: boolean) => {
      if (tutorialVideo) tutorialVideo.loop = loop;
      if (btnVideoLoop) {
        btnVideoLoop.textContent = loop ? 'วนลูป: เปิด' : 'วนลูป: ปิด';
        btnVideoLoop.classList.toggle('active', loop);
      }
      if (loop && btnStartVerify) {
        btnStartVerify.classList.remove('ready-nudge');
      }
    },
    onEscapeHatch: (active: boolean) => {
      if (escapeHatchBanner) {
        escapeHatchBanner.classList.toggle('hidden', !active);
      }
    },
    onCelebrationStart: (step: number) => {
      stopCamera();
      const total = tutor.getTotalSteps();
      if (celebrationTitle) {
        celebrationTitle.textContent = `ยอดเยี่ยมมาก! ขั้นตอนที่ ${step} ผ่านเรียบร้อย`;
      }
      if (celebrationSubtitle) {
        celebrationSubtitle.textContent =
          step < total
            ? `เตรียมพบกับวิดีโอสอนขั้นตอนที่ ${step + 1} ใน 2 วินาที...`
            : 'ยินดีด้วยครับ! ผลงานโอริกามิเสร็จสมบูรณ์แล้ว';
      }
      if (celebrationModal) celebrationModal.classList.remove('hidden');
    },
    onCelebrationEnd: (nextStep: number | null) => {
      if (celebrationModal) celebrationModal.classList.add('hidden');
      if (nextStep === null) {
        // Course completed: ensure camera stops and background polling terminates
        stopCamera();
        sessionEngine.setStep(tutor.getTotalSteps() + 1, tutor.getCompletedSteps());

        if (completionTitle && currentFigureDetail) {
          completionTitle.textContent = `ยินดีด้วยครับ! ${currentFigureDetail.title_th} เสร็จสมบูรณ์แล้ว`;
        }
        if (completionSubtitle && currentFigureDetail) {
          completionSubtitle.textContent = `คุณผ่านการพับ ${currentFigureDetail.title_th} ครบทั้ง ${currentFigureDetail.total_steps} ขั้นตอนด้วยความช่วยเหลือของ GamiSenpai`;
        }
        if (completionModal) completionModal.classList.remove('hidden');
      }
    },
  });

  // Sync initial state from coordinator to engine
  sessionEngine.setStep(tutor.getCurrentStep(), tutor.getCompletedSteps());

  // --- Toast Notification Helper ---
  function getToastIconSvg(icon: string): string {
    if (icon.startsWith('<svg')) return icon;
    switch (icon) {
      case 'check':
      case 'success':
        return '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="var(--color-bamboo)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>';
      case 'warning':
      case 'alert':
        return '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="var(--color-accent)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>';
      case 'info':
      case 'time':
        return '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="var(--color-indigo)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>';
      case 'sparkle':
      default:
        return '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="var(--color-accent)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/></svg>';
    }
  }

  function showToast(icon: string, message: string, durationMs: number = 3500): void {
    if (!appToast || !toastIcon || !toastMessage) return;
    toastIcon.innerHTML = getToastIconSvg(icon);
    toastMessage.textContent = message;
    appToast.classList.remove('hidden');

    if (toastTimeout) clearTimeout(toastTimeout);
    toastTimeout = setTimeout(() => {
      appToast.classList.add('hidden');
    }, durationMs);
  }

  // --- UI Helper Functions ---
  function setStatusBox(
    status: UIStatusState,
    streak: number = 0,
    requiredStreak: number = sessionEngine.getRequiredStreak(),
  ): void {
    if (!resultDisplay) return;
    const statusIcon = resultDisplay.querySelector('.status-icon');
    const statusTitle = resultDisplay.querySelector('.status-text h3') as HTMLElement | null;
    const statusDesc = resultDisplay.querySelector('.status-text p');

    const isRetryable = status.kind === 'error' && cameraAdapter.hasActiveStream();
    resultDisplay.className = isRetryable ? `status-box ${status.kind} retryable` : `status-box ${status.kind}`;
    if (isRetryable) {
      resultDisplay.setAttribute('role', 'button');
      resultDisplay.setAttribute('tabindex', '0');
      resultDisplay.setAttribute('aria-label', 'ลองตรวจสอบอีกครั้ง');
    } else {
      resultDisplay.removeAttribute('role');
      resultDisplay.removeAttribute('tabindex');
      resultDisplay.removeAttribute('aria-label');
    }
    if (statusIcon) statusIcon.textContent = status.icon;
    if (statusTitle) {
      statusTitle.textContent = status.title;
      statusTitle.style.color =
        status.kind === 'correct'
          ? 'var(--color-bamboo)'
          : status.kind === 'incorrect'
            ? 'var(--color-accent)'
            : status.kind === 'error'
              ? '#b45309'
              : '';
    }
    if (statusDesc) statusDesc.textContent = status.description;

    if (streakBarContainer && streakBarFill) {
      if (streak > 0 && status.kind !== 'incorrect' && status.kind !== 'error') {
        streakBarContainer.classList.remove('hidden');
        const percent = Math.min(100, Math.round((streak / Math.max(1, requiredStreak)) * 100));
        streakBarFill.style.width = `${percent}%`;
      } else {
        streakBarContainer.classList.add('hidden');
        streakBarFill.style.width = '0%';
      }
    }
  }

  function retryAfterError(): void {
    if (
      sessionEngine.getState().verificationState === 'ERROR' &&
      cameraAdapter.hasActiveStream()
    ) {
      captureFailureCount = 0;
      verificationClient.resetBackoff();
      sessionEngine.markDetecting();
      setStatusBox({
        kind: 'waiting',
        icon: '...',
        title: 'กำลังเชื่อมต่อใหม่...',
        description: 'กำลังลองส่งภาพไปตรวจสอบอีกครั้ง',
      });
      scheduleNextPredict(50);
    }
  }

  if (resultDisplay) {
    resultDisplay.addEventListener('click', retryAfterError);
    resultDisplay.addEventListener('keydown', (event: KeyboardEvent) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        retryAfterError();
      }
    });
  }

  function setCameraHint(message: string, variant: 'info' | 'success' | 'warning' = 'info'): void {
    if (!cameraHint) return;
    cameraHint.textContent = message;
    cameraHint.className = `camera-hint ${variant}`;
  }

  function renderStepProgress(): void {
    if (!stepProgress) return;
    stepProgress.innerHTML = '';
    const current = tutor.getCurrentStep();
    const guides = tutor.getGuides();

    guides.forEach((g, index) => {
      const stepNumber = index + 1;
      const item = document.createElement('div');
      item.className = 'step-pill';
      let stateLabel = 'รอดำเนินการ';

      if (tutor.isStepCompleted(stepNumber)) {
        item.classList.add('done');
        stateLabel = 'ผ่านแล้ว';
      } else if (stepNumber === current) {
        item.classList.add('active');
        stateLabel = tutor.getMode() === 'watch' ? 'กำลังดูวิธีพับ' : 'กำลังตรวจ';
      } else {
        item.classList.add('locked');
      }

      const stepDisplayName = g.thaiName || g.name;
      item.setAttribute('aria-label', `ขั้นตอนที่ ${stepNumber}: ${stepDisplayName} — ${stateLabel}`);
      item.innerHTML = `
        <span class="step-index">${stepNumber}</span>
        <span class="step-content">
            <span class="step-name">${stepDisplayName}</span>
            <span class="step-state">${stateLabel}</span>
        </span>
      `;
      stepProgress.appendChild(item);
    });
  }

  function updateCurrentStepUI(): void {
    const currentStep = tutor.getCurrentStep();
    const guide = tutor.getCurrentGuide();
    const total = tutor.getTotalSteps();
    const currentDef = activeStepDefs[currentStep - 1];

    if (lblCurrentStep) {
      lblCurrentStep.textContent = currentStep <= total ? `Step ${currentStep}` : 'Complete';
    }
    if (currentStepCounter) {
      currentStepCounter.textContent =
        currentStep <= total ? `ขั้นตอนที่ ${currentStep} จาก ${total}` : 'พับสำเร็จครบทุกขั้นตอน!';
    }
    if (currentStepTitle) {
      currentStepTitle.textContent = guide
        ? guide.thaiName || guide.name
        : 'เสร็จสมบูรณ์ทุกขั้นตอน';
    }
    if (stepFoldTip) {
      stepFoldTip.textContent = guide?.foldTip || 'ไม่มีคำแนะนำเพิ่มเติมในขั้นตอนนี้';
    }
    if (stepCheckpointTip) {
      stepCheckpointTip.textContent = guide?.checkPointTip || 'วางชิ้นงานให้ตรงกับหน้ากล้อง';
    }
    if (senpaiTip) {
      senpaiTip.textContent = guide
        ? `${guide.foldTip} — จุดสังเกต: ${guide.checkPointTip}`
        : 'เสร็จสมบูรณ์ทุกขั้นตอน';
    }

    if (currentDef) {
      if (referenceStepTitle) referenceStepTitle.textContent = `Step ${currentStep}: ${currentDef.name}`;
      if (referenceStepDescription) referenceStepDescription.textContent = currentDef.reference;
      if (stepReferenceImage) {
        const targetSrc = guide?.fallbackImageUrl || `/references/step-${currentStep}.jpg`;
        stepReferenceImage.onerror = () => {
          stepReferenceImage.onerror = null;
          if (stepReferenceImage.src.endsWith('.jpg')) {
            stepReferenceImage.src = stepReferenceImage.src.replace(/\.jpg$/, '.png');
          } else if (stepReferenceImage.src.endsWith('.png')) {
            stepReferenceImage.src = stepReferenceImage.src.replace(/\.png$/, '.jpg');
          }
        };
        stepReferenceImage.src = targetSrc;
        stepReferenceImage.alt = `รูปทรงเป้าหมายขั้นตอนที่ ${currentStep}: ${guide?.thaiName || currentDef.name}`;
      }
    }

    renderStepProgress();
  }

  function updateSpeedPillsUI(speed: PlaybackSpeed): void {
    [btnSpeed05, btnSpeed075, btnSpeed10].forEach((btn) => {
      if (!btn) return;
      btn.classList.remove('active');
    });
    if (speed === 0.5 && btnSpeed05) btnSpeed05.classList.add('active');
    if (speed === 0.75 && btnSpeed075) btnSpeed075.classList.add('active');
    if (speed === 1.0 && btnSpeed10) btnSpeed10.classList.add('active');
  }

  function formatVideoTime(seconds: number): string {
    if (!Number.isFinite(seconds) || seconds < 0) return '00:00';
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  }

  // --- Video Playback State & UI ---
  type VideoPlayState = 'paused' | 'playing' | 'ended';

  function updateVideoPlayUI(state: VideoPlayState): void {
    const isPlaying = state === 'playing';
    const isEnded = state === 'ended';

    // 1. Center Overlay Play Button
    if (btnVideoOverlayPlay) {
      if (isPlaying) {
        btnVideoOverlayPlay.classList.add('hidden');
        btnVideoOverlayPlay.classList.remove('is-paused');
      } else {
        btnVideoOverlayPlay.classList.remove('hidden');
        const isMidPlaybackPause = !isEnded && (tutorialVideo?.currentTime || 0) > 0;
        btnVideoOverlayPlay.classList.toggle('is-paused', isMidPlaybackPause);
        const iconSpan = btnVideoOverlayPlay.querySelector('.overlay-play-icon');
        const textSpan = btnVideoOverlayPlay.querySelector('.overlay-play-text');

        if (isEnded) {
          btnVideoOverlayPlay.classList.add('is-replay');
          if (iconSpan) {
            iconSpan.classList.add('is-replay');
            iconSpan.innerHTML = '<svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>';
          }
          if (textSpan) {
            textSpan.textContent = '↻ เล่นอีกครั้ง';
          }
        } else {
          btnVideoOverlayPlay.classList.remove('is-replay');
          if (iconSpan) {
            iconSpan.classList.remove('is-replay');
            iconSpan.innerHTML = '<svg viewBox="0 0 24 24" width="36" height="36" fill="currentColor"><polygon points="7 4 21 12 7 20 7 4"/></svg>';
          }
          if (textSpan) {
            textSpan.textContent = 'กดเพื่อเล่นคลิปสอน';
          }
        }
      }
    }

    // 2. Toolbar Play Button
    if (btnVideoPlay) {
      btnVideoPlay.classList.toggle('is-playing', isPlaying);
      btnVideoPlay.classList.toggle('is-replay', isEnded);

      if (isPlaying) {
        btnVideoPlay.innerHTML = '<span class="play-btn-icon">⏸</span><span class="play-btn-label">หยุดชั่วคราว</span>';
      } else if (isEnded) {
        btnVideoPlay.innerHTML = '<span class="play-btn-icon">↻</span><span class="play-btn-label">เล่นอีกครั้ง</span>';
      } else {
        btnVideoPlay.innerHTML = '<span class="play-btn-icon">▶</span><span class="play-btn-label">เล่นคลิปสอน</span>';
      }
    }

    // 3. CTA Verify Nudge (subtle pulse when video ends with loop off)
    if (btnStartVerify) {
      if (isEnded) {
        btnStartVerify.classList.add('ready-nudge');
      } else {
        btnStartVerify.classList.remove('ready-nudge');
      }
    }
  }

  function toggleVideoPlayback(): void {
    if (!tutorialVideo) return;
    if (tutorialVideo.paused || tutorialVideo.ended) {
      if (tutorialVideo.ended) {
        tutorialVideo.currentTime = 0;
      }
      tutorialVideo.play().catch((err: unknown) => {
        console.warn('[Tutor] Video play request was prevented:', err);
        const errName = (err as { name?: string })?.name;
        if (errName === 'NotAllowedError' && !isVideoMuted && tutorialVideo) {
          isVideoMuted = true;
          syncVideoMuteUI();
          tutorialVideo.play().catch((e) => {
            console.warn('[Tutor] Muted playback retry failed:', e);
          });
        }
      });
    } else {
      tutorialVideo.pause();
    }
  }

  // --- Video Loading & Fallback ---
  function loadVideoForStep(step: number): void {
    if (!tutorialVideo) return;
    const guide = tutor.getCurrentGuide();

    updateVideoPlayUI('paused');

    videoLoader.load(
      tutorialVideo,
      guide.videoUrl,
      guide.fallbackImageUrl,
      tutor.getPlaybackSpeed(),
      tutor.getIsLooping(),
      {
        onStart: () => {
          if (videoFallbackContainer) videoFallbackContainer.classList.add('hidden');
          tutorialVideo.classList.remove('hidden');
          if (videoLoadingOverlay) videoLoadingOverlay.classList.remove('hidden');
          if (btnVideoPlay) btnVideoPlay.disabled = false;
          isUserSeeking = false;
          if (videoTimelineContainer) videoTimelineContainer.classList.remove('hidden');
          if (videoTimelineSlider) videoTimelineSlider.value = '0';
          if (videoTimeCurrent) videoTimeCurrent.textContent = '00:00';
          if (videoTimeDuration) videoTimeDuration.textContent = '00:00';
          if (btnVideoLoop) btnVideoLoop.disabled = false;
          if (btnVideoMute) {
            btnVideoMute.disabled = false;
            syncVideoMuteUI();
          }
          if (btnSpeed05) btnSpeed05.disabled = false;
          if (btnSpeed075) btnSpeed075.disabled = false;
          if (btnSpeed10) btnSpeed10.disabled = false;
          if (btnVideoFullscreen) btnVideoFullscreen.disabled = false;
          if (btnVideoFullscreenCorner) btnVideoFullscreenCorner.classList.remove('hidden');
        },
        onSuccess: () => {
          if (videoLoadingOverlay) videoLoadingOverlay.classList.add('hidden');
          if (Number.isFinite(tutorialVideo.duration) && tutorialVideo.duration > 0) {
            if (videoTimeDuration) {
              videoTimeDuration.textContent = formatVideoTime(tutorialVideo.duration);
            }
            if (videoTimeCurrent) {
              videoTimeCurrent.textContent = formatVideoTime(tutorialVideo.currentTime);
            }
            if (videoTimelineSlider) {
              const percent = (tutorialVideo.currentTime / tutorialVideo.duration) * 100;
              videoTimelineSlider.value = percent.toFixed(1);
            }
          }
          updateVideoPlayUI('paused');
        },
        onFallback: (fallbackUrl) => {
          console.warn(`[Tutor] Video load failed for Step ${step} (${guide.videoUrl}), triggering fallback.`);
          triggerFallback(fallbackUrl);
        },
      },
      false,
      isVideoMuted
    );
  }

  function triggerFallback(fallbackImageUrl: string): void {
    exitVideoFullscreenIfActive(tutorVideoContainer, tutorialVideo);
    updateVideoFullscreenUI();
    videoLoader.cancel();
    if (videoLoadingOverlay) videoLoadingOverlay.classList.add('hidden');
    if (btnVideoOverlayPlay) btnVideoOverlayPlay.classList.add('hidden');
    if (tutorialVideo) {
      tutorialVideo.pause();
      tutorialVideo.classList.add('hidden');
    }
    if (btnVideoPlay) {
      btnVideoPlay.disabled = true;
      btnVideoPlay.classList.remove('is-playing', 'is-replay');
      btnVideoPlay.innerHTML = '<span class="play-btn-icon">—</span><span class="play-btn-label">โหมดรูปภาพ</span>';
      if (videoTimelineContainer) videoTimelineContainer.classList.add('hidden');
      if (btnVideoLoop) btnVideoLoop.disabled = true;
      if (btnVideoMute) btnVideoMute.disabled = true;
      if (btnSpeed05) btnSpeed05.disabled = true;
      if (btnSpeed075) btnSpeed075.disabled = true;
      if (btnSpeed10) btnSpeed10.disabled = true;
      if (btnVideoFullscreen) btnVideoFullscreen.disabled = true;
      if (btnVideoFullscreenCorner) btnVideoFullscreenCorner.classList.add('hidden');
    }
    if (videoFallbackContainer && fallbackGuideImage) {
      fallbackGuideImage.onerror = () => {
        fallbackGuideImage.onerror = null;
        if (fallbackGuideImage.src.endsWith('.jpg')) {
          fallbackGuideImage.src = fallbackGuideImage.src.replace(/\.jpg$/, '.png');
        } else if (fallbackGuideImage.src.endsWith('.png')) {
          fallbackGuideImage.src = fallbackGuideImage.src.replace(/\.png$/, '.jpg');
        }
      };
      fallbackGuideImage.src = fallbackImageUrl || '/references/step-1.jpg';
      videoFallbackContainer.classList.remove('hidden');
    }
  }

  // --- Mode Switching (Watch vs Verify) ---
  function applyModeUI(mode: TutorMode): void {
    if (mode === 'watch') {
      watchStage?.classList.remove('hidden');
      verifyStage?.classList.add('hidden');
      modePillWatch?.classList.add('active');
      modePillVerify?.classList.remove('active');

      stopCamera();

      // Keep playback state in sync without forcing autoplay
      updateVideoPlayUI(
        tutorialVideo?.ended ? 'ended' : tutorialVideo && !tutorialVideo.paused ? 'playing' : 'paused'
      );

      setStatusBox({
        kind: 'waiting',
        icon: '...',
        title: 'โหมดดูคลิปสอน (Watch & Fold)',
        description: 'ดูวิดีโอสอนพับกระดาษตามขั้นตอน เมื่อพับเสร็จแล้วให้กดปุ่มเปิดกล้องเพื่อตรวจ',
      });
    } else {
      exitVideoFullscreenIfActive(tutorVideoContainer, tutorialVideo);
      updateVideoFullscreenUI();
      watchStage?.classList.add('hidden');
      verifyStage?.classList.remove('hidden');
      hudOverlay.resize();
      modePillWatch?.classList.remove('active');
      modePillVerify?.classList.add('active');

      if (tutorialVideo) {
        tutorialVideo.pause();
        updateVideoPlayUI('paused');
      }

      startCamera();

      setStatusBox({
        kind: 'waiting',
        icon: '...',
        title: 'ส่องไปที่กระดาษโอริกามิ',
        description: 'แสดงชิ้นงานที่พับเสร็จต่อหน้ากล้อง และถือค้างไว้ให้นิ่ง',
      });
    }

    renderStepProgress();
  }

  // --- Camera Operations ---
  const REAR_CAMERA_LABEL_RE = /back|rear|environment|หลัง/i;

  async function refreshCameraList(): Promise<void> {
    if (!cameraSelect || !btnRefreshCameras) return;
    btnRefreshCameras.disabled = true;
    const devices = await cameraAdapter.getAvailableVideoDevices();

    cameraSelect.innerHTML = '';
    if (devices.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.text = 'No cameras found';
      cameraSelect.appendChild(opt);
      cameraAdapter.setSelectedDeviceId('');
    } else {
      const preferredRear = !userSelectedDeviceId
        ? devices.find((d) => REAR_CAMERA_LABEL_RE.test(d.label || ''))
        : undefined;
      const targetId = userSelectedDeviceId || preferredRear?.deviceId || '';

      devices.forEach((dev: MediaDeviceInfo, idx: number) => {
        const opt = document.createElement('option');
        opt.value = dev.deviceId;
        opt.text = dev.label || `Camera ${idx + 1}`;
        if (targetId && dev.deviceId === targetId) {
          opt.selected = true;
        }
        cameraSelect.appendChild(opt);
      });
      cameraAdapter.setSelectedDeviceId(userSelectedDeviceId);
    }
    btnRefreshCameras.disabled = false;
  }

  async function startCamera(): Promise<void> {
    try {
      if (activePredictAbortController) {
        activePredictAbortController.abort();
        activePredictAbortController = null;
      }
      clearPredictLoop();
      hudOverlay.clear();
      flowVersion += 1;

      const requestedDeviceId = userSelectedDeviceId;
      const requestedLabel =
        (requestedDeviceId && cameraSelect?.options[cameraSelect.selectedIndex]?.text) || 'กล้องหลัก';
      cameraAdapter.setSelectedDeviceId(requestedDeviceId);

      await cameraAdapter.start();

      // Refresh camera list now that camera access is granted (labels will be visible)
      const devices = await cameraAdapter.getAvailableVideoDevices();
      if (!cameraAdapter.hasActiveStream()) return;

      const actualDeviceId = cameraAdapter.getActiveDeviceId();
      const targetSelectDeviceId = actualDeviceId || requestedDeviceId;

      if (devices.length > 0 && cameraSelect) {
        cameraSelect.innerHTML = '';
        devices.forEach((dev: MediaDeviceInfo, idx: number) => {
          const opt = document.createElement('option');
          opt.value = dev.deviceId;
          opt.text = dev.label || `Camera ${idx + 1}`;
          if (dev.deviceId === targetSelectDeviceId) opt.selected = true;
          cameraSelect.appendChild(opt);
        });
        cameraAdapter.setSelectedDeviceId(cameraSelect.value || '');
      }

      if (btnStart) btnStart.disabled = true;
      if (btnStop) btnStop.disabled = false;
      if (cameraSelect) cameraSelect.disabled = false;
      if (btnRefreshCameras) btnRefreshCameras.disabled = true;

      const selectedLabel = cameraSelect?.options[cameraSelect.selectedIndex]?.text || requestedLabel;
      const actualLabel = cameraAdapter.getActiveTrackLabel();
      const fellBackByDeviceId = Boolean(
        requestedDeviceId && actualDeviceId && actualDeviceId !== requestedDeviceId
      );
      const fellBackByLabel = Boolean(
        actualLabel &&
          requestedLabel &&
          requestedLabel !== 'กล้องหลัก' &&
          !actualLabel.toLowerCase().includes(requestedLabel.toLowerCase()) &&
          !requestedLabel.toLowerCase().includes(actualLabel.toLowerCase())
      );

      if (fellBackByDeviceId || fellBackByLabel) {
        setCameraHint(
          `กำลังสตรีมจาก: ${actualLabel || selectedLabel} (ไม่สามารถเปิด ${requestedLabel} ได้ อาจถูกโปรแกรมอื่นใช้งานอยู่)`,
          'warning'
        );
      } else {
        setCameraHint(`กำลังสตรีมภาพจาก: ${actualLabel || selectedLabel}`, 'success');
      }

      captureFailureCount = 0;
      verificationClient.resetBackoff();
      sessionEngine.markDetecting();
      clearPredictLoop();
      scheduleNextPredict(50);
    } catch (err: unknown) {
      const errName = (err as { name?: string })?.name;
      if (errName === 'AbortError') {
        return;
      }
      console.error('Camera start error:', err);
      stopCamera();
      const camErr = classifyCameraError(err);
      const errAction = sessionEngine.recordError('camera', camErr.message);
      setStatusBox(errAction.status);
      showToast('warning', camErr.message);
      setCameraHint(camErr.message, 'warning');
    }
  }

  function stopCamera(): void {
    if (activePredictAbortController) {
      activePredictAbortController.abort();
      activePredictAbortController = null;
    }
    cameraAdapter.stop();
    clearPredictLoop();
    captureFailureCount = 0;
    verificationClient.resetBackoff();
    sessionEngine.markIdle();

    hudOverlay.reset();
    if (roiMethodBadge) roiMethodBadge.classList.add('hidden');

    if (btnStart) btnStart.disabled = false;
    if (btnStop) btnStop.disabled = true;
    if (cameraSelect) cameraSelect.disabled = false;
    if (btnRefreshCameras) btnRefreshCameras.disabled = false;

    setCameraHint('กล้องปิดอยู่ — กรุณาเลือกกล้องแล้วกด "เปิดกล้องตรวจจับ"', 'info');

    flowVersion += 1;

    if (
      tutor.getMode() === 'verify' &&
      !tutor.getIsCelebrating() &&
      tutor.getCurrentStep() <= tutor.getTotalSteps()
    ) {
      setStatusBox({
        kind: 'waiting',
        icon: '📷',
        title: 'กล้องปิดอยู่',
        description: 'กดปุ่ม "เปิดกล้องตรวจจับ" เพื่อเริ่มตรวจเช็คขั้นตอนปัจจุบัน',
      });
    }
  }

  function clearPredictLoop(): void {
    if (predictTimerId !== null) {
      window.clearTimeout(predictTimerId);
      predictTimerId = null;
    }
  }

  function scheduleNextPredict(delayMs: number = PREDICT_DEBOUNCE_MS): void {
    clearPredictLoop();
    if (!cameraAdapter.hasActiveStream()) return;
    predictTimerId = window.setTimeout(async () => {
      await captureAndPredict();
    }, delayMs);
  }

  // --- AI Frame Polling & Decision Loop ---
  async function captureAndPredict(): Promise<void> {
    if (!cameraAdapter.hasActiveStream()) return;
    if (isProcessing) {
      scheduleNextPredict(PREDICT_DEBOUNCE_MS);
      return;
    }
    if (!cameraAdapter.isStreaming()) {
      scheduleNextPredict(100);
      return;
    }
    const currentState = sessionEngine.getState();
    const total = tutor.getTotalSteps();
    if (currentState.currentStep > total) return;
    if (currentState.isAdvancing) {
      scheduleNextPredict(PREDICT_DEBOUNCE_MS);
      return;
    }

    isProcessing = true;
    const reqStep = currentState.currentStep;
    const reqFlowVersion = flowVersion;
    let nextDelayMs = PREDICT_DEBOUNCE_MS;
    let shouldReschedule = true;
    let requestController: AbortController | null = null;

    try {
      const { blob, quality, captureWidth, captureHeight } = await cameraAdapter.captureFrameBlob(640, 0.7);
      if (reqFlowVersion !== flowVersion || !cameraAdapter.hasActiveStream()) {
        shouldReschedule = false;
        return;
      }
      captureFailureCount = 0;
      const sourceDimensions =
        captureWidth > 0 && captureHeight > 0 ? { width: captureWidth, height: captureHeight } : undefined;

      if (!quality.ready || !blob) {
        hudOverlay.clear();
        if (roiMethodBadge) roiMethodBadge.classList.add('hidden');
        if (lblStep) lblStep.textContent = '-';
        if (lblConfidence) lblConfidence.textContent = '0%';

        const unreadyReason = !quality.ready ? quality.reason : 'empty_frame';
        const action = sessionEngine.evaluatePrediction({
          frame_ready: false,
          recognized: false,
          reason: unreadyReason,
        });
        setStatusBox(action.status);
        return;
      }

      if (activePredictAbortController) {
        activePredictAbortController.abort();
      }
      requestController = new AbortController();
      activePredictAbortController = requestController;

      const outcome = await verificationClient.predict({
        blob,
        figureId: currentFigureId,
        expectedStep: reqStep,
        signal: requestController.signal,
      });

      if (!outcome.ok) {
        if (outcome.aborted) {
          shouldReschedule = false;
          return;
        }
        if (
          reqStep !== sessionEngine.getState().currentStep ||
          reqFlowVersion !== flowVersion ||
          !cameraAdapter.hasActiveStream()
        ) {
          shouldReschedule = false;
          return;
        }
        nextDelayMs = outcome.nextDelayMs;
        console.warn('Verification request failed:', outcome.source, outcome.statusCode, outcome.message);
        const failures = verificationClient.getConsecutiveFailures();
        if (failures === 1 || failures % 3 === 0) {
          showToast('warning', outcome.message);
        }
        const errAction = sessionEngine.recordError(outcome.source, outcome.message);
        setStatusBox(errAction.status);
        hudOverlay.clear();
        return;
      }

      nextDelayMs = outcome.nextDelayMs;
      const data: VerificationResult = outcome.data;

      if (
        reqStep !== sessionEngine.getState().currentStep ||
        reqFlowVersion !== flowVersion ||
        !cameraAdapter.hasActiveStream()
      ) {
        shouldReschedule = false;
        return;
      }

      // Update badge
      if (data.roi && data.roi.applied && data.roi.method && roiMethodBadge) {
        roiMethodBadge.textContent = `ROI: ${formatRoiMethod(data.roi.method)}`;
        roiMethodBadge.classList.remove('hidden');
      } else if (roiMethodBadge) {
        roiMethodBadge.classList.add('hidden');
      }

      // Update UI labels
      if (lblStep) lblStep.textContent = data.step_name || data.step || '-';
      if (lblConfidence) {
        lblConfidence.textContent = data.confidence ? `${Math.round(data.confidence)}%` : '0%';
      }

      // Evaluate via Session Engine
      const action = sessionEngine.evaluatePrediction(data);

      switch (action.type) {
        case 'FRAME_NOT_READY':
          setStatusBox(action.status);
          hudOverlay.clear();
          break;

        case 'UNRECOGNIZED':
          setStatusBox(action.status);
          if (senpaiTip && action.tip) senpaiTip.textContent = action.tip;
          hudOverlay.clear();
          break;

        case 'LOW_CONFIDENCE':
          setStatusBox(action.status);
          if (senpaiTip && action.tip) senpaiTip.textContent = action.tip;
          hudOverlay.updateFromAPI(data, reqStep, 'tracking', undefined, sourceDimensions);
          break;

        case 'LOCKED_MISMATCH':
          setStatusBox(action.status);
          if (senpaiTip && action.tip) senpaiTip.textContent = action.tip;
          hudOverlay.updateFromAPI(data, reqStep, action.overlayState, undefined, sourceDimensions);
          break;

        case 'CONFIRMING':
          setStatusBox(action.status, action.streak, action.requiredStreak);
          if (senpaiTip && action.tip) senpaiTip.textContent = action.tip;
          hudOverlay.updateFromAPI(
            data,
            reqStep,
            'tracking',
            `${action.streak}/${action.requiredStreak}`,
            sourceDimensions,
          );
          break;

        case 'MATCH_SUCCESS':
          setStatusBox(
            action.status,
            sessionEngine.getRequiredStreak(),
            sessionEngine.getRequiredStreak(),
          );
          hudOverlay.updateFromAPI(data, reqStep, 'matched', 'PASS', sourceDimensions);
          tutor.handleStepVerified(action.finishedStep);
          break;

        case 'ALL_COMPLETE':
          setStatusBox(
            action.status,
            sessionEngine.getRequiredStreak(),
            sessionEngine.getRequiredStreak(),
          );
          hudOverlay.updateFromAPI(data, reqStep, 'matched', 'COMPLETE', sourceDimensions);
          tutor.handleStepVerified(total);
          break;
      }
    } catch (err: any) {
      if (
        err?.name === 'AbortError' ||
        reqStep !== sessionEngine.getState().currentStep ||
        reqFlowVersion !== flowVersion ||
        !cameraAdapter.hasActiveStream()
      ) {
        shouldReschedule = false;
        return;
      }
      console.error('Unexpected capture error:', err);
      captureFailureCount += 1;
      const delayIdx = Math.min(captureFailureCount, DEFAULT_BACKOFF_SCHEDULE_MS.length - 1);
      nextDelayMs = DEFAULT_BACKOFF_SCHEDULE_MS[delayIdx];
      const errAction = sessionEngine.recordError('camera', 'เกิดข้อผิดพลาดระหว่างจับภาพจากกล้อง');
      if (captureFailureCount === 1 || captureFailureCount % 3 === 0) {
        showToast('warning', errAction.status.description);
      }
      setStatusBox(errAction.status);
      hudOverlay.clear();
    } finally {
      if (requestController && activePredictAbortController === requestController) {
        activePredictAbortController = null;
      }
      isProcessing = false;
      const stateAfter = sessionEngine.getState();
      const totalSteps = tutor.getTotalSteps();
      if (shouldReschedule && cameraAdapter.hasActiveStream() && stateAfter.currentStep <= totalSteps) {
        scheduleNextPredict(nextDelayMs);
      }
    }
  }

  // --- Figure Selection & Hub Routing ---
  function updateFilterCounts(figures: OrigamiFigureSummary[]): void {
    const total = figures.length;
    const available = figures.filter((f) => f.status === 'available').length;
    const comingSoon = total - available;
    if (countAll) countAll.textContent = String(total);
    if (countAvailable) countAvailable.textContent = String(available);
    if (countComingSoon) countComingSoon.textContent = String(comingSoon);
  }

  // Setup gallery filter tabs listener
  filterTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      const filter = tab.getAttribute('data-filter') || 'all';
      currentGalleryFilter = filter;
      filterTabs.forEach((t) => {
        const isActive = t === tab;
        t.classList.toggle('active', isActive);
        t.setAttribute('aria-selected', isActive ? 'true' : 'false');
      });
      if (loadedFigures.length > 0) {
        renderFiguresGrid(loadedFigures, currentGalleryFilter);
      }
    });
  });

  async function fetchFigures(): Promise<void> {
    if (!figuresGrid) return;
    try {
      const res = await fetch('/api/figures');
      const figures: OrigamiFigureSummary[] = await res.json();
      loadedFigures = figures;
      updateFilterCounts(figures);
      renderFiguresGrid(figures, currentGalleryFilter);
    } catch (e) {
      console.error('Failed to load figures:', e);
      figuresGrid.innerHTML = `
        <div class="gallery-error">
          <div class="gallery-error-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="var(--color-accent)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="12" cy="12" r="10" />
              <line x1="12" y1="8" x2="12" y2="12" />
              <line x1="12" y1="16" x2="12.01" y2="16" />
            </svg>
          </div>
          <p>ไม่สามารถดึงข้อมูลคลังโอริกามิได้ กรุณาลองใหม่อีกครั้ง</p>
          <button id="btn-retry-figures" class="btn primary" type="button">ลองใหม่</button>
        </div>
      `;
      document.getElementById('btn-retry-figures')?.addEventListener('click', fetchFigures);
    }
  }

  function getStoredProgress(figureId: string, totalSteps: number): { completedCount: number; currentStep: number; percent: number } {
    try {
      const raw = localStorage.getItem(`gamisenpai_progress_${figureId}`);
      if (!raw) return { completedCount: 0, currentStep: 1, percent: 0 };
      const parsed = JSON.parse(raw);
      const completed = Array.isArray(parsed.completedSteps) ? parsed.completedSteps.length : 0;
      const current = typeof parsed.currentStep === 'number' ? parsed.currentStep : 1;
      const percent = Math.min(100, Math.round((completed / totalSteps) * 100));
      return { completedCount: completed, currentStep: current, percent };
    } catch {
      return { completedCount: 0, currentStep: 1, percent: 0 };
    }
  }

  function renderFiguresGrid(figures: OrigamiFigureSummary[], filter: string = 'all'): void {
    if (!figuresGrid) return;
    figuresGrid.innerHTML = '';

    const filtered = figures.filter((fig) => {
      if (filter === 'available') return fig.status === 'available';
      if (filter === 'coming_soon') return fig.status !== 'available';
      return true;
    });

    figuresGrid.classList.toggle('is-single-card', filtered.length === 1);

    if (filtered.length === 0) {
      figuresGrid.innerHTML = `
        <div class="gallery-empty">
          <p>ยังไม่มีโมเดลโอริกามิในหมวดหมู่นี้</p>
        </div>
      `;
      return;
    }

    filtered.forEach((fig) => {
      const card = document.createElement('div');
      const isAvailable = fig.status === 'available';
      card.className = `figure-card glass-panel ${isAvailable ? 'is-available' : 'is-coming-soon'}`;
      card.setAttribute('data-figure-id', fig.id);

      const progress = getStoredProgress(fig.id, fig.total_steps);
      const diffLevel = fig.difficulty_level || (fig.difficulty === 'ระดับง่าย' ? 1 : fig.difficulty === 'ระดับกลาง' ? 2 : 3);
      const diffClass = `diff-lvl-${diffLevel}`;
      const diffDots = diffLevel === 1 ? '●○○' : diffLevel === 2 ? '●●○' : '●●●';

      const clockSvg = `<svg class="meta-icon" viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>`;
      const stepsSvg = `<svg class="meta-icon" viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>`;
      const checkSvg = `<svg class="meta-icon-success" viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>`;
      const arrowSvg = `<svg class="btn-arrow" viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>`;

      let progressLabel = 'ยังไม่ได้เริ่ม';
      let progressLabelClass = 'status-new';
      if (progress.percent === 100) {
        progressLabel = `${checkSvg} สำเร็จแล้ว 100%`;
        progressLabelClass = 'status-complete';
      } else if (progress.completedCount > 0) {
        progressLabel = `ผ่านแล้ว ${progress.completedCount}/${fig.total_steps} ขั้น (${progress.percent}%)`;
        progressLabelClass = 'status-progress';
      }

      const buttonLabel = isAvailable
        ? (progress.completedCount > 0 && progress.percent < 100 ? 'ฝึกพับต่อจากเดิม' : 'เริ่มฝึกพับ')
        : 'เปิดให้ฝึกพับเร็วๆ นี้';

      card.innerHTML = `
        <div class="figure-card-media">
          <img class="figure-card-img" src="${fig.thumbnail}" alt="${fig.title_th}" loading="lazy">
          <div class="figure-card-badges">
            <span class="status-badge ${isAvailable ? 'badge-available' : 'badge-coming-soon'}">
              <span class="status-badge-dot"></span>
              <span>${isAvailable ? 'พร้อมฝึกพับ' : 'เร็วๆ นี้'}</span>
            </span>
            <span class="difficulty-badge ${diffClass}" title="ระดับความยาก: ${fig.difficulty}">
              <span>${fig.difficulty} ${diffDots}</span>
            </span>
          </div>
          <div class="figure-card-time">
            ${clockSvg}
            <span>~${fig.estimated_minutes} นาที</span>
          </div>
        </div>

        <div class="figure-card-body">
          <div class="figure-card-header">
            <h3 class="figure-card-title">${fig.title_th}</h3>
            <span class="figure-card-subtitle">${fig.title_en}</span>
          </div>
          <p class="figure-card-desc">${fig.description_th}</p>

          <div class="figure-card-meta">
            <span class="meta-steps">
              ${stepsSvg}
              <span>${fig.total_steps} ขั้นตอน</span>
            </span>
            <span class="meta-progress-label ${progressLabelClass}">
              ${progressLabel}
            </span>
          </div>

          <div class="figure-card-progress" role="progressbar" aria-valuenow="${progress.percent}" aria-valuemin="0" aria-valuemax="100">
            <div class="figure-progress-fill" style="width: ${progress.percent}%"></div>
          </div>

          <div class="figure-card-footer">
            <button class="btn ${isAvailable ? 'primary btn-select-figure' : 'secondary btn-disabled'}" type="button" ${isAvailable ? '' : 'disabled'}>
              <span>${buttonLabel}</span>
              ${isAvailable ? arrowSvg : ''}
            </button>
          </div>
        </div>
      `;

      card.addEventListener('click', (e) => {
        e.preventDefault();
        if (isAvailable) {
          selectFigure(fig.id);
        } else {
          showToast('info', `ชิ้นงาน "${fig.title_th}" จะเปิดให้ฝึกพับเร็วๆ นี้ครับ`);
        }
      });

      figuresGrid.appendChild(card);
    });
  }

  async function selectFigure(figureId: string): Promise<void> {
    try {
      const res = await fetch(`/api/figures/${figureId}`);
      if (!res.ok) throw new Error('Figure not found');
      const detail: OrigamiFigureDetail = await res.json();
      openFigurePreviewModal(detail);
    } catch (e) {
      console.error('Failed to load figure detail:', e);
      showToast('warning', 'เกิดข้อผิดพลาดในการโหลดข้อมูลตัวพับ กรุณาลองใหม่อีกครั้ง');
    }
  }

  function openFigurePreviewModal(fig: OrigamiFigureDetail): void {
    if (!figurePreviewModal) return;

    if (previewFigureImg) {
      previewFigureImg.src = fig.thumbnail;
      previewFigureImg.alt = fig.title_th;
    }

    if (previewDifficultyBadge) {
      const diffLevel = fig.difficulty_level || (fig.difficulty === 'ระดับง่าย' ? 1 : fig.difficulty === 'ระดับกลาง' ? 2 : 3);
      const diffDots = diffLevel === 1 ? '●○○' : diffLevel === 2 ? '●●○' : '●●●';
      previewDifficultyBadge.className = `difficulty-badge diff-lvl-${diffLevel}`;
      previewDifficultyBadge.textContent = `${fig.difficulty} ${diffDots}`;
    }

    if (previewFigureSubtitle) {
      previewFigureSubtitle.remove();
    }

    if (previewFigureTitle) {
      previewFigureTitle.textContent = fig.title_th;
    }

    if (previewFigureDesc) {
      previewFigureDesc.textContent = fig.description_th;
    }

    if (previewMetaTime) {
      previewMetaTime.textContent = `~${fig.estimated_minutes} นาที`;
    }

    if (previewMetaSteps) {
      previewMetaSteps.textContent = `${fig.total_steps} ขั้นตอน`;
    }

    const progress = getStoredProgress(fig.id, fig.total_steps);
    const hasProgress = progress.completedCount > 0 && progress.percent < 100;

    if (hasProgress && previewProgressSummary && previewProgressText && previewProgressFill) {
      previewProgressSummary.classList.remove('hidden');
      previewProgressText.textContent = `ผ่านแล้ว ${progress.completedCount}/${fig.total_steps} ขั้นตอน (${progress.percent}%)`;
      previewProgressFill.style.width = `${progress.percent}%`;
    } else {
      if (previewProgressSummary) previewProgressSummary.classList.add('hidden');
      if (previewProgressText) previewProgressText.textContent = `ผ่านแล้ว 0/${fig.total_steps} ขั้นตอน`;
      if (previewProgressFill) previewProgressFill.style.width = '0%';
    }

    if (btnPreviewStart) {
      const arrowSvg = `<svg class="btn-arrow" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>`;
      const startText = hasProgress
        ? `ฝึกพับต่อจากเดิม (ขั้นตอนที่ ${progress.currentStep})`
        : 'เริ่มฝึกพับกระดาษ';
      btnPreviewStart.innerHTML = `<span>${startText}</span> ${arrowSvg}`;

      btnPreviewStart.onclick = () => {
        closeFigurePreviewModal();
        enterFigureWorkspace(fig);
      };
    }

    if (btnPreviewRestart) {
      btnPreviewRestart.classList.toggle('hidden', !hasProgress);
      btnPreviewRestart.onclick = () => {
        localStorage.removeItem(`gamisenpai_progress_${fig.id}`);
        closeFigurePreviewModal();
        enterFigureWorkspace(fig);
      };
    }

    figurePreviewModal.classList.remove('hidden');
  }

  function closeFigurePreviewModal(): void {
    figurePreviewModal?.classList.add('hidden');
  }

  function enterFigureWorkspace(fig: OrigamiFigureDetail): void {
    currentFigureId = fig.id;
    currentFigureDetail = fig;

    // Map step definitions
    activeStepDefs = fig.steps.map((s) => ({
      name: s.name_en,
      tip: `${s.fold_tip} — จุดสังเกต: ${s.checkpoint_tip}`,
      reference: s.reference_description,
    }));

    activeGuides = fig.steps.map((s) => ({
      stepNumber: s.step_number,
      name: s.name_en,
      thaiName: s.name_th,
      foldTip: s.fold_tip,
      checkPointTip: s.checkpoint_tip,
      videoUrl: s.video_url,
      fallbackImageUrl: s.fallback_image_url,
    }));

    // Update Header Navigation UI
    if (btnBackToGallery) btnBackToGallery.classList.remove('hidden');
    if (workspaceFigureTag) workspaceFigureTag.textContent = `กำลังฝึกพับ: ${fig.title_th}`;
    if (brandHeaderTag) brandHeaderTag.textContent = 'ORIGAMI STUDIO';

    // Switch View before reconfiguring tutor so video loads once while visible
    viewGallery?.classList.add('hidden');
    viewWorkspace?.classList.remove('hidden');

    // Reset modals
    completionModal?.classList.add('hidden');
    celebrationModal?.classList.add('hidden');

    // Configure session engine & coordinator (triggers onStepChange -> updateCurrentStepUI & loadVideoForStep)
    sessionEngine.reconfigure(fig.total_steps, activeStepDefs, {
      matchStreakRequired: fig.match_streak_required,
      stepMatchRules: buildStepMatchRulesFromFigure(fig),
    });
    tutor.reconfigure(fig.total_steps, activeGuides, `gamisenpai_progress_${fig.id}`);
    applyModeUI(tutor.getMode());
    window.scrollTo({ top: 0, behavior: 'smooth' });

    showToast('sparkle', `เข้าสู่สตูดิโอสอนพับ: ${fig.title_th}`);
  }

  function returnToGallery(): void {
    if (videoClickTimer !== null) {
      window.clearTimeout(videoClickTimer);
      videoClickTimer = null;
    }
    exitVideoFullscreenIfActive(tutorVideoContainer, tutorialVideo);
    updateVideoFullscreenUI();
    videoLoader.cancel();
    stopCamera();
    if (tutorialVideo) {
      tutorialVideo.pause();
      tutorialVideo.removeAttribute('src');
      tutorialVideo.load();
    }
    tutor.destroy();

    viewWorkspace?.classList.add('hidden');
    viewGallery?.classList.remove('hidden');

    if (btnBackToGallery) btnBackToGallery.classList.add('hidden');
    if (brandHeaderTag) brandHeaderTag.textContent = 'ORIGAMI STUDIO';

    fetchFigures();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  // --- Event Bindings ---
  btnBackToGallery?.addEventListener('click', returnToGallery);
  brandHomeLink?.addEventListener('click', (e) => {
    e.preventDefault();
    returnToGallery();
  });
  brandTitleLink?.addEventListener('click', (e) => {
    e.preventDefault();
    returnToGallery();
  });
  btnCompletionBackGallery?.addEventListener('click', () => {
    completionModal?.classList.add('hidden');
    returnToGallery();
  });

  // Mode controls
  modePillWatch?.addEventListener('click', () => tutor.enterWatchMode());
  modePillVerify?.addEventListener('click', () => tutor.enterVerifyMode());
  btnStartVerify?.addEventListener('click', () => tutor.enterVerifyMode());
  btnBackToWatch?.addEventListener('click', () => tutor.enterWatchMode());

  // Video playback controls
  btnVideoOverlayPlay?.addEventListener('click', (e) => {
    e.stopPropagation();
    toggleVideoPlayback();
  });

  btnVideoPlay?.addEventListener('click', (e) => {
    e.stopPropagation();
    toggleVideoPlayback();
  });

  tutorialVideo?.addEventListener('click', () => {
    if (videoClickTimer !== null) {
      window.clearTimeout(videoClickTimer);
    }
    videoClickTimer = window.setTimeout(() => {
      videoClickTimer = null;
      toggleVideoPlayback();
    }, 200);
  });

  tutorialVideo?.addEventListener('play', () => {
    updateVideoPlayUI('playing');
  });

  tutorialVideo?.addEventListener('pause', () => {
    if (!tutorialVideo.ended) {
      updateVideoPlayUI('paused');
    }
  });

  tutorialVideo?.addEventListener('ended', () => {
    if (!tutor.getIsLooping()) {
      updateVideoPlayUI('ended');
    }
  });

  btnSpeed05?.addEventListener('click', () => tutor.setPlaybackSpeed(0.5));
  btnSpeed075?.addEventListener('click', () => tutor.setPlaybackSpeed(0.75));
  btnSpeed10?.addEventListener('click', () => tutor.setPlaybackSpeed(1.0));
  btnVideoLoop?.addEventListener('click', () => tutor.toggleLoop());

  tutorialVideo?.addEventListener('timeupdate', () => {
    if (!isUserSeeking) {
      if (videoTimelineSlider && Number.isFinite(tutorialVideo.duration) && tutorialVideo.duration > 0) {
        const percent = (tutorialVideo.currentTime / tutorialVideo.duration) * 100;
        videoTimelineSlider.value = percent.toFixed(1);
      }
      if (videoTimeCurrent) {
        videoTimeCurrent.textContent = formatVideoTime(tutorialVideo.currentTime);
      }
    }
  });

  tutorialVideo?.addEventListener('loadedmetadata', () => {
    if (videoTimeDuration) {
      videoTimeDuration.textContent = formatVideoTime(tutorialVideo.duration);
    }
    if (videoTimeCurrent) {
      videoTimeCurrent.textContent = formatVideoTime(tutorialVideo.currentTime);
    }
    if (videoTimelineSlider) {
      videoTimelineSlider.value = '0';
    }
  });

  tutorialVideo?.addEventListener('durationchange', () => {
    if (videoTimeDuration) {
      videoTimeDuration.textContent = formatVideoTime(tutorialVideo.duration);
    }
  });

  videoTimelineSlider?.addEventListener('input', () => {
    isUserSeeking = true;
    if (tutorialVideo && Number.isFinite(tutorialVideo.duration) && tutorialVideo.duration > 0 && videoTimeCurrent) {
      const targetTime = (parseFloat(videoTimelineSlider.value) / 100) * tutorialVideo.duration;
      videoTimeCurrent.textContent = formatVideoTime(targetTime);
    }
  });

  const finishTimelineSeek = (forceSeek: boolean = false): void => {
    if (!forceSeek && !isUserSeeking) return;
    if (tutorialVideo && Number.isFinite(tutorialVideo.duration) && tutorialVideo.duration > 0 && videoTimelineSlider) {
      const targetTime = (parseFloat(videoTimelineSlider.value) / 100) * tutorialVideo.duration;
      tutorialVideo.currentTime = targetTime;
    }
    isUserSeeking = false;
  };

  videoTimelineSlider?.addEventListener('change', () => finishTimelineSeek(true));
  videoTimelineSlider?.addEventListener('pointerup', () => finishTimelineSeek(false));
  videoTimelineSlider?.addEventListener('touchend', () => finishTimelineSeek(false));
  videoTimelineSlider?.addEventListener('pointercancel', () => {
    isUserSeeking = false;
  });
  videoTimelineSlider?.addEventListener('touchcancel', () => {
    isUserSeeking = false;
  });
  videoTimelineSlider?.addEventListener('blur', () => {
    isUserSeeking = false;
  });

  btnVideoMute?.addEventListener('click', () => {
    isVideoMuted = !isVideoMuted;
    syncVideoMuteUI();
  });

  btnVideoFullscreen?.addEventListener('click', async () => {
    await toggleVideoFullscreen(tutorVideoContainer, tutorialVideo);
    updateVideoFullscreenUI();
  });

  btnVideoFullscreenCorner?.addEventListener('click', async (e) => {
    e.stopPropagation();
    await toggleVideoFullscreen(tutorVideoContainer, tutorialVideo);
    updateVideoFullscreenUI();
  });

  tutorialVideo?.addEventListener('dblclick', async () => {
    if (videoClickTimer !== null) {
      window.clearTimeout(videoClickTimer);
      videoClickTimer = null;
    }
    await toggleVideoFullscreen(tutorVideoContainer, tutorialVideo);
    updateVideoFullscreenUI();
  });

  window.addEventListener('orientationchange', () => {
    hudOverlay.resize();
  });
  document.addEventListener('fullscreenchange', updateVideoFullscreenUI);
  document.addEventListener('webkitfullscreenchange', updateVideoFullscreenUI);
  tutorialVideo?.addEventListener('webkitbeginfullscreen', updateVideoFullscreenUI);
  tutorialVideo?.addEventListener('webkitendfullscreen', updateVideoFullscreenUI);
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && isVideoFullscreen(tutorVideoContainer, tutorialVideo)) {
      exitVideoFullscreenIfActive(tutorVideoContainer, tutorialVideo);
      updateVideoFullscreenUI();
    }
  });

  // Camera toolbar & settings
  btnCameraSettings?.addEventListener('click', () => {
    if (!cameraSettingsPanel) return;
    const isHidden = cameraSettingsPanel.classList.toggle('hidden');
    btnCameraSettings.setAttribute('aria-expanded', (!isHidden).toString());
  });

  btnStart?.addEventListener('click', startCamera);
  btnStop?.addEventListener('click', stopCamera);
  btnRefreshCameras?.addEventListener('click', refreshCameraList);
  if (cameraSelect) {
    cameraSelect.addEventListener('change', async () => {
      userSelectedDeviceId = cameraSelect.value?.trim() || '';
      cameraAdapter.setSelectedDeviceId(userSelectedDeviceId);
      const chosenText = cameraSelect.options[cameraSelect.selectedIndex]?.text || '';
      if (cameraAdapter.hasActiveStream() || btnStart?.disabled) {
        await startCamera();
      } else {
        setCameraHint(`เลือกอุปกรณ์: ${chosenText} (กดปุ่ม "เปิดกล้องตรวจจับ" เพื่อเริ่มใช้งาน)`, 'info');
      }
    });
  }

  if (toggleDetectionBox) {
    toggleDetectionBox.addEventListener('change', (e) => {
      hudOverlay.setEnabled((e.target as HTMLInputElement).checked);
    });
  }

  if (toggleDebugHud) {
    toggleDebugHud.addEventListener('change', (e) => {
      hudOverlay.setShowDebugInfo((e.target as HTMLInputElement).checked);
    });
  }

  // Figure preview modal events
  btnClosePreviewModal?.addEventListener('click', closeFigurePreviewModal);
  figurePreviewModal?.addEventListener('click', (e) => {
    if (e.target === figurePreviewModal) {
      closeFigurePreviewModal();
    }
  });
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (figurePreviewModal && !figurePreviewModal.classList.contains('hidden')) {
        closeFigurePreviewModal();
      }
    }
  });

  // Escape hatch & reset
  btnSkipStep?.addEventListener('click', () => {
    tutor.skipCurrentStep();
  });

  btnReset?.addEventListener('click', () => {
    if (confirm('ต้องการเริ่มต้นฝึกพับใหม่ตั้งแต่ขั้นตอนที่ 1 หรือไม่?')) {
      tutor.resetProgress();
      stopCamera();
    }
  });

  btnRestartCourse?.addEventListener('click', () => {
    completionModal?.classList.add('hidden');
    tutor.resetProgress();
    stopCamera();
  });

  window.addEventListener('beforeunload', () => {
    if (videoClickTimer !== null) {
      window.clearTimeout(videoClickTimer);
      videoClickTimer = null;
    }
    stopCamera();
    videoLoader.cancel();
    tutor.destroy();
    hudOverlay.destroy();
  });

  // --- Initial Mount Execution ---
  fetchFigures();
  refreshCameraList();
});
