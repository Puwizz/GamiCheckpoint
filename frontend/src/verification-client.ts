import { VerificationErrorSource, VerificationResult } from './types';

export const DEFAULT_PREDICT_TIMEOUT_MS = 8000;
export const DEFAULT_BACKOFF_SCHEDULE_MS = [150, 500, 1500, 3000];

export interface CameraErrorInfo {
  code: string;
  message: string;
}

export function classifyCameraError(err: unknown): CameraErrorInfo {
  const errName = (err as { name?: string })?.name || 'UnknownError';
  if (errName === 'NotAllowedError' || errName === 'PermissionDeniedError') {
    return {
      code: errName,
      message: 'เบราว์เซอร์บล็อกการเข้าถึงกล้อง กรุณาคลิกไอคอนรูปแม่กุญแจที่แถบ URL และกด "อนุญาต (Allow)"',
    };
  }
  if (errName === 'NotFoundError' || errName === 'DevicesNotFoundError') {
    return {
      code: errName,
      message: 'ไม่พบอุปกรณ์กล้องที่พร้อมใช้งาน กรุณาตรวจสอบการเชื่อมต่อกล้อง',
    };
  }
  if (errName === 'NotReadableError' || errName === 'TrackStartError') {
    return {
      code: errName,
      message: 'กล้องกำลังถูกใช้งานโดยแอปพลิเคชันอื่น (เช่น Zoom, Teams, OBS หรือเบราว์เซอร์แท็บอื่น)',
    };
  }
  return {
    code: errName,
    message: 'ไม่สามารถเข้าถึงกล้องได้ กรุณาตรวจสอบการอนุญาตสิทธิ์ในเบราว์เซอร์',
  };
}

export interface PredictRequestOptions {
  blob: Blob;
  figureId: string;
  expectedStep: number;
  signal?: AbortSignal;
}

export type PredictOutcome =
  | { ok: true; data: VerificationResult; nextDelayMs: number }
  | { ok: false; aborted: true }
  | {
      ok: false;
      aborted: false;
      source: Exclude<VerificationErrorSource, 'camera'>;
      message: string;
      statusCode?: number;
      nextDelayMs: number;
    };

export interface VerificationApiClientOptions {
  baseUrl?: string;
  timeoutMs?: number;
  backoffScheduleMs?: number[];
  fetchImpl?: typeof fetch;
  setTimeoutImpl?: (handler: () => void, ms: number) => ReturnType<typeof setTimeout>;
  clearTimeoutImpl?: (id: ReturnType<typeof setTimeout>) => void;
}

function parseRetryAfterMs(headerValue: string | null): number | null {
  if (!headerValue) return null;
  const trimmed = headerValue.trim();
  if (!trimmed) return null;
  const seconds = Number(trimmed);
  if (Number.isFinite(seconds)) {
    if (seconds <= 0) return null;
    return Math.min(10000, Math.max(150, Math.round(seconds * 1000)));
  }
  const dateMs = Date.parse(trimmed);
  if (!Number.isFinite(dateMs)) return null;
  const deltaMs = dateMs - Date.now();
  if (deltaMs <= 0) return null;
  return Math.min(10000, Math.max(150, Math.round(deltaMs)));
}

export class VerificationApiClient {
  private readonly baseUrl: string;
  private readonly timeoutMs: number;
  private readonly backoffScheduleMs: number[];
  private readonly fetchImpl: typeof fetch;
  private readonly setTimeoutImpl: (handler: () => void, ms: number) => ReturnType<typeof setTimeout>;
  private readonly clearTimeoutImpl: (id: ReturnType<typeof setTimeout>) => void;
  private consecutiveFailures: number = 0;

  constructor(options: VerificationApiClientOptions = {}) {
    this.baseUrl = options.baseUrl ?? '/api/predict';
    this.timeoutMs =
      options.timeoutMs !== undefined && Number.isFinite(options.timeoutMs) && options.timeoutMs > 0
        ? options.timeoutMs
        : DEFAULT_PREDICT_TIMEOUT_MS;
    const validSchedule = (options.backoffScheduleMs ?? []).filter(
      (ms) => typeof ms === 'number' && Number.isFinite(ms) && ms > 0,
    );
    this.backoffScheduleMs =
      validSchedule.length > 0 ? validSchedule : [...DEFAULT_BACKOFF_SCHEDULE_MS];
    this.fetchImpl = options.fetchImpl ?? ((input, init) => fetch(input, init));
    this.setTimeoutImpl = options.setTimeoutImpl ?? ((handler, ms) => setTimeout(handler, ms));
    this.clearTimeoutImpl = options.clearTimeoutImpl ?? ((id) => clearTimeout(id));
  }

  public getConsecutiveFailures(): number {
    return this.consecutiveFailures;
  }

  public resetBackoff(): void {
    this.consecutiveFailures = 0;
  }

  public getNextDelayMs(): number {
    const idx = Math.min(this.consecutiveFailures, this.backoffScheduleMs.length - 1);
    return this.backoffScheduleMs[idx];
  }

  private recordFailure(retryAfterMs: number | null = null): number {
    this.consecutiveFailures += 1;
    const baseDelay = this.getNextDelayMs();
    if (retryAfterMs !== null) {
      return Math.max(baseDelay, retryAfterMs);
    }
    return baseDelay;
  }

  public async predict(options: PredictRequestOptions): Promise<PredictOutcome> {
    const internalController = new AbortController();
    let timedOut = false;
    let externalAborted = false;

    const onExternalAbort = (): void => {
      externalAborted = true;
      internalController.abort();
    };

    if (options.signal) {
      if (options.signal.aborted) {
        return { ok: false, aborted: true };
      }
      options.signal.addEventListener('abort', onExternalAbort, { once: true });
    }

    const timeoutId = this.setTimeoutImpl(() => {
      timedOut = true;
      internalController.abort();
    }, this.timeoutMs);

    const formData = new FormData();
    formData.append('file', options.blob, 'frame.jpg');
    const url = `${this.baseUrl}?figure=${encodeURIComponent(options.figureId)}&expected_step=${encodeURIComponent(String(options.expectedStep))}`;

    try {
      const response = await this.fetchImpl(url, {
        method: 'POST',
        body: formData,
        signal: internalController.signal,
      });

      if (!response.ok) {
        let errorMsg = `Server error (${response.status})`;
        try {
          const errData = (await response.json()) as { error?: unknown; detail?: unknown };
          if (typeof errData.error === 'string' && errData.error) {
            errorMsg = errData.error;
          } else if (errData.detail) {
            errorMsg =
              typeof errData.detail === 'string'
                ? errData.detail
                : JSON.stringify(errData.detail);
          }
        } catch (parseErr: unknown) {
          const parseErrName = (parseErr as { name?: string })?.name;
          if (
            externalAborted ||
            timedOut ||
            options.signal?.aborted ||
            parseErrName === 'AbortError'
          ) {
            throw parseErr;
          }
          errorMsg = `Server error (${response.status})`;
        }

        const retryAfterMs = parseRetryAfterMs(response.headers?.get('Retry-After') ?? null);
        const source: Exclude<VerificationErrorSource, 'camera'> =
          response.status === 500 ? 'inference' : 'api';
        return {
          ok: false,
          aborted: false,
          source,
          message: errorMsg,
          statusCode: response.status,
          nextDelayMs: this.recordFailure(retryAfterMs),
        };
      }

      let rawData: unknown;
      try {
        rawData = await response.json();
      } catch (parseErr: unknown) {
        const parseErrName = (parseErr as { name?: string })?.name;
        if (
          externalAborted ||
          timedOut ||
          options.signal?.aborted ||
          parseErrName === 'AbortError'
        ) {
          throw parseErr;
        }
        return {
          ok: false,
          aborted: false,
          source: 'api',
          message: 'ข้อมูลตอบกลับจากเซิร์ฟเวอร์ไม่ถูกต้อง',
          statusCode: response.status,
          nextDelayMs: this.recordFailure(),
        };
      }

      if (rawData === null || typeof rawData !== 'object' || Array.isArray(rawData)) {
        return {
          ok: false,
          aborted: false,
          source: 'api',
          message: 'ข้อมูลตอบกลับจากเซิร์ฟเวอร์ไม่ถูกต้อง',
          statusCode: response.status,
          nextDelayMs: this.recordFailure(),
        };
      }

      const data = rawData as VerificationResult;
      if (data.error) {
        return {
          ok: false,
          aborted: false,
          source: 'inference',
          message: data.error,
          nextDelayMs: this.recordFailure(),
        };
      }

      this.consecutiveFailures = 0;
      return {
        ok: true,
        data,
        nextDelayMs: this.backoffScheduleMs[0],
      };
    } catch (err: unknown) {
      if (externalAborted || (options.signal?.aborted && !timedOut)) {
        return { ok: false, aborted: true };
      }
      if (timedOut) {
        return {
          ok: false,
          aborted: false,
          source: 'timeout',
          message: `เซิร์ฟเวอร์ไม่ตอบสนองภายใน ${Math.round(this.timeoutMs / 1000)} วินาที กรุณาลองใหม่อีกครั้ง`,
          nextDelayMs: this.recordFailure(),
        };
      }
      const errName = (err as { name?: string })?.name;
      if (errName === 'AbortError') {
        return { ok: false, aborted: true };
      }
      return {
        ok: false,
        aborted: false,
        source: 'network',
        message: 'ไม่สามารถติดต่อ AI Server ได้ กรุณาตรวจสอบสถานะเซิร์ฟเวอร์',
        nextDelayMs: this.recordFailure(),
      };
    } finally {
      this.clearTimeoutImpl(timeoutId);
      if (options.signal) {
        options.signal.removeEventListener('abort', onExternalAbort);
      }
    }
  }
}
