import { describe, it, expect, vi } from 'vitest';
import {
  VerificationApiClient,
  classifyCameraError,
} from './verification-client';

function makeBlob(): Blob {
  return new Blob(['fake-jpeg'], { type: 'image/jpeg' });
}

function makeJsonResponse(body: unknown, status: number = 200, headers?: Record<string, string>): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'Content-Type': 'application/json',
      ...(headers || {}),
    },
  });
}

describe('VerificationApiClient', () => {
  it('returns data and resets backoff on success', async () => {
    const fetchMock = vi
      .fn()
      .mockRejectedValueOnce(new TypeError('Failed to fetch'))
      .mockResolvedValueOnce(makeJsonResponse({ frame_ready: true, recognized: true, step: 'Chk1' }, 200));

    const client = new VerificationApiClient({ fetchImpl: fetchMock as unknown as typeof fetch });

    const failed = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });
    expect(failed.ok).toBe(false);
    if (!failed.ok && !failed.aborted) {
      expect(failed.source).toBe('network');
      expect(failed.nextDelayMs).toBe(500);
    }
    expect(client.getConsecutiveFailures()).toBe(1);

    const recovered = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });
    expect(recovered.ok).toBe(true);
    if (recovered.ok) {
      expect(recovered.nextDelayMs).toBe(150);
      expect(recovered.data.step).toBe('Chk1');
    }
    expect(client.getConsecutiveFailures()).toBe(0);
  });

  it('aborts hung request on timeout and classifies source as timeout', async () => {
    let timerCallback: (() => void) | null = null;
    const fetchMock = vi.fn((_url: RequestInfo | URL, init?: RequestInit) => {
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          const err = new Error('aborted');
          err.name = 'AbortError';
          reject(err);
        });
        if (timerCallback) {
          timerCallback();
        }
      });
    });

    const client = new VerificationApiClient({
      timeoutMs: 8000,
      fetchImpl: fetchMock as unknown as typeof fetch,
      setTimeoutImpl: (handler) => {
        timerCallback = handler;
        return 1 as unknown as ReturnType<typeof setTimeout>;
      },
      clearTimeoutImpl: vi.fn(),
    });

    const outcome = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 2 });
    expect(outcome.ok).toBe(false);
    if (!outcome.ok && !outcome.aborted) {
      expect(outcome.source).toBe('timeout');
      expect(outcome.nextDelayMs).toBe(500);
      expect(outcome.message).toContain('8');
    }
    expect(client.getConsecutiveFailures()).toBe(1);
  });

  it('treats external abort as aborted without incrementing failure count', async () => {
    const controller = new AbortController();
    const fetchMock = vi.fn((_url: RequestInfo | URL, init?: RequestInit) => {
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          const err = new Error('aborted');
          err.name = 'AbortError';
          reject(err);
        });
        controller.abort();
      });
    });

    const client = new VerificationApiClient({
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    const outcome = await client.predict({
      blob: makeBlob(),
      figureId: 'crane',
      expectedStep: 1,
      signal: controller.signal,
    });
    expect(outcome).toEqual({ ok: false, aborted: true });
    expect(client.getConsecutiveFailures()).toBe(0);
  });

  it('classifies HTTP 500 as inference and HTTP 503 with Retry-After as api', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(makeJsonResponse({ error: 'CUDA OOM' }, 500))
      .mockResolvedValueOnce(makeJsonResponse({ detail: 'Server busy' }, 503, { 'Retry-After': '4' }));

    const client = new VerificationApiClient({ fetchImpl: fetchMock as unknown as typeof fetch });

    const res500 = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });
    expect(res500.ok).toBe(false);
    if (!res500.ok && !res500.aborted) {
      expect(res500.source).toBe('inference');
      expect(res500.statusCode).toBe(500);
      expect(res500.message).toBe('CUDA OOM');
      expect(res500.nextDelayMs).toBe(500);
    }

    const res503 = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });
    expect(res503.ok).toBe(false);
    if (!res503.ok && !res503.aborted) {
      expect(res503.source).toBe('api');
      expect(res503.statusCode).toBe(503);
      expect(res503.message).toBe('Server busy');
      expect(res503.nextDelayMs).toBe(4000);
    }
  });

  it('escalates consecutive failures along bounded backoff schedule and resets cleanly', async () => {
    const fetchMock = vi.fn().mockRejectedValue(new TypeError('offline'));
    const client = new VerificationApiClient({ fetchImpl: fetchMock as unknown as typeof fetch });

    const d1 = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });
    const d2 = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });
    const d3 = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });
    const d4 = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });

    expect(d1.ok === false && !d1.aborted && d1.nextDelayMs).toBe(500);
    expect(d2.ok === false && !d2.aborted && d2.nextDelayMs).toBe(1500);
    expect(d3.ok === false && !d3.aborted && d3.nextDelayMs).toBe(3000);
    expect(d4.ok === false && !d4.aborted && d4.nextDelayMs).toBe(3000);

    client.resetBackoff();
    expect(client.getConsecutiveFailures()).toBe(0);
    expect(client.getNextDelayMs()).toBe(150);
  });

  it('classifies JSON payload data.error as inference failure', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(makeJsonResponse({ error: 'model execution failed' }, 200));

    const client = new VerificationApiClient({ fetchImpl: fetchMock as unknown as typeof fetch });
    const outcome = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });

    expect(outcome.ok).toBe(false);
    if (!outcome.ok && !outcome.aborted) {
      expect(outcome.source).toBe('inference');
      expect(outcome.message).toBe('model execution failed');
    }
  });

  it('rethrows abort during !response.ok body parsing without counting failure', async () => {
    const controller = new AbortController();
    const abortErr = new Error('aborted');
    abortErr.name = 'AbortError';
    const response = {
      ok: false,
      status: 503,
      headers: new Headers(),
      json: () => {
        controller.abort();
        return Promise.reject(abortErr);
      },
    } as unknown as Response;

    const client = new VerificationApiClient({
      fetchImpl: vi.fn().mockResolvedValueOnce(response) as unknown as typeof fetch,
    });
    const outcome = await client.predict({
      blob: makeBlob(),
      figureId: 'crane',
      expectedStep: 1,
      signal: controller.signal,
    });
    expect(outcome).toEqual({ ok: false, aborted: true });
    expect(client.getConsecutiveFailures()).toBe(0);
  });

  it('classifies malformed or non-object 200 OK body as api error instead of network', async () => {
    const badJsonResponse = new Response('<html>oops</html>', {
      status: 200,
      headers: { 'Content-Type': 'text/html' },
    });
    const nullJsonResponse = makeJsonResponse(null, 200);
    const arrayJsonResponse = makeJsonResponse([1, 2, 3], 200);

    const client = new VerificationApiClient({
      fetchImpl: vi
        .fn()
        .mockResolvedValueOnce(badJsonResponse)
        .mockResolvedValueOnce(nullJsonResponse)
        .mockResolvedValueOnce(arrayJsonResponse) as unknown as typeof fetch,
    });

    for (let i = 0; i < 3; i += 1) {
      const outcome = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });
      expect(outcome.ok).toBe(false);
      if (!outcome.ok && !outcome.aborted) {
        expect(outcome.source).toBe('api');
        expect(outcome.message).toContain('ไม่ถูกต้อง');
      }
    }
    expect(client.getConsecutiveFailures()).toBe(3);
  });

  it('clamps numeric and HTTP-date Retry-After headers and validates constructor options', async () => {
    const futureDate = new Date(Date.now() + 20_000).toUTCString();
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(makeJsonResponse({ detail: 'busy' }, 503, { 'Retry-After': '0.1' }))
      .mockResolvedValueOnce(makeJsonResponse({ detail: 'busy' }, 503, { 'Retry-After': '99' }))
      .mockResolvedValueOnce(makeJsonResponse({ detail: 'busy' }, 503, { 'Retry-After': futureDate }));

    const client = new VerificationApiClient({
      timeoutMs: -10,
      backoffScheduleMs: [-1, 0, Number.NaN],
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    const r1 = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });
    expect(r1.ok === false && !r1.aborted && r1.nextDelayMs).toBe(500);

    const r2 = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });
    expect(r2.ok === false && !r2.aborted && r2.nextDelayMs).toBe(10000);

    const r3 = await client.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });
    expect(r3.ok === false && !r3.aborted && r3.nextDelayMs).toBe(10000);

    const singleBackoffClient = new VerificationApiClient({
      backoffScheduleMs: [400],
      fetchImpl: vi.fn().mockRejectedValue(new TypeError('offline')) as unknown as typeof fetch,
    });
    const s1 = await singleBackoffClient.predict({ blob: makeBlob(), figureId: 'crane', expectedStep: 1 });
    expect(s1.ok === false && !s1.aborted && s1.nextDelayMs).toBe(400);
  });
});

describe('classifyCameraError', () => {
  it('distinguishes permission, missing device, busy device, and generic errors', () => {
    expect(classifyCameraError({ name: 'NotAllowedError' }).message).toContain('อนุญาต');
    expect(classifyCameraError({ name: 'NotFoundError' }).message).toContain('ไม่พบอุปกรณ์กล้อง');
    expect(classifyCameraError({ name: 'NotReadableError' }).message).toContain('แอปพลิเคชันอื่น');
    expect(classifyCameraError(new Error('unknown')).message).toContain('ไม่สามารถเข้าถึงกล้องได้');
  });
});
