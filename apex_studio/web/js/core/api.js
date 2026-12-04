export class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }
}

async function request(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json().catch(() => null);
  if (!response.ok || !payload || Array.isArray(payload) || typeof payload !== 'object') {
    throw new ApiError(response.status, payload?.error?.code ?? 'invalid_response',
      payload?.error?.message ?? 'Studio could not read the server response.');
  }
  return payload;
}

export const api = {
  get token() {
    return document.querySelector('meta[name="apex-token"]')?.content ?? '';
  },

  get(path, { signal } = {}) {
    return request(path, { signal });
  },

  post(path, body) {
    return request(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Apex-Token': api.token },
      body: JSON.stringify(body ?? {}),
    });
  },

  events(handler) {
    const source = new EventSource('/api/events');
    source.addEventListener('open', () => handler({ type: 'open' }));
    source.addEventListener('job', (event) => {
      handler({ type: 'job', data: JSON.parse(event.data) });
    });
    return () => source.close();
  },
};
