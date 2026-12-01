export function uuid(): string {
  if (globalThis.crypto.randomUUID) return globalThis.crypto.randomUUID();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 15) | 64;
  bytes[8] = (bytes[8] & 63) | 128;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join(
    "",
  );
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}
export const clientId = uuid();
let csrf = "";
export const setCsrf = (value: string) => {
  csrf = value;
};
export async function api<T = any>(
  path: string,
  body?: unknown,
  method?: string,
): Promise<T> {
  const form = body instanceof FormData;
  const response = await fetch("/api/v1" + path, {
    method: method || (body === undefined ? "GET" : "POST"),
    credentials: "same-origin",
    headers: {
      "x-client-id": clientId,
      "x-csrf-token": csrf,
      ...(body === undefined || form
        ? {}
        : { "Content-Type": "application/json" }),
    },
    body: body === undefined ? undefined : form ? body : JSON.stringify(body),
  });
  if (!response.ok) {
    const data = await response
      .json()
      .catch(() => ({ detail: response.statusText }));
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail),
    );
  }
  return response.json();
}
// A POST whose body is sent as it is, for example a licence file that is
// already JSON text; errors carry the server's code like api().
export async function apiRaw<T = any>(
  path: string,
  text: string,
  contentType = "application/json",
): Promise<T> {
  const response = await fetch("/api/v1" + path, {
    method: "POST",
    credentials: "same-origin",
    headers: {
      "x-client-id": clientId,
      "x-csrf-token": csrf,
      "Content-Type": contentType,
    },
    body: text,
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
  }
  return response.json();
}
// A POST that answers an image (the live camera frame); errors carry the
// server's code like api().
export async function apiBlob(path: string): Promise<Blob> {
  const response = await fetch("/api/v1" + path, {
    method: "POST",
    credentials: "same-origin",
    headers: { "x-client-id": clientId, "x-csrf-token": csrf },
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
  }
  return response.blob();
}
export function releaseJog() {
  return fetch("/api/v1/jog/release", {
    method: "POST",
    credentials: "same-origin",
    keepalive: true,
    headers: { "x-client-id": clientId, "x-csrf-token": csrf },
  }).catch(() => undefined);
}
