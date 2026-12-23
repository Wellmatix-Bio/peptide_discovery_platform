import type { CreateJobRequest } from "./types";

// Only unresolved submissions need a key. Keep an in-memory fallback for private
// windows and HTTP development hosts where sessionStorage or Web Crypto is limited.
const pending = new Map<string, string>();

function hex(bytes: Uint8Array): string {
  return Array.from(bytes, (n) => n.toString(16).padStart(2, "0")).join("");
}

export async function pendingSubmission(userId: number | undefined, request: CreateJobRequest) {
  const payload = JSON.stringify(request);
  // Persist only a digest and a random handle, never the run name or form fields.
  const digest = crypto.subtle
    ? hex(new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(payload))))
    : null;
  const slot = `wmx.peptide.pending.${userId}.${digest ?? payload}`;
  let key = pending.get(slot);
  if (digest && !key) {
    try {
      key = sessionStorage.getItem(slot) ?? undefined;
    } catch { /* in-memory only */ }
  }
  if (!key) {
    key = hex(crypto.getRandomValues(new Uint8Array(16)));
    if (digest) {
      try {
        sessionStorage.setItem(slot, key);
      } catch { /* in-memory only */ }
    }
  }
  pending.set(slot, key);

  return {
    key,
    confirm() {
      // A late reply must not clear a subsequent, intentional run of the same form.
      if (pending.get(slot) === key) pending.delete(slot);
      if (digest) {
        try {
          if (sessionStorage.getItem(slot) === key) sessionStorage.removeItem(slot);
        } catch { /* in-memory only */ }
      }
    },
  };
}
