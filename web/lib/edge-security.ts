/**
 * @module web/lib/edge-security
 * @owns Input validation, UUID guards, canonical edge cache keys, and API response headers for Cloudflare Pages Functions.
 * @invariants Queries <= 300 chars (control chars stripped); modes & movements allowlisted; IDs strict 36-char UUIDs; cache keys header-free.
 * @sideEffects None (pure Web Standard validation helpers shared by edge functions and tests).
 * @verify node --test tests/edge-security.test.mjs
 */

export const MAX_QUERY_LENGTH = 300;
export const DEFAULT_K = 24;
export const MAX_K = 50;

export const ALLOWED_MODES = ["hybrid", "images", "text"] as const;
export type AllowedMode = (typeof ALLOWED_MODES)[number];

export const ALLOWED_MOVEMENTS = [
  "art_nouveau",
  "baroque",
  "renaissance",
  "romanticism",
  "realism",
  "expressionism",
  "surrealism",
  "impressionism",
  "post_impressionism",
] as const;

const ALLOWED_MOVEMENT_SET = new Set<string>(ALLOWED_MOVEMENTS);
const CONTROL_CHARS_RE = /[\u0000-\u001f\u007f]+/g;
const WHITESPACE_RE = /\s+/g;
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const STRICT_INT_RE = /^\d+$/;

export const DEFAULT_BACKEND_URL = "https://kerchoo-nga-art-search.hf.space";

export const API_SECURITY_HEADERS: Record<string, string> = {
  "Content-Type": "application/json; charset=utf-8",
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "strict-origin-when-cross-origin",
};

export function jsonResponse(
  body: unknown,
  status = 200,
  extraHeaders?: Record<string, string>
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      ...API_SECURITY_HEADERS,
      ...extraHeaders,
    },
  });
}

export function sanitizeSearchQuery(
  raw: string | null
): { ok: true; query: string; cacheQuery: string } | { ok: false; error: string } {
  if (raw === null) {
    return { ok: false, error: "A search query is required." };
  }
  const cleaned = raw.replace(CONTROL_CHARS_RE, " ").replace(WHITESPACE_RE, " ").trim();
  if (!cleaned) {
    return { ok: false, error: "A search query is required." };
  }
  if (cleaned.length > MAX_QUERY_LENGTH) {
    return {
      ok: false,
      error: `Search query must be ${MAX_QUERY_LENGTH} characters or fewer.`,
    };
  }
  return {
    ok: true,
    query: cleaned,
    cacheQuery: cleaned.toLowerCase(),
  };
}

export function parseSearchMode(
  raw: string | null
): { ok: true; mode: AllowedMode } | { ok: false; error: string } {
  if (raw === null || raw.trim() === "") {
    return { ok: true, mode: "hybrid" };
  }
  const normalized = raw.trim().toLowerCase();
  if (
    normalized === "hybrid" ||
    normalized === "images" ||
    normalized === "text"
  ) {
    return { ok: true, mode: normalized };
  }
  return { ok: false, error: "Unsupported search mode." };
}

export function parseMovementsParam(
  raw: string | null
): { ok: true; movements: string | undefined } | { ok: false; error: string } {
  if (raw === null || raw.trim() === "") {
    return { ok: true, movements: undefined };
  }
  if (raw.length > 200) {
    return { ok: false, error: "Movement filter is too long." };
  }
  const unique = new Set<string>();
  for (const part of raw.split(",")) {
    const token = part.trim().toLowerCase();
    if (!token) continue;
    if (!ALLOWED_MOVEMENT_SET.has(token)) {
      return { ok: false, error: "Unsupported movement filter." };
    }
    unique.add(token);
  }
  if (unique.size === 0) {
    return { ok: true, movements: undefined };
  }
  return { ok: true, movements: Array.from(unique).sort().join(",") };
}

export function parseResultCount(
  raw: string | null
): { ok: true; k: number } | { ok: false; error: string } {
  if (raw === null || raw.trim() === "") {
    return { ok: true, k: DEFAULT_K };
  }
  const trimmed = raw.trim();
  if (!STRICT_INT_RE.test(trimmed)) {
    return { ok: false, error: `Result count k must be an integer between 1 and ${MAX_K}.` };
  }
  const parsed = Number.parseInt(trimmed, 10);
  if (!Number.isSafeInteger(parsed) || parsed < 1 || parsed > MAX_K) {
    return { ok: false, error: `Result count k must be between 1 and ${MAX_K}.` };
  }
  return { ok: true, k: parsed };
}

export function validateArtworkUuid(
  raw: string | null
): { ok: true; id: string } | { ok: false; error: string } {
  if (raw === null) {
    return { ok: false, error: "An artwork ID is required." };
  }
  const trimmed = raw.trim();
  if (!trimmed) {
    return { ok: false, error: "An artwork ID is required." };
  }
  if (!UUID_RE.test(trimmed)) {
    return { ok: false, error: "Invalid artwork ID format." };
  }
  return { ok: true, id: trimmed.toLowerCase() };
}

export function buildCanonicalCacheKey(
  requestOrigin: string,
  pathname: string,
  params: Record<string, string | number | undefined>
): Request {
  // Cloudflare caches.default requires the cache key URL to belong to the active zone origin.
  const canonical = new URL(pathname, requestOrigin);
  for (const key of Object.keys(params).sort()) {
    const val = params[key];
    if (val !== undefined && val !== "") {
      canonical.searchParams.set(key, String(val));
    }
  }
  // Never pass client headers into the cache key — prevents header-based cache bypass and poisoning.
  return new Request(canonical.toString(), { method: "GET" });
}

export function resolveBackendBase(configured?: string): string {
  const candidate = (configured || DEFAULT_BACKEND_URL).trim().replace(/\/$/, "");
  try {
    const parsed = new URL(candidate);
    if (parsed.protocol === "https:") {
      return candidate;
    }
    if (
      parsed.protocol === "http:" &&
      (parsed.hostname === "localhost" || parsed.hostname === "127.0.0.1")
    ) {
      return candidate;
    }
  } catch {
    // Fall back to default HTTPS Space URL if misconfigured.
  }
  return DEFAULT_BACKEND_URL;
}

export function isJsonResponse(res: Response): boolean {
  const ct = res.headers.get("content-type") || "";
  return ct.toLowerCase().includes("application/json");
}
