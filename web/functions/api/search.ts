/**
 * @module web/functions/api/search
 * @owns Cloudflare Pages Function GET /api/search with edge cache canonicalization and strict parameter bounds.
 * @invariants Rejects invalid/overlong params before cache/origin lookup; caches only verified JSON 200 responses under canonical keys.
 * @sideEffects Reads/writes Cloudflare edge cache (caches.default) and proxies cache misses to FastAPI backend.
 * @verify node --test tests/edge-security.test.mjs
 */
import {
  API_SECURITY_HEADERS,
  buildCanonicalCacheKey,
  isJsonResponse,
  jsonResponse,
  parseMovementsParam,
  parseResultCount,
  parseSearchMode,
  resolveBackendBase,
  sanitizeSearchQuery,
} from "../../lib/edge-security.ts";

interface Env {
  ART_API_URL?: string;
}

export const onRequestGet: PagesFunction<Env> = async (context) => {
  const url = new URL(context.request.url);

  const qRes = sanitizeSearchQuery(url.searchParams.get("q"));
  if (!qRes.ok) {
    return jsonResponse({ error: qRes.error }, 400);
  }

  const modeRes = parseSearchMode(url.searchParams.get("mode"));
  if (!modeRes.ok) {
    return jsonResponse({ error: modeRes.error }, 400);
  }

  const kRes = parseResultCount(url.searchParams.get("k"));
  if (!kRes.ok) {
    return jsonResponse({ error: kRes.error }, 400);
  }

  const mvRes = parseMovementsParam(url.searchParams.get("movements"));
  if (!mvRes.ok) {
    return jsonResponse({ error: mvRes.error }, 400);
  }

  const effectiveMovements = modeRes.mode !== "text" ? mvRes.movements : undefined;
  const cache = caches.default;
  const cacheKey = buildCanonicalCacheKey(url.origin, "/api/search", {
    q: qRes.cacheQuery,
    mode: modeRes.mode,
    k: kRes.k,
    movements: effectiveMovements,
  });

  const cached = await cache.match(cacheKey);
  if (cached) {
    const cachedHeaders = new Headers(cached.headers);
    for (const [hk, hv] of Object.entries(API_SECURITY_HEADERS)) {
      cachedHeaders.set(hk, hv);
    }
    cachedHeaders.set("X-Cache-Status", "HIT");
    return new Response(cached.body, {
      status: cached.status,
      headers: cachedHeaders,
    });
  }

  const backendBase = resolveBackendBase(context.env.ART_API_URL);
  const path =
    modeRes.mode === "hybrid"
      ? "/search/hybrid"
      : modeRes.mode === "text"
      ? "/search/text"
      : "/search/images";
  const backendUrl = new URL(`${backendBase}${path}`);
  backendUrl.searchParams.set("q", qRes.cacheQuery);
  backendUrl.searchParams.set("k", String(kRes.k));
  if (effectiveMovements) {
    backendUrl.searchParams.set("movements", effectiveMovements);
  }

  try {
    const res = await fetch(backendUrl.toString(), {
      signal: AbortSignal.timeout(90_000),
    });
    if (res.status === 429) {
      return jsonResponse(
        { error: "Search rate limit reached. Please wait a moment and try again." },
        429,
        { "Retry-After": res.headers.get("Retry-After") || "60" }
      );
    }
    if (!res.ok) {
      return jsonResponse({ error: `Search backend returned ${res.status}.` }, res.status);
    }
    if (!isJsonResponse(res)) {
      return jsonResponse({ error: "Unexpected response from search backend." }, 502);
    }

    const data = await res.text();
    const response = new Response(data, {
      status: 200,
      headers: {
        ...API_SECURITY_HEADERS,
        "Cache-Control": "public, max-age=86400, s-maxage=86400",
        "X-Cache-Status": "MISS",
      },
    });
    context.waitUntil(cache.put(cacheKey, response.clone()));
    return response;
  } catch {
    return jsonResponse(
      {
        error:
          "Couldn't reach the search backend. It may be waking up, please try again in a moment.",
      },
      504
    );
  }
};
