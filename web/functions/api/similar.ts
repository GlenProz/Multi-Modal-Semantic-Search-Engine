/**
 * @module web/functions/api/similar
 * @owns Cloudflare Pages Function GET /api/similar with strict UUID validation and canonical edge caching.
 * @invariants Artwork ID must be a 36-char hex UUID; caches only verified JSON 200 responses without client headers.
 * @sideEffects Reads/writes Cloudflare edge cache (caches.default) and proxies cache misses to FastAPI /search/visual.
 * @verify node --test tests/edge-security.test.mjs
 */
import {
  API_SECURITY_HEADERS,
  buildCanonicalCacheKey,
  isJsonResponse,
  jsonResponse,
  parseResultCount,
  resolveBackendBase,
  validateArtworkUuid,
} from "../../lib/edge-security.ts";

interface Env {
  ART_API_URL?: string;
}

export const onRequestGet: PagesFunction<Env> = async (context) => {
  const url = new URL(context.request.url);

  const idRes = validateArtworkUuid(url.searchParams.get("id"));
  if (!idRes.ok) {
    return jsonResponse({ error: idRes.error }, 400);
  }

  const kRes = parseResultCount(url.searchParams.get("k"));
  if (!kRes.ok) {
    return jsonResponse({ error: kRes.error }, 400);
  }

  const cache = caches.default;
  const cacheKey = buildCanonicalCacheKey(url.origin, "/api/similar", {
    id: idRes.id,
    k: kRes.k,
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
  const backendUrl = new URL(`${backendBase}/search/visual`);
  backendUrl.searchParams.set("id", idRes.id);
  backendUrl.searchParams.set("k", String(kRes.k));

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
    if (res.status === 404) {
      return jsonResponse({ error: "Artwork not found in visual similarity index." }, 404);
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
    return jsonResponse({ error: "Couldn't reach the search backend." }, 504);
  }
};
