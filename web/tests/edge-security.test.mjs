import assert from "node:assert/strict";
import test from "node:test";

import {
  buildCanonicalCacheKey,
  MAX_QUERY_LENGTH,
  parseMovementsParam,
  parseResultCount,
  parseSearchMode,
  sanitizeSearchQuery,
  validateArtworkUuid,
} from "../lib/edge-security.ts";
import { onRequestGet as searchHandler } from "../functions/api/search.ts";
import { onRequestGet as similarHandler } from "../functions/api/similar.ts";

test("sanitizeSearchQuery strips control chars, collapses whitespace, and caps at 300 chars", () => {
  assert.equal(sanitizeSearchQuery(null).ok, false);
  assert.equal(sanitizeSearchQuery("   \u0000\n\t  ").ok, false);
  assert.equal(sanitizeSearchQuery("a".repeat(MAX_QUERY_LENGTH + 1)).ok, false);

  const ok = sanitizeSearchQuery("  Candlelit\u0007   Solitude \n ");
  assert.equal(ok.ok, true);
  if (ok.ok) {
    assert.equal(ok.query, "Candlelit Solitude");
    assert.equal(ok.cacheQuery, "candlelit solitude");
  }
});

test("parseSearchMode and parseMovementsParam enforce strict allowlists and canonical order", () => {
  assert.deepEqual(parseSearchMode(null), { ok: true, mode: "hybrid" });
  assert.deepEqual(parseSearchMode("IMAGES"), { ok: true, mode: "images" });
  assert.equal(parseSearchMode("invalid_mode").ok, false);

  const mv = parseMovementsParam(" Realism , baroque, realism ");
  assert.deepEqual(mv, { ok: true, movements: "baroque,realism" });
  assert.equal(parseMovementsParam("baroque,unknown_movement").ok, false);
});

test("parseResultCount and validateArtworkUuid reject malformed inputs", () => {
  assert.deepEqual(parseResultCount(null), { ok: true, k: 24 });
  assert.equal(parseResultCount("0").ok, false);
  assert.equal(parseResultCount("51").ok, false);
  assert.equal(parseResultCount("12abc").ok, false);

  const validUuid = validateArtworkUuid("14BC263E-2137-4EEE-832D-E872578C9914");
  assert.deepEqual(validUuid, {
    ok: true,
    id: "14bc263e-2137-4eee-832d-e872578c9914",
  });
  assert.equal(validateArtworkUuid("not-a-uuid").ok, false);
  assert.equal(validateArtworkUuid("../../etc/passwd").ok, false);
});

test("buildCanonicalCacheKey preserves zone origin, drops client headers, and normalizes param order", () => {
  const keyA = buildCanonicalCacheKey("https://art.anchoranalytics.space", "/api/search", {
    movements: "baroque,realism",
    k: 24,
    mode: "hybrid",
    q: "storm at sea",
  });
  const keyB = buildCanonicalCacheKey("https://art.anchoranalytics.space", "/api/search", {
    q: "storm at sea",
    mode: "hybrid",
    k: 24,
    movements: "baroque,realism",
  });
  assert.equal(keyA.url, keyB.url);
  assert.equal(
    keyA.url,
    "https://art.anchoranalytics.space/api/search?k=24&mode=hybrid&movements=baroque%2Crealism&q=storm+at+sea"
  );
  assert.equal([...keyA.headers.keys()].length, 0);
});

test("searchHandler shares edge cache across curl/browser headers and rejects cache-poisoning HTML", async () => {
  const store = new Map();
  globalThis.caches = {
    default: {
      async match(req) {
        const hit = store.get(req.url);
        return hit ? hit.clone() : undefined;
      },
      async put(req, res) {
        store.set(req.url, res.clone());
      },
    },
  };

  let upstreamCalls = 0;
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    upstreamCalls += 1;
    return new Response(JSON.stringify({ query: "candlelit solitude", results: [] }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };

  try {
    // 1. Keep-warm style curl request
    const req1 = new Request(
      "https://art.anchoranalytics.space/api/search?q=Candlelit%20%20Solitude&mode=hybrid&movements=realism,baroque",
      { headers: { "User-Agent": "curl/8.5.0", "X-Custom": "one" } }
    );
    const res1 = await searchHandler({
      request: req1,
      env: { ART_API_URL: "https://kerchoo-nga-art-search.hf.space" },
      waitUntil: (p) => p,
    });
    assert.equal(res1.status, 200);
    assert.equal(res1.headers.get("X-Cache-Status"), "MISS");
    assert.equal(upstreamCalls, 1);

    // 2. Browser request with reordered params, junk cache-buster, different casing & headers -> HIT!
    const req2 = new Request(
      "https://art.anchoranalytics.space/api/search?junk=999&movements=Baroque,Realism&mode=HYBRID&q=candlelit%20solitude",
      { headers: { "User-Agent": "Mozilla/5.0", "Accept-Language": "en-US" } }
    );
    const res2 = await searchHandler({
      request: req2,
      env: { ART_API_URL: "https://kerchoo-nga-art-search.hf.space" },
      waitUntil: (p) => p,
    });
    assert.equal(res2.status, 200);
    assert.equal(res2.headers.get("X-Cache-Status"), "HIT");
    assert.equal(upstreamCalls, 1);

    // 3. Overlong query rejected with 400 before touching fetch
    const reqLong = new Request(
      `https://art.anchoranalytics.space/api/search?q=${"x".repeat(301)}`
    );
    const resLong = await searchHandler({
      request: reqLong,
      env: {},
      waitUntil: () => {},
    });
    assert.equal(resLong.status, 400);
    assert.equal(upstreamCalls, 1);

    // 4. Upstream HTML 200 interstitial is rejected with 502 and NOT cached
    globalThis.fetch = async () =>
      new Response("<html>Gateway challenge</html>", {
        status: 200,
        headers: { "Content-Type": "text/html" },
      });
    const reqHtml = new Request(
      "https://art.anchoranalytics.space/api/similar?id=14bc263e-2137-4eee-832d-e872578c9914"
    );
    const resHtml = await similarHandler({
      request: reqHtml,
      env: {},
      waitUntil: (p) => p,
    });
    assert.equal(resHtml.status, 502);
    assert.equal(
      store.has(
        "https://art.anchoranalytics.space/api/similar?id=14bc263e-2137-4eee-832d-e872578c9914&k=24"
      ),
      false
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});
