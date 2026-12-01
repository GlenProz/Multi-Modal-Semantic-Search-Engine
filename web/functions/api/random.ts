import {
  API_SECURITY_HEADERS,
  isJsonResponse,
  jsonResponse,
  resolveBackendBase,
} from "../../lib/edge-security.ts";

interface Env {
  ART_API_URL?: string;
}

export const onRequestGet: PagesFunction<Env> = async (context) => {
  const backendBase = resolveBackendBase(context.env.ART_API_URL);
  try {
    const res = await fetch(`${backendBase}/random-artwork`, {
      signal: AbortSignal.timeout(90_000),
    });
    if (res.status === 429) {
      return jsonResponse(
        { error: "Search rate limit reached. Please wait a moment and try again." },
        429,
        {
          "Cache-Control": "no-store",
          "Retry-After": res.headers.get("Retry-After") || "60",
        }
      );
    }
    if (!res.ok) {
      return jsonResponse(
        { error: `Search backend returned ${res.status}.` },
        res.status,
        { "Cache-Control": "no-store" }
      );
    }
    if (!isJsonResponse(res)) {
      return jsonResponse(
        { error: "Unexpected response from search backend." },
        502,
        { "Cache-Control": "no-store" }
      );
    }
    const data = await res.text();
    return new Response(data, {
      status: 200,
      headers: {
        ...API_SECURITY_HEADERS,
        "Cache-Control": "no-store",
      },
    });
  } catch {
    return jsonResponse({ error: "Couldn't reach the search backend." }, 504, {
      "Cache-Control": "no-store",
    });
  }
};
