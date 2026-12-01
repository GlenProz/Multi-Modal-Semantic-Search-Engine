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
    const res = await fetch(`${backendBase}/health`, {
      signal: AbortSignal.timeout(30_000),
    });
    if (!isJsonResponse(res)) {
      return jsonResponse({ ok: false, error: "Backend unreachable" }, 503, {
        "Cache-Control": "no-store",
      });
    }
    const data = await res.text();
    return new Response(data, {
      status: res.status,
      headers: {
        ...API_SECURITY_HEADERS,
        "Cache-Control": "no-store",
      },
    });
  } catch {
    return jsonResponse({ ok: false, error: "Backend unreachable" }, 503, {
      "Cache-Control": "no-store",
    });
  }
};
