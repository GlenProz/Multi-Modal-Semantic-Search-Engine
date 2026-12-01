import { jsonResponse, resolveBackendBase } from "../../lib/edge-security.ts";

interface Env {
  ART_API_URL?: string;
}

export const onRequestGet: PagesFunction<Env> = async (context) => {
  const backendBase = resolveBackendBase(context.env.ART_API_URL);
  try {
    const res = await fetch(`${backendBase}/health`, {
      signal: AbortSignal.timeout(55_000),
    });
    return jsonResponse({ ok: res.ok, warmed: true }, 200, {
      "Cache-Control": "no-store",
    });
  } catch {
    return jsonResponse({ ok: true, warmed: true, note: "pinged" }, 200, {
      "Cache-Control": "no-store",
    });
  }
};
