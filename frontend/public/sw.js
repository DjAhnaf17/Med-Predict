// No runtime cache. The offline screen ships with the worker and contains no account data.
const offline = `<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#1246c8"><title>Offline | Med-Predict</title>
<style>
body{margin:0;display:grid;place-items:center;min-height:100dvh;background:#f4f8fe;color:#102a43;font:1rem/1.6 system-ui}
main{padding:2rem;max-width:24rem}strong{color:#1246c8}h1{line-height:1.2;letter-spacing:-.04em}
a{display:inline-block;margin-top:1rem;background:#1246c8;color:white;border-radius:12px;text-decoration:none;padding:.8rem 1.4rem}
</style></head><body><main><strong>Med-Predict</strong><h1>Unable to connect</h1>
<p>Check your internet connection and try again. Your records and visits require an online connection.</p>
<a href="">Try again</a></main></body></html>`;

self.addEventListener("activate", (event) =>
  event.waitUntil(self.clients.claim()),
);

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET" || request.mode !== "navigate") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin || url.pathname.startsWith("/api/"))
    return;
  event.respondWith(
    fetch(request).catch(
      () =>
        new Response(offline, {
          status: 503,
          headers: {
            "Content-Type": "text/html; charset=utf-8",
            "Cache-Control": "no-store",
            "Content-Security-Policy":
              "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'",
          },
        }),
    ),
  );
});
