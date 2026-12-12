// 오프라인 지원: 페이지는 항상 새로 받아 보고(network-first), 안 되면 마지막 저장본을 보여 준다.
// 차트 라이브러리(Plotly, lightweight-charts CDN)는 버전이 고정이라 한 번 받으면 저장본을 쓴다(cache-first).
const CACHE = 'mm-v3';
const CORE = ['./', './manifest.webmanifest', './icon-192.png', './icon-512.png'];

self.addEventListener('install', e => {
  self.skipWaiting();
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(CORE)));
});

self.addEventListener('activate', e => {
  e.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});

self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET') return;
  const url = new URL(e.request.url);
  if (url.origin === location.origin) {
    e.respondWith(
      fetch(e.request).then(r => {
        if (r.ok) { const copy = r.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); }
        return r;
      }).catch(() => caches.match(e.request, {ignoreSearch: true}).then(r => r || caches.match('./')))
    );
  } else if ((url.hostname === 'cdn.plot.ly' || url.hostname === 'unpkg.com')) {
    e.respondWith(caches.match(e.request).then(hit => hit || fetch(e.request).then(r => {
      const copy = r.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); return r;
    })));
  }
});
