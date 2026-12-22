// Retry transient image failures once. A newer view always wins.
document.addEventListener('error', event => {
  const img = event.target;
  if (!(img instanceof HTMLImageElement) || !img.src) return;
  const url = new URL(img.src);
  if (!/^https?:$/.test(url.protocol) || url.searchParams.has('retry')) return;
  const failed = img.src;
  setTimeout(() => {
    if (img.src !== failed || img.naturalWidth || !img.isConnected) return;
    url.searchParams.set('retry', '1');
    img.src = url.href;
  }, 400);
}, true);
