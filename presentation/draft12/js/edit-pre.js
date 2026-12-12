/* Merges saved edits (js/edits.js) with unsaved ones kept in this browser, before the scenes load. */
(() => {
  const E = window.EDITS || { canvas: {}, html: {} }; let L = {};
  if (new URLSearchParams(location.search).has("edit")) try { L = JSON.parse(localStorage.getItem("deck5709-edits") || "{}"); } catch {}
  window.EDITS_CANVAS = Object.assign({}, E.canvas, L.canvas); window.EDITS_HTML = Object.assign({}, E.html, L.html);
})();
