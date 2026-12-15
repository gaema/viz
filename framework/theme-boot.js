/* gaema.ai shared theme — the one theme toggle of every gaema.ai site.
 * Vendored verbatim into each site under the name that site serves its theme
 * script as (theme.js on most). Do not edit a site's copy: change the shared
 * source and re-sync every site at once; a hash check fails any copy that
 * differs.
 *
 * A blocking classic script for <head>, after the site's stylesheet, so the
 * theme resolves before first paint:
 *   <script src="theme.js" data-key="arch-theme"></script>
 *   data-key   the site's own localStorage key (required; origins never collide)
 *   data-attr  the attribute set on <html> (default data-theme)
 *
 * Three modes: light / dark / auto, auto the default. Auto removes the
 * attribute, so the site's CSS follows the system with
 *   @media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {…} }
 *   :root[data-theme="dark"] {…}
 * The cycle is light -> dark -> auto. The glyph is fixed width (☀ ☾ A) and the
 * tooltip says what auto currently resolves to.
 *
 * Toggles: once the DOM is ready, every #theme-toggle, .theme-btn and
 * [data-theme-toggle] button is wired, and every [data-theme-switch] host is
 * filled with one (its class from the host's data-btn-class, else theme-btn).
 * A toggle made later: GaemaTheme.mount(button).
 *
 * ?theme=light|dark|auto shows that mode without saving it, and such a pinned
 * page ignores changes made in other tabs. Otherwise a choice made in one tab
 * or frame of the site reaches the others.
 *
 * GaemaTheme: key, attr, mode(), effective(), set(mode), cycle(), mount(btn),
 * onChange(fn) -> unsubscribe (fn gets the resolved mode). Every change also
 * fires "themechange" on document, detail { mode, resolved }. Both fire on a
 * click, on a change from another tab, and on a system change while in auto,
 * for a page that paints in the theme's colours itself.
 */
(function () {
  "use strict";
  var me = document.currentScript;
  var KEY = (me && me.getAttribute("data-key")) || "gaema-theme";
  var ATTR = (me && me.getAttribute("data-attr")) || "data-theme";
  var root = document.documentElement;
  var mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  var MODES = ["light", "dark", "auto"];
  var GLYPH = { light: "☀", dark: "☾", auto: "A" };
  var buttons = [];
  var listeners = [];

  function valid(m) { return MODES.indexOf(m) >= 0 ? m : null; }
  var pinned = null;
  try { pinned = valid(new URLSearchParams(location.search).get("theme")); } catch (e) {}
  function stored() { try { return valid(localStorage.getItem(KEY)); } catch (e) { return null; } }
  var current = pinned || stored() || "auto"; /* held here: storage may refuse a write */
  function mode() { return current; }
  function systemDark() { return !!(mq && mq.matches); }
  function resolve(m) { return m === "auto" ? (systemDark() ? "dark" : "light") : m; }
  function next(m) { return MODES[(MODES.indexOf(m) + 1) % MODES.length]; }

  function render(btn) {
    var m = mode();
    btn.textContent = GLYPH[m];
    var s = "Theme: " + m + (m === "auto" ? " (system: " + resolve(m) + ")" : "") + " — click for " + next(m);
    btn.title = s;
    btn.setAttribute("aria-label", s);
  }
  function paint() {
    var m = mode();
    if (m === "auto") root.removeAttribute(ATTR);
    else root.setAttribute(ATTR, m);
  }
  function changed() {
    paint();
    for (var i = 0; i < buttons.length; i++) render(buttons[i]);
    var r = resolve(mode());
    for (var j = 0; j < listeners.length; j++) {
      try { listeners[j](r); } catch (e) { setTimeout(function (x) { throw x; }.bind(null, e)); }
    }
    try {
      document.dispatchEvent(new CustomEvent("themechange", { detail: { mode: mode(), resolved: r } }));
    } catch (e) {}
  }
  function set(m) {
    m = valid(m) || "auto";
    pinned = null; /* a click is the reader's own choice: it is kept */
    current = m;
    try { if (m === "auto") localStorage.removeItem(KEY); else localStorage.setItem(KEY, m); } catch (e) {}
    changed();
  }
  function mount(btn) {
    if (!btn || buttons.indexOf(btn) >= 0) return btn;
    buttons.push(btn);
    if (btn.tagName === "BUTTON" && !btn.getAttribute("type")) btn.type = "button";
    btn.addEventListener("click", function () { set(next(mode())); });
    render(btn);
    return btn;
  }
  function mountAll() {
    var hosts = document.querySelectorAll("[data-theme-switch]");
    for (var i = 0; i < hosts.length; i++) {
      var host = hosts[i];
      if (host.querySelector("button")) continue;
      host.setAttribute("role", "group");
      if (!host.getAttribute("aria-label")) host.setAttribute("aria-label", "colour theme");
      var b = document.createElement("button");
      b.className = host.getAttribute("data-btn-class") || "theme-btn";
      host.appendChild(b);
    }
    var found = document.querySelectorAll("#theme-toggle, .theme-btn, [data-theme-toggle], [data-theme-switch] > button");
    for (var j = 0; j < found.length; j++) mount(found[j]);
  }

  if (mq) {
    var onSystem = function () { if (mode() === "auto") changed(); };
    if (mq.addEventListener) mq.addEventListener("change", onSystem);
    else if (mq.addListener) mq.addListener(onSystem);
  }
  window.addEventListener("storage", function (e) {
    if (e.key === KEY && !pinned) { current = valid(e.newValue) || "auto"; changed(); }
  });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mountAll);
  else mountAll();

  window.GaemaTheme = {
    key: KEY, attr: ATTR, mode: mode, set: set, mount: mount,
    effective: function () { return resolve(mode()); },
    cycle: function () { set(next(mode())); },
    onChange: function (fn) {
      listeners.push(fn);
      return function () { var i = listeners.indexOf(fn); if (i >= 0) listeners.splice(i, 1); };
    },
  };
  paint(); /* before first paint */
})();
