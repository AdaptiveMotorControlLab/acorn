/* Landing-page scroll reveal: sections, cards and figures fade and rise into
 * view as they enter the viewport, staggered when several arrive together.
 *
 * Markup: elements to reveal carry the class `al-reveal` inside `.acorn-landing`.
 * They are only hidden while <html> has the class `acorn-reveal`, which an inline
 * snippet in <head> (docs/_templates/layout.html) sets before first paint, and
 * only when JavaScript is on, IntersectionObserver exists and the visitor has not
 * asked for reduced motion. Without that class nothing is hidden. That snippet
 * also drops the class again after 3 s if this script never starts, so a failed
 * load cannot leave the page blank.
 *
 * Only opacity and the individual `translate` / `scale` properties are animated
 * (see acorn.css), so there is no layout shift. Once an element has settled the
 * classes are removed, which hands its own hover transitions back to it.
 */
(function () {
  "use strict";

  var root = document.documentElement;
  var STEP = 70; /* ms between siblings that arrive in the same frame */
  var MAX_DELAY = 420;
  var SETTLE = 1200; /* longest transition (820 ms hero + title bar) plus slack */

  function settle(el) {
    el.classList.remove("al-reveal", "is-in");
    el.style.transitionDelay = "";
  }

  function init() {
    if (!root.classList.contains("acorn-reveal")) {
      return; /* reduced motion, or the failsafe already showed everything */
    }
    var items = document.querySelectorAll(".acorn-landing .al-reveal");
    if (!items.length || typeof IntersectionObserver !== "function") {
      root.classList.remove("acorn-reveal");
      return;
    }
    root.classList.add("acorn-reveal-ready");

    var observer = new IntersectionObserver(
      function (entries) {
        var batch = [];
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            batch.push(entry.target);
          } else if (entry.boundingClientRect.top < 0) {
            /* already scrolled past (deep link, restored scroll, fast jump):
               show it at once rather than animate off-screen */
            observer.unobserve(entry.target);
            settle(entry.target);
          }
        });
        batch.sort(function (a, b) {
          return a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1;
        });
        batch.forEach(function (el, i) {
          var delay = Math.min(i * STEP, MAX_DELAY);
          observer.unobserve(el);
          el.style.transitionDelay = delay + "ms";
          el.classList.add("is-in");
          window.setTimeout(function () {
            settle(el);
          }, SETTLE + delay);
        });
      },
      { threshold: 0.06, rootMargin: "0px 0px -6% 0px" }
    );

    Array.prototype.forEach.call(items, function (el) {
      observer.observe(el);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
