/* Play the short ACORN animations only while they are on screen.
 *
 * Markup: <video class="acorn-video" muted loop playsinline preload="none" poster="...">.
 * Without JavaScript the poster stays visible. With `prefers-reduced-motion: reduce` the
 * video never autoplays and shows the native controls instead. Otherwise it plays when at
 * least 35% of it is visible, pauses when it scrolls away, and a click toggles play/pause.
 */
(function () {
  "use strict";

  var THRESHOLD = 0.35;

  function play(video) {
    try {
      var promise = video.play();
      if (promise && typeof promise.catch === "function") {
        promise.catch(function () {});
      }
    } catch (err) {
      /* playback refused or unsupported: the poster stays visible */
    }
  }

  function init() {
    var videos = document.querySelectorAll("video.acorn-video");
    if (!videos.length) {
      return;
    }

    var reduced =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    if (reduced) {
      Array.prototype.forEach.call(videos, function (video) {
        video.controls = true;
        video.removeAttribute("autoplay");
        video.pause();
      });
      return;
    }

    Array.prototype.forEach.call(videos, function (video) {
      video.addEventListener("click", function () {
        if (video.paused) {
          play(video);
        } else {
          video.pause();
        }
      });
    });

    if (typeof IntersectionObserver !== "function") {
      return;
    }

    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting && entry.intersectionRatio >= THRESHOLD) {
            play(entry.target);
          } else {
            entry.target.pause();
          }
        });
      },
      { threshold: [0, THRESHOLD] }
    );
    Array.prototype.forEach.call(videos, function (video) {
      observer.observe(video);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
