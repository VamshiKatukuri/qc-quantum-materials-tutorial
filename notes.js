// wide equations scroll sideways on small screens: make those reachable by keyboard
(function () {
  function mark() {
    document.querySelectorAll('.eq-body').forEach(function (m) {
      if (m.scrollWidth > m.clientWidth + 1) {
        m.tabIndex = 0; m.setAttribute('role', 'region'); m.setAttribute('aria-label', 'Equation, scrolls sideways');
      } else {
        m.removeAttribute('tabindex'); m.removeAttribute('role'); m.removeAttribute('aria-label');
      }
    });
  }
  window.addEventListener('load', mark);
  window.addEventListener('resize', mark);
})();
