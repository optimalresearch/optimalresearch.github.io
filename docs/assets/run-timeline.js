(() => {
  const spine = document.querySelector('.run-timeline');
  if (!spine) return;
  const svg = spine.querySelector('svg');
  const cursor = document.getElementById('timeline-cursor');
  const tip = spine.querySelector('.tip');
  const data = JSON.parse(document.getElementById('run-timeline-data').textContent);
  const rows = data.steps.map(step => ({...step, el: document.getElementById('step-' + step.id)}));
  const traceRows = [...document.querySelectorAll('.timeline-ch > .st')];
  const extent = Number(svg.dataset.extent);
  let pending = false;
  function spy() {
    pending = false;
    const threshold = Math.max(0, spine.getBoundingClientRect().bottom) + 30;
    const visible = rows.filter(row => !row.el.closest('.st').hidden);
    if (!visible.length) return;
    let lo = 0, hi = visible.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (visible[mid].el.closest('.st').getBoundingClientRect().top <= threshold) lo = mid + 1;
      else hi = mid;
    }
    const row = visible[Math.max(0, lo - 1)];
    const time = lo === 0 ? 0 : row.time;
    const x = 40 + 942 * Math.max(0, Math.min(extent, time)) / extent;
    cursor.setAttribute('x1', x);
    cursor.setAttribute('x2', x);
    cursor.dataset.time = String(time);
  }
  function schedule() {
    if (!pending) { pending = true; requestAnimationFrame(spy); }
  }
  function jump() {
    const el = document.getElementById(location.hash.slice(1));
    if (!el || !el.id.startsWith('step-')) return;
    for (let parent = el; parent; parent = parent.parentElement) {
      parent.hidden = false;
      if (parent.tagName === 'DETAILS') parent.open = true;
    }
    requestAnimationFrame(() => { el.scrollIntoView({block:'start'}); schedule(); });
  }
  function showTip(target) {
    const mark = target.closest('[data-tip]');
    if (!mark) { tip.hidden = true; return; }
    tip.textContent = mark.dataset.tip;
    tip.hidden = false;
    const rect = mark.getBoundingClientRect(), box = spine.getBoundingClientRect();
    tip.style.left = Math.max(0, Math.min(rect.left - box.left, box.width - tip.offsetWidth)) + 'px';
    tip.style.top = Math.max(0, rect.top - box.top - tip.offsetHeight - 6) + 'px';
  }
  svg.addEventListener('mouseover', event => showTip(event.target));
  svg.addEventListener('focusin', event => showTip(event.target));
  svg.addEventListener('mouseleave', () => { tip.hidden = true; });
  svg.addEventListener('focusout', () => { tip.hidden = true; });
  svg.querySelector('.timeline-strip').addEventListener('click', event => {
    const box = svg.getBoundingClientRect();
    const time = ((event.clientX - box.left) / box.width * 1000 - 40) / 942 * extent;
    const nearest = rows.reduce((best, row) => Math.abs(row.time - time) < Math.abs(best.time - time) ? row : best);
    const hash = '#step-' + nearest.id;
    if (location.hash === hash) jump(); else location.hash = hash;
  });
  addEventListener('scroll', schedule, {passive:true});
  addEventListener('resize', schedule);
  addEventListener('hashchange', jump);
  document.addEventListener('toggle', schedule, true);
  if (document.fonts) document.fonts.ready.then(schedule);
  const expand = document.getElementById('expand');
  const query = document.getElementById('q');
  const count = document.getElementById('cnt');
  expand.addEventListener('click', () => {
    const on = expand.dataset.on !== '1';
    document.querySelectorAll('.timeline-ch details.grp,.timeline-ch details.call').forEach(el => {el.open = on;});
    expand.dataset.on = on ? '1' : '';
    expand.textContent = on ? 'Collapse commands' : 'Expand commands';
    schedule();
  });
  const opened = new Set();
  query.addEventListener('input', () => {
    const term = query.value.trim().toLowerCase();
    opened.forEach(el => { el.open = false; }); opened.clear();
    let matches = 0;
    traceRows.forEach(row => {
      const match = !term || row.textContent.toLowerCase().includes(term);
      row.hidden = !match;
      if (match) matches++;
      if (match && term) row.querySelectorAll('details').forEach(el => {
        if (!el.open && el.textContent.toLowerCase().includes(term)) {el.open = true; opened.add(el);}
      });
    });
    document.querySelectorAll('.timeline-ch').forEach(section => {
      section.hidden = !!term && ![...section.querySelectorAll(':scope > .st')].some(row => !row.hidden);
    });
    count.textContent = term ? `${matches} of ${traceRows.length} match` : '';
    schedule();
  });
  jump(); spy();
})();
