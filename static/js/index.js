'use strict';

(() => {
  /* ---- Table of contents: highlight the section in view ---- */
  const tocLinks = [...document.querySelectorAll('.toc a')];
  const sections = tocLinks.map(link => document.querySelector(link.getAttribute('href')));
  let ticking = false;
  const updateToc = () => {
    const marker = window.scrollY + window.innerHeight * 0.3;
    let active = -1;
    sections.forEach((section, i) => { if (section.offsetTop <= marker) active = i; });
    if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 2) active = sections.length - 1;
    tocLinks.forEach((link, i) => {
      if (i === active) {
        link.setAttribute('aria-current', 'location');
        // Keep the active tab visible in the horizontal mobile nav.
        const nav = link.parentElement;
        if (nav.scrollWidth > nav.clientWidth) {
          nav.scrollTo({ left: link.offsetLeft - nav.clientWidth / 2 + link.offsetWidth / 2, behavior: 'smooth' });
        }
      } else {
        link.removeAttribute('aria-current');
      }
    });
    ticking = false;
  };
  window.addEventListener('scroll', () => {
    if (!ticking) { requestAnimationFrame(updateToc); ticking = true; }
  }, { passive: true });
  window.addEventListener('resize', updateToc);
  window.addEventListener('load', updateToc);
  updateToc();

  /* ---- Figure lightbox ---- */
  const dialog = document.getElementById('figure-dialog');
  const dialogImage = document.getElementById('dialog-image');
  let opener = null;
  document.querySelectorAll('[data-figure]').forEach(link => {
    link.addEventListener('click', event => {
      if (typeof dialog.showModal !== 'function') return;
      event.preventDefault();
      opener = link;
      document.getElementById('dialog-title').textContent = link.dataset.caption;
      dialogImage.src = link.dataset.figure;
      dialogImage.alt = link.dataset.caption;
      dialog.showModal();
    });
  });
  document.getElementById('close-figure').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
  dialog.addEventListener('close', () => opener?.focus({ preventScroll: true }));

  /* ---- Demo recordings ---- */
  const tabs = [...document.querySelectorAll('.demo-tabs [role="tab"]')];
  const video = document.getElementById('demo-video');
  const playButton = document.getElementById('demo-play');
  const playLabel = playButton.querySelector('span');
  const poster = video.getAttribute('poster');
  playButton.hidden = false;
  playButton.addEventListener('click', async () => {
    try { await video.play(); }
    catch (_) { playLabel.textContent = 'Try playing again'; }
  });
  video.addEventListener('play', () => { playButton.hidden = true; });
  video.addEventListener('pause', () => { playButton.hidden = false; });
  video.addEventListener('ended', () => { playButton.hidden = false; playLabel.textContent = 'Replay recording'; });

  const selectTab = tab => {
    if (tab.getAttribute('aria-selected') === 'true') return;
    video.pause();
    tabs.forEach(item => {
      const selected = item === tab;
      item.setAttribute('aria-selected', String(selected));
      item.tabIndex = selected ? 0 : -1;
    });
    if (tab === tabs[0]) video.setAttribute('poster', poster);
    else video.removeAttribute('poster');
    video.src = tab.dataset.src;
    video.setAttribute('aria-label', `Case ${tab.dataset.case}: local TMP drafting demonstration`);
    video.load();
    playButton.hidden = false;
    playButton.setAttribute('aria-label', `Play Case ${tab.dataset.case} recording`);
    playLabel.textContent = 'Play recording';
    document.getElementById('demo-panel').setAttribute('aria-labelledby', tab.id);
    document.getElementById('demo-case-label').textContent = `CASE ${tab.dataset.case}`;
    document.getElementById('recording-link').href = tab.dataset.src;
  };
  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => selectTab(tab));
    tab.addEventListener('keydown', event => {
      const keys = { ArrowRight: (index + 1) % tabs.length, ArrowLeft: (index - 1 + tabs.length) % tabs.length, Home: 0, End: tabs.length - 1 };
      if (!(event.key in keys)) return;
      event.preventDefault();
      const next = tabs[keys[event.key]];
      next.focus();
      selectTab(next);
    });
  });

  /* ---- Copy BibTeX ---- */
  const copyButton = document.getElementById('copy-btn');
  const copyStatus = document.getElementById('copy-status');
  let copyTimer;
  const fallbackCopy = text => {
    const area = document.createElement('textarea');
    area.value = text;
    area.readOnly = true;
    area.style.position = 'fixed';
    area.style.left = '-9999px';
    document.body.appendChild(area);
    area.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (_) { /* manual fallback below */ }
    area.remove();
    copyButton.focus({ preventScroll: true });
    return ok;
  };
  copyButton.addEventListener('click', async () => {
    const text = document.getElementById('bibtex-code').textContent.trim();
    let ok = false;
    if (navigator.clipboard && window.isSecureContext) {
      try { await navigator.clipboard.writeText(text); ok = true; } catch (_) { /* fall back */ }
    }
    if (!ok) ok = fallbackCopy(text);
    copyButton.textContent = ok ? 'Copied!' : 'Copy';
    copyStatus.textContent = ok ? 'Citation copied to clipboard.' : 'Copy was unavailable. Select and copy the BibTeX text above.';
    clearTimeout(copyTimer);
    copyTimer = setTimeout(() => { copyButton.textContent = 'Copy'; copyStatus.textContent = ''; }, 3000);
  });
})();
