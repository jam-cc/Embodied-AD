(() => {
  'use strict';

  /* --- 1. Hero robot inspection loop --- */
  const heroImg = document.querySelector('#hero-cell-image');
  const heroToggle = document.querySelector('#hero-motion-toggle');
  const prefersReduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const heroFrames = ACQUISITION_REPLAY.map(f => f.cell).filter(Boolean);
  let heroIdx = 0;
  let heroTimer;

  function setHeroMotion(playing) {
    window.clearInterval(heroTimer);
    heroTimer = undefined;
    if (playing && heroFrames.length > 1) {
      heroTimer = window.setInterval(() => {
        heroIdx = (heroIdx + 1) % heroFrames.length;
        heroImg.src = heroFrames[heroIdx];
      }, 900);
      heroToggle.textContent = 'Ⅱ Pause robot';
      heroToggle.setAttribute('aria-pressed', 'true');
    } else {
      heroToggle.textContent = '▶ Animate robot';
      heroToggle.setAttribute('aria-pressed', 'false');
    }
  }
  heroToggle.addEventListener('click', () => setHeroMotion(heroTimer === undefined));
  setHeroMotion(!prefersReduced);

  /* --- 2. Recorded views with translucent defect overlay --- */
  const recorded = {
    image: document.querySelector('#recorded-image'),
    overlay: document.querySelector('#recorded-overlay'),
    view: document.querySelector('#view-id'),
    visibility: document.querySelector('#visibility'),
    instance: document.querySelector('#instance'),
    range: document.querySelector('#recorded-position'),
    mask: document.querySelector('#mask-toggle'),
    choices: [...document.querySelectorAll('[data-case]')],
  };
  let caseIndex = 0;
  let frameIndex = RECORDED_EXAMPLES[0].initial;
  let showMask = false;

  function renderRecorded() {
    const example = RECORDED_EXAMPLES[caseIndex];
    const frame = example.frames[frameIndex];
    const view = String(frame.view).padStart(2, '0');
    const visible = frame.pixels > 0;
    recorded.image.src = frame.image;
    recorded.image.alt = showMask
      ? `Recorded wrist image of a defective ${example.title.toLowerCase()}, view ${view}, with ground-truth mask overlay (${frame.pixels} annotated pixels)`
      : `Recorded wrist image of a defective ${example.title.toLowerCase()}, view ${view}`;
    if (showMask && visible && frame.overlay) {
      recorded.overlay.src = frame.overlay;
      recorded.overlay.hidden = false;
    } else {
      recorded.overlay.hidden = true;
    }
    recorded.view.textContent = `VIEW ${view}`;
    recorded.visibility.textContent = visible
      ? `Defect visible · ${frame.pixels.toLocaleString()} px`
      : 'Defect not visible · 0 px';
    recorded.visibility.classList.toggle('detected', visible);
    recorded.instance.textContent = `${example.category} / ${example.instance}`;
    recorded.range.max = example.frames.length - 1;
    recorded.range.value = frameIndex;
    recorded.range.setAttribute('aria-valuetext', `View ${view}`);
    recorded.mask.setAttribute('aria-pressed', String(showMask));
    recorded.mask.textContent = showMask ? 'Hide highlight' : 'Highlight defect';
    for (const choice of recorded.choices) {
      choice.setAttribute('aria-pressed', String(Number(choice.dataset.case) === caseIndex));
    }
  }

  function moveView(step) {
    const length = RECORDED_EXAMPLES[caseIndex].frames.length;
    frameIndex = (frameIndex + step + length) % length;
    renderRecorded();
  }

  for (const choice of recorded.choices) {
    choice.addEventListener('click', () => {
      caseIndex = Number(choice.dataset.case);
      frameIndex = RECORDED_EXAMPLES[caseIndex].initial;
      showMask = false;
      renderRecorded();
    });
  }
  document.querySelector('#previous-view').addEventListener('click', () => moveView(-1));
  document.querySelector('#next-view').addEventListener('click', () => moveView(1));
  recorded.range.addEventListener('input', () => {
    frameIndex = Number(recorded.range.value);
    renderRecorded();
  });
  recorded.mask.addEventListener('click', () => {
    showMask = !showMask;
    renderRecorded();
  });
  renderRecorded();

  /* --- 3. Pose-conditioned perception showcase --- */
  const detTabs = [...document.querySelectorAll('[data-det]')];
  function renderPerception(idx) {
    const item = PERCEPTION_SHOWCASE[idx];
    document.querySelector('#det-query').src = item.query;
    document.querySelector('#det-ref').src = item.reference;
    document.querySelector('#det-heat').src = item.heatmap;
    document.querySelector('#det-gt').src = item.gt;
    document.querySelector('#det-instance').textContent = item.instance;
    document.querySelector('#det-anom-score').textContent = `Anomaly score: ${item.anomaly_score.toFixed(4)}`;
    document.querySelector('#det-norm-score').textContent = `Normal fixture: ${item.normal_score.toFixed(4)}`;
    document.querySelector('#det-note').textContent = item.note;
    for (const tab of detTabs) {
      tab.setAttribute('aria-pressed', String(Number(tab.dataset.det) === idx));
    }
  }
  for (const tab of detTabs) {
    tab.addEventListener('click', () => renderPerception(Number(tab.dataset.det)));
  }
  if (typeof PERCEPTION_SHOWCASE !== 'undefined' && PERCEPTION_SHOWCASE.length) {
    renderPerception(0);
  }

  /* --- 4. Synchronized 15-step online acquisition replay --- */
  const replay = {
    cell: document.querySelector('#replay-cell-image'),
    image: document.querySelector('#replay-image'),
    step: document.querySelector('#replay-step'),
    stagePill: document.querySelector('#replay-stage-pill'),
    stageDot: document.querySelector('#replay-stage-dot'),
    visBadge: document.querySelector('#replay-vis-badge'),
    score: document.querySelector('#replay-score'),
    track: document.querySelector('#score-track'),
    range: document.querySelector('#replay-position'),
    play: document.querySelector('#play-replay'),
  };
  let replayIndex = 0;
  let timer;
  const scores = ACQUISITION_REPLAY.map(frame => frame.z);
  const low = Math.min(...scores);
  const high = Math.max(...scores);
  const scoreButtons = ACQUISITION_REPLAY.map((frame, index) => {
    const button = document.createElement('button');
    const bar = document.createElement('span');
    button.type = 'button';
    if (frame.stage === 'suspect' || frame.stage === 'refine') {
      button.className = frame.stage;
    }
    button.style.setProperty('--height', `${12 + 88 * (frame.z - low) / Math.max(high - low, 1e-6)}%`);
    button.setAttribute('aria-label', `Step ${index + 1}, ${frame.label}, z score ${frame.z.toFixed(2)}`);
    bar.setAttribute('aria-hidden', 'true');
    button.append(bar);
    button.addEventListener('click', () => {
      stopReplay();
      showReplay(index);
    });
    return button;
  });
  replay.track.append(...scoreButtons);

  function showReplay(index) {
    replayIndex = index;
    const frame = ACQUISITION_REPLAY[index];
    const title = `View ${index + 1} / ${ACQUISITION_REPLAY.length} · ${frame.label}`;
    replay.image.src = frame.image;
    replay.image.alt = `Wrist-camera view ${index + 1} (${frame.label}) for bag0 bulge0`;
    if (frame.cell) {
      replay.cell.src = frame.cell;
      replay.cell.alt = `Third-person SAPIEN inspection cell at view ${index + 1} (${frame.label})`;
    }
    replay.step.textContent = title;
    replay.score.textContent = `z = ${frame.z.toFixed(2)}`;
    const stageText = frame.stage === 'refine' ? 'Local refinement' : (frame.stage === 'suspect' ? 'Suspect peak' : 'Coverage');
    replay.stagePill.textContent = stageText;
    replay.stagePill.className = `stage-pill ${frame.stage}`;
    replay.stageDot.className = `stage-dot ${frame.stage}`;
    replay.visBadge.textContent = frame.visible ? 'Defect visible' : 'Defect occluded';
    replay.visBadge.className = frame.visible ? 'inline-vis' : 'inline-vis occluded';
    replay.range.value = index;
    replay.range.setAttribute('aria-valuetext', title);
    scoreButtons.forEach((button, j) => button.setAttribute('aria-pressed', String(j === index)));
  }

  function stopReplay() {
    window.clearInterval(timer);
    timer = undefined;
    replay.play.textContent = '▶ Play episode';
    replay.play.setAttribute('aria-pressed', 'false');
  }

  replay.range.max = ACQUISITION_REPLAY.length - 1;
  replay.range.addEventListener('input', () => {
    stopReplay();
    showReplay(Number(replay.range.value));
  });
  replay.play.addEventListener('click', () => {
    if (timer !== undefined) {
      stopReplay();
      return;
    }
    if (replayIndex + 1 === ACQUISITION_REPLAY.length) showReplay(0);
    replay.play.textContent = 'Ⅱ Pause episode';
    replay.play.setAttribute('aria-pressed', 'true');
    timer = window.setInterval(() => {
      if (replayIndex + 1 === ACQUISITION_REPLAY.length) {
        stopReplay();
        return;
      }
      showReplay(replayIndex + 1);
    }, 850);
  });
  showReplay(0);

  /* --- 5. Copy BibTeX --- */
  const copy = document.querySelector('#copy-citation');
  const citation = document.querySelector('#bibtex');
  copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(citation.textContent);
      copy.textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(citation);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      copy.textContent = 'Selected for copying';
    }
  });
})();
