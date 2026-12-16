(() => {
  'use strict';

  const recorded = {
    image: document.querySelector('#recorded-image'),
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
    recorded.image.src = showMask ? frame.mask : frame.image;
    recorded.image.alt = showMask
      ? `Ground-truth mask for ${example.title.toLowerCase()}, view ${view}, ${frame.pixels} annotated pixels`
      : `Recorded wrist image of a defective ${example.title.toLowerCase()}, view ${view}`;
    recorded.view.textContent = `VIEW ${view}`;
    recorded.visibility.textContent = visible ? 'Defect visible' : 'Defect not visible';
    recorded.visibility.classList.toggle('detected', visible);
    recorded.instance.textContent = `${example.category} / ${example.instance}`;
    recorded.range.max = example.frames.length - 1;
    recorded.range.value = frameIndex;
    recorded.range.setAttribute('aria-valuetext', `View ${view}`);
    recorded.mask.setAttribute('aria-pressed', showMask);
    recorded.mask.textContent = showMask ? 'Show RGB' : 'Show mask';
    for (const choice of recorded.choices) {
      choice.setAttribute('aria-pressed', Number(choice.dataset.case) === caseIndex);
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

  const replay = {
    image: document.querySelector('#replay-image'),
    step: document.querySelector('#replay-step'),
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
    button.style.setProperty('--height', `${12 + 88 * (frame.z - low) / (high - low)}%`);
    button.setAttribute('aria-label', `Acquired view ${index + 1}, z score ${frame.z.toFixed(2)}`);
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
    const title = `View ${index + 1} / ${ACQUISITION_REPLAY.length}`;
    replay.image.src = frame.image;
    replay.image.alt = `Foreground preview of acquired view ${index + 1} for bag0 bulge0`;
    replay.step.textContent = title;
    replay.score.textContent = `z = ${frame.z.toFixed(2)}`;
    replay.range.value = index;
    replay.range.setAttribute('aria-valuetext', title);
    scoreButtons.forEach((button, j) => button.setAttribute('aria-pressed', j === index));
  }

  function stopReplay() {
    window.clearInterval(timer);
    timer = undefined;
    replay.play.textContent = 'Play sequence';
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
    replay.play.textContent = 'Pause sequence';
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
