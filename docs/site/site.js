'use strict';
const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const pressed = (button, value) => button.setAttribute('aria-pressed', String(value));
function choose(key, index) {
  for (const el of all('[data-' + key + ']')) pressed(el, +el.dataset[key] === index);
}
function bind(key, render, initial = 0) {
  const select = i => { choose(key, i); render(i); };
  all('[data-' + key + ']').forEach(el => el.onclick = () => select(+el.dataset[key]));
  select(initial);
}

// Keep the hidden view fixed so that the second camera always has a point of comparison.
let example, annotation = true;
const range = $('#recorded-position');
function showFrame(index) {
  const frames = example.frames;
  range.value = (index + frames.length) % frames.length;
  const frame = frames[range.value];
  $('#recorded-image').src = frame.image;
  $('#recorded-image').alt = example.title + ', camera view ' + frame.view;
  $('#recorded-overlay').src = frame.overlay;
  $('#recorded-overlay').hidden = !annotation || !frame.pixels;
  $('#visibility').textContent = frame.pixels ? example.defect + ' visible' : 'Hidden';
  $('#visibility').classList.toggle('visible', !!frame.pixels);
  $('#view-id').textContent = 'View ' + String(frame.view).padStart(2,'0');
  range.setAttribute('aria-valuetext', $('#view-id').textContent + ', ' + $('#visibility').textContent);
}
bind('case', i => {
  example = RECORDED_EXAMPLES[i];
  $('#hidden-image').src = example.frames[0].image;
  $('#hidden-image').alt = example.title + ' at view 00, with the defect hidden';
  range.max = example.frames.length - 1;
  showFrame(example.initial);
}, 2);
range.oninput = () => showFrame(+range.value);
$('#previous-view').onclick = () => showFrame(+range.value - 1);
$('#next-view').onclick = () => showFrame(+range.value + 1);
$('#mask-toggle').onclick = () => {
  annotation = !annotation;
  pressed($('#mask-toggle'), annotation);
  showFrame(+range.value);
};

// Each trace is a measured 392² field in detector coordinates. Map it through
// the padded shared crop and center crop into the displayed RGB coordinate system.
let detector;
const findings = [
  'Render 2 lights up the background to the right of the bag. Combining the four maps suppresses that response while keeping the bulge bright.',
  'The shoulder bulge is visible at the upper right. The center of this bottle also draws a strong response outside the annotation.',
  'The response concentrates near the chipped left rim. It extends beyond the two small annotated chips.'
];
function alignMap(field, trace) {
  const [cx, cy, length] = trace.crop, [left, top, size] = trace.display;
  const side = Math.trunc(length) + 2;
  const percent = d => (100*d/size) + '%';
  field.style.width = percent(side*392/448);
  field.style.left = percent(Math.trunc(cx-length/2) + side*28/448 - left);
  field.style.top = percent(Math.trunc(cy-length/2) + side*28/448 - top);
}

alignMap($('#inspect-heat'), TRACES[0]);
const inspectToggle = $('#inspect-toggle');
inspectToggle.onclick = () => {
  const truth = $('#inspect-truth').hidden;
  $('#inspect-truth').hidden = !truth;
  $('#inspect-heat').hidden = truth;
  $('#inspect-caption').textContent = truth ? 'Ground truth' : 'Defect localization';
  pressed(inspectToggle, truth);
};

function showResponse(i) {
  const trace = TRACES[detector], item = PERCEPTION_SHOWCASE[detector];
  const field = i === 4 ? $('#response') : $('#one-response');
  field.src = 'assets/trace/' + item.category + '-map' + i + '.png';
  alignMap(field, trace);
  if (i === 4) {
    $('#det-score').textContent = trace.scores[i];
    return;
  }
  $('#map-label').textContent = 'Render ' + (i+1) + ' only';
  $('#observation').textContent = detector === 0 && i !== 1 ?
    'The bulge remains bright in the fused map. Select render 2 to see a strong response outside the bag.' : findings[detector];
  choose('ref',i);
}
all('[data-ref]').forEach(el => el.onclick = () => showResponse(+el.dataset.ref));

bind('det', i => {
  detector = i;
  const item = PERCEPTION_SHOWCASE[i], [x,y,s] = TRACES[i].display;
  $('#det-note').textContent = item.note;
  $('#det-query').src = $('#map-base').src = $('#one-base').src = item.query;
  $('#det-query').alt = item.title + ' with ' + item.note.toLowerCase();
  $('#det-gt').src = item.gt;
  all('[data-ref]').forEach((el,j) => {
    const img = el.querySelector('img');
    img.src = 'assets/trace/' + item.category + '-ref' + j + '.png';
    el.setAttribute('aria-label','Use normal render ' + (j+1));
    img.style.width = 96000/s + '%';
    img.style.left = -100*x/s + '%';
    img.style.top = -100*y/s + '%';
  });
  showResponse(4);
  showResponse(1);

  const archive = 'hull-v1-' + item.category + '.tar';
  const backbone = 'backbone-dinov2-vitb14-reg4.tar';
  $('#category-file').textContent = archive;
  $('#case-caption').textContent = item.category + ' · Cached renders';
  $('#inference').textContent = [
    'sha256sum -c ' + backbone + '.sha256 ' + archive + '.sha256 &&',
    'tar -xf ' + backbone + ' && tar -xf ' + archive + ' &&',
    'python scripts/infer.py --device cpu --cached-references \\',
    '  --case examples/' + item.category + '/anomaly/case.json --out outputs/' + item.category
  ].join('\n');
  $('#check-score').textContent = 'Look for an image score near ' + TRACES[i].scores[4] +
    ' in outputs/' + item.category + '/result.json. The full_image_map.npy file stores the pixel scores. This example uses all four cached renders and a supplied pose.';
});

// Display the original paper figure as five columns, without modifying its colors.
const comparisonNotes = [
  ['Vase', 'SplatPose+ also responds near the base. Embodied-AD peaks at the small bulge on the side.'],
  ['Cap', 'Both Dinomaly2 and Embodied-AD locate the dent. SplatPose+ responds across the brim.'],
  ['Helmet', 'SplatPose+ highlights the rim. Dinomaly2 adds a second peak on the left. Embodied-AD peaks at the dent.'],
  ['Turtle', 'Dinomaly2 highlights much of the body. Embodied-AD concentrates on the missing part.'],
  ['Bird', 'Dinomaly2 also highlights the background. Embodied-AD peaks at the missing brick in this photograph.']
];
const grid = $('#comparison-grid');
grid.append(grid.firstElementChild.cloneNode(true));
all('.case-controls .tabs').forEach((tabs, row) => {
  const buttons = [...tabs.children];
  function select(button) {
    const i = +button.dataset.example;
    buttons.forEach(el => pressed(el, el === button));
    const [name, note] = comparisonNotes[i];
    [...grid.children[row].children].forEach((figure, j) => {
      const cell = figure.lastElementChild;
      cell.style.backgroundPosition = (j*25) + '% ' + (100*(48+194*i)/(1018-190)) + '%';
      cell.setAttribute('role', 'img');
      cell.setAttribute('aria-label', name + ', ' + figure.firstElementChild.textContent);
    });
    const label = document.createElement('b');
    label.textContent = name + '. ';
    $('#compare-note').children[row].replaceChildren(label, note);
  }
  buttons.forEach(button => button.onclick = () => select(button));
  select(buttons[0]);
});

const frames = ACQUISITION_REPLAY, play = $('#play-replay');
let timer, current = 0;
function stop() {
  clearInterval(timer);
  timer = null;
  play.textContent = '▶ Play';
  pressed(play, false);
}
function showStep(i) {
  current = i;
  const frame = frames[i];
  $('#replay-cell-image').src = frame.cell;
  $('#replay-image').src = frame.image;
  $('#replay-image').alt = 'View ' + frame.step + (frame.visible ? ', defect visible' : ', defect hidden');
  $('#replay-position').value = i;
  $('#replay-pose').textContent = frame.pose === null ? frame.label : 'Pose ' + frame.pose;
  $('#replay-stage-dot').className = frame.stage;
  $('#replay-vis-badge').textContent = frame.visible ? 'Defect visible' : 'Defect hidden';
  $('#replay-vis-badge').className = frame.visible ? 'seen' : '';
  $('#replay-step').textContent = frame.step + ' / ' + frames.length;
  $('#replay-stage-pill').textContent = frame.stage === 'refine' ? 'Refinement' :
    frame.stage === 'suspect' ? 'Peak' : 'Coverage';
  $('#replay-score').textContent = 'z = ' + frame.z.toFixed(2);
  let explanation = 'View 12 has the highest pose-calibrated score. Two more views lower its score to the median, 10.66. View 13 then determines the object score of 20.88.';
  if (i === 11) explanation = 'View 12 scores 23.06. Once the robot finishes coverage, it returns to this angle to check whether the response persists.';
  if (i === 12) explanation = 'View 13 scores 20.88. After the robot verifies view 12, this becomes the highest remaining coverage score and determines the object score.';
  if (i === 13) explanation = 'At +8°, the score drops to 8.83. The robot now checks the other side of the original peak.';
  if (i === 14) explanation = 'At −12°, the score is 10.66. The median of 23.06, 8.83 and 10.66 replaces the original peak. View 13 now leads at 20.88.';
  $('#decision-text').textContent = explanation;
  choose('jump',i);
}
frames.forEach((frame,i) => {
  const button = document.createElement('button');
  button.dataset.jump = i;
  button.dataset.step = frame.step;
  button.className = frame.stage;
  button.setAttribute('aria-label','View ' + frame.step + ', z = ' + frame.z.toFixed(2));
  const bar = document.createElement('span');
  bar.style.height = Math.abs(frame.z)*3.7 + '%';
  bar.style.bottom = (7+Math.min(0,frame.z)*3.7) + '%';
  button.title = button.getAttribute('aria-label');
  button.append(bar);
  $('#score-track').append(button);
});
all('[data-jump]').forEach(el => el.onclick = () => { stop(); showStep(+el.dataset.jump); });
$('#replay-position').oninput = e => { stop(); showStep(+e.target.value); };
showStep(0);
play.onclick = () => {
  if (timer) return stop();
  if (current === frames.length-1) showStep(0);
  play.textContent = 'Ⅱ Pause';
  pressed(play, true);
  timer = setInterval(() => {
    showStep(current+1);
    if (current === frames.length-1) stop();
  },1100);
};
document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });

// Paper Table 1, image AUROC / pixel AP pairs, including the reported means.
const methods = [
  ['Embodied-AD',.969,.613,.838,.384,.954,.563,.956,.352,.929,.478],
  ['SplatPose+',.964,.630,.788,.282,.803,.235,.819,.258,.844,.351],
  ['PIAD',.972,.507,.643,.099,.637,.292,.936,.369,.797,.317],
  ['Dinomaly2',.652,.098,.713,.259,.924,.560,.853,.323,.786,.310],
  ['PatchCore',.772,.172,.622,.189,.770,.315,.941,.265,.776,.235],
  ['UniNet',.685,.088,.596,.225,.759,.373,.905,.359,.736,.261],
  ['SplatPose',.940,.571,.506,.058,.531,.183,.857,.308,.708,.280]
];
bind('metric', i => {
  const columns = [1,3,5,7,9].map(k => k+i);
  const best = columns.map(k => Math.max(...methods.map(row=>row[k])));
  const body = $('#results');
  body.replaceChildren();
  for(const method of [...methods].sort((a,b)=>b[9+i]-a[9+i])) {
    const row = body.insertRow();
    if(method === methods[0]) row.className = 'ours';
    row.insertCell().textContent = method[0];
    columns.forEach((k,j) => {
      const cell = row.insertCell();
      cell.textContent = method[k].toFixed(3);
      if(method[k] === best[j]) cell.className='best';
    });
  }
  $('#metric-note').textContent = 'Bold values lead each column. ' + (i ?
    'Embodied-AD leads on MAD-Real and RAD. SplatPose+ leads on MAD-Sim and PIAD on PIAD-Sim.' :
    'PIAD leads on MAD-Sim. Embodied-AD leads on MAD-Real, RAD and PIAD-Sim.');
});
// These choices configure real CLI commands. No model inference runs in the browser.
bind('pool', i => {
  const ap = i ? [0.439, 0.496] : [0.600, 0.592];
  all('.bars div').forEach((row, j) => {
    row.querySelector('span').style.width = (100 * ap[j]) + '%';
    row.querySelector('b').textContent = ap[j].toFixed(3);
  });
  $('#pool-explain').textContent = i ?
    'Pooled pixel AP favors passive inspection. Every acquired frame contributes, including angles that hide the defect.' :
    'Top-view pixel AP favors active inspection. Each object contributes its highest-ranked view.';
});

const controller = $('#controller');
const predictor = $('#predictor');
let online = false;
function configure() {
  const policy = controller.value;
  const detector = predictor.value;
  const mode = online ? 'online' : 'recorded';
  const dest = 'outputs/' + mode + '-' + policy.split(':').pop() + '-' + detector.split(':').pop();
  $('#mode-description').textContent = online ?
    'Use SAPIEN on a Vulkan ray-tracing GPU. Install ManiSkill 3.0.1 or set PANDA_URDF first. Each requested move goes through sampled path checks in simulation.' :
    'Download just bag0 (about 348 MB). Choose among 48 recorded views on a CPU. Each step reveals only the image you request.';
  $('#policy-help').textContent = {
    'active_plugins:TwoLook': online ? 'Move toward the peak of the first map, then stop after two views.' : 'Request views 00 and 01, then stop.',
    fixed: 'Visit the camera indices in order until the budget runs out.',
    adaptive: online ? 'Check the strongest view from a nearby continuous pose.' : 'Use the last view to revisit the strongest region from a nearby camera.'
  }[policy];
  $('#detector-help').textContent = detector === 'contrast' ?
    'Measure the difference between intensity and a blurred image.' :
    'Use image gradients as a simple example response map.';
  const lines = [
    'python -m pip install -r requirements-active.txt huggingface_hub',
    'python scripts/prepare_active.py --snapshot snapshot --data data \\',
    '  --category bag0 --download' + (online ? '' : ' --recorded-only'),
    ...(online ? ['python -m pip install -r snapshot/online/requirements.txt',
      'export CUDA_VISIBLE_DEVICES=0 RENDER_GPU=0'] : []),
    'export PYTHONPATH="$PWD/examples' + (online ? ':$PWD/snapshot/online' : '') + '"',
    'python scripts/evaluate_active.py --category bag0 --mode ' + mode + ' \\',
    '  --policy ' + policy + ' --detector ' + detector + ' \\',
    '  --limit 2 --max-views 4 --max-attempts 8' + (online ? ' --spp 4' : '') + ' \\',
    '  --out ' + dest
  ];
  $('#command').textContent = lines.join('\n');
  $('#run-result').textContent = 'Inspect ' + dest + '/bag0.json for the two episode traces and stop reasons. The paired .npz file contains localization results.';
}
bind('mode', i => { online = i === 1; configure(); });
controller.addEventListener('change', configure);
predictor.addEventListener('change', configure);

for (const button of all('[data-copy]')) {
  const block = document.getElementById(button.dataset.copy);
  const initial = button.textContent;
  let timeout;
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(block.textContent);
      button.textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(block);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = 'Selected for copying';
    }
    clearTimeout(timeout);
    timeout = setTimeout(() => { button.textContent = initial; }, 2600);
  });
}
