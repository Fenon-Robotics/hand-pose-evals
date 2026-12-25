// Each comparison is a single encoded movie. Both panels share every seek.
(() => {
  const gallery = document.querySelector('.gallery');
  if (!gallery) return;
  const movie = gallery.querySelector('video');
  const groups = [...gallery.querySelectorAll('.group-switch button')];
  const clips = [...gallery.querySelectorAll('.tiles a')];
  const modes = [...gallery.querySelectorAll('[data-pair]')];
  const rates = [...gallery.querySelectorAll('[data-rate]')];
  const output = gallery.querySelector('output');
  const title = gallery.querySelector('.clip-title');
  const steps = [...gallery.querySelectorAll('[data-step]')];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let selected, paired = false, rate, fps, length, pending = 0;
  let shouldPlay = !reduced, inView = false, changing = false;
  const frameIndex = () => Math.min(length - 1, Math.floor(movie.currentTime * fps + 0.0001));
  function count() {
    const i = changing ? pending : frameIndex();
    output.value = (i + 1) + ' / ' + length;
    steps[0].disabled = i === 0;
    steps[1].disabled = i === length - 1;
  }
  function speed(value) {
    rate = value;
    movie.defaultPlaybackRate = movie.playbackRate = value;
    for (const button of rates) button.setAttribute('aria-pressed', Number(button.dataset.rate) === value);
  }
  function playIfVisible() {
    if (inView && shouldPlay && !changing) movie.play().catch(() => {});
  }
  function select(clip, preserve = false) {
    const meta = clip.dataset;
    const changedGroup = selected?.dataset.group !== meta.group;
    if (changedGroup) speed(meta.group === 'Gen-HumanEgo' ? 1 : 0.5);
    pending = preserve ? (changing ? pending : frameIndex()) : 0;
    changing = true;
    selected = clip;
    fps = Number(meta.fps);
    length = Number(meta.frames);
    for (const tab of groups) tab.setAttribute('aria-pressed', tab.dataset.group === meta.group);
    for (const option of clips) {
      option.hidden = option.dataset.group !== meta.group;
      if (option === clip) option.setAttribute('aria-current', 'true');
      else option.removeAttribute('aria-current');
    }
    for (const mode of modes) mode.setAttribute('aria-pressed', mode.dataset.pair === String(paired));
    title.textContent = meta.label;
    const info = document.createElement('span');
    info.className = 'clip-info';
    info.textContent = length + ' frames · ' + fps + ' fps';
    if (Number(meta.empty)) info.textContent += ' · ' + meta.empty + ' frames without a pose';
    title.appendChild(info);
    gallery.querySelector('.download').href = clip.href;
    gallery.querySelector('.reference').href = meta.reference;
    movie.setAttribute('aria-label', meta.group + ' ' + meta.label +
      (paired ? ', ViDiHand2 on the left and FenHands on the right' : ', FenHands'));
    movie.poster = paired ? '' : clip.querySelector('img').src;
    const src = paired ? clip.href.replace(/\.mp4$/, '-pair.mp4') : clip.href;
    movie.classList.toggle('paired', paired);
    movie.dataset.group = meta.group;
    count();
    movie.onloadedmetadata = () => {
      if (movie.currentSrc !== src) return;
      if (pending) movie.currentTime = (pending + 0.25) / fps;
      changing = false;
      speed(rate);
      count();
      playIfVisible();
    };
    movie.src = src;
    movie.load();
  }
  for (const tab of groups) tab.onclick = () => {
    if (tab.dataset.group !== selected.dataset.group)
      select(clips.find(c => c.dataset.group === tab.dataset.group));
  };
  for (const clip of clips) clip.onclick = event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (clip !== selected) select(clip);
  };
  for (const mode of modes) mode.onclick = () => {
    const compare = mode.dataset.pair === 'true';
    if (compare !== paired) {
      paired = compare;
      select(selected, true);
    }
  };
  for (const button of rates) button.onclick = () => speed(Number(button.dataset.rate));
  for (const button of steps) button.onclick = () => {
    shouldPlay = false;
    movie.pause();
    const next = (changing ? pending : frameIndex()) + Number(button.dataset.step);
    pending = Math.max(0, Math.min(length - 1, next));
    if (!changing) movie.currentTime = (pending + 0.25) / fps;
    count();
  };
  movie.addEventListener('play', () => { shouldPlay = true; });
  movie.addEventListener('pause', () => {
    if (inView && !changing && movie.readyState) shouldPlay = false;
  });
  movie.addEventListener('timeupdate', count);
  movie.addEventListener('seeked', count);
  if (movie.requestVideoFrameCallback) {
    const tick = () => { count(); movie.requestVideoFrameCallback(tick); };
    movie.requestVideoFrameCallback(tick);
  }
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      inView = entry.isIntersecting && entry.intersectionRatio >= 0.15;
      if (inView) playIfVisible();
      else movie.pause();
    }, {threshold: [0, 0.15]}).observe(movie);
  } else inView = true;
  const initial = new URLSearchParams(location.search).get('clip');
  select(clips.find(c => c.dataset.id === initial) || clips[0]);
  gallery.classList.add('ready');
})();
