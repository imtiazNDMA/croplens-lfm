const form = document.querySelector('#screen-form');
const input = document.querySelector('#photo');
const button = document.querySelector('#screen-button');
const preview = document.querySelector('#preview');
const status = document.querySelector('#status');
const result = document.querySelector('#result');
const cropChoice = document.querySelector('#crop-choice');
let ready = false;
let previewURL;

cropChoice.addEventListener('change', () => {
  button.firstChild.textContent = cropChoice.value === 'Auto' ? 'Identify crop ' : 'Screen this photo ';
  result.hidden = true;
  document.querySelector('#scope').textContent = '';
  document.querySelector('#timing').textContent = '';
  status.textContent = 'Crop selection changed. Screen the photo again.';
});

input.addEventListener('change', () => {
  if (previewURL) URL.revokeObjectURL(previewURL);
  const file = input.files[0];
  result.hidden = true;
  document.querySelector('#timing').textContent = '';
  document.querySelector('#scope').textContent = '';
  preview.hidden = !file;
  document.querySelector('#empty-preview').hidden = Boolean(file);
  if (file) { previewURL = URL.createObjectURL(file); preview.src = previewURL; }
  button.disabled = !ready || !file;
  if (ready) status.textContent = file ? 'Ready to screen this photo.' : 'Choose a crop photo to begin.';
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  const file = input.files[0];
  if (!file || !ready) return;
  if (file.size > 10 * 1024 * 1024) { status.textContent = 'Choose a photo smaller than 10 MiB.'; return; }
  button.disabled = true;
  input.disabled = true;
  cropChoice.disabled = true;
  form.setAttribute('aria-busy', 'true');
  result.hidden = true;
  status.textContent = 'Checking the crop independently, then screening only if suitable…';
  try {
    const response = await fetch('/predict', { method: 'POST', body: file, headers: { 'X-Crop': cropChoice.value } });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Screening failed. Try another photo.');
    const screened = data.status === 'screened' && Boolean(data.condition);
    document.querySelector('#crop').textContent = data.crop || 'Unidentified';
    document.querySelector('#condition').textContent = screened ? data.condition.replaceAll('_', ' ') : '';
    document.querySelector('#timing').textContent = `${Math.round(data.elapsed_ms)} ms total · ${data.model_version}`;
    document.querySelector('#scope').textContent = data.supported_conditions?.length
      ? `${data.crop} adapter coverage: ${data.supported_conditions.map(value => value.replaceAll('_', ' ')).join(', ')}. Conditions outside this list cannot be assessed.`
      : '';
    result.hidden = !screened;
    status.textContent = data.message;
  } catch (error) {
    status.textContent = error.message;
  } finally {
    button.disabled = !ready;
    input.disabled = false;
    cropChoice.disabled = false;
    form.removeAttribute('aria-busy');
  }
});

fetch('/health').then(response => {
  if (!response.ok) throw new Error('Local model unavailable.');
  return response.json();
}).then(data => {
  ready = data.status === 'ready' && data.photo_check === true;
  button.disabled = !ready || !input.files[0];
  status.textContent = ready ? 'Choose a crop photo to begin.' : 'The independent photo check is unavailable. Screening is disabled.';
  document.querySelector('#version').textContent = `${data.release} · ${data.model_version}`;
  const groups = {};
  for (const item of data.supported) (groups[item.crop] ||= []).push(item.condition.replaceAll('_', ' '));
  for (const [crop, conditions] of Object.entries(groups)) {
    const line = document.createElement('p');
    line.textContent = `${crop}: ${conditions.join(', ')}`;
    document.querySelector('#supported').append(line);
  }
}).catch(() => { status.textContent = 'The local model is unavailable. Start the demo server, then reload this page.'; });
