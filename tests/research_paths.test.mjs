import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

const html = fs.readFileSync(new URL('../docs/paths.html', import.meta.url), 'utf8');
const notes = JSON.parse(fs.readFileSync(new URL('../docs/notes.json', import.meta.url), 'utf8'));
const pathsSource = html.match(/const RESEARCH_PATHS = \[[\s\S]*?\];/)[0];
const renderSource = html.match(/function renderPaths\(notes\)\{[\s\S]*?\n\}/)[0];
const escSource = html.match(/function esc\(value\)\{[^\n]+\}/)[0];
const urlSource = html.match(/function noteUrl\(id\)\{[^\n]+\}/)[0];

test('all curated steps render real notes without missing placeholders', () => {
  const renderPaths = eval(`${pathsSource}\n${escSource}\n${urlSource}\n${renderSource}\nrenderPaths`);
  const container = {innerHTML:''};
  const document = {getElementById: () => container};
  renderPaths(notes);

  assert.doesNotMatch(container.innerHTML, /Missing note:/);
  assert.equal((container.innerHTML.match(/class="step-link"/g) || []).length, 42);
  assert.match(container.innerHTML, /note.html\?id=Multi-head-attention/);
  assert.match(container.innerHTML, /note.html\?id=The-2KB-Token/);
  assert.match(container.innerHTML, /note.html\?id=Beyond-Token-Balance/);
});
