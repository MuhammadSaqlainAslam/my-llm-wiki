import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

const html = fs.readFileSync(new URL('../docs/note.html', import.meta.url), 'utf8');
const scriptSource = name => html.match(new RegExp(`function ${name}\\([^)]*\\) \\{[\\s\\S]*?\\n    \\}`))[0];

test('article URLs preserve note IDs for permanent links', () => {
  const source = html.match(/function noteUrl\(id\) \{[^\n]+\}/)[0];
  const noteUrl = eval(`${source}\nnoteUrl`);
  assert.equal(noteUrl('Native Sparse DeltaNet'), 'note.html?id=Native%20Sparse%20DeltaNet');
  assert.equal(noteUrl('A/B'), 'note.html?id=A%2FB');
});

test('article wikilinks become permanent note URLs', () => {
  const esc = value => String(value);
  const noteUrl = id => `note.html?id=${encodeURIComponent(id)}`;
  const resolveNoteLinks = eval(`${scriptSource('resolveNoteLinks')}\nresolveNoteLinks`);
  const rendered = resolveNoteLinks('Read [[Native Sparse DeltaNet|NSD]] and [[Sluice]].');
  assert.match(rendered, /href="note.html\?id=Native-Sparse-DeltaNet">NSD<\/a>/);
  assert.match(rendered, /href="note.html\?id=Sluice">Sluice<\/a>/);
});

test('citation copying includes source metadata and permanent URL', () => {
  const noteUrl = id => `note.html?id=${encodeURIComponent(id)}`;
  const citationForNote = eval(`${scriptSource('citationForNote')}\ncitationForNote`);
  const citation = citationForNote({
    id:'Paper-One', title:'Paper One', authors:'A. Researcher', year:'2026', arxiv:'2612.00001',
  });
  assert.match(citation, /A\. Researcher\. \(2026\)\. Paper One\. arXiv:2612.00001\./);
  assert.match(citation, /note.html\?id=Paper-One/);
});

test('table of contents uses headings and stable section IDs', () => {
  const slugifyHeading = eval(`${scriptSource('slugifyHeading')}\nslugifyHeading`);
  const esc = value => String(value);
  const buildTableOfContents = eval(`${scriptSource('buildTableOfContents')}\nbuildTableOfContents`);
  const headings = [
    {tagName: 'H2', textContent: 'The Idea', id: ''},
    {tagName: 'H3', textContent: 'Exact sparse training', id: ''},
  ];
  const body = {querySelectorAll: selector => selector === 'h2, h3' ? headings : []};
  const container = {innerHTML: ''};
  buildTableOfContents(body, container);
  assert.equal(headings[0].id, 'the-idea');
  assert.equal(headings[1].id, 'exact-sparse-training');
  assert.match(container.innerHTML, /class="h2" href="#the-idea"/);
  assert.match(container.innerHTML, /class="h3" href="#exact-sparse-training"/);
  assert.equal(slugifyHeading('***', 4), 'section-5');
});
