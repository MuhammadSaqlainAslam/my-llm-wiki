import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

const html = fs.readFileSync(new URL('../docs/index.html', import.meta.url), 'utf8');
function source(name) {
  return html.match(new RegExp(`function ${name}\\([^)]*\\) \\{[\\s\\S]*?\\n\\}`))[0];
}
const notes = [{
  id:'Paper-One', title:'A "Quoted" Paper', note_type:'paper', authors:'A. Researcher',
  year:'2026', arxiv:'2612.00001', citation_count:4, tags:['kv-cache','inference'],
}];

test('shareable URLs encode search, mode, sort, tab, and tags', () => {
  const query = 'kv cache', currentSearchMode = 'fulltext', sortBy = 'year', activeTab = 'timeline';
  const activeTags = new Set(['kv-cache','inference']);
  const buildViewUrl = eval(`${source('buildViewUrl')}\nbuildViewUrl`);
  const url = buildViewUrl('https://example.test/docs/index.html');
  assert.match(url, /q=kv\+cache/);
  assert.match(url, /mode=fulltext/);
  assert.match(url, /sort=year/);
  assert.match(url, /tab=timeline/);
  assert.match(url, /tags=inference%2Ckv-cache|tags=kv-cache%2Cinference/);
});

test('shared URLs restore explicit search state', () => {
  const location = {search:'?q=attention&mode=papers&sort=citations&tab=by-theme&tags=kv-cache'};
  let query = '', currentSearchMode = 'concepts', sortBy = 'title', activeTab = 'all';
  let activeTags = new Set();
  const searchEl = {value:''};
  function updateSearchClearBtn() {}
  const restoreViewFromUrl = eval(`${source('restoreViewFromUrl')}\nrestoreViewFromUrl`);
  restoreViewFromUrl();
  assert.equal(query, 'attention');
  assert.equal(currentSearchMode, 'papers');
  assert.equal(sortBy, 'citations');
  assert.equal(activeTab, 'by-theme');
  assert.deepEqual([...activeTags], ['kv-cache']);
  assert.equal(searchEl.value, 'attention');
});

test('CSV export escapes values and includes permanent URLs', () => {
  const location = {href:'https://example.test/docs/index.html'};
  const articleUrl = eval(`${source('articleUrl')}\narticleUrl`);
  const csvCell = eval(`${source('csvCell')}\ncsvCell`);
  const notesToCsv = eval(`${source('notesToCsv')}\nnotesToCsv`);
  const csv = notesToCsv(notes);
  assert.match(csv, /"A ""Quoted"" Paper"/);
  assert.match(csv, /"https:\/\/example.test\/docs\/note.html\?id=Paper-One"/);
  assert.match(csv, /"kv-cache;inference"/);
});

test('BibTeX export includes identifiers and unique keys', () => {
  const location = {href:'https://example.test/docs/index.html'};
  const articleUrl = eval(`${source('articleUrl')}\narticleUrl`);
  const bibEscape = eval(`${source('bibEscape')}\nbibEscape`);
  const notesToBibtex = eval(`${source('notesToBibtex')}\nnotesToBibtex`);
  const bib = notesToBibtex(notes);
  assert.match(bib, /@misc\{PaperOne20261,/);
  assert.match(bib, /eprint = \{2612.00001\}/);
  assert.match(bib, /archivePrefix = \{arXiv\}/);
  assert.match(bib, /url = \{https:\/\/example.test\/docs\/note.html\?id=Paper-One\}/);
});
