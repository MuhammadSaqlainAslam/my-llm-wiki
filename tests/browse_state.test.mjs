import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

const html = fs.readFileSync(new URL('../docs/index.html', import.meta.url), 'utf8');
const saveSource = html.match(/function saveBrowseState\(\) \{[\s\S]*?\n\}/)[0];
const initSource = html.match(/async function init\(\) \{[\s\S]*?\n\}/)[0]
  .replace('async function init()', 'async function restoreInit()');

function createHarness(savedState) {
  const store = {'llm-wiki-browse-state': JSON.stringify(savedState)};
  const listeners = {};
  const localStorage = {
    getItem: key => store[key] || null,
    setItem: (key, value) => { store[key] = value; },
  };
  const tabs = ['all', 'top-cited', 'by-theme', 'timeline', 'agent'].map(tab => ({
    dataset: {tab},
    classList: {add() {}, remove() {}, toggle() {}},
    addEventListener(type, fn) { listeners[tab] = fn; },
  }));
  const searchEl = {value: ''};
  const headerCount = {textContent: ''};
  const byId = {}, byArxiv = {};
  let notes = [], query = '', sortBy = 'title', activeTab = 'all';
  let currentSearchMode = 'concepts', renders = 0;
  const document = {querySelectorAll: selector => selector === '.tab-btn' ? tabs : []};
  const fetch = async () => ({
    json: async () => [{id: 'Note', title: 'Note', tags: [], arxiv: ''}],
  });

  function saveAndInit() {
    const saveBrowseState = eval(`${saveSource}\nsaveBrowseState`);
    function setSearchMode(mode) { currentSearchMode = mode; saveBrowseState(); }
    function updateSearchClearBtn() {}
    function updateSearchModeLabels() {}
    function loadWikiMeta() {}
    function hasViewParams() { return false; }
    function updateViewUrl() {}
    function render() { renders++; }
    const restore = eval(`${initSource}\nrestoreInit`);
    return restore();
  }

  return {
    saveAndInit, listeners, store, searchEl, headerCount,
    get query() { return query; },
    get sortBy() { return sortBy; },
    get activeTab() { return activeTab; },
    get currentSearchMode() { return currentSearchMode; },
    get renders() { return renders; },
  };
}

test('preferences restore but saved search text is cleared', async () => {
  const harness = createHarness({
    query: 'delta attention', sortBy: 'year', activeTab: 'by-theme',
    currentSearchMode: 'fulltext',
  });
  await harness.saveAndInit();

  assert.equal(harness.query, '');
  assert.equal(harness.searchEl.value, '');
  assert.equal(harness.sortBy, 'year');
  assert.equal(harness.activeTab, 'by-theme');
  assert.equal(harness.currentSearchMode, 'fulltext');
  assert.equal(harness.headerCount.textContent, '1 notes');
  assert.equal(JSON.parse(harness.store['llm-wiki-browse-state']).query, undefined);

  harness.listeners.timeline();
  assert.equal(harness.activeTab, 'timeline');
  assert.equal(JSON.parse(harness.store['llm-wiki-browse-state']).activeTab, 'timeline');
  assert.ok(harness.renders >= 2);
});

test('invalid saved settings fall back to safe defaults', async () => {
  const harness = createHarness({
    query: 42, sortBy: 'unknown', activeTab: 'unknown', currentSearchMode: 'unknown',
  });
  await harness.saveAndInit();

  assert.equal(harness.query, '');
  assert.equal(harness.sortBy, 'title');
  assert.equal(harness.activeTab, 'all');
  assert.equal(harness.currentSearchMode, 'concepts');
});
