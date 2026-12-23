import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

const html = fs.readFileSync(new URL('../docs/graph.html', import.meta.url), 'utf8');
const selectSource = html.match(/function selectVisibleGraphItems\([^)]*\) \{[\s\S]*?\n\}/)[0];
const labelSource = html.match(/function shouldShowGraphLabel\([^)]*\) \{[\s\S]*?\n\}/)[0];
const selectVisibleGraphItems = eval(`${selectSource}\nselectVisibleGraphItems`);
const shouldShowGraphLabel = eval(`${labelSource}\nshouldShowGraphLabel`);

const nodes = [
  {id:'paper',note_type:'paper',citation_count:100,inCount:4,r:10},
  {id:'concept',note_type:'concept',citation_count:0,inCount:8,r:7},
  {id:'reference',note_type:'reference',citation_count:0,inCount:2,r:5},
  {id:'nav',note_type:'navigation',citation_count:0,inCount:50,r:15},
];
for (let i=0;i<55;i++) nodes.push({id:`p${i}`,note_type:'paper',citation_count:50-i,inCount:1,r:8});
const edges = [
  {source:'paper',target:'concept'},
  {source:'paper',target:'nav'},
  {source:'paper',target:'p1'},
];

test('focused graph shows at most 50 papers and hides navigation', () => {
  const {visibleNodes,visibleEdges} = selectVisibleGraphItems(nodes,edges,{
    mode:'focus',noteType:'all',showNavigation:false,
  });
  assert.equal(visibleNodes.length,50);
  assert.ok(visibleNodes.every(n=>n.note_type==='paper'));
  assert.ok(!visibleNodes.some(n=>n.id==='nav'));
  assert.ok(visibleEdges.every(e=>e.source!=='nav'&&e.target!=='nav'));
});

test('type filters and navigation visibility work in full graph', () => {
  const concepts = selectVisibleGraphItems(nodes,edges,{
    mode:'full',noteType:'concept',showNavigation:false,
  });
  assert.deepEqual(concepts.visibleNodes.map(n=>n.id),['concept']);

  const withNavigation = selectVisibleGraphItems(nodes,edges,{
    mode:'full',noteType:'all',showNavigation:true,
  });
  assert.ok(withNavigation.visibleNodes.some(n=>n.id==='nav'));
});

test('labels adapt to zoom, density, node importance, and forced state', () => {
  const major = {r:14}, minor = {r:5};
  assert.equal(shouldShowGraphLabel(minor,0.5,354,false),false);
  assert.equal(shouldShowGraphLabel(major,0.5,354,false),true);
  assert.equal(shouldShowGraphLabel(minor,1.2,354,false),true);
  assert.equal(shouldShowGraphLabel(minor,0.5,50,false),true);
  assert.equal(shouldShowGraphLabel(minor,0.5,354,true),true);
});
